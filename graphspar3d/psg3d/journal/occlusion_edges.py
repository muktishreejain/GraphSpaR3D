"""Explicit directed occlusion-edge builder for 3DPSG (`experiment/3dpsg/occlusion-edges`).

Keeps directed `occluder -> occludee` relationships separate from general spatial relations
(`front_of`/`behind`/`left_of`/`right_of`), tracks visible vs. inferred amodal vs. 3D geometric
evidence separately, and represents multiple plausible occluders when image evidence is ambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np

from graphspar3d.psg3d.journal.schema import OcclusionEdgeRecord


@dataclass
class ExplicitOcclusionEdgeConfig:
    """Configurable thresholds and ambiguity handling for directed occlusion edges."""

    enabled: bool = False
    min_occlusion_probability: float = 0.28
    ambiguity_margin_max: float = 0.18
    max_plausible_occluders_per_node: int = 3
    boundary_dilate_px: int = 3
    depth_temperature: float = 0.06
    mirror_to_legacy_graph_edges: bool = True

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "ExplicitOcclusionEdgeConfig":
        cfg = cfg or {}
        has_sec = "explicit_occlusion_edges" in cfg
        oc = cfg.get("explicit_occlusion_edges", cfg)
        default_en = True if has_sec else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(oc.get("enabled", default_en)),
            min_occlusion_probability=float(oc.get("min_occlusion_probability", 0.28)),
            ambiguity_margin_max=float(oc.get("ambiguity_margin_max", 0.18)),
            max_plausible_occluders_per_node=int(oc.get("max_plausible_occluders_per_node", 3)),
            boundary_dilate_px=int(oc.get("boundary_dilate_px", 3)),
            depth_temperature=float(oc.get("depth_temperature", 0.06)),
            mirror_to_legacy_graph_edges=bool(oc.get("mirror_to_legacy_graph_edges", True)),
        )


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


class ExplicitOcclusionEdgeBuilder:
    """Infers directed occluder -> occludee edges with separated visible, amodal, and 3D evidence."""

    def __init__(self, config: Optional[ExplicitOcclusionEdgeConfig] = None):
        self.cfg = config or ExplicitOcclusionEdgeConfig(enabled=True)

    def build_occlusion_edges(
        self,
        nodes_by_id: Mapping[str, dict],
        visible_masks: Mapping[str, np.ndarray],
        *,
        inferred_occluded_masks: Optional[Mapping[str, np.ndarray]] = None,
        amodal_records: Optional[Mapping[str, dict]] = None,
        uncertainty_records: Optional[Mapping[str, dict]] = None,
    ) -> List[OcclusionEdgeRecord]:
        inferred_occluded_masks = inferred_occluded_masks or {}
        amodal_records = amodal_records or {}
        uncertainty_records = uncertainty_records or {}

        rad = max(1, int(self.cfg.boundary_dilate_px))
        kernel = np.ones((2 * rad + 1, 2 * rad + 1), np.uint8)
        dilated_vis: Dict[str, np.ndarray] = {
            oid: cv2.dilate(m.astype(np.uint8), kernel, iterations=1) > 0
            for oid, m in visible_masks.items()
        }

        nids = sorted(nodes_by_id.keys())
        edges_out: List[OcclusionEdgeRecord] = []

        # Evaluate candidate occluders `u` for each potential occludee `v`.
        for v_id in nids:
            node_v = nodes_by_id[v_id]
            vis_v = visible_masks.get(v_id)
            if vis_v is None or not vis_v.any():
                continue
            occ_v = inferred_occluded_masks.get(v_id)
            am_v = (amodal_records.get(v_id) or {}).get("amodal", {})
            occ_ratio_v = float(am_v.get("occlusion_ratio") or max(0.0, 1.0 - float(node_v.get("visibility", 1.0))))
            cv_xyz = np.asarray(node_v.get("centroid", [0.0, 0.0, 0.0]), dtype=np.float64)
            ev_xyz = np.asarray(node_v.get("extent", [0.15, 0.15, 0.15]), dtype=np.float64)
            uv_dep = (uncertainty_records.get(v_id) or {}).get("depth_uncertainty", {})
            sigma_zv = float(uv_dep.get("depth_std", 0.04))
            vis_v_perim = max(int((vis_v & (~(cv2.erode(vis_v.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))).sum()), 1)

            candidates_for_v: List[Tuple[str, float, float, Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []

            for u_id in nids:
                if u_id == v_id:
                    continue
                vis_u = visible_masks.get(u_id)
                if vis_u is None or not vis_u.any():
                    continue
                node_u = nodes_by_id[u_id]
                cu_xyz = np.asarray(node_u.get("centroid", [0.0, 0.0, 0.0]), dtype=np.float64)
                eu_xyz = np.asarray(node_u.get("extent", [0.15, 0.15, 0.15]), dtype=np.float64)
                uu_dep = (uncertainty_records.get(u_id) or {}).get("depth_uncertainty", {})
                sigma_zu = float(uu_dep.get("depth_std", 0.04))

                # 1. Observed visible evidence: shared boundary contact between u's dilated visible mask and v's visible mask.
                contact_px = int((dilated_vis[u_id] & vis_v).sum())
                contact_frac = float(np.clip(contact_px / float(vis_v_perim), 0.0, 1.0))

                # 2. Inferred amodal evidence (tagged explicitly as inferred): u's visible mask covering v's inferred hidden region.
                amodal_cover_frac = 0.0
                amodal_overlap_px = 0
                if occ_v is not None and int(occ_v.sum()) > 0:
                    amodal_overlap_px = int((vis_u & occ_v).sum())
                    amodal_cover_frac = float(np.clip(amodal_overlap_px / float(max(int(occ_v.sum()), 1)), 0.0, 1.0))

                # 3. 3D Geometric line-of-sight & depth ordering evidence (smaller z = closer to camera).
                dz = float(cv_xyz[2] - cu_xyz[2])  # positive => u is closer than v
                joint_sigma = max(float(np.hypot(sigma_zu, sigma_zv)), self.cfg.depth_temperature)
                prob_u_nearer = _sigmoid(dz / joint_sigma)

                lat_dist = abs(float(cu_xyz[0] - cv_xyz[0]))
                lat_rad = max(0.5 * float(eu_xyz[0] + ev_xyz[0]), 0.06)
                los_cone_overlap = float(np.clip(1.0 - (lat_dist / (1.35 * lat_rad)), 0.0, 1.0))

                if contact_px == 0 and amodal_overlap_px == 0:
                    continue

                if occ_v is not None and int(occ_v.sum()) > 0:
                    spatial_block_cue = 0.62 * amodal_cover_frac + 0.23 * contact_frac + 0.15 * los_cone_overlap
                else:
                    spatial_block_cue = 0.58 * contact_frac + 0.42 * los_cone_overlap * min(1.0, occ_ratio_v * 2.0 + 0.25)

                occ_prob = float(np.clip(prob_u_nearer * spatial_block_cue * 1.35, 0.0, 0.995))
                if occ_prob < self.cfg.min_occlusion_probability:
                    continue

                amo_unc_v = float(
                    (uncertainty_records.get(v_id) or {})
                    .get("amodal_completion_uncertainty", {})
                    .get("amodal_completion_uncertainty")
                    or 0.25
                )
                depth_ambig = float(4.0 * prob_u_nearer * (1.0 - prob_u_nearer))  # 1 at dz=0, 0 when well separated
                edge_unc = float(np.clip(0.50 * depth_ambig + 0.30 * amo_unc_v + 0.20 * (1.0 - spatial_block_cue), 0.02, 0.98))
                edge_conf = float(np.clip(occ_prob * (1.0 - 0.5 * edge_unc), 0.05, 0.995))

                vis_ev = {
                    "evidence_source": "observed_rgb",
                    "shared_boundary_contact_px": contact_px,
                    "visible_perimeter_contact_fraction": round(contact_frac, 4),
                }
                amo_ev = {
                    "evidence_source": "inferred_amodal",
                    "active": bool(occ_v is not None and int(occ_v.sum()) > 0),
                    "occluder_visible_on_occludee_hidden_px": amodal_overlap_px,
                    "hidden_region_explained_fraction": round(amodal_cover_frac, 4),
                }
                geo_ev = {
                    "evidence_source": "monocular_vggt_3d",
                    "signed_depth_gap_zv_minus_zu": round(dz, 5),
                    "prob_occluder_nearer": round(prob_u_nearer, 5),
                    "line_of_sight_lateral_overlap": round(los_cone_overlap, 4),
                }
                candidates_for_v.append((u_id, occ_prob, edge_unc, vis_ev, amo_ev, geo_ev))

            if not candidates_for_v:
                continue

            candidates_for_v.sort(key=lambda item: item[1], reverse=True)
            kept = candidates_for_v[: max(1, self.cfg.max_plausible_occluders_per_node)]
            is_ambig = (
                len(kept) >= 2 and (kept[0][1] - kept[1][1]) <= self.cfg.ambiguity_margin_max
            )
            ambig_gid = f"occ_ambig_{v_id}" if is_ambig else None

            for rank_idx, (u_id, occ_prob, edge_unc, vis_ev, amo_ev, geo_ev) in enumerate(kept):
                alts = [
                    {"occluder_id": other_u, "occlusion_probability": round(other_p, 4)}
                    for j, (other_u, other_p, _, _, _, _) in enumerate(kept)
                    if j != rank_idx
                ]
                edge_conf = float(np.clip(occ_prob * (1.0 - 0.45 * edge_unc), 0.05, 0.995))
                edges_out.append(
                    OcclusionEdgeRecord(
                        occluder_id=u_id,
                        occludee_id=v_id,
                        occlusion_probability=occ_prob,
                        occlusion_confidence=edge_conf,
                        occlusion_uncertainty=edge_unc,
                        supporting_visible_evidence=vis_ev,
                        supporting_amodal_evidence=amo_ev,
                        geometric_evidence=geo_ev,
                        is_ambiguous=is_ambig,
                        ambiguity_group_id=ambig_gid,
                        alternative_occluders=alts,
                    )
                )

        return edges_out
