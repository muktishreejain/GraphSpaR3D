"""Conservative missing-object hypothesis generator for 3DPSG (`experiment/3dpsg/missing-object-recovery`).

Distinguishes three strict observation tiers:
1. `directly_observed`   — high visibility, verified scene graph node
2. `partially_observed`  — occluded/partially visible, verified scene graph node
3. `plausible_unconfirmed` — conservative hypothesis backed by concrete single-image evidence
   (e.g., heavily occluded low-point SAM fragment discarded by point-count filter behind a
   verified front occluder, or large unexplained occlusion shadow/cavity behind a nearer object).

Unconfirmed hypotheses are stored in `unconfirmed_hypotheses` with explicit existence probabilities
and are NEVER silently promoted into verified `nodes`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from graphspar3d.psg3d.journal.schema import (
    MissingObjectHypothesis,
    ObservationTier,
)


@dataclass
class MissingObjectHypothesisConfig:
    """Configurable thresholds for conservative missing-object hypothesis generation."""

    enabled: bool = False
    directly_observed_min_visibility: float = 0.85
    min_hypothesis_existence_prob: float = 0.22
    max_hypotheses_per_scene: int = 4
    min_cavity_occluder_area_px: int = 900
    min_unexplained_depth_cliff_fraction: float = 0.35

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "MissingObjectHypothesisConfig":
        cfg = cfg or {}
        has_sec = "missing_object_hypotheses" in cfg
        mc = cfg.get("missing_object_hypotheses", cfg)
        default_en = True if has_sec else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(mc.get("enabled", default_en)),
            directly_observed_min_visibility=float(mc.get("directly_observed_min_visibility", 0.85)),
            min_hypothesis_existence_prob=float(mc.get("min_hypothesis_existence_prob", 0.22)),
            max_hypotheses_per_scene=int(mc.get("max_hypotheses_per_scene", 4)),
            min_cavity_occluder_area_px=int(mc.get("min_cavity_occluder_area_px", 900)),
            min_unexplained_depth_cliff_fraction=float(mc.get("min_unexplained_depth_cliff_fraction", 0.35)),
        )


class ConservativeMissingObjectHandler:
    """Tags verified nodes with observation tiers and generates unconfirmed missing-object hypotheses."""

    def __init__(self, config: Optional[MissingObjectHypothesisConfig] = None):
        self.cfg = config or MissingObjectHypothesisConfig(enabled=True)

    def classify_verified_node_tiers(
        self,
        nodes_by_id: Dict[str, dict],
        amodal_records: Optional[Mapping[str, dict]] = None,
    ) -> Dict[str, str]:
        amodal_records = amodal_records or {}
        tiers: Dict[str, str] = {}
        for nid, node in nodes_by_id.items():
            am = (amodal_records.get(nid) or {}).get("amodal", {})
            occ_ratio = am.get("occlusion_ratio")
            if occ_ratio is not None:
                vis = 1.0 - float(occ_ratio)
            else:
                vis = float(node.get("visibility", 1.0))
            tier = (
                ObservationTier.DIRECTLY_OBSERVED.value
                if vis >= self.cfg.directly_observed_min_visibility
                else ObservationTier.PARTIALLY_OBSERVED.value
            )
            node["observation_tier"] = tier
            node["verified_node"] = True
            tiers[nid] = tier
        return tiers

    def generate_hypotheses(
        self,
        nodes_by_id: Mapping[str, dict],
        visible_masks: Mapping[str, np.ndarray],
        *,
        pre_filter_candidates: Optional[List[dict]] = None,
        occlusion_edges_count_by_occluder: Optional[Mapping[str, int]] = None,
        geometry_journal_objects: Optional[Mapping[str, dict]] = None,
    ) -> List[MissingObjectHypothesis]:
        """
        Propose conservative unconfirmed hypotheses ONLY from concrete image/geometry evidence:
        1. Candidate small visible fragments removed by strict phantom/point-count filters that sit
           adjacent to a nearer verified front occluder.
        2. Verified large front occluders exhibiting a strong rear depth-cliff boundary with zero
           currently explained occludees behind them (conservative hidden-cavity hypothesis).
        """
        if not self.cfg.enabled:
            return []

        pre_filter_candidates = pre_filter_candidates or []
        occlusion_edges_count_by_occluder = occlusion_edges_count_by_occluder or {}
        geometry_journal_objects = geometry_journal_objects or {}

        hypotheses: List[MissingObjectHypothesis] = []
        verified_bboxes = [n.get("bbox", [0, 0, 0, 0]) for n in nodes_by_id.values()]

        # Source 1: Low-visibility pre-filter SAM fragments adjacent to a verified front occluder.
        for idx, cand in enumerate(pre_filter_candidates):
            cbb = cand.get("bbox")
            if not cbb or len(cbb) < 4:
                continue
            sam_sc = float(cand.get("sam_score", 0.5))
            area = int(cand.get("area", 0))
            if area < 18 or sam_sc < 0.45:
                continue
            # Skip if already overlapping a verified node bbox heavily.
            cx, cy = 0.5 * (cbb[0] + cbb[2]), 0.5 * (cbb[1] + cbb[3])
            already_represented = any(
                (vb[0] <= cx <= vb[2] and vb[1] <= cy <= vb[3]) for vb in verified_bboxes if len(vb) == 4
            )
            if already_represented:
                continue

            # Check proximity to any verified node (potential occluder).
            nearest_occ: Optional[str] = None
            best_gap = 1e9
            for nid, vnode in nodes_by_id.items():
                vbb = vnode.get("bbox", [0, 0, 0, 0])
                dx = max(0.0, max(vbb[0] - cbb[2], cbb[0] - vbb[2]))
                dy = max(0.0, max(vbb[1] - cbb[3], cbb[1] - vbb[3]))
                gap = float(np.hypot(dx, dy))
                if gap < best_gap:
                    best_gap = gap
                    nearest_occ = nid

            if nearest_occ is None or best_gap > 16.0:
                continue

            ex_prob = float(np.clip(0.32 * sam_sc + 0.25 * min(1.0, area / 120.0), 0.15, 0.58))
            if ex_prob < self.cfg.min_hypothesis_existence_prob:
                continue
            occ_c = list(nodes_by_id[nearest_occ].get("centroid", [0.0, 0.0, 0.0]))
            est_c = [occ_c[0], occ_c[1], round(float(occ_c[2] + 0.12), 5)]
            hypotheses.append(
                MissingObjectHypothesis(
                    hypothesis_id=f"hyp_{len(hypotheses):02d}",
                    trigger_type="filtered_boundary_fragment",
                    occluder_node_id=nearest_occ,
                    existence_probability=ex_prob,
                    existence_uncertainty=1.0 - ex_prob,
                    estimated_centroid=est_c,
                    estimated_bbox=[float(x) for x in cbb],
                    candidate_attributes={"label": str(cand.get("label", "unknown_occluded_object"))},
                    supporting_evidence={
                        "evidence_source": "observed_rgb_fragment",
                        "fragment_area_px": area,
                        "sam_score": round(sam_sc, 4),
                        "border_gap_to_occluder_px": round(best_gap, 2),
                    },
                )
            )
            if len(hypotheses) >= self.cfg.max_hypotheses_per_scene:
                return hypotheses

        # Source 2: Large front object with high depth-cliff boundary fraction but zero detected occludees.
        for nid, vnode in sorted(nodes_by_id.items()):
            if len(hypotheses) >= self.cfg.max_hypotheses_per_scene:
                break
            if int(occlusion_edges_count_by_occluder.get(nid, 0)) > 0:
                continue
            vm = visible_masks.get(nid)
            if vm is None or int(vm.sum()) < self.cfg.min_cavity_occluder_area_px:
                continue
            obs_g = (geometry_journal_objects.get(nid) or {}).get("observed_geometry", {})
            cliff = float(obs_g.get("boundary_cliff_fraction", 0.0))
            if cliff < self.cfg.min_unexplained_depth_cliff_fraction:
                continue

            ex_prob = float(np.clip(0.20 + 0.42 * cliff, 0.22, 0.49))
            if ex_prob < self.cfg.min_hypothesis_existence_prob:
                continue
            occ_c = list(vnode.get("centroid", [0.0, 0.0, 0.0]))
            occ_e = list(vnode.get("extent", [0.15, 0.15, 0.15]))
            est_c = [occ_c[0], occ_c[1], round(float(occ_c[2] + max(occ_e[2], 0.14)), 5)]
            hypotheses.append(
                MissingObjectHypothesis(
                    hypothesis_id=f"hyp_{len(hypotheses):02d}",
                    trigger_type="unexplained_rear_depth_cavity",
                    occluder_node_id=nid,
                    existence_probability=ex_prob,
                    existence_uncertainty=1.0 - ex_prob,
                    estimated_centroid=est_c,
                    estimated_bbox=vnode.get("bbox"),
                    candidate_attributes={"label": "unconfirmed_hidden_object"},
                    supporting_evidence={
                        "evidence_source": "inferred_depth_discontinuity",
                        "occluder_area_px": int(vm.sum()),
                        "unexplained_boundary_cliff_fraction": round(cliff, 4),
                    },
                )
            )

        return hypotheses
