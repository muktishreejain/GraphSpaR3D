"""Evidence-driven adaptive 3D scene graph refinement (`experiment/3dpsg/adaptive-refinement`).

Refines spatial relation distributions and geometric consistency without hallucinating unsupported
nodes or edges:
1. Computes uncertainty-propagated probabilistic spatial edges (`left_of`/`right_of`, `front_of`/`behind`).
2. Detects and resolves antisymmetry and 3-cycle transitivity contradictions by down-weighting
   high-uncertainty conflict edges while preserving confident baseline edges.
3. Enforces physical occlusion–depth consistency within 1.5 sigma depth uncertainty bounds when an
   explicit high-confidence occlusion edge proves `u` occludes `v` yet noisy monocular depth inverted `z`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from graphspar3d.psg3d.journal.schema import (
    OcclusionEdgeRecord,
    SpatialRelationDistributionEdge,
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass
class AdaptiveGraphRefinementConfig:
    """Configurable parameters for evidence-driven graph refinement."""

    enabled: bool = False
    spatial_deadzone: float = 0.035
    min_spatial_edge_prob: float = 0.52
    enable_cycle_breaking: bool = True
    enable_occlusion_depth_consistency: bool = True
    max_depth_nudge_sigma: float = 1.5
    high_confidence_occlusion_min: float = 0.65

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "AdaptiveGraphRefinementConfig":
        cfg = cfg or {}
        has_sec = "adaptive_refinement" in cfg
        ar = cfg.get("adaptive_refinement", cfg)
        default_en = True if has_sec else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(ar.get("enabled", default_en)),
            spatial_deadzone=float(ar.get("spatial_deadzone", 0.035)),
            min_spatial_edge_prob=float(ar.get("min_spatial_edge_prob", 0.52)),
            enable_cycle_breaking=bool(ar.get("enable_cycle_breaking", True)),
            enable_occlusion_depth_consistency=bool(ar.get("enable_occlusion_depth_consistency", True)),
            max_depth_nudge_sigma=float(ar.get("max_depth_nudge_sigma", 1.5)),
            high_confidence_occlusion_min=float(ar.get("high_confidence_occlusion_min", 0.65)),
        )


class AdaptiveSceneGraphRefiner:
    """Refines node geometry consistency and probabilistic spatial relation edges."""

    def __init__(self, config: Optional[AdaptiveGraphRefinementConfig] = None):
        self.cfg = config or AdaptiveGraphRefinementConfig(enabled=True)

    def _refine_occlusion_depth_ordering(
        self,
        nodes_by_id: Dict[str, dict],
        occlusion_edges: List[OcclusionEdgeRecord],
        uncertainty_records: Mapping[str, dict],
    ) -> List[Dict[str, Any]]:
        adjustments: List[Dict[str, Any]] = []
        if not self.cfg.enable_occlusion_depth_consistency:
            return adjustments

        for oe in occlusion_edges:
            if oe.occlusion_confidence < self.cfg.high_confidence_occlusion_min or oe.is_ambiguous:
                continue
            u, v = oe.occluder_id, oe.occludee_id
            if u not in nodes_by_id or v not in nodes_by_id:
                continue
            cu = list(nodes_by_id[u].get("centroid", [0.0, 0.0, 0.0]))
            cv = list(nodes_by_id[v].get("centroid", [0.0, 0.0, 0.0]))
            if cu[2] < cv[2] - 0.01:
                continue  # Already consistent (occluder nearer than occludee).

            su = float((uncertainty_records.get(u) or {}).get("depth_uncertainty", {}).get("depth_std", 0.05))
            sv = float((uncertainty_records.get(v) or {}).get("depth_uncertainty", {}).get("depth_std", 0.05))
            max_shift = self.cfg.max_depth_nudge_sigma * (su + sv + 0.02)
            needed = (cu[2] - cv[2]) + 0.025
            if needed <= max_shift:
                w_u = su / max(su + sv, 1e-5)
                w_v = 1.0 - w_u
                old_zu, old_zv = cu[2], cv[2]
                cu[2] = round(float(cu[2] - w_u * needed), 6)
                cv[2] = round(float(cv[2] + w_v * needed), 6)
                nodes_by_id[u]["centroid"] = cu
                nodes_by_id[v]["centroid"] = cv
                adjustments.append({
                    "occluder": u,
                    "occludee": v,
                    "old_z_pair": [round(old_zu, 5), round(old_zv, 5)],
                    "new_z_pair": [cu[2], cv[2]],
                    "occlusion_confidence": round(oe.occlusion_confidence, 4),
                })
        return adjustments

    def _compute_pairwise_spatial_distributions(
        self,
        nodes_by_id: Mapping[str, dict],
        uncertainty_records: Mapping[str, dict],
    ) -> List[SpatialRelationDistributionEdge]:
        nids = sorted(nodes_by_id.keys())
        spatial_edges: List[SpatialRelationDistributionEdge] = []
        eps = self.cfg.spatial_deadzone

        for u in nids:
            nu = nodes_by_id[u]
            cu = np.asarray(nu.get("centroid", [0.0, 0.0, 0.0]), dtype=np.float64)
            gu = (uncertainty_records.get(u) or {}).get("geometric_uncertainty", {})
            std_u = np.asarray(gu.get("centroid_bootstrap_std_xyz") or [0.035, 0.035, 0.045], dtype=np.float64)
            ex_u = float(nu.get("confidence", {}).get("existence", 0.85))

            for v in nids:
                if u == v:
                    continue
                nv = nodes_by_id[v]
                cv = np.asarray(nv.get("centroid", [0.0, 0.0, 0.0]), dtype=np.float64)
                gv = (uncertainty_records.get(v) or {}).get("geometric_uncertainty", {})
                std_v = np.asarray(gv.get("centroid_bootstrap_std_xyz") or [0.035, 0.035, 0.045], dtype=np.float64)
                ex_v = float(nv.get("confidence", {}).get("existence", 0.85))
                pair_ex = float(np.sqrt(max(ex_u, 0.05) * max(ex_v, 0.05)))

                sig_x = max(float(np.hypot(std_u[0], std_v[0])), 0.03)
                sig_z = max(float(np.hypot(std_u[2], std_v[2])), 0.04)
                dx = float(cv[0] - cu[0])  # dx > 0 => u has smaller x => u is left_of v
                dz = float(cv[2] - cu[2])  # dz > 0 => u has smaller z => u is front_of v
                dist_3d = float(np.linalg.norm(cu - cv))

                p_left = _norm_cdf((dx - eps) / sig_x)
                p_right = _norm_cdf((-dx - eps) / sig_x)
                p_lat_none = max(0.0, 1.0 - p_left - p_right)

                p_front = _norm_cdf((dz - eps) / sig_z)
                p_behind = _norm_cdf((-dz - eps) / sig_z)
                p_dep_none = max(0.0, 1.0 - p_front - p_behind)

                rel_probs = {
                    "left_of": p_left,
                    "right_of": p_right,
                    "lateral_neutral": p_lat_none,
                    "front_of": p_front,
                    "behind": p_behind,
                    "depth_neutral": p_dep_none,
                }
                feats = {
                    "distance": dist_3d,
                    "depth_difference": float(cu[2] - cv[2]),
                    "depth_gap": abs(dz),
                    "lateral_gap": abs(dx),
                }

                # Emit horizontal edge if probability exceeds threshold.
                for rel_name, p_val in (("left_of", p_left), ("right_of", p_right)):
                    if p_val >= self.cfg.min_spatial_edge_prob:
                        unc = float(np.clip(1.0 - abs(2.0 * p_val - 1.0), 0.01, 0.99))
                        conf = float(np.clip(p_val * pair_ex, 0.05, 0.995))
                        spatial_edges.append(
                            SpatialRelationDistributionEdge(
                                source=u,
                                target=v,
                                primary_relation=rel_name,
                                probability=p_val,
                                confidence=conf,
                                uncertainty=unc,
                                relation_probs=rel_probs,
                                features=feats,
                                refined=True,
                            )
                        )

                # Emit depth spatial edge (strictly distinct from occlusion edges!).
                for rel_name, p_val in (("front_of", p_front), ("behind", p_behind)):
                    if p_val >= self.cfg.min_spatial_edge_prob:
                        unc = float(np.clip(1.0 - abs(2.0 * p_val - 1.0), 0.01, 0.99))
                        conf = float(np.clip(p_val * pair_ex, 0.05, 0.995))
                        spatial_edges.append(
                            SpatialRelationDistributionEdge(
                                source=u,
                                target=v,
                                primary_relation=rel_name,
                                probability=p_val,
                                confidence=conf,
                                uncertainty=unc,
                                relation_probs=rel_probs,
                                features=feats,
                                refined=True,
                            )
                        )

        return spatial_edges

    def _break_directed_cycles(
        self,
        edges: List[SpatialRelationDistributionEdge],
    ) -> Tuple[List[SpatialRelationDistributionEdge], int]:
        """Eliminate any directed 2-cycles or 3-cycles per transitive relation by removing the weakest link."""
        if not self.cfg.enable_cycle_breaking:
            return edges, 0
        removed_count = 0
        kept_edges = list(edges)

        for rel in ("left_of", "right_of", "front_of", "behind"):
            while True:
                rel_map: Dict[Tuple[str, str], SpatialRelationDistributionEdge] = {
                    (e.source, e.target): e for e in kept_edges if e.primary_relation == rel
                }
                adj: Dict[str, List[str]] = {}
                for u, v in rel_map:
                    adj.setdefault(u, []).append(v)

                cycle_edges: Optional[List[SpatialRelationDistributionEdge]] = None
                # Check 2-cycles first
                for (u, v), e_uv in rel_map.items():
                    if (v, u) in rel_map:
                        cycle_edges = [e_uv, rel_map[(v, u)]]
                        break
                # Check 3-cycles
                if cycle_edges is None:
                    for u, nbrs_u in adj.items():
                        for v in nbrs_u:
                            for w in adj.get(v, []):
                                if (w, u) in rel_map:
                                    cycle_edges = [rel_map[(u, v)], rel_map[(v, w)], rel_map[(w, u)]]
                                    break
                            if cycle_edges:
                                break
                        if cycle_edges:
                            break

                if cycle_edges is None:
                    break
                weakest = min(cycle_edges, key=lambda e: e.confidence)
                kept_edges.remove(weakest)
                removed_count += 1

        return kept_edges, removed_count

    def refine(
        self,
        nodes_by_id: Dict[str, dict],
        baseline_edges: List[dict],
        occlusion_edges: List[OcclusionEdgeRecord],
        uncertainty_records: Optional[Mapping[str, dict]] = None,
    ) -> Tuple[Dict[str, dict], List[dict], Dict[str, Any]]:
        """
        Perform adaptive graph refinement returning `(refined_nodes_by_id, refined_spatial_edges, report)`.
        """
        uncertainty_records = uncertainty_records or {}
        depth_nudges = self._refine_occlusion_depth_ordering(nodes_by_id, occlusion_edges, uncertainty_records)
        prob_spatial = self._compute_pairwise_spatial_distributions(nodes_by_id, uncertainty_records)
        clean_spatial, cycles_broken = self._break_directed_cycles(prob_spatial)

        # Preserve non-directional baseline edges (`near`, `resting_on`, `supported_by`) untouched.
        preserved_aux = [
            dict(e)
            for e in baseline_edges
            if e.get("relation") not in ("left_of", "right_of", "front_of", "behind", "occludes", "occluded_by")
        ]
        final_edges = [e.to_v1_edge() for e in clean_spatial] + preserved_aux

        uncertain_edges = [
            {"source": e.source, "target": e.target, "relation": e.primary_relation, "uncertainty": round(e.uncertainty, 4)}
            for e in clean_spatial
            if e.uncertainty >= 0.45
        ]
        report = {
            "enabled": bool(self.cfg.enabled),
            "num_depth_consistency_adjustments": len(depth_nudges),
            "depth_adjustments": depth_nudges,
            "cycles_broken": cycles_broken,
            "num_refined_spatial_edges": len(clean_spatial),
            "num_preserved_auxiliary_edges": len(preserved_aux),
            "num_uncertain_spatial_edges": len(uncertain_edges),
            "uncertain_spatial_edges": uncertain_edges[:25],
        }
        return nodes_by_id, final_edges, report
