"""Probabilistic multi-cue object association for 3DPSG (`experiment/3dpsg/probabilistic-association`).

Evaluates candidate object pairs using:
1. Visible mask overlap (`visible_iou`)
2. Amodal mask consistency (`amodal_iou`)
3. Semantic attribute similarity (`semantic_similarity`)
4. 3D centroid proximity normalized by extent & geometric uncertainty (`centroid_affinity`)
5. 3D extent compatibility (`extent_similarity`)
6. Monocular depth consistency (`depth_consistency`)
7. Occlusion ordering veto (`occluder_veto` — never merge an occluder with its occludee solely due to amodal overlap!)
8. Object-existence confidence (`existence_pair_prior`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from graphspar3d.psg3d.journal.schema import AssociationPairDecision


def _mask_iou(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    u = int((a | b).sum())
    if u <= 0:
        return 0.0
    return float(int((a & b).sum()) / float(u))


@dataclass
class ProbabilisticAssociationConfig:
    """Configurable weights and anti-overmerge guards for probabilistic object association."""

    enabled: bool = False
    merge_probability_threshold: float = 0.68
    ambiguous_band_low: float = 0.42
    ambiguous_band_high: float = 0.68
    occluder_depth_gap_veto: float = 0.045
    occluder_hidden_overlap_veto: float = 0.12
    min_semantic_sim_for_split_merge: float = 0.72
    w_visible_iou: float = 0.24
    w_amodal_iou: float = 0.18
    w_semantic: float = 0.22
    w_centroid: float = 0.16
    w_extent: float = 0.10
    w_depth: float = 0.10

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "ProbabilisticAssociationConfig":
        cfg = cfg or {}
        has_sec = "probabilistic_association" in cfg
        pa = cfg.get("probabilistic_association", cfg)
        default_en = True if has_sec else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(pa.get("enabled", default_en)),
            merge_probability_threshold=float(pa.get("merge_probability_threshold", 0.68)),
            ambiguous_band_low=float(pa.get("ambiguous_band_low", 0.42)),
            ambiguous_band_high=float(pa.get("ambiguous_band_high", 0.68)),
            occluder_depth_gap_veto=float(pa.get("occluder_depth_gap_veto", 0.045)),
            occluder_hidden_overlap_veto=float(pa.get("occluder_hidden_overlap_veto", 0.12)),
            min_semantic_sim_for_split_merge=float(pa.get("min_semantic_sim_for_split_merge", 0.72)),
            w_visible_iou=float(pa.get("w_visible_iou", 0.24)),
            w_amodal_iou=float(pa.get("w_amodal_iou", 0.18)),
            w_semantic=float(pa.get("w_semantic", 0.22)),
            w_centroid=float(pa.get("w_centroid", 0.16)),
            w_extent=float(pa.get("w_extent", 0.10)),
            w_depth=float(pa.get("w_depth", 0.10)),
        )


class ProbabilisticObjectAssociator:
    """Associates duplicate or occluder-split detections while protecting distinct occluded objects."""

    def __init__(self, config: Optional[ProbabilisticAssociationConfig] = None):
        self.cfg = config or ProbabilisticAssociationConfig(enabled=True)

    @staticmethod
    def _semantic_similarity(attr_a: dict, attr_b: dict) -> float:
        weights = {"color": 0.38, "shape": 0.34, "material": 0.14, "size": 0.14}
        score = 0.0
        total_w = 0.0
        for key, w in weights.items():
            va = str(attr_a.get(key, "") or "").lower()
            vb = str(attr_b.get(key, "") or "").lower()
            if not va or not vb or va == "unknown" or vb == "unknown":
                continue
            total_w += w
            if va == vb:
                score += w
        return float(score / total_w) if total_w > 0 else 0.5

    def _check_occluder_veto(
        self,
        obj_a: dict,
        obj_b: dict,
        vis_a: Optional[np.ndarray],
        vis_b: Optional[np.ndarray],
        occ_a: Optional[np.ndarray],
        occ_b: Optional[np.ndarray],
    ) -> Tuple[bool, float]:
        """
        Return `(veto_triggered, occlusion_ordering_score)`.

        Prevents merging an occluder and an occludee simply because their amodal masks overlap.
        """
        za = float((obj_a.get("centroid") or [0.0, 0.0, 0.0])[2])
        zb = float((obj_b.get("centroid") or [0.0, 0.0, 0.0])[2])
        dz = abs(za - zb)

        overlap_a_blocks_b = 0.0
        if vis_a is not None and occ_b is not None and int(occ_b.sum()) > 0:
            overlap_a_blocks_b = float(int((vis_a & occ_b).sum()) / float(max(int(occ_b.sum()), 1)))
        overlap_b_blocks_a = 0.0
        if vis_b is not None and occ_a is not None and int(occ_a.sum()) > 0:
            overlap_b_blocks_a = float(int((vis_b & occ_a).sum()) / float(max(int(occ_a.sum()), 1)))

        if za < zb - self.cfg.occluder_depth_gap_veto and overlap_a_blocks_b >= self.cfg.occluder_hidden_overlap_veto:
            return True, overlap_a_blocks_b
        if zb < za - self.cfg.occluder_depth_gap_veto and overlap_b_blocks_a >= self.cfg.occluder_hidden_overlap_veto:
            return True, overlap_b_blocks_a
        # Strong depth separation with disjoint visible masks and different colors also vetoes merge.
        if dz > 3.0 * self.cfg.occluder_depth_gap_veto and max(overlap_a_blocks_b, overlap_b_blocks_a) > 0.05:
            return True, max(overlap_a_blocks_b, overlap_b_blocks_a)
        return False, max(overlap_a_blocks_b, overlap_b_blocks_a)

    def score_pair(
        self,
        id_a: str,
        id_b: str,
        obj_a: dict,
        obj_b: dict,
        attr_a: dict,
        attr_b: dict,
        vis_a: Optional[np.ndarray],
        vis_b: Optional[np.ndarray],
        amo_a: Optional[np.ndarray],
        amo_b: Optional[np.ndarray],
        occ_a: Optional[np.ndarray],
        occ_b: Optional[np.ndarray],
        ex_a: float,
        ex_b: float,
    ) -> AssociationPairDecision:
        vis_iou = _mask_iou(vis_a, vis_b)
        amo_iou = _mask_iou(amo_a, amo_b) if (amo_a is not None and amo_b is not None) else vis_iou
        sem_sim = self._semantic_similarity(attr_a, attr_b)

        ca = np.asarray(obj_a.get("centroid") or [0.0, 0.0, 0.0], dtype=np.float64)
        cb = np.asarray(obj_b.get("centroid") or [0.0, 0.0, 0.0], dtype=np.float64)
        ea = np.asarray(obj_a.get("extent") or [0.15, 0.15, 0.15], dtype=np.float64)
        eb = np.asarray(obj_b.get("extent") or [0.15, 0.15, 0.15], dtype=np.float64)

        scale_norm = max(float(np.linalg.norm(0.5 * (ea + eb))), 0.08)
        c_dist = float(np.linalg.norm(ca - cb))
        centroid_aff = float(np.exp(-((c_dist / scale_norm) ** 2)))

        ext_ratio = np.minimum(ea, eb) / np.maximum(np.maximum(ea, eb), 1e-4)
        extent_sim = float(np.clip(np.mean(ext_ratio), 0.0, 1.0))

        sigma_z = max(float(obj_a.get("depth_std", 0.04)) + float(obj_b.get("depth_std", 0.04)), 0.05)
        dz = abs(float(ca[2] - cb[2]))
        depth_cons = float(np.exp(-0.5 * ((dz / sigma_z) ** 2)))

        veto, occ_order_score = self._check_occluder_veto(obj_a, obj_b, vis_a, vis_b, occ_a, occ_b)

        w_sum = (
            self.cfg.w_visible_iou
            + self.cfg.w_amodal_iou
            + self.cfg.w_semantic
            + self.cfg.w_centroid
            + self.cfg.w_extent
            + self.cfg.w_depth
        )
        raw_prob = (
            self.cfg.w_visible_iou * vis_iou
            + self.cfg.w_amodal_iou * amo_iou
            + self.cfg.w_semantic * sem_sim
            + self.cfg.w_centroid * centroid_aff
            + self.cfg.w_extent * extent_sim
            + self.cfg.w_depth * depth_cons
        ) / max(w_sum, 1e-6)

        # Boost legitimate split-object fragments: disjoint visible fragments whose predicted amodal
        # masks strongly coincide AND have matching depth + semantics + zero occluder-veto.
        if (
            not veto
            and vis_iou < 0.15
            and amo_iou >= 0.52
            and sem_sim >= self.cfg.min_semantic_sim_for_split_merge
            and depth_cons >= 0.65
        ):
            raw_prob = max(raw_prob, 0.40 * amo_iou + 0.35 * sem_sim + 0.25 * depth_cons)

        # Never merge solely due to amodal overlap when semantic or depth consistency disagrees!
        if vis_iou < 0.20 and (sem_sim < 0.50 or depth_cons < 0.35):
            raw_prob *= 0.35

        if veto:
            assoc_prob = float(min(raw_prob * 0.15, 0.20))
            decision = "kept_distinct_occluder_occludee"
        elif raw_prob >= self.cfg.merge_probability_threshold:
            assoc_prob = float(np.clip(raw_prob, 0.0, 0.995))
            decision = "merged_duplicate" if vis_iou >= 0.35 else "merged_split_fragments"
        else:
            assoc_prob = float(np.clip(raw_prob, 0.0, 0.995))
            decision = "kept_distinct"

        ex_prior = float(np.sqrt(np.clip(ex_a, 0.05, 1.0) * np.clip(ex_b, 0.05, 1.0)))
        margin_from_thresh = abs(assoc_prob - self.cfg.merge_probability_threshold)
        assoc_conf = float(np.clip((0.55 + 1.4 * margin_from_thresh) * (0.4 + 0.6 * ex_prior), 0.05, 0.995))

        return AssociationPairDecision(
            id_a=id_a,
            id_b=id_b,
            decision=decision,
            association_probability=assoc_prob,
            association_confidence=assoc_conf,
            occluder_veto_triggered=veto,
            signals={
                "visible_iou": vis_iou,
                "amodal_iou": amo_iou,
                "semantic_similarity": sem_sim,
                "centroid_affinity": centroid_aff,
                "extent_similarity": extent_sim,
                "depth_consistency": depth_cons,
                "occlusion_order_score": occ_order_score,
                "existence_pair_prior": ex_prior,
            },
        )

    def associate(
        self,
        objects_3d: Dict[str, dict],
        attributes_by_id: Dict[str, dict],
        visible_masks: Dict[str, np.ndarray],
        *,
        amodal_masks: Optional[Dict[str, np.ndarray]] = None,
        occluded_masks: Optional[Dict[str, np.ndarray]] = None,
        existence_probs: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, dict], Dict[str, dict], Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Execute probabilistic association across candidate objects.

        Returns `(associated_objects_3d, associated_attributes, associated_visible_masks, association_report)`.
        """
        amodal_masks = amodal_masks or {}
        occluded_masks = occluded_masks or {}
        existence_probs = existence_probs or {}

        oids = sorted(objects_3d.keys())
        decisions: List[AssociationPairDecision] = []
        ambiguous_pairs: List[Dict[str, Any]] = []
        merged_into: Dict[str, str] = {}

        for i, id_a in enumerate(oids):
            if id_a in merged_into:
                continue
            for id_b in oids[i + 1 :]:
                if id_b in merged_into:
                    continue
                ex_a = float(existence_probs.get(id_a, 0.85))
                ex_b = float(existence_probs.get(id_b, 0.85))
                dec = self.score_pair(
                    id_a,
                    id_b,
                    objects_3d[id_a],
                    objects_3d[id_b],
                    attributes_by_id.get(id_a, {}),
                    attributes_by_id.get(id_b, {}),
                    visible_masks.get(id_a),
                    visible_masks.get(id_b),
                    amodal_masks.get(id_a),
                    amodal_masks.get(id_b),
                    occluded_masks.get(id_a),
                    occluded_masks.get(id_b),
                    ex_a,
                    ex_b,
                )
                decisions.append(dec)
                if self.cfg.ambiguous_band_low <= dec.association_probability < self.cfg.ambiguous_band_high:
                    ambiguous_pairs.append(dec.to_dict())

                if dec.decision in ("merged_duplicate", "merged_split_fragments"):
                    # Retain higher-existence / higher-point-count detection as primary ID.
                    pts_a = int(objects_3d[id_a].get("num_points", 0))
                    pts_b = int(objects_3d[id_b].get("num_points", 0))
                    keep_id, drop_id = (id_a, id_b) if (ex_a, pts_a) >= (ex_b, pts_b) else (id_b, id_a)
                    merged_into[drop_id] = keep_id
                    if keep_id == id_b:
                        break

        new_objs3d: Dict[str, dict] = {}
        new_attrs: Dict[str, dict] = {}
        new_vmasks: Dict[str, np.ndarray] = {}

        for oid in oids:
            if oid in merged_into:
                continue
            new_objs3d[oid] = dict(objects_3d[oid])
            new_attrs[oid] = dict(attributes_by_id.get(oid, {"id": oid}))
            if oid in visible_masks:
                new_vmasks[oid] = visible_masks[oid].copy()

        for drop_id, keep_id in merged_into.items():
            while keep_id in merged_into:
                keep_id = merged_into[keep_id]
            if keep_id not in new_objs3d:
                continue
            # Confidence-weighted 3D centroid fusion + union visible mask for split fragments.
            wa = max(float(existence_probs.get(keep_id, 0.85)), 0.1)
            wb = max(float(existence_probs.get(drop_id, 0.50)), 0.1)
            ca = np.asarray(new_objs3d[keep_id].get("centroid", [0, 0, 0]), dtype=np.float64)
            cb = np.asarray(objects_3d[drop_id].get("centroid", [0, 0, 0]), dtype=np.float64)
            fused_c = ((wa * ca + wb * cb) / (wa + wb)).tolist()
            new_objs3d[keep_id]["centroid"] = [round(float(x), 6) for x in fused_c]
            new_objs3d[keep_id]["num_points"] = int(new_objs3d[keep_id].get("num_points", 0)) + int(
                objects_3d[drop_id].get("num_points", 0)
            )
            new_objs3d[keep_id].setdefault("merged_member_ids", [keep_id]).append(drop_id)
            if keep_id in new_vmasks and drop_id in visible_masks:
                new_vmasks[keep_id] = new_vmasks[keep_id] | visible_masks[drop_id]

        report = {
            "enabled": bool(self.cfg.enabled),
            "input_count": len(oids),
            "output_count": len(new_objs3d),
            "num_merged": len(merged_into),
            "merged_into_map": merged_into,
            "ambiguous_associations": ambiguous_pairs,
            "pair_decisions": [d.to_dict() for d in decisions if d.association_probability >= 0.20 or d.occluder_veto_triggered],
        }
        return new_objs3d, new_attrs, new_vmasks, report
