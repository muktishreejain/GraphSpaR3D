"""Partial-object 3D centroid & extent completion with separated observed/inferred representations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from graphspar3d.musep.geometry.amodal_depth_adapter import (
    AmodalDepthCompletionAdapter,
    AmodalDepthConfig,
)
from graphspar3d.musep.geometry.schema import (
    GeometryEvidenceSource,
    InferredGeometryRecord,
    ObservedGeometryRecord,
)


@dataclass
class PartialGeometryConfig:
    """Configuration controlling partial-object completion and observed/inferred export blending."""

    enable_hidden_completion: bool = True
    enable_symmetry_thickness_prior: bool = True
    export_policy: str = "uncertainty_weighted_amodal"  # observed_only | uncertainty_weighted_amodal
    max_inferred_blend_weight: float = 0.65
    min_cliff_for_unmasked_completion: float = 0.12

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "PartialGeometryConfig":
        cfg = cfg or {}
        return cls(
            enable_hidden_completion=bool(cfg.get("enable_hidden_completion", True)),
            enable_symmetry_thickness_prior=bool(cfg.get("enable_symmetry_thickness_prior", True)),
            export_policy=str(cfg.get("export_policy", "uncertainty_weighted_amodal")),
            max_inferred_blend_weight=float(cfg.get("max_inferred_blend_weight", 0.65)),
            min_cliff_for_unmasked_completion=float(cfg.get("min_cliff_for_unmasked_completion", 0.12)),
        )


def compute_observed_bounds(observed_pts: np.ndarray) -> Tuple[List[float], List[float]]:
    """Compute robust centroid and axis-aligned extent `[w, h, d]` on clean observed points."""
    if len(observed_pts) == 0:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    centroid = np.mean(observed_pts, axis=0)
    lo = np.percentile(observed_pts, 2.0, axis=0) if len(observed_pts) >= 20 else observed_pts.min(axis=0)
    hi = np.percentile(observed_pts, 98.0, axis=0) if len(observed_pts) >= 20 else observed_pts.max(axis=0)
    extent = np.maximum(hi - lo, 1e-5)
    return centroid.tolist(), extent.tolist()


def estimate_inferred_hidden_geometry(
    *,
    point_map: np.ndarray,
    observed_pts: np.ndarray,
    observed_yx: np.ndarray,
    observed_rec: ObservedGeometryRecord,
    visible_mask_orig: np.ndarray,
    amodal_mask_orig: Optional[np.ndarray],
    inferred_occluded_mask_orig: Optional[np.ndarray],
    occlusion_ratio: Optional[float],
    amodal_confidence: Optional[float],
    partial_cfg: PartialGeometryConfig,
    amodal_depth_adapter: AmodalDepthCompletionAdapter,
) -> Tuple[InferredGeometryRecord, np.ndarray, List[float], List[float]]:
    """
    Estimate inferred hidden geometry without mutating `observed_rec`.

    Returns `(inferred_record, inferred_hidden_pts, exported_centroid, exported_extent)`.
    """
    obs_c = np.asarray(observed_rec.visible_centroid, dtype=np.float64)
    obs_e = np.asarray(observed_rec.visible_extent, dtype=np.float64)

    if not partial_cfg.enable_hidden_completion or observed_rec.fallback_used or len(observed_pts) < 8:
        rec = InferredGeometryRecord(active=False, completion_method="disabled")
        return rec, np.zeros((0, 3), dtype=np.float32), obs_c.tolist(), obs_e.tolist()

    # Path 1: Amodal mask + inferred occluded region available (A4 / A5).
    if (
        inferred_occluded_mask_orig is not None
        and inferred_occluded_mask_orig.any()
        and (occlusion_ratio or 0.0) > 0.01
    ):
        hidden_pts, pt_unc, depth_diag = amodal_depth_adapter.infer_hidden_points(
            point_map=point_map,
            observed_pts=observed_pts,
            observed_yx=observed_yx,
            visible_mask_orig=visible_mask_orig,
            inferred_occluded_mask_orig=inferred_occluded_mask_orig,
        )
        if len(hidden_pts) > 0:
            all_amodal_pts = np.concatenate([observed_pts, hidden_pts], axis=0)
            inf_c, inf_e = compute_observed_bounds(all_amodal_pts)
            inf_c_arr = np.asarray(inf_c, dtype=np.float64)
            inf_e_arr = np.asarray(inf_e, dtype=np.float64)

            if partial_cfg.enable_symmetry_thickness_prior:
                # Single-view cameras only observe front surfaces; ensure depth thickness is at least
                # consistent with the minimum observed lateral cross-section under self-occlusion.
                min_self_depth = 0.75 * min(float(inf_e_arr[0]), float(inf_e_arr[1]))
                if inf_e_arr[2] < min_self_depth:
                    delta_z = 0.5 * (min_self_depth - inf_e_arr[2])
                    inf_e_arr[2] = min_self_depth
                    inf_c_arr[2] += 0.5 * delta_z

            mean_depth_unc = float(pt_unc.mean()) if len(pt_unc) else 0.5
            occ_r = float(occlusion_ratio or 0.0)
            amo_c = float(amodal_confidence if amodal_confidence is not None else 0.6)
            epistemic_unc = float(np.clip(0.5 * mean_depth_unc + 0.5 * (1.0 - amo_c) + 0.25 * occ_r, 0.05, 0.98))
            axis_std = (np.abs(inf_e_arr - obs_e) * epistemic_unc + 0.01).tolist()

            obs_vol = float(np.prod(np.maximum(obs_e, 1e-5)))
            inf_vol = float(np.prod(np.maximum(inf_e_arr, 1e-5)))
            hidden_vol_frac = float(np.clip(1.0 - (obs_vol / max(inf_vol, 1e-9)), 0.0, 1.0))
            shift_l2 = float(np.linalg.norm(inf_c_arr - obs_c))

            inferred_rec = InferredGeometryRecord(
                active=True,
                evidence_source=GeometryEvidenceSource.INFERRED_AMODAL_DEPTH.value,
                completion_method=f"amodal_depth_{amodal_depth_adapter.cfg.method}",
                inferred_amodal_centroid=inf_c_arr.tolist(),
                inferred_amodal_extent=inf_e_arr.tolist(),
                num_inferred_hidden_points=int(len(hidden_pts)),
                inferred_hidden_volume_fraction=hidden_vol_frac,
                centroid_shift_l2=shift_l2,
                occluder_clearance_enforced=bool(amodal_depth_adapter.cfg.enforce_occluder_clearance),
                hidden_geometry_uncertainty={
                    "axis_std": [round(float(v), 6) for v in axis_std],
                    "epistemic_completion_uncertainty": round(epistemic_unc, 4),
                    "amodal_depth_uncertainty": round(mean_depth_unc, 4),
                    "diagnostics": depth_diag,
                },
            )
            exp_c, exp_e = _select_exported_geometry(
                obs_c, obs_e, inf_c_arr, inf_e_arr, epistemic_unc, partial_cfg,
            )
            return inferred_rec, hidden_pts, exp_c, exp_e

    # Path 2: Visible-only occlusion-boundary & self-occlusion thickness completion (A2 without amodal net).
    cliff = float(observed_rec.boundary_cliff_fraction)
    if partial_cfg.enable_symmetry_thickness_prior and (
        cliff >= partial_cfg.min_cliff_for_unmasked_completion or obs_e[2] < 0.65 * max(obs_e[0], obs_e[1])
    ):
        inf_c_arr = obs_c.copy()
        inf_e_arr = obs_e.copy()
        lateral_max = max(float(obs_e[0]), float(obs_e[1]))
        # Conservative lateral symmetry completion when one lateral axis is truncated against an occluder cliff.
        if cliff >= partial_cfg.min_cliff_for_unmasked_completion and lateral_max > 0:
            if obs_e[0] < 0.78 * obs_e[1]:
                inf_e_arr[0] = 0.5 * (obs_e[0] + obs_e[1])
            elif obs_e[1] < 0.78 * obs_e[0]:
                inf_e_arr[1] = 0.5 * (obs_e[0] + obs_e[1])
        target_depth = max(float(obs_e[2]), 0.75 * min(float(inf_e_arr[0]), float(inf_e_arr[1])))
        if target_depth > inf_e_arr[2]:
            dz = target_depth - inf_e_arr[2]
            inf_e_arr[2] = target_depth
            inf_c_arr[2] += 0.35 * dz

        epistemic_unc = float(np.clip(0.35 + 0.45 * cliff + (1.0 - observed_rec.depth_consistency_score) * 0.3, 0.10, 0.95))
        axis_std = (np.abs(inf_e_arr - obs_e) * epistemic_unc + 0.01).tolist()
        obs_vol = float(np.prod(np.maximum(obs_e, 1e-5)))
        inf_vol = float(np.prod(np.maximum(inf_e_arr, 1e-5)))
        hidden_vol_frac = float(np.clip(1.0 - (obs_vol / max(inf_vol, 1e-9)), 0.0, 1.0))

        inferred_rec = InferredGeometryRecord(
            active=True,
            evidence_source=GeometryEvidenceSource.INFERRED_OCCLUSION_COMPLETION.value,
            completion_method="boundary_cliff_symmetry_prior",
            inferred_amodal_centroid=inf_c_arr.tolist(),
            inferred_amodal_extent=inf_e_arr.tolist(),
            num_inferred_hidden_points=0,
            inferred_hidden_volume_fraction=hidden_vol_frac,
            centroid_shift_l2=float(np.linalg.norm(inf_c_arr - obs_c)),
            occluder_clearance_enforced=False,
            hidden_geometry_uncertainty={
                "axis_std": [round(float(v), 6) for v in axis_std],
                "epistemic_completion_uncertainty": round(epistemic_unc, 4),
                "amodal_depth_uncertainty": None,
            },
        )
        exp_c, exp_e = _select_exported_geometry(
            obs_c, obs_e, inf_c_arr, inf_e_arr, epistemic_unc, partial_cfg,
        )
        return inferred_rec, np.zeros((0, 3), dtype=np.float32), exp_c, exp_e

    inferred_rec = InferredGeometryRecord(active=False, completion_method="unoccluded_no_completion_needed")
    return inferred_rec, np.zeros((0, 3), dtype=np.float32), obs_c.tolist(), obs_e.tolist()


def _select_exported_geometry(
    obs_c: np.ndarray,
    obs_e: np.ndarray,
    inf_c: np.ndarray,
    inf_e: np.ndarray,
    epistemic_unc: float,
    cfg: PartialGeometryConfig,
) -> Tuple[List[float], List[float]]:
    if cfg.export_policy == "observed_only":
        return obs_c.tolist(), obs_e.tolist()
    blend_w = float(np.clip((1.0 - epistemic_unc), 0.0, cfg.max_inferred_blend_weight))
    blended_c = (1.0 - blend_w) * obs_c + blend_w * inf_c
    blended_e = (1.0 - blend_w) * obs_e + blend_w * inf_e
    return blended_c.tolist(), blended_e.tolist()
