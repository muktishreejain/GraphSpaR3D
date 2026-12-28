"""Evaluation-only 3D geometry metrics using Umeyama similarity alignment against GT 3D annotations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from graphspar3d.datasets.base import ObjectAmodalAnnotation, require_ground_truth_authorization
from graphspar3d.utils.umeyama_alignment import apply_alignment, umeyama_alignment

_CLEVR_NOMINAL_DIAMETER = {"large": 1.40, "small": 0.70}


def _sample_clevr_primitive_surface(shape: str, diameter: float, center_3d: np.ndarray, n_pts: int = 256) -> np.ndarray:
    rng = np.random.default_rng(17)
    rad = 0.5 * float(diameter)
    shp = shape.lower()
    if shp == "sphere":
        vec = rng.normal(size=(n_pts, 3))
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
        pts = vec * rad
    elif shp == "cylinder":
        theta = rng.uniform(0.0, 2.0 * np.pi, size=(n_pts,))
        z = rng.uniform(-rad, rad, size=(n_pts,))
        pts = np.stack([rad * np.cos(theta), rad * np.sin(theta), z], axis=1)
    else:
        pts = rng.uniform(-rad, rad, size=(n_pts, 3))
        axis = rng.integers(0, 3, size=(n_pts,))
        sign = rng.choice([-1.0, 1.0], size=(n_pts,))
        for idx in range(n_pts):
            pts[idx, axis[idx]] = sign[idx] * rad
    return (pts + center_3d.reshape(1, 3)).astype(np.float64)


def compute_chamfer_l2(pts_a: np.ndarray, pts_b: np.ndarray) -> Optional[float]:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return None
    if len(pts_a) > 512:
        pts_a = pts_a[np.linspace(0, len(pts_a) - 1, 512, dtype=int)]
    if len(pts_b) > 512:
        pts_b = pts_b[np.linspace(0, len(pts_b) - 1, 512, dtype=int)]
    dists = np.linalg.norm(pts_a[:, None, :] - pts_b[None, :, :], axis=-1)
    return float(0.5 * (dists.min(axis=1).mean() + dists.min(axis=0).mean()))


def evaluate_matched_3d_geometry(
    matched_pairs: Sequence[Tuple[Dict[str, Any], ObjectAmodalAnnotation]],
    *,
    occluded_min_ratio: float = 0.05,
    pointclouds_by_id: Optional[Dict[str, np.ndarray]] = None,
    allow_ground_truth: bool = False,
) -> Optional[Dict[str, Any]]:
    require_ground_truth_authorization(allow_ground_truth, "evaluate_matched_3d_geometry")
    valid_rows = []
    for pobj, gobj in matched_pairs:
        gt_3d = (gobj.pose_3d or {}).get("3d_coords")
        if gt_3d is None or len(gt_3d) < 3:
            continue
        exp_c = pobj.get("centroid")
        if exp_c is None or len(exp_c) < 3:
            continue
        obs_block = pobj.get("observed_geometry", {})
        obs_c = obs_block.get("visible_centroid", exp_c)
        exp_e = pobj.get("extent", [0.0, 0.0, 0.0])
        gt_size = str(gobj.attributes.get("size", "large")).lower()
        gt_shape = str(gobj.attributes.get("shape", "cube")).lower()
        gt_diam = _CLEVR_NOMINAL_DIAMETER.get(gt_size, 1.0)
        valid_rows.append((
            str(pobj.get("id", "")),
            np.asarray(exp_c, dtype=np.float64),
            np.asarray(obs_c, dtype=np.float64),
            np.asarray(gt_3d, dtype=np.float64),
            np.asarray(exp_e, dtype=np.float64),
            gt_diam,
            gt_shape,
            float(gobj.occlusion_ratio_gt or 0.0),
        ))

    if len(valid_rows) < 3:
        return None

    exp_pts = np.stack([r[1] for r in valid_rows], axis=0)
    obs_pts = np.stack([r[2] for r in valid_rows], axis=0)
    gt_pts = np.stack([r[3] for r in valid_rows], axis=0)
    extents = np.stack([r[4] for r in valid_rows], axis=0)
    gt_diams = np.array([r[5] for r in valid_rows], dtype=np.float64)
    occ_ratios = np.array([r[7] for r in valid_rows], dtype=np.float64)

    scale_exp, rot_exp, trans_exp = umeyama_alignment(exp_pts, gt_pts, estimate_scale=True)
    aligned_exp = apply_alignment(exp_pts, scale_exp, rot_exp, trans_exp)
    err_exp = np.linalg.norm(aligned_exp - gt_pts, axis=1)
    depth_err_exp = np.abs(aligned_exp[:, 2] - gt_pts[:, 2])

    scale_obs, rot_obs, trans_obs = umeyama_alignment(obs_pts, gt_pts, estimate_scale=True)
    aligned_obs = apply_alignment(obs_pts, scale_obs, rot_obs, trans_exp if False else trans_obs)
    err_obs = np.linalg.norm(aligned_obs - gt_pts, axis=1)

    scaled_lateral_extent = scale_exp * np.maximum(extents[:, 0], extents[:, 1])
    extent_abs_err = np.abs(scaled_lateral_extent - gt_diams)

    chamfers: List[float] = []
    if pointclouds_by_id:
        for oid, _, _, gt_c, _, gt_diam, gt_shape, _ in valid_rows:
            pc = pointclouds_by_id.get(oid)
            if pc is not None and len(pc) >= 10:
                aligned_pc = apply_alignment(pc.astype(np.float64), scale_exp, rot_exp, trans_exp)
                cd = compute_chamfer_l2(aligned_pc, _sample_clevr_primitive_surface(gt_shape, gt_diam, gt_c))
                if cd is not None:
                    chamfers.append(cd)

    occ_mask = occ_ratios >= occluded_min_ratio
    return {
        "num_aligned_objects": int(len(valid_rows)),
        "exported_centroid_l2_mean": float(err_exp.mean()),
        "observed_only_centroid_l2_mean": float(err_obs.mean()),
        "exported_depth_mae": float(depth_err_exp.mean()),
        "scaled_lateral_extent_mae": float(extent_abs_err.mean()),
        "surface_chamfer_l2_mean": float(np.mean(chamfers)) if chamfers else None,
        "occluded_subset_count": int(occ_mask.sum()),
        "occluded_exported_centroid_l2": float(err_exp[occ_mask].mean()) if occ_mask.any() else None,
        "occluded_observed_centroid_l2": float(err_obs[occ_mask].mean()) if occ_mask.any() else None,
    }
