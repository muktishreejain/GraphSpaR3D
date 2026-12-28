"""Occlusion-aware object depth consistency and boundary ray-smearing removal on VGGT point maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import cv2
import numpy as np


@dataclass
class DepthConsistencyConfig:
    """Configurable parameters for occlusion-boundary desmearing and intra-object depth consistency."""

    enable_boundary_desmear: bool = True
    erode_occluder_border_px: int = 2
    occluder_depth_cliff_min: float = 0.03
    enable_mad_filter: bool = True
    mad_outlier_sigma: float = 2.8
    quantile_low: float = 5.0
    quantile_high: float = 95.0
    depth_std_reliability_scale: float = 0.15
    min_inlier_points: int = 15

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "DepthConsistencyConfig":
        cfg = cfg or {}
        return cls(
            enable_boundary_desmear=bool(cfg.get("enable_boundary_desmear", True)),
            erode_occluder_border_px=int(cfg.get("erode_occluder_border_px", 2)),
            occluder_depth_cliff_min=float(cfg.get("occluder_depth_cliff_min", 0.03)),
            enable_mad_filter=bool(cfg.get("enable_mad_filter", True)),
            mad_outlier_sigma=float(cfg.get("mad_outlier_sigma", 2.8)),
            quantile_low=float(cfg.get("quantile_low", 5.0)),
            quantile_high=float(cfg.get("quantile_high", 95.0)),
            depth_std_reliability_scale=float(cfg.get("depth_std_reliability_scale", 0.15)),
            min_inlier_points=int(cfg.get("min_inlier_points", 15)),
        )


def resize_bool_mask(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    h_t, w_t = int(target_hw[0]), int(target_hw[1])
    if mask.shape == (h_t, w_t):
        return mask.astype(bool)
    u8 = mask.astype(np.uint8) * 255
    return cv2.resize(u8, (w_t, h_t), interpolation=cv2.INTER_NEAREST) > 127


def extract_consistent_visible_pointcloud(
    point_map: np.ndarray,
    target_visible_mask: np.ndarray,
    other_visible_masks: Mapping[str, np.ndarray],
    target_id: str,
    cfg: Optional[DepthConsistencyConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Extract clean observed 3D points and pixel coordinates `(ys, xs)` in point-map space.

    Steps:
    1. Detect visible mask boundary pixels adjacent to nearer front occluders (depth cliff)
       and strip ray-smeared boundary pixels without eroding unoccluded free borders.
    2. Apply robust MAD + quantile depth outlier rejection on observed 3D points.
    3. Compute `depth_consistency_score`, `boundary_cliff_fraction`, and `geometry_reliability`.
    """
    cfg = cfg or DepthConsistencyConfig()
    h_pm, w_pm = point_map.shape[:2]
    vis_pm = resize_bool_mask(target_visible_mask, (h_pm, w_pm))
    z_map = point_map[:, :, 2]
    finite_pm = np.isfinite(point_map).all(axis=-1)

    raw_valid = vis_pm & finite_pm
    num_raw = int(raw_valid.sum())
    if num_raw == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 2), dtype=np.int32),
            {
                "num_raw_mask_points": 0,
                "num_boundary_desmeared_points": 0,
                "num_consistent_inlier_points": 0,
                "boundary_cliff_fraction": 0.0,
                "depth_consistency_score": 0.0,
                "depth_median": 0.0,
                "depth_std": 0.0,
                "depth_iqr": 0.0,
                "geometry_reliability": 0.0,
            },
        )

    z_med_raw = float(np.median(z_map[raw_valid]))

    # Compute visible boundary ring and check for adjacent nearer front occluders.
    k3 = np.ones((3, 3), np.uint8)
    eroded_1 = cv2.erode(vis_pm.astype(np.uint8), k3, iterations=1) > 0
    boundary_ring = vis_pm & (~eroded_1)
    boundary_px_count = max(int(boundary_ring.sum()), 1)

    nearer_occluder_zone = np.zeros((h_pm, w_pm), dtype=bool)
    rad = max(1, int(cfg.erode_occluder_border_px))
    k_occ = np.ones((2 * rad + 1, 2 * rad + 1), np.uint8)

    for oid, omask in other_visible_masks.items():
        if oid == target_id:
            continue
        om_pm = resize_bool_mask(omask, (h_pm, w_pm)) & finite_pm
        if int(om_pm.sum()) < 5:
            continue
        oz_med = float(np.median(z_map[om_pm]))
        if oz_med < z_med_raw - cfg.occluder_depth_cliff_min:
            dil_occ = cv2.dilate(om_pm.astype(np.uint8), k_occ, iterations=1) > 0
            nearer_occluder_zone |= dil_occ

    cliff_boundary = boundary_ring & nearer_occluder_zone
    boundary_cliff_fraction = float(int(cliff_boundary.sum()) / float(boundary_px_count))

    if cfg.enable_boundary_desmear and nearer_occluder_zone.any():
        desmeared_mask = raw_valid & (~nearer_occluder_zone)
        if int(desmeared_mask.sum()) < cfg.min_inlier_points:
            desmeared_mask = raw_valid
    else:
        desmeared_mask = raw_valid

    num_desmeared = int(desmeared_mask.sum())
    ys, xs = np.where(desmeared_mask)
    pts = point_map[ys, xs].astype(np.float64)
    z_vals = pts[:, 2]

    # Quantile + MAD depth outlier filtering.
    keep = np.ones(len(pts), dtype=bool)
    if len(pts) >= 10:
        z_lo, z_hi = np.percentile(z_vals, [cfg.quantile_low, cfg.quantile_high])
        keep &= (z_vals >= z_lo) & (z_vals <= z_hi)

    if cfg.enable_mad_filter and int(keep.sum()) >= 10:
        z_sub = z_vals[keep]
        z_med = float(np.median(z_sub))
        mad = float(np.median(np.abs(z_sub - z_med)))
        robust_sigma = max(1.4826 * mad, 1e-4)
        mad_keep = np.abs(z_vals - z_med) <= (cfg.mad_outlier_sigma * robust_sigma)
        combined = keep & mad_keep
        if int(combined.sum()) >= max(5, cfg.min_inlier_points // 2):
            keep = combined

    pts_in = pts[keep]
    coords_in = np.stack([ys[keep], xs[keep]], axis=1).astype(np.int32)
    num_inliers = len(pts_in)

    if num_inliers == 0:
        pts_in = pts
        coords_in = np.stack([ys, xs], axis=1).astype(np.int32)
        num_inliers = len(pts_in)

    z_in = pts_in[:, 2]
    z_med_final = float(np.median(z_in))
    z_std = float(np.std(z_in))
    q75, q25 = np.percentile(z_in, [75, 25]) if num_inliers >= 4 else (z_med_final, z_med_final)
    z_iqr = float(q75 - q25)

    inlier_ratio = float(num_inliers / max(num_desmeared, 1))
    spread_consistency = float(np.clip(1.0 - (z_std / max(cfg.depth_std_reliability_scale, 1e-5)), 0.0, 1.0))
    depth_consistency_score = float(np.clip(0.55 * spread_consistency + 0.45 * inlier_ratio, 0.0, 1.0))
    point_support = float(np.clip(num_inliers / 250.0, 0.15, 1.0))
    geometry_reliability = float(
        np.clip(depth_consistency_score * (0.35 + 0.65 * point_support), 0.0, 1.0)
    )

    return (
        pts_in.astype(np.float32),
        coords_in,
        {
            "num_raw_mask_points": num_raw,
            "num_boundary_desmeared_points": num_desmeared,
            "num_consistent_inlier_points": num_inliers,
            "boundary_cliff_fraction": round(boundary_cliff_fraction, 4),
            "depth_consistency_score": round(depth_consistency_score, 4),
            "depth_median": round(z_med_final, 6),
            "depth_std": round(z_std, 6),
            "depth_iqr": round(z_iqr, 6),
            "geometry_reliability": round(geometry_reliability, 4),
        },
    )
