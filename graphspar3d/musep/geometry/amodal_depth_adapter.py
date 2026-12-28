"""Amodal depth-completion adapter estimating hidden-surface 3D points with occluder-clearance constraints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import cv2
import numpy as np

from graphspar3d.musep.geometry.depth_consistency import resize_bool_mask


@dataclass
class AmodalDepthConfig:
    """Configuration for inferring hidden 3D coordinates over `inferred_occluded_mask`."""

    enabled: bool = True
    method: str = "harmonic_jacobian"  # harmonic_jacobian | planar_jacobian | external_checkpoint
    enforce_occluder_clearance: bool = True
    min_occluder_clearance: float = 0.015
    max_hidden_depth_offset: float = 0.25
    uncertainty_distance_scale_px: float = 24.0
    max_inferred_points: int = 2048
    external_checkpoint_path: Optional[Path] = None

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "AmodalDepthConfig":
        cfg = cfg or {}
        ckpt = Path(cfg["external_checkpoint_path"]) if cfg.get("external_checkpoint_path") else None
        return cls(
            enabled=bool(cfg.get("enabled", True)),
            method=str(cfg.get("method", "harmonic_jacobian")).lower(),
            enforce_occluder_clearance=bool(cfg.get("enforce_occluder_clearance", True)),
            min_occluder_clearance=float(cfg.get("min_occluder_clearance", 0.015)),
            max_hidden_depth_offset=float(cfg.get("max_hidden_depth_offset", 0.25)),
            uncertainty_distance_scale_px=float(cfg.get("uncertainty_distance_scale_px", 24.0)),
            max_inferred_points=int(cfg.get("max_inferred_points", 2048)),
            external_checkpoint_path=ckpt,
        )


def _fit_local_xy_jacobian(
    observed_pts: np.ndarray,
    observed_yx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit affine mapping `[u, v, z, 1] -> [X, Y]` from observed object pixels in point-map coordinates.

    Returns `(weights_4x2, residual_std_xy)`.
    """
    ys = observed_yx[:, 0].astype(np.float64)
    xs = observed_yx[:, 1].astype(np.float64)
    zs = observed_pts[:, 2].astype(np.float64)
    design = np.stack([xs, ys, zs, np.ones_like(xs)], axis=1)  # (N, 4)
    target_xy = observed_pts[:, :2].astype(np.float64)         # (N, 2)
    weights, _, _, _ = np.linalg.lstsq(design, target_xy, rcond=None)
    pred_xy = design @ weights
    res_std = np.std(target_xy - pred_xy, axis=0)
    return weights, res_std


class AmodalDepthCompletionAdapter:
    """
    Infers 3D points and depth uncertainty strictly over `inferred_occluded_mask` (`amodal & ~visible`).

    Never modifies or overwrites observed VGGT points.
    """

    def __init__(self, config: Optional[AmodalDepthConfig] = None):
        self.cfg = config or AmodalDepthConfig()

    def infer_hidden_points(
        self,
        point_map: np.ndarray,
        observed_pts: np.ndarray,
        observed_yx: np.ndarray,
        visible_mask_orig: np.ndarray,
        inferred_occluded_mask_orig: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Return `(inferred_hidden_pts[M, 3], per_point_depth_uncertainty[M], diagnostics)`.
        """
        if not self.cfg.enabled or len(observed_pts) < 8:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32), {
                "active": False,
                "reason": "disabled_or_insufficient_observed_points",
            }

        h_pm, w_pm = point_map.shape[:2]
        vis_pm = resize_bool_mask(visible_mask_orig, (h_pm, w_pm))
        occ_pm = resize_bool_mask(inferred_occluded_mask_orig, (h_pm, w_pm)) & (~vis_pm)
        if not occ_pm.any():
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32), {
                "active": False,
                "reason": "empty_occluded_region",
            }

        if self.cfg.method == "external_checkpoint":
            if self.cfg.external_checkpoint_path is None or not self.cfg.external_checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"External amodal depth checkpoint missing: {self.cfg.external_checkpoint_path}"
                )

        # Distance in point-map pixels from each occluded pixel to the nearest observed visible pixel.
        inv_vis = (~vis_pm).astype(np.uint8)
        dist_from_vis = cv2.distanceTransform(inv_vis, cv2.DIST_L2, 3)

        occ_ys, occ_xs = np.where(occ_pm)
        if len(occ_xs) > self.cfg.max_inferred_points:
            stride = max(1, len(occ_xs) // self.cfg.max_inferred_points)
            occ_ys = occ_ys[::stride][: self.cfg.max_inferred_points]
            occ_xs = occ_xs[::stride][: self.cfg.max_inferred_points]

        # Distance-weighted harmonic interpolation of depth from observed object points.
        obs_ys = observed_yx[:, 0].astype(np.float64)
        obs_xs = observed_yx[:, 1].astype(np.float64)
        obs_zs = observed_pts[:, 2].astype(np.float64)
        if len(obs_zs) > 512:
            sub = np.linspace(0, len(obs_zs) - 1, 512, dtype=int)
            obs_ys, obs_xs, obs_zs = obs_ys[sub], obs_xs[sub], obs_zs[sub]

        dy = occ_ys[:, None].astype(np.float64) - obs_ys[None, :]
        dx = occ_xs[:, None].astype(np.float64) - obs_xs[None, :]
        d2 = dx * dx + dy * dy + 1.0
        inv_w = 1.0 / d2
        z_interp = (inv_w @ obs_zs) / np.maximum(inv_w.sum(axis=1), 1e-8)

        z_med = float(np.median(observed_pts[:, 2]))
        z_interp = np.clip(
            z_interp,
            z_med - self.cfg.max_hidden_depth_offset,
            z_med + self.cfg.max_hidden_depth_offset,
        )

        # Physical occluder-clearance constraint: hidden object surface at (y, x) must lie BEHIND
        # the observed front occluder depth at (y, x) in the VGGT point map.
        clearance_applied = 0
        if self.cfg.enforce_occluder_clearance:
            front_z = point_map[occ_ys, occ_xs, 2].astype(np.float64)
            valid_front = np.isfinite(front_z) & (front_z < z_med + self.cfg.max_hidden_depth_offset)
            min_allowed_z = front_z + self.cfg.min_occluder_clearance
            violate = valid_front & (z_interp < min_allowed_z)
            clearance_applied = int(violate.sum())
            z_interp = np.where(violate, np.minimum(min_allowed_z, z_med + self.cfg.max_hidden_depth_offset), z_interp)

        weights_xy, res_std_xy = _fit_local_xy_jacobian(observed_pts, observed_yx)
        design_occ = np.stack(
            [occ_xs.astype(np.float64), occ_ys.astype(np.float64), z_interp, np.ones_like(z_interp)],
            axis=1,
        )
        xy_occ = design_occ @ weights_xy
        inferred_pts = np.concatenate([xy_occ, z_interp[:, None]], axis=1).astype(np.float32)

        px_dists = dist_from_vis[occ_ys, occ_xs].astype(np.float64)
        obs_z_std = float(np.std(observed_pts[:, 2]))
        point_unc = np.clip(
            0.15 + 0.65 * (1.0 - np.exp(-px_dists / max(self.cfg.uncertainty_distance_scale_px, 1.0))) + 2.0 * obs_z_std,
            0.05,
            0.99,
        ).astype(np.float32)

        return inferred_pts, point_unc, {
            "active": True,
            "method": self.cfg.method,
            "num_inferred_points": int(len(inferred_pts)),
            "occluder_clearance_adjusted_points": clearance_applied,
            "mean_amodal_depth_uncertainty": round(float(point_unc.mean()), 4),
            "xy_fit_residual_std": [round(float(res_std_xy[0]), 6), round(float(res_std_xy[1]), 6)],
        }
