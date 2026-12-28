"""Configurable single-image ZeroShape-W 3D shape reconstruction adapter (`experiment/musep/zeroshape-comparison`).

Strictly obeys the single-image GraphSpaR3D inference protocol:
- Consumes ONLY one RGB image and SAM 2.1 observed visible masks (plus optional predicted amodal masks).
- Aligns ZeroShape-W canonical object reconstructions into the VGGT camera coordinate frame using ONLY
  observed visible VGGT surface points (never ground-truth 3D poses or scene JSON).
- Stores observed visible points and inferred hidden shape points separately with explicit uncertainty.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from graphspar3d.musep.amodal.base import (
    ZEROSHAPE_W_EXTERNAL_SPEC,
    ExternalAdapterNotReadyError,
)


@dataclass
class ZeroShapeWConfig:
    """Configuration for the external ZeroShape-W adapter and observed-surface registration."""

    repo_path: str = ZEROSHAPE_W_EXTERNAL_SPEC.expected_repo_relpath
    checkpoint_path: str = ZEROSHAPE_W_EXTERNAL_SPEC.expected_checkpoint_relpath
    entrypoint_module: str = "zeroshape.inference"
    entrypoint_class: str = "ZeroShapePredictor"
    crop_resolution: int = 224
    crop_padding_ratio: float = 0.15
    max_sampled_points: int = 1024
    icp_iterations: int = 12
    min_observed_anchor_points: int = 25
    uncertainty_blend_cap: float = 0.75
    strict_availability: bool = True
    device: str = "cuda"

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "ZeroShapeWConfig":
        cfg = cfg or {}
        zs = cfg.get("zeroshape_w", cfg)
        return cls(
            repo_path=str(zs.get("repo_path", ZEROSHAPE_W_EXTERNAL_SPEC.expected_repo_relpath)),
            checkpoint_path=str(zs.get("checkpoint_path", ZEROSHAPE_W_EXTERNAL_SPEC.expected_checkpoint_relpath)),
            entrypoint_module=str(zs.get("entrypoint_module", "zeroshape.inference")),
            entrypoint_class=str(zs.get("entrypoint_class", "ZeroShapePredictor")),
            crop_resolution=int(zs.get("crop_resolution", 224)),
            crop_padding_ratio=float(zs.get("crop_padding_ratio", 0.15)),
            max_sampled_points=int(zs.get("max_sampled_points", 1024)),
            icp_iterations=int(zs.get("icp_iterations", 12)),
            min_observed_anchor_points=int(zs.get("min_observed_anchor_points", 25)),
            uncertainty_blend_cap=float(zs.get("uncertainty_blend_cap", 0.75)),
            strict_availability=bool(zs.get("strict_availability", True)),
            device=str(zs.get("device", "cuda")),
        )


@dataclass
class ZeroShapeObjectPrediction:
    """Single-object ZeroShape-W reconstruction registered to the VGGT camera frame."""

    object_id: str
    status: str  # "ok" | "unavailable" | "insufficient_anchor"
    registered_visible_points: np.ndarray  # (Mv, 3) float32
    inferred_hidden_points: np.ndarray     # (Mh, 3) float32
    inferred_amodal_centroid: Optional[List[float]]
    inferred_amodal_extent: Optional[List[float]]
    registration_scale: float = 1.0
    registration_residual_l2: float = 0.0
    shape_completion_uncertainty: Dict[str, Any] = field(default_factory=dict)
    diagnostic_note: str = ""


class ZeroShapeWAdapter:
    """
    External adapter for ZeroShape-W single-image 3D object shape completion.

    Does not assume external weights or repositories are pre-installed; validates paths
    explicitly and raises `ExternalAdapterNotReadyError` with actionable setup instructions
    when `strict_availability=True`.
    """

    spec = ZEROSHAPE_W_EXTERNAL_SPEC

    def __init__(self, config: Optional[ZeroShapeWConfig] = None, project_root: Optional[Path] = None):
        self.cfg = config or ZeroShapeWConfig()
        self.project_root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
        self._predictor: Any = None

    def resolve_paths(self) -> Tuple[Path, Path]:
        repo = Path(self.cfg.repo_path)
        if not repo.is_absolute():
            repo = (self.project_root / repo).resolve()
        ckpt = Path(self.cfg.checkpoint_path)
        if not ckpt.is_absolute():
            ckpt = (self.project_root / ckpt).resolve()
        return repo, ckpt

    def check_availability(self) -> Dict[str, Any]:
        repo, ckpt = self.resolve_paths()
        return {
            "adapter": self.spec.name,
            "repo_path": str(repo),
            "repo_exists": repo.is_dir(),
            "checkpoint_path": str(ckpt),
            "checkpoint_exists": ckpt.is_file(),
            "required_packages": list(self.spec.required_packages),
            "ready": bool(repo.is_dir() and ckpt.is_file()),
        }

    def load_model(self) -> None:
        if self._predictor is not None:
            return
        status = self.check_availability()
        if not status["ready"]:
            msg = (
                f"ZeroShape-W adapter is not ready: repo_exists={status['repo_exists']} ({status['repo_path']}), "
                f"checkpoint_exists={status['checkpoint_exists']} ({status['checkpoint_path']}). "
                f"Clone ZeroShape into `{self.spec.expected_repo_relpath}` and place weights at "
                f"`{self.spec.expected_checkpoint_relpath}` before running ZS2/ZS3."
            )
            if self.cfg.strict_availability:
                raise ExternalAdapterNotReadyError(msg)
            return

        repo, ckpt = self.resolve_paths()
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        try:
            mod = importlib.import_module(self.cfg.entrypoint_module)
            cls = getattr(mod, self.cfg.entrypoint_class)
            self._predictor = cls(checkpoint_path=str(ckpt), device=self.cfg.device)
        except Exception as exc:
            if self.cfg.strict_availability:
                raise ExternalAdapterNotReadyError(
                    f"Failed to initialize ZeroShape-W `{self.cfg.entrypoint_module}.{self.cfg.entrypoint_class}`: {exc}"
                ) from exc
            self._predictor = None

    def unload_model(self) -> None:
        self._predictor = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _crop_masked_rgb(
        self,
        image_rgb: np.ndarray,
        visible_mask: np.ndarray,
        amodal_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        import cv2

        ref_mask = amodal_mask if (amodal_mask is not None and amodal_mask.any()) else visible_mask
        ys, xs = np.where(ref_mask)
        h, w = image_rgb.shape[:2]
        if len(xs) == 0:
            res = self.cfg.crop_resolution
            return np.zeros((res, res, 3), dtype=np.uint8), np.zeros((res, res), dtype=bool)

        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        span = max(x2 - x1, y2 - y1, 8)
        pad = int(round(span * self.cfg.crop_padding_ratio))
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        half = 0.5 * span + pad
        bx1 = max(0, int(np.floor(cx - half)))
        by1 = max(0, int(np.floor(cy - half)))
        bx2 = min(w, int(np.ceil(cx + half)))
        by2 = min(h, int(np.ceil(cy + half)))

        res = self.cfg.crop_resolution
        rgb_crop = cv2.resize(image_rgb[by1:by2, bx1:bx2], (res, res), interpolation=cv2.INTER_LINEAR)
        vis_crop = cv2.resize(
            visible_mask[by1:by2, bx1:bx2].astype(np.uint8) * 255,
            (res, res),
            interpolation=cv2.INTER_NEAREST,
        ) > 127
        return rgb_crop, vis_crop

    def _extract_canonical_points(self, raw_out: Any) -> np.ndarray:
        """Normalize ZeroShape-W mesh/point-cloud output to `(N, 3)` float64 in camera-aligned axes."""
        pts: Optional[np.ndarray] = None
        if isinstance(raw_out, dict):
            if "points" in raw_out:
                pts = np.asarray(raw_out["points"], dtype=np.float64)
            elif "vertices" in raw_out:
                pts = np.asarray(raw_out["vertices"], dtype=np.float64)
        elif hasattr(raw_out, "vertices"):
            pts = np.asarray(raw_out.vertices, dtype=np.float64)
        elif isinstance(raw_out, np.ndarray) and raw_out.ndim == 2 and raw_out.shape[1] == 3:
            pts = raw_out.astype(np.float64)

        if pts is None or len(pts) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if len(pts) > self.cfg.max_sampled_points:
            idx = np.linspace(0, len(pts) - 1, self.cfg.max_sampled_points, dtype=int)
            pts = pts[idx]
        return pts

    def register_canonical_to_observed_vggt(
        self,
        canonical_pts: np.ndarray,
        observed_vggt_pts: np.ndarray,
        occlusion_ratio: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """
        Inference-safe registration of ZeroShape canonical points onto observed VGGT points.

        Uses ONLY observed visible VGGT points:
        1. Split canonical points into front camera-facing half (`z <= median(z)`) vs. self-occluded back half.
        2. Estimate isotropic scale `s` matching canonical front lateral span to observed VGGT span,
           compensated conservatively when lateral occlusion is predicted.
        3. Refine 3D translation via iterative closest-point updates between scaled canonical front points
           and observed VGGT inliers (zero ground-truth access).
        """
        canon_center = np.median(canonical_pts, axis=0)
        canon_zero = canonical_pts - canon_center
        front_mask = canon_zero[:, 2] <= np.percentile(canon_zero[:, 2], 55.0)
        canon_front = canon_zero[front_mask] if int(front_mask.sum()) >= 8 else canon_zero

        obs_q90, obs_q10 = np.percentile(observed_vggt_pts[:, :2], [90.0, 10.0], axis=0)
        can_q90, can_q10 = np.percentile(canon_front[:, :2], [90.0, 10.0], axis=0)
        obs_span = float(np.linalg.norm(obs_q90 - obs_q10))
        can_span = max(float(np.linalg.norm(can_q90 - can_q10)), 1e-5)

        occ = float(np.clip(occlusion_ratio or 0.0, 0.0, 0.80))
        occ_scale_boost = 1.0 / max(np.sqrt(1.0 - 0.5 * occ), 0.65)
        scale = float(np.clip((obs_span / can_span) * occ_scale_boost, 1e-3, 100.0))

        scaled_all = canon_zero * scale
        scaled_front = scaled_all[front_mask] if int(front_mask.sum()) >= 8 else scaled_all

        obs_anchor = observed_vggt_pts.astype(np.float64)
        if len(obs_anchor) > 384:
            obs_anchor = obs_anchor[np.linspace(0, len(obs_anchor) - 1, 384, dtype=int)]

        trans = np.median(obs_anchor, axis=0) - np.median(scaled_front, axis=0)
        residual = 0.0
        for _ in range(max(1, self.cfg.icp_iterations)):
            shifted_front = scaled_front + trans.reshape(1, 3)
            diff = obs_anchor[:, None, :] - shifted_front[None, :, :]
            dmat = np.linalg.norm(diff, axis=-1)
            nn_idx = np.argmin(dmat, axis=1)
            matched_front = shifted_front[nn_idx]
            step = np.median(obs_anchor - matched_front, axis=0)
            trans = trans + 0.65 * step
            residual = float(np.median(np.linalg.norm(obs_anchor - (scaled_front[nn_idx] + trans), axis=1)))
            if float(np.linalg.norm(step)) < 1e-4:
                break

        registered_all = (scaled_all + trans.reshape(1, 3)).astype(np.float32)
        # Partition into observed-aligned front surface vs inferred hidden points.
        diff_final = registered_all[:, None, :] - obs_anchor[None, :, :].astype(np.float32)
        min_dist_to_obs = np.linalg.norm(diff_final, axis=-1).min(axis=1)
        tol = max(0.15 * obs_span, residual * 1.5, 1e-3)
        is_hidden = (min_dist_to_obs > tol) | (registered_all[:, 2] > float(np.percentile(obs_anchor[:, 2], 85.0)))

        reg_vis = registered_all[~is_hidden]
        reg_hid = registered_all[is_hidden]
        return reg_vis, reg_hid, scale, residual

    def reconstruct_object(
        self,
        object_id: str,
        image_rgb: np.ndarray,
        visible_mask: np.ndarray,
        observed_vggt_pts: np.ndarray,
        *,
        amodal_mask: Optional[np.ndarray] = None,
        occlusion_ratio: Optional[float] = None,
        amodal_confidence: Optional[float] = None,
    ) -> ZeroShapeObjectPrediction:
        if len(observed_vggt_pts) < self.cfg.min_observed_anchor_points:
            return ZeroShapeObjectPrediction(
                object_id=object_id,
                status="insufficient_anchor",
                registered_visible_points=np.zeros((0, 3), dtype=np.float32),
                inferred_hidden_points=np.zeros((0, 3), dtype=np.float32),
                inferred_amodal_centroid=None,
                inferred_amodal_extent=None,
                diagnostic_note=f"Need >= {self.cfg.min_observed_anchor_points} observed VGGT points for metric/scale registration.",
            )

        self.load_model()
        if self._predictor is None:
            return ZeroShapeObjectPrediction(
                object_id=object_id,
                status="unavailable",
                registered_visible_points=np.zeros((0, 3), dtype=np.float32),
                inferred_hidden_points=np.zeros((0, 3), dtype=np.float32),
                inferred_amodal_centroid=None,
                inferred_amodal_extent=None,
                diagnostic_note="ZeroShape-W external repository or checkpoint not installed.",
            )

        rgb_crop, vis_crop = self._crop_masked_rgb(image_rgb, visible_mask, amodal_mask)
        if hasattr(self._predictor, "predict"):
            raw = self._predictor.predict(rgb_crop, vis_crop)
        else:
            raw = self._predictor(rgb_crop, vis_crop)
        canonical_pts = self._extract_canonical_points(raw)
        if len(canonical_pts) < 16:
            return ZeroShapeObjectPrediction(
                object_id=object_id,
                status="empty_prediction",
                registered_visible_points=np.zeros((0, 3), dtype=np.float32),
                inferred_hidden_points=np.zeros((0, 3), dtype=np.float32),
                inferred_amodal_centroid=None,
                inferred_amodal_extent=None,
                diagnostic_note="ZeroShape-W returned fewer than 16 canonical surface points.",
            )

        reg_vis, reg_hid, scale, residual = self.register_canonical_to_observed_vggt(
            canonical_pts=canonical_pts,
            observed_vggt_pts=observed_vggt_pts,
            occlusion_ratio=occlusion_ratio,
        )
        full_shape = np.concatenate([observed_vggt_pts.astype(np.float32), reg_hid], axis=0) if len(reg_hid) else observed_vggt_pts.astype(np.float32)
        c_amo = full_shape.mean(axis=0).astype(float).tolist()
        q95 = np.percentile(full_shape, 95.0, axis=0)
        q05 = np.percentile(full_shape, 5.0, axis=0)
        e_amo = np.maximum(q95 - q05, 1e-4).astype(float).tolist()

        occ = float(np.clip(occlusion_ratio or 0.0, 0.0, 1.0))
        amo_c = float(amodal_confidence if amodal_confidence is not None else 0.75)
        norm_resid = float(np.clip(residual / max(float(np.max(e_amo)), 1e-4), 0.0, 1.0))
        epistemic_unc = float(np.clip(0.45 * norm_resid + 0.35 * occ + 0.20 * (1.0 - amo_c), 0.02, 0.98))

        return ZeroShapeObjectPrediction(
            object_id=object_id,
            status="ok",
            registered_visible_points=reg_vis,
            inferred_hidden_points=reg_hid,
            inferred_amodal_centroid=c_amo,
            inferred_amodal_extent=e_amo,
            registration_scale=round(scale, 6),
            registration_residual_l2=round(residual, 6),
            shape_completion_uncertainty={
                "registration_residual_l2": round(residual, 6),
                "normalized_registration_error": round(norm_resid, 4),
                "hidden_point_fraction": round(float(len(reg_hid) / max(len(reg_vis) + len(reg_hid), 1)), 4),
                "epistemic_shape_uncertainty": round(epistemic_unc, 4),
            },
            diagnostic_note="ZeroShape-W canonical shape registered to observed VGGT front surface",
        )
