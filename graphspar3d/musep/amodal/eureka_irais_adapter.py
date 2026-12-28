"""External adapter for EUREKA / IRAIS visible-mask-conditioned amodal segmentation.

Expected setup (not downloaded or installed automatically):
- Repository path: `external/EUREKA_IRAIS` (or override via `amodal.eureka_irais.repo_path`)
- Checkpoint path: `checkpoints/amodal/eureka_irais/amodal_best.pth`
- Inference input: single RGB image `uint8[H, W, 3]` + per-object observed SAM 2.1 `visible_mask`
  and `visible_bbox` (strictly single-image; zero ground-truth inputs).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import numpy as np

from graphspar3d.musep.amodal.base import (
    EUREKA_IRAIS_EXTERNAL_SPEC,
    AmodalCompletionBackend,
    ExternalAdapterNotReadyError,
    RawAmodalPrediction,
    VisibleObjectInput,
)
from graphspar3d.musep.amodal.schema import AmodalPredictionStatus
from graphspar3d.paths import PROJECT_ROOT
from graphspar3d.utils.gpu_memory import release_gpu_memory

logger = logging.getLogger(__name__)


@dataclass
class EurekaIraisAdapterConfig:
    """Configuration for the EUREKA / IRAIS amodal completion adapter."""

    variant: str = "eureka"  # eureka | irais
    repo_path: Path = PROJECT_ROOT / EUREKA_IRAIS_EXTERNAL_SPEC.expected_repo_relpath
    checkpoint_path: Path = PROJECT_ROOT / EUREKA_IRAIS_EXTERNAL_SPEC.expected_checkpoint_relpath
    model_config_path: Optional[Path] = None
    device: str = "cuda"
    mask_threshold: float = 0.50

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]], *, device: str = "cuda") -> "EurekaIraisAdapterConfig":
        cfg = cfg or {}
        repo = Path(cfg.get("repo_path", EUREKA_IRAIS_EXTERNAL_SPEC.expected_repo_relpath))
        if not repo.is_absolute():
            repo = PROJECT_ROOT / repo
        ckpt = Path(cfg.get("checkpoint_path", EUREKA_IRAIS_EXTERNAL_SPEC.expected_checkpoint_relpath))
        if not ckpt.is_absolute():
            ckpt = PROJECT_ROOT / ckpt
        mcfg = Path(cfg["model_config_path"]) if cfg.get("model_config_path") else None
        if mcfg is not None and not mcfg.is_absolute():
            mcfg = PROJECT_ROOT / mcfg
        return cls(
            variant=str(cfg.get("variant", "eureka")).lower(),
            repo_path=repo,
            checkpoint_path=ckpt,
            model_config_path=mcfg,
            device=str(cfg.get("device", device)),
            mask_threshold=float(cfg.get("mask_threshold", 0.50)),
        )


class EurekaIraisAmodalAdapter(AmodalCompletionBackend):
    """
    Visible-mask-conditioned amodal completion adapter for EUREKA / IRAIS models.
    """

    backend_name = "eureka_irais"
    spec = EUREKA_IRAIS_EXTERNAL_SPEC

    def __init__(
        self,
        config: Optional[EurekaIraisAdapterConfig] = None,
        *,
        predictor_fn: Optional[Callable[[np.ndarray, np.ndarray, Sequence[float]], Dict[str, Any]]] = None,
    ):
        self.cfg = config or EurekaIraisAdapterConfig()
        self._predictor_fn = predictor_fn
        self._model = None

    def load_model(self) -> None:
        if self._predictor_fn is not None:
            return

        if self.cfg.repo_path.is_dir() and str(self.cfg.repo_path) not in sys.path:
            sys.path.insert(0, str(self.cfg.repo_path))

        if not self.cfg.checkpoint_path.is_file():
            raise ExternalAdapterNotReadyError(
                f"EUREKA/IRAIS checkpoint missing at {self.cfg.checkpoint_path}.\n"
                f"Variant: {self.cfg.variant}\n"
                f"Expected repo: {self.cfg.repo_path}\n"
                f"Expected checkpoint: {self.cfg.checkpoint_path}\n"
                f"Required packages: {list(self.spec.required_packages)}"
            )

        mod = None
        for mod_name in (self.cfg.variant, "eureka_amodal", "irais_amodal", "eureka", "irais"):
            try:
                mod = __import__(mod_name)
                break
            except ImportError:
                continue
        if mod is None:
            raise ExternalAdapterNotReadyError(
                f"Could not import EUREKA/IRAIS Python package from {self.cfg.repo_path}. "
                "Clone the external repository into `external/EUREKA_IRAIS` or configure `amodal.eureka_irais.repo_path`."
            )

        builder = getattr(mod, "load_amodal_predictor", None) or getattr(mod, "AmodalPredictor", None)
        if builder is None:
            raise ExternalAdapterNotReadyError(
                f"Module {mod.__name__!r} does not define `load_amodal_predictor` or `AmodalPredictor`."
            )
        self._model = builder(
            checkpoint_path=str(self.cfg.checkpoint_path),
            config_path=str(self.cfg.model_config_path) if self.cfg.model_config_path else None,
            variant=self.cfg.variant,
            device=self.cfg.device,
        )
        logger.info("[MuSeP-EUREKA/IRAIS] Loaded %s from %s", self.cfg.variant, self.cfg.checkpoint_path)

    def unload_model(self) -> None:
        self._model = None
        release_gpu_memory("MuSeP EUREKA/IRAIS unload")

    def _predict_single_instance(
        self,
        image_rgb: np.ndarray,
        visible_mask: np.ndarray,
        visible_bbox: Sequence[float],
    ) -> Dict[str, Any]:
        if self._predictor_fn is not None:
            return dict(self._predictor_fn(image_rgb, visible_mask, visible_bbox))
        if self._model is None:
            raise RuntimeError("Call load_model() before predict_image().")
        if hasattr(self._model, "predict_amodal"):
            return dict(self._model.predict_amodal(image_rgb, visible_mask=visible_mask, bbox=list(visible_bbox)))
        if callable(self._model):
            return dict(self._model(image_rgb, visible_mask, list(visible_bbox)))
        raise RuntimeError("Loaded EUREKA/IRAIS predictor exposes neither `predict_amodal` nor `__call__`.")

    def predict_image(
        self,
        image_rgb: np.ndarray,
        visible_objects: Sequence[VisibleObjectInput],
    ) -> Dict[str, RawAmodalPrediction]:
        h, w = image_rgb.shape[:2]
        predictions: Dict[str, RawAmodalPrediction] = {}

        for obj in visible_objects:
            vis = obj.visible_mask.astype(bool)
            if int(vis.sum()) == 0:
                predictions[obj.id] = RawAmodalPrediction(
                    id=obj.id,
                    amodal_mask=None,
                    status_hint=AmodalPredictionStatus.INVALID_VISIBLE_MASK,
                    diagnostic_note="empty visible_mask",
                )
                continue

            raw = self._predict_single_instance(image_rgb, vis, obj.visible_bbox)
            prob_or_mask = raw.get("amodal_prob", raw.get("amodal_mask", raw.get("mask")))
            if prob_or_mask is None:
                predictions[obj.id] = RawAmodalPrediction(
                    id=obj.id,
                    amodal_mask=None,
                    status_hint=AmodalPredictionStatus.MISSING_PREDICTION,
                    diagnostic_note=f"{self.cfg.variant} returned no amodal_mask",
                )
                continue

            arr = np.asarray(prob_or_mask)
            if arr.shape[:2] != (h, w):
                import cv2

                arr = cv2.resize(arr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

            if arr.dtype == np.bool_:
                amo_bool = arr
                prob_map = arr.astype(np.float32)
            else:
                prob_map = np.clip(arr.astype(np.float32), 0.0, 1.0)
                amo_bool = prob_map >= self.cfg.mask_threshold

            conf_raw = raw.get("confidence", raw.get("amodal_confidence", raw.get("score")))
            if conf_raw is None:
                sup = amo_bool
                conf = float(prob_map[sup].mean()) if int(sup.sum()) > 0 else 0.0
            else:
                conf = float(np.clip(float(conf_raw), 0.0, 1.0))

            predictions[obj.id] = RawAmodalPrediction(
                id=obj.id,
                amodal_mask=amo_bool,
                amodal_prob_map=prob_map,
                amodal_confidence=round(conf, 4),
            )

        return predictions
