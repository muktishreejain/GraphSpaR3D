"""External adapter for CObL (Concurrent Object Layers) amodal instance segmentation.

Expected setup (not downloaded or installed automatically):
- Repository path: `external/CObL` (or override via `amodal.cobl.repo_path`)
- Checkpoint path: `checkpoints/amodal/cobl/cobl_best.pth` (or override via `amodal.cobl.checkpoint_path`)
- Inference input: single RGB image `uint8[H, W, 3]`; predicted concurrent object layers are
  matched one-to-one against Stage 01 SAM 2.1 visible instances via Hungarian visible-mask IoU.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from graphspar3d.musep.amodal.base import (
    COBL_EXTERNAL_SPEC,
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
class CObLAdapterConfig:
    """Configuration for the external CObL layered amodal segmentation adapter."""

    repo_path: Path = PROJECT_ROOT / COBL_EXTERNAL_SPEC.expected_repo_relpath
    checkpoint_path: Path = PROJECT_ROOT / COBL_EXTERNAL_SPEC.expected_checkpoint_relpath
    model_config_path: Optional[Path] = None
    device: str = "cuda"
    score_threshold: float = 0.40
    mask_threshold: float = 0.50
    min_visible_match_iou: float = 0.20

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]], *, device: str = "cuda") -> "CObLAdapterConfig":
        cfg = cfg or {}
        repo = Path(cfg.get("repo_path", COBL_EXTERNAL_SPEC.expected_repo_relpath))
        if not repo.is_absolute():
            repo = PROJECT_ROOT / repo
        ckpt = Path(cfg.get("checkpoint_path", COBL_EXTERNAL_SPEC.expected_checkpoint_relpath))
        if not ckpt.is_absolute():
            ckpt = PROJECT_ROOT / ckpt
        mcfg = Path(cfg["model_config_path"]) if cfg.get("model_config_path") else None
        if mcfg is not None and not mcfg.is_absolute():
            mcfg = PROJECT_ROOT / mcfg
        return cls(
            repo_path=repo,
            checkpoint_path=ckpt,
            model_config_path=mcfg,
            device=str(cfg.get("device", device)),
            score_threshold=float(cfg.get("score_threshold", 0.40)),
            mask_threshold=float(cfg.get("mask_threshold", 0.50)),
            min_visible_match_iou=float(cfg.get("min_visible_match_iou", 0.20)),
        )


def _visible_amodal_alignment_score(visible_mask: np.ndarray, layer_amodal_mask: np.ndarray) -> float:
    """Score compatibility between an observed visible mask and a CObL amodal layer."""
    inter = int((visible_mask & layer_amodal_mask).sum())
    if inter == 0:
        return 0.0
    vis_area = max(int(visible_mask.sum()), 1)
    union = max(int((visible_mask | layer_amodal_mask).sum()), 1)
    containment = inter / float(vis_area)
    iou = inter / float(union)
    return 0.65 * containment + 0.35 * iou


class CObLAmodalAdapter(AmodalCompletionBackend):
    """
    Configurable adapter for Concurrent Object Layers (CObL).

    Supports either an installed `cobl` Python module / `external/CObL` checkout or an injected
    callable predictor (`predictor_fn(image_rgb) -> List[dict]`) for custom checkpoints.
    """

    backend_name = "cobl"
    spec = COBL_EXTERNAL_SPEC

    def __init__(
        self,
        config: Optional[CObLAdapterConfig] = None,
        *,
        predictor_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
    ):
        self.cfg = config or CObLAdapterConfig()
        self._predictor_fn = predictor_fn
        self._model = None

    def load_model(self) -> None:
        if self._predictor_fn is not None:
            return

        if self.cfg.repo_path.is_dir() and str(self.cfg.repo_path) not in sys.path:
            sys.path.insert(0, str(self.cfg.repo_path))

        if not self.cfg.checkpoint_path.is_file():
            raise ExternalAdapterNotReadyError(
                f"CObL checkpoint missing at {self.cfg.checkpoint_path}.\n"
                f"Expected repo: {self.cfg.repo_path}\n"
                f"Expected checkpoint: {self.cfg.checkpoint_path}\n"
                f"Required packages: {list(self.spec.required_packages)}"
            )

        try:
            import cobl  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ExternalAdapterNotReadyError(
                f"CObL package could not be imported (searched {self.cfg.repo_path}). "
                "Place the CObL repository under `external/CObL` or pass `amodal.cobl.repo_path`."
            ) from exc

        builder = getattr(cobl, "load_cobl_predictor", None) or getattr(cobl, "CObLPredictor", None)
        if builder is None:
            raise ExternalAdapterNotReadyError(
                "CObL module imported, but neither `load_cobl_predictor` nor `CObLPredictor` was found."
            )
        self._model = builder(
            checkpoint_path=str(self.cfg.checkpoint_path),
            config_path=str(self.cfg.model_config_path) if self.cfg.model_config_path else None,
            device=self.cfg.device,
        )
        logger.info("[MuSeP-CObL] Loaded CObL model from %s", self.cfg.checkpoint_path)

    def unload_model(self) -> None:
        self._model = None
        release_gpu_memory("MuSeP CObL unload")

    def _run_raw_layers(self, image_rgb: np.ndarray) -> List[Dict[str, Any]]:
        if self._predictor_fn is not None:
            return list(self._predictor_fn(image_rgb))
        if self._model is None:
            raise RuntimeError("Call load_model() before predict_image().")
        if callable(self._model):
            out = self._model(image_rgb)
        elif hasattr(self._model, "predict"):
            out = self._model.predict(image_rgb)
        else:
            raise RuntimeError("Loaded CObL object exposes neither `__call__` nor `predict`.")
        return list(out.get("layers", out) if isinstance(out, dict) else out)

    def predict_image(
        self,
        image_rgb: np.ndarray,
        visible_objects: Sequence[VisibleObjectInput],
    ) -> Dict[str, RawAmodalPrediction]:
        if not visible_objects:
            return {}

        h, w = image_rgb.shape[:2]
        raw_layers = self._run_raw_layers(image_rgb)

        parsed_layers: List[Dict[str, Any]] = []
        for l_idx, layer in enumerate(raw_layers):
            score = float(layer.get("score", layer.get("confidence", 1.0)))
            if score < self.cfg.score_threshold:
                continue
            prob_or_mask = layer.get("amodal_prob", layer.get("amodal_mask", layer.get("mask")))
            if prob_or_mask is None:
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
            parsed_layers.append({
                "amodal_mask": amo_bool,
                "amodal_prob": prob_map,
                "score": score,
                "layer_order": int(layer.get("layer_order", layer.get("depth_rank", l_idx))),
            })

        predictions: Dict[str, RawAmodalPrediction] = {}
        if not parsed_layers:
            for obj in visible_objects:
                predictions[obj.id] = RawAmodalPrediction(
                    id=obj.id,
                    amodal_mask=None,
                    status_hint=AmodalPredictionStatus.MISSING_PREDICTION,
                    diagnostic_note="CObL produced zero layers above score_threshold",
                )
            return predictions

        cost = np.ones((len(visible_objects), len(parsed_layers)), dtype=np.float64)
        sim_matrix = np.zeros_like(cost)
        for i, obj in enumerate(visible_objects):
            vis = obj.visible_mask.astype(bool)
            for j, lyr in enumerate(parsed_layers):
                sim = _visible_amodal_alignment_score(vis, lyr["amodal_mask"])
                sim_matrix[i, j] = sim
                cost[i, j] = 1.0 - sim

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_rows: Dict[int, int] = {
            int(r): int(c)
            for r, c in zip(row_ind, col_ind)
            if sim_matrix[r, c] >= self.cfg.min_visible_match_iou
        }

        for i, obj in enumerate(visible_objects):
            if i not in matched_rows:
                predictions[obj.id] = RawAmodalPrediction(
                    id=obj.id,
                    amodal_mask=None,
                    status_hint=AmodalPredictionStatus.MISSING_PREDICTION,
                    diagnostic_note="no CObL layer matched visible mask above min_visible_match_iou",
                )
                continue
            lyr = parsed_layers[matched_rows[i]]
            conf = round(float(np.clip(0.7 * lyr["score"] + 0.3 * sim_matrix[i, matched_rows[i]], 0.0, 1.0)), 4)
            predictions[obj.id] = RawAmodalPrediction(
                id=obj.id,
                amodal_mask=lyr["amodal_mask"],
                amodal_prob_map=lyr["amodal_prob"],
                amodal_confidence=conf,
                layer_order=lyr["layer_order"],
            )

        return predictions
