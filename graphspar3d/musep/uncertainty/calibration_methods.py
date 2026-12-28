"""Calibration methods for MuSeP perception uncertainties: Temperature Scaling, MC Dropout, and Ensembles."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
import torch
import torch.nn as nn


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=axis, keepdims=True), 1e-12)


@dataclass
class TemperatureScaler:
    """
    Post-hoc per-source temperature scaling calibrated on validation predictions via NLL minimization.

    Each uncertainty source (`segmentation`, `amodal`, `depth`, `geometry`, `existence`,
    `shape`, `color`, `material`, `size`) maintains its own independent temperature `T_k > 0`.
    """

    temperatures: Dict[str, float] = field(
        default_factory=lambda: {
            "segmentation": 1.0,
            "amodal": 1.0,
            "depth": 1.0,
            "geometry": 1.0,
            "existence": 1.0,
            "shape": 1.0,
            "color": 1.0,
            "material": 1.0,
            "size": 1.0,
        }
    )

    def fit_binary_head(
        self,
        source_name: str,
        confidences: Sequence[float],
        outcomes: Sequence[int],
        bounds: Tuple[float, float] = (0.15, 8.0),
    ) -> float:
        """Fit scalar temperature `T` minimizing binary NLL on `(confidence, binary_correctness)`."""
        p = np.asarray(confidences, dtype=np.float64)
        y = np.asarray(outcomes, dtype=np.float64)
        if len(p) < 5:
            self.temperatures[source_name] = 1.0
            return 1.0
        logits = _safe_logit(p)

        def nll(temp: float) -> float:
            scaled = _sigmoid(logits / max(temp, 1e-3))
            scaled = np.clip(scaled, 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y * np.log(scaled) + (1.0 - y) * np.log(1.0 - scaled)))

        res = minimize_scalar(nll, bounds=bounds, method="bounded")
        best_t = float(res.x) if res.success else 1.0
        self.temperatures[source_name] = round(best_t, 5)
        return self.temperatures[source_name]

    def fit_categorical_head(
        self,
        source_name: str,
        prob_matrices: np.ndarray,
        target_indices: Sequence[int],
        bounds: Tuple[float, float] = (0.15, 8.0),
    ) -> float:
        """Fit scalar temperature `T` minimizing multi-class cross-entropy over log-probabilities."""
        probs = np.asarray(prob_matrices, dtype=np.float64)
        targets = np.asarray(target_indices, dtype=np.int64)
        if probs.ndim != 2 or len(probs) < 5:
            self.temperatures[source_name] = 1.0
            return 1.0
        log_p = np.log(np.clip(probs, 1e-7, 1.0))

        def nll(temp: float) -> float:
            scaled = _softmax(log_p / max(temp, 1e-3), axis=-1)
            chosen = np.clip(scaled[np.arange(len(targets)), targets], 1e-7, 1.0)
            return float(-np.mean(np.log(chosen)))

        res = minimize_scalar(nll, bounds=bounds, method="bounded")
        best_t = float(res.x) if res.success else 1.0
        self.temperatures[source_name] = round(best_t, 5)
        return self.temperatures[source_name]

    def scale_binary_confidence(self, source_name: str, confidence: float) -> float:
        temp = float(self.temperatures.get(source_name, 1.0))
        if abs(temp - 1.0) < 1e-6:
            return float(np.clip(confidence, 0.0, 1.0))
        logit = float(_safe_logit(np.array([confidence]))[0])
        return float(_sigmoid(np.array([logit / max(temp, 1e-3)]))[0])

    def scale_categorical_probs(self, source_name: str, probs: Mapping[str, float]) -> Dict[str, float]:
        if not probs:
            return {}
        keys = list(probs.keys())
        arr = np.array([float(probs[k]) for k in keys], dtype=np.float64)
        arr = np.clip(arr, 1e-7, 1.0)
        arr /= arr.sum()
        temp = float(self.temperatures.get(source_name, 1.0))
        scaled = _softmax(np.log(arr) / max(temp, 1e-3))
        return {k: float(v) for k, v in zip(keys, scaled)}

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": "1.1-journal", "temperatures": self.temperatures}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "TemperatureScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        scaler = cls()
        for k, v in data.get("temperatures", {}).items():
            scaler.temperatures[str(k)] = float(v)
        return scaler


class MCDropoutEstimator:
    """
    Monte Carlo Dropout epistemic & aleatoric uncertainty estimator for PyTorch perception heads.

    Activates only `nn.Dropout` / `nn.Dropout2d` / `nn.Dropout3d` modules during `num_passes`
    stochastic forward passes while keeping normalization layers in `eval()` mode.
    """

    def __init__(self, num_passes: int = 8):
        self.num_passes = max(2, int(num_passes))

    @staticmethod
    def _enable_dropout_only(model: nn.Module) -> List[Tuple[nn.Module, bool]]:
        prev_states: List[Tuple[nn.Module, bool]] = []
        model.eval()
        for m in model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                prev_states.append((m, m.training))
                m.train(True)
        return prev_states

    @staticmethod
    def _restore_states(prev_states: Sequence[Tuple[nn.Module, bool]]) -> None:
        for m, was_training in prev_states:
            m.train(was_training)

    @torch.no_grad()
    def sample_binary_mask_head(
        self,
        model: nn.Module,
        forward_fn: Callable[[], torch.Tensor],
    ) -> Dict[str, Any]:
        """
        Run `num_passes` stochastic forward passes returning spatial binary probabilities `(B, H, W)`
        or `(B, 1, H, W)` and compute BALD mutual information.
        """
        prev = self._enable_dropout_only(model)
        samples: List[np.ndarray] = []
        try:
            for _ in range(self.num_passes):
                probs = forward_fn().detach().float().cpu().numpy()
                samples.append(np.clip(probs, 1e-6, 1.0 - 1e-6))
        finally:
            self._restore_states(prev)

        stack = np.stack(samples, axis=0)  # (T, ...)
        p_mean = stack.mean(axis=0)
        h_total = -(p_mean * np.log2(p_mean) + (1.0 - p_mean) * np.log2(1.0 - p_mean))
        h_each = -(stack * np.log2(stack) + (1.0 - stack) * np.log2(1.0 - stack))
        h_aleatoric = h_each.mean(axis=0)
        mi_epistemic = np.maximum(0.0, h_total - h_aleatoric)

        return {
            "mean_prob": p_mean,
            "predictive_entropy_mean": float(h_total.mean()),
            "aleatoric_entropy_mean": float(h_aleatoric.mean()),
            "epistemic_mutual_info_mean": float(mi_epistemic.mean()),
            "predictive_std_mean": float(stack.std(axis=0).mean()),
        }

    @torch.no_grad()
    def sample_categorical_head(
        self,
        model: nn.Module,
        forward_probs_fn: Callable[[], torch.Tensor],
    ) -> Dict[str, Any]:
        """Run `num_passes` stochastic passes for a categorical classifier returning `(B, C)` probabilities."""
        prev = self._enable_dropout_only(model)
        samples: List[np.ndarray] = []
        try:
            for _ in range(self.num_passes):
                probs = forward_probs_fn().detach().float().cpu().numpy()
                samples.append(np.clip(probs, 1e-7, 1.0))
        finally:
            self._restore_states(prev)

        stack = np.stack(samples, axis=0)  # (T, B, C)
        stack /= stack.sum(axis=-1, keepdims=True)
        p_mean = stack.mean(axis=0)
        num_c = max(p_mean.shape[-1], 2)
        log_base = np.log(num_c)
        h_total = -np.sum(p_mean * np.log(np.clip(p_mean, 1e-7, 1.0)), axis=-1) / log_base
        h_aleatoric = np.mean(-np.sum(stack * np.log(stack), axis=-1) / log_base, axis=0)
        mi_epistemic = np.maximum(0.0, h_total - h_aleatoric)
        return {
            "mean_probs": p_mean,
            "total_entropy_norm": h_total,
            "aleatoric_entropy_norm": h_aleatoric,
            "epistemic_mutual_info": mi_epistemic,
        }


class DeepEnsembleAggregator:
    """Aggregates predictions from `M` ensemble members into mean prediction + Jensen-Shannon epistemic uncertainty."""

    @staticmethod
    def aggregate_categorical(member_distributions: Sequence[Mapping[str, float]]) -> Dict[str, Any]:
        if not member_distributions:
            return {"mean_probs": {}, "js_divergence_norm": 0.0}
        keys = sorted(member_distributions[0].keys())
        mat = np.array([[float(d.get(k, 0.0)) for k in keys] for d in member_distributions], dtype=np.float64)
        mat = np.clip(mat, 1e-7, 1.0)
        mat /= mat.sum(axis=-1, keepdims=True)
        p_mean = mat.mean(axis=0)
        log_c = np.log(max(len(keys), 2))
        h_mean = float(-np.sum(p_mean * np.log(p_mean)) / log_c)
        h_members = float(np.mean(-np.sum(mat * np.log(mat), axis=-1) / log_c))
        js_div = max(0.0, h_mean - h_members)
        return {
            "mean_probs": {k: float(v) for k, v in zip(keys, p_mean)},
            "js_divergence_norm": round(js_div, 5),
            "predictive_entropy_norm": round(h_mean, 5),
        }

    @staticmethod
    def aggregate_binary_masks(member_prob_maps: Sequence[np.ndarray]) -> Dict[str, Any]:
        if not member_prob_maps:
            return {"mean_prob_map": None, "disagreement": 0.0}
        stack = np.clip(np.stack(member_prob_maps, axis=0).astype(np.float32), 1e-6, 1.0 - 1e-6)
        p_mean = stack.mean(axis=0)
        disagreement = float(stack.std(axis=0).mean())
        return {
            "mean_prob_map": p_mean,
            "disagreement": round(disagreement, 5),
        }
