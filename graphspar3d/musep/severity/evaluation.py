"""Evaluation metrics for 4-class occlusion severity classification (`experiment/musep/occlusion-severity`)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from graphspar3d.musep.amodal.severity_interface import (
    OcclusionSeverityLevel,
    OcclusionSeverityThresholds,
)
from graphspar3d.musep.severity.estimators import SEVERITY_ORDERED_LEVELS
from graphspar3d.musep.uncertainty.evaluation_plots import compute_binary_calibration_metrics

_LEVEL_TO_INDEX = {lvl.value: idx for idx, lvl in enumerate(SEVERITY_ORDERED_LEVELS)}


def classify_ratio_with_thresholds(ratio: float, thresholds: OcclusionSeverityThresholds) -> str:
    """Map a ground-truth occlusion ratio into one of the 4 severity levels under `thresholds`."""
    r = float(np.clip(ratio, 0.0, 1.0))
    if r <= thresholds.no_occlusion_max:
        return OcclusionSeverityLevel.NO_OCCLUSION.value
    if r <= thresholds.mild_occlusion_max:
        return OcclusionSeverityLevel.MILD_OCCLUSION.value
    if r <= thresholds.moderate_occlusion_max:
        return OcclusionSeverityLevel.MODERATE_OCCLUSION.value
    return OcclusionSeverityLevel.SEVERE_OCCLUSION.value


def _quadratic_weighted_kappa(conf_mat: np.ndarray) -> float:
    k = conf_mat.shape[0]
    n = float(conf_mat.sum())
    if n <= 0:
        return 0.0
    i_idx, j_idx = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    weights = ((i_idx - j_idx) ** 2) / float((k - 1) ** 2)
    hist_true = conf_mat.sum(axis=1)
    hist_pred = conf_mat.sum(axis=0)
    expected = np.outer(hist_true, hist_pred) / n
    denom = float((weights * expected).sum())
    if denom <= 1e-12:
        return 1.0
    num = float((weights * conf_mat).sum())
    return float(1.0 - (num / denom))


def evaluate_severity_predictions(
    pred_levels: Sequence[str],
    pred_confidences: Sequence[float],
    gt_ratios: Sequence[float],
    thresholds: OcclusionSeverityThresholds,
) -> Dict[str, Any]:
    """
    Evaluate predicted 4-tier occlusion severity against ground-truth occlusion ratios
    discretized under the identical `thresholds`.
    """
    valid_p: List[int] = []
    valid_g: List[int] = []
    valid_c: List[float] = []
    unknown_count = 0

    for pl, pc, gr in zip(pred_levels, pred_confidences, gt_ratios):
        gl = classify_ratio_with_thresholds(gr, thresholds)
        if pl not in _LEVEL_TO_INDEX:
            unknown_count += 1
            continue
        valid_p.append(_LEVEL_TO_INDEX[pl])
        valid_g.append(_LEVEL_TO_INDEX[gl])
        valid_c.append(float(pc))

    n = len(valid_p)
    if n == 0:
        return {
            "num_evaluated": 0,
            "num_unknown_predictions": unknown_count,
            "accuracy_4class": None,
            "adjacent_accuracy": None,
            "macro_f1": None,
            "quadratic_weighted_kappa": None,
            "per_class": {},
            "confusion_matrix": [],
            "calibration": {},
        }

    p_arr = np.asarray(valid_p, dtype=np.int64)
    g_arr = np.asarray(valid_g, dtype=np.int64)
    conf_mat = np.zeros((4, 4), dtype=np.int64)
    for gi, pi in zip(g_arr, p_arr):
        conf_mat[gi, pi] += 1

    acc_exact = float((p_arr == g_arr).mean())
    acc_adj = float((np.abs(p_arr - g_arr) <= 1).mean())
    per_class: Dict[str, Any] = {}
    f1_list: List[float] = []

    for idx, lvl in enumerate(SEVERITY_ORDERED_LEVELS):
        tp = int(conf_mat[idx, idx])
        fp = int(conf_mat[:, idx].sum() - tp)
        fn = int(conf_mat[idx, :].sum() - tp)
        support = int(conf_mat[idx, :].sum())
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1_list.append(f1)
        per_class[lvl.value] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    qwk = _quadratic_weighted_kappa(conf_mat)
    cal = compute_binary_calibration_metrics(valid_c, (p_arr == g_arr).astype(int).tolist())

    return {
        "num_evaluated": n,
        "num_unknown_predictions": unknown_count,
        "thresholds_evaluated": thresholds.to_dict(),
        "accuracy_4class": round(acc_exact, 4),
        "adjacent_accuracy": round(acc_adj, 4),
        "macro_f1": round(float(np.mean(f1_list)), 4) if f1_list else 0.0,
        "quadratic_weighted_kappa": round(qwk, 4),
        "per_class": per_class,
        "confusion_matrix_rows_gt_cols_pred": conf_mat.tolist(),
        "class_order": [lvl.value for lvl in SEVERITY_ORDERED_LEVELS],
        "calibration": {
            "ece": cal["ece"],
            "brier_score": cal["brier_score"],
            "aurc": cal["aurc"],
        },
    }
