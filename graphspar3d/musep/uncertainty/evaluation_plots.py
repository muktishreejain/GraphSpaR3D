"""Calibration evaluation metrics and reliability / threshold plots (`ECE`, `Brier`, reliability diagrams)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CONFIDENCE_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)


def compute_binary_calibration_metrics(
    confidences: Sequence[float],
    correct_outcomes: Sequence[int],
    *,
    num_bins: int = 10,
    thresholds: Sequence[float] = DEFAULT_CONFIDENCE_THRESHOLDS,
) -> Dict[str, Any]:
    """
    Compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Brier score,
    Negative Log-Likelihood (NLL), AURC, and Accuracy-at-Confidence-Thresholds.
    """
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    acc = np.asarray(correct_outcomes, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return {
            "num_samples": 0,
            "overall_accuracy": None,
            "mean_confidence": None,
            "ece": None,
            "mce": None,
            "brier_score": None,
            "nll": None,
            "aurc": None,
            "bins": [],
            "accuracy_at_thresholds": {},
        }

    brier = float(np.mean((conf - acc) ** 2))
    nll = float(-np.mean(acc * np.log(conf) + (1.0 - acc) * np.log(1.0 - conf)))

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_report: List[Dict[str, Any]] = []
    for b in range(num_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (conf >= lo) & (conf <= hi if b == num_bins - 1 else conf < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            b_conf = float(conf[in_bin].mean())
            b_acc = float(acc[in_bin].mean())
            gap = abs(b_acc - b_conf)
            ece += (cnt / float(n)) * gap
            mce = max(mce, gap)
        else:
            b_conf = float(0.5 * (lo + hi))
            b_acc = 0.0
            gap = 0.0
        bins_report.append({
            "bin_index": b,
            "bin_low": round(float(lo), 3),
            "bin_high": round(float(hi), 3),
            "count": cnt,
            "mean_confidence": round(b_conf, 5),
            "empirical_accuracy": round(b_acc, 5),
            "calibration_gap": round(gap, 5),
        })

    # Area Under Risk-Coverage Curve (AURC).
    order = np.argsort(-conf)
    sorted_err = 1.0 - acc[order]
    cum_risk = np.cumsum(sorted_err) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(cum_risk))

    thresh_report: Dict[str, Any] = {}
    for tau in thresholds:
        keep = conf >= float(tau)
        cov = float(keep.mean())
        t_acc = float(acc[keep].mean()) if keep.any() else None
        thresh_report[f"{tau:.2f}"] = {
            "threshold": round(float(tau), 2),
            "count": int(keep.sum()),
            "coverage": round(cov, 4),
            "accuracy": round(t_acc, 4) if t_acc is not None else None,
        }

    return {
        "num_samples": n,
        "overall_accuracy": round(float(acc.mean()), 4),
        "mean_confidence": round(float(conf.mean()), 4),
        "ece": round(float(ece), 5),
        "mce": round(float(mce), 5),
        "brier_score": round(brier, 5),
        "nll": round(nll, 5),
        "aurc": round(aurc, 5),
        "bins": bins_report,
        "accuracy_at_thresholds": thresh_report,
    }


def render_reliability_diagram(
    metrics: Dict[str, Any],
    source_label: str,
    output_png: Path,
) -> Optional[Path]:
    """Save a publication-clean reliability diagram PNG for a specific uncertainty source."""
    bins = metrics.get("bins", [])
    if not bins or not metrics.get("num_samples"):
        return None
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    centers = [0.5 * (b["bin_low"] + b["bin_high"]) for b in bins]
    widths = [0.85 * (b["bin_high"] - b["bin_low"]) for b in bins]
    accs = [b["empirical_accuracy"] if b["count"] > 0 else 0.0 for b in bins]
    confs = [b["mean_confidence"] if b["count"] > 0 else 0.0 for b in bins]

    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=160)
    ax.plot([0.0, 1.0], [0.0, 1.0], "--", color="#555555", linewidth=1.2, label="Perfect calibration")
    ax.bar(centers, accs, width=widths, color="#3b78b5", alpha=0.82, edgecolor="#1c3d5e", label="Empirical accuracy")
    ax.plot(centers, confs, "o-", color="#d95f02", linewidth=1.4, markersize=4, label="Bin mean confidence")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(
        f"{source_label} Reliability\nECE={metrics['ece']:.4f} | Brier={metrics['brier_score']:.4f} (N={metrics['num_samples']})"
    )
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)
    return output_png


def render_accuracy_at_threshold_curve(
    metrics: Dict[str, Any],
    source_label: str,
    output_png: Path,
) -> Optional[Path]:
    """Plot empirical accuracy and retained sample coverage across confidence thresholds."""
    t_dict = metrics.get("accuracy_at_thresholds", {})
    if not t_dict or not metrics.get("num_samples"):
        return None
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    rows = [v for v in t_dict.values() if v.get("accuracy") is not None]
    if not rows:
        return None
    rows.sort(key=lambda r: r["threshold"])
    xs = [r["threshold"] for r in rows]
    ys_acc = [r["accuracy"] for r in rows]
    ys_cov = [r["coverage"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(5.4, 4.4), dpi=160)
    ax1.plot(xs, ys_acc, "s-", color="#1b9e77", linewidth=1.8, label="Accuracy >= tau")
    ax1.set_xlabel("Confidence Threshold (tau)")
    ax1.set_ylabel("Accuracy", color="#1b9e77")
    ax1.set_ylim(0.0, 1.03)
    ax1.grid(True, linestyle=":", alpha=0.45)

    ax2 = ax1.twinx()
    ax2.plot(xs, ys_cov, "^--", color="#7570b3", linewidth=1.5, label="Coverage >= tau")
    ax2.set_ylabel("Coverage Fraction", color="#7570b3")
    ax2.set_ylim(0.0, 1.03)

    fig.suptitle(f"{source_label}: Accuracy & Coverage vs. Threshold (AURC={metrics['aurc']:.4f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)
    return output_png
