"""Aggregate and evaluate Dual Explainability D0-D4 faithfulness, counterfactual, and VLM metrics."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

_METRIC_KEYS = (
    "evidence_precision",
    "evidence_recall",
    "evidence_f1",
    "sufficiency",
    "comprehensiveness",
    "counterfactual_consistency",
    "symbolic_trace_agreement",
    "composite_faithfulness_score",
)


def summarize_explainability_dir(run_dir: Path) -> Dict[str, Any]:
    res_path = run_dir / "explainability_results.json"
    if not res_path.is_file():
        raise FileNotFoundError(f"Missing explainability_results.json in {run_dir}")
    data = json.loads(res_path.read_text(encoding="utf-8"))
    recs = data.get("records", [])
    if not recs:
        return {"evaluated_explanations": 0}

    means = {
        mk: round(float(np.mean([float(r["faithfulness_metrics"][mk]) for r in recs])), 4)
        for mk in _METRIC_KEYS
    }
    override_violations = sum(1 for r in recs if r.get("symbolic_answer_overridden"))
    hallucinated_total = sum(int(r["faithfulness_metrics"].get("hallucinated_edge_count", 0)) for r in recs)

    vlm_modes: Dict[str, Dict[str, float]] = {}
    vlm_rows = [r["vlm_comparison_summary"] for r in recs if r.get("vlm_comparison_summary")]
    if vlm_rows:
        for mode_name in ("original_graph_cot", "uncertainty_aware_graph_cot", "qwen_vl_refined", "independent_vlm_baseline"):
            valid_m = [vr[mode_name] for vr in vlm_rows if isinstance(vr.get(mode_name), dict)]
            if valid_m:
                vlm_modes[mode_name] = {
                    mk: round(float(np.mean([float(m[mk]) for m in valid_m])), 4)
                    for mk in _METRIC_KEYS
                }

    return {
        "evaluated_explanations": len(recs),
        "symbolic_answer_override_violations": override_violations,
        "faithfulness": means,
        "total_hallucinated_edges": hallucinated_total,
        "occlusion_counterfactuals": {
            "mean_interventions_per_question": round(
                float(np.mean([r.get("num_occlusion_interventions", 0) for r in recs])), 2
            ),
            "mean_causal_sensitivity": round(
                float(np.mean([r.get("occlusion_causal_sensitivity_mean", 0.0) for r in recs])), 4
            ),
        },
        "vlm_comparison_by_mode": vlm_modes,
        "efficiency": {
            "total_runtime_s": data.get("total_runtime_s"),
            "ram_rss_mb": data.get("ram_rss_mb"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Dual Explainability D0-D4 runs")
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs LABEL=PATH, e.g. D0=out/D0 D4=out/D4")
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    report = {}
    for spec in args.runs:
        if "=" not in spec:
            raise SystemExit(f"Expected LABEL=PATH, got {spec!r}")
        lbl, pstr = spec.split("=", 1)
        report[lbl] = summarize_explainability_dir(Path(pstr).resolve())

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved Dual Explainability evaluation -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
