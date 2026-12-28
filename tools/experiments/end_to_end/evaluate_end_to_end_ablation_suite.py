"""Evaluate End-to-End GraphSpaR3D journal ablations (E0-E5) across VQA accuracy, calibration,
abstention, and explanation faithfulness under single-image protocol.
"""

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

from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.datasets.scanqa_single_frame_adapter import SINGLE_FRAME_SCANQA_PROTOCOL
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.symgrap.journal.evaluation import evaluate_symgrap_predictions

logger = logging.getLogger(__name__)


def evaluate_e2e_dir(
    run_dir: Path,
    dataset_name: str,
    split: str,
    base_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    pfile = run_dir / "e2e_predictions.json"
    if not pfile.is_file():
        raise FileNotFoundError(f"Missing e2e_predictions.json in {run_dir}")
    data = json.loads(pfile.read_text(encoding="utf-8"))

    adapter = build_dataset_adapter(dataset_name, base_cfg)
    gt_by_qid = {
        str(s.question_id): adapter.load_eval_ground_truth(s, allow_ground_truth=True)
        for s in adapter.iter_inference_samples(split)
    }

    rows: List[Dict[str, Any]] = []
    faith_rows: List[Dict[str, Any]] = []
    for p in data.get("predictions", []):
        gt = gt_by_qid.get(str(p["question_id"]))
        if gt is None or gt.answer is None:
            continue
        rows.append({**p, "gt_answer": gt.answer, "gt_answers_all": gt.answers_all or [gt.answer], "program": gt.program})
        if isinstance(p.get("faithfulness_metrics"), dict):
            faith_rows.append(p["faithfulness_metrics"])

    vqa_metrics = evaluate_symgrap_predictions(rows)
    faith_summary = {}
    if faith_rows:
        for k in ("evidence_precision", "evidence_recall", "sufficiency", "comprehensiveness", "counterfactual_consistency", "symbolic_trace_agreement", "composite_faithfulness_score"):
            faith_summary[k] = round(float(np.mean([float(fr[k]) for fr in faith_rows])), 4)

    out: Dict[str, Any] = {
        "ablation_id": data.get("ablation_id"),
        "dataset": dataset_name,
        "split": split,
        "program_mode": data.get("program_mode"),
        "vqa_and_calibration": vqa_metrics,
        "explanation_faithfulness": faith_summary,
        "total_runtime_s": data.get("total_runtime_s"),
    }
    if dataset_name in ("scanqa", "scanqa_single_frame"):
        out["scanqa_protocol_declaration"] = {
            "protocol_id": SINGLE_FRAME_SCANQA_PROTOCOL,
            "comparable_to_full_3d_scanqa_benchmark": False,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate End-to-End E0-E5 runs")
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs LABEL=PATH, e.g. E0=out/E0 E4=out/E4")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    report = {}
    for spec in args.runs:
        if "=" not in spec:
            raise SystemExit(f"Expected LABEL=PATH, got {spec!r}")
        lbl, pstr = spec.split("=", 1)
        report[lbl] = evaluate_e2e_dir(Path(pstr).resolve(), args.dataset, args.split, base_cfg)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved End-to-End evaluation -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
