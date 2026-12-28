"""Evaluate SymGrap C0-C4 predictions across overall/spatial/occlusion/multi-hop accuracy,
calibration (`ECE`, `Brier`), abstention selective accuracy/AURC, and reasoning consistency.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.datasets.scanqa_single_frame_adapter import SINGLE_FRAME_SCANQA_PROTOCOL
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.symgrap.journal.evaluation import evaluate_symgrap_predictions

logger = logging.getLogger(__name__)


def evaluate_symgrap_run_dir(
    run_dir: Path,
    dataset_name: str,
    split: str,
    base_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    pred_file = run_dir / "symgrap_predictions.json"
    if not pred_file.is_file():
        raise FileNotFoundError(f"Missing symgrap_predictions.json in {run_dir}")
    payload = json.loads(pred_file.read_text(encoding="utf-8"))

    adapter = build_dataset_adapter(dataset_name, base_cfg)
    gt_by_qid: Dict[str, Any] = {}
    for sample in adapter.iter_inference_samples(split):
        gt_rec = adapter.load_eval_ground_truth(sample, allow_ground_truth=True)
        gt_by_qid[str(sample.question_id)] = gt_rec

    eval_rows: List[Dict[str, Any]] = []
    for p in payload.get("predictions", []):
        qid = str(p["question_id"])
        gt = gt_by_qid.get(qid)
        if gt is None or gt.answer is None:
            continue
        eval_rows.append({
            **p,
            "gt_answer": gt.answer,
            "gt_answers_all": gt.answers_all or [gt.answer],
            "program": gt.program,
        })

    metrics = evaluate_symgrap_predictions(eval_rows)
    metrics["program_mode"] = payload.get("program_mode", "nl_parser")
    metrics["efficiency"] = {
        "total_runtime_s": payload.get("total_runtime_s"),
        "mean_question_runtime_ms": payload.get("mean_question_runtime_ms"),
        "ram_rss_mb": payload.get("ram_rss_mb"),
    }
    if dataset_name in ("scanqa", "scanqa_single_frame"):
        metrics["scanqa_protocol_declaration"] = {
            "protocol_id": SINGLE_FRAME_SCANQA_PROTOCOL,
            "comparable_to_full_3d_scanqa_benchmark": False,
        }
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SymGrap C0-C4 ablations")
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs LABEL=PATH, e.g. C0=out/C0 C4=out/C4")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    report: Dict[str, Any] = {}
    for spec in args.runs:
        if "=" not in spec:
            raise SystemExit(f"Expected LABEL=PATH, got {spec!r}")
        lbl, pstr = spec.split("=", 1)
        report[lbl] = evaluate_symgrap_run_dir(Path(pstr).resolve(), args.dataset, args.split, base_cfg)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved SymGrap evaluation -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
