"""Aggregate evaluation JSON reports across MuSeP (A0-A5, ZS0-ZS3, SEV0-SEV2),
3DPSG (B0-B5), SymGrap (C0-C4), Dual Explainability (D0-D4), and End-to-End (E0-E5)
into unified JSON, CSV, and Markdown comparison tables.

Strictly enforces protocol separation:
- Single-frame ScanQA (`graphspar3d_single_frame_scanqa`) results are never merged with
  standard full-3D RGB-D ScanQA reference numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.datasets.scanqa_single_frame_adapter import SINGLE_FRAME_SCANQA_PROTOCOL

logger = logging.getLogger(__name__)


def _load_optional_json(path: Path | None) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate GraphSpaR3D journal ablation & baseline reports")
    parser.add_argument("--musep_report", type=Path, default=None)
    parser.add_argument("--zeroshape_report", type=Path, default=None)
    parser.add_argument("--psg3d_report", type=Path, default=None)
    parser.add_argument("--symgrap_report", type=Path, default=None)
    parser.add_argument("--explainability_report", type=Path, default=None)
    parser.add_argument("--e2e_report", type=Path, default=None)
    parser.add_argument(
        "--external_scanqa_full3d_ref_json",
        type=Path,
        default=None,
        help="Optional external full-scene 3D ScanQA literature numbers (kept strictly separate from single-frame results)",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    consolidated: Dict[str, Any] = {
        "inference_protocol": "single_rgb_image_plus_nl_question",
        "single_image_suites": {
            "musep": _load_optional_json(args.musep_report),
            "zeroshape_comparison": _load_optional_json(args.zeroshape_report),
            "psg3d": _load_optional_json(args.psg3d_report),
            "symgrap": _load_optional_json(args.symgrap_report),
            "explainability": _load_optional_json(args.explainability_report),
            "end_to_end": _load_optional_json(args.e2e_report),
        },
        "external_non_single_image_references": {},
    }

    if args.external_scanqa_full3d_ref_json is not None and args.external_scanqa_full3d_ref_json.is_file():
        consolidated["external_non_single_image_references"]["standard_full_3d_scanqa"] = {
            "protocol_warning": (
                f"Standard ScanQA uses complete 3D RGB-D scans and is NOT comparable to "
                f"{SINGLE_FRAME_SCANQA_PROTOCOL} single-RGB-frame results."
            ),
            "comparable_to_single_frame_graphspar3d": False,
            "entries": _load_optional_json(args.external_scanqa_full3d_ref_json),
        }

    (out_dir / "consolidated_journal_results.json").write_text(
        json.dumps(consolidated, indent=2),
        encoding="utf-8",
    )

    csv_rows: List[Dict[str, Any]] = []
    e2e = consolidated["single_image_suites"]["end_to_end"]
    for label, entry in sorted(e2e.items()):
        if not isinstance(entry, dict):
            continue
        vqa = entry.get("vqa_and_calibration", {})
        faith = entry.get("explanation_faithfulness", {})
        csv_rows.append({
            "run_label": label,
            "dataset": entry.get("dataset"),
            "split": entry.get("split"),
            "protocol": SINGLE_FRAME_SCANQA_PROTOCOL if entry.get("dataset") in ("scanqa", "scanqa_single_frame") else "single_rgb_image",
            "overall_acc": vqa.get("overall_accuracy"),
            "spatial_acc": vqa.get("spatial_qa_accuracy"),
            "occlusion_acc": vqa.get("occlusion_qa_accuracy"),
            "multihop_acc": vqa.get("multihop_qa_accuracy"),
            "ece": vqa.get("calibration", {}).get("ece") if isinstance(vqa.get("calibration"), dict) else None,
            "selective_acc": vqa.get("abstention", {}).get("selective_accuracy") if isinstance(vqa.get("abstention"), dict) else None,
            "coverage": vqa.get("abstention", {}).get("coverage") if isinstance(vqa.get("abstention"), dict) else None,
            "composite_faithfulness": faith.get("composite_faithfulness_score"),
            "total_runtime_s": entry.get("total_runtime_s"),
        })

    if csv_rows:
        csv_path = out_dir / "end_to_end_summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    md_lines = [
        "# GraphSpaR3D Journal Extension — Aggregated Single-Image Evaluation Summary",
        "",
        "- **Inference Protocol:** `One RGB image + one natural-language question`",
        f"- **ScanQA Separation Rule:** `{SINGLE_FRAME_SCANQA_PROTOCOL}` results are strictly separated from full-3D RGB-D ScanQA.",
        "",
    ]
    if csv_rows:
        md_lines.append("| Run | Dataset | Protocol | Overall Acc | Spatial Acc | Occlusion Acc | Multi-Hop Acc | ECE | Composite Faithfulness |")
        md_lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in csv_rows:
            md_lines.append(
                f"| `{r['run_label']}` | `{r['dataset']}` | `{r['protocol']}` | {r['overall_acc']} | "
                f"{r['spatial_acc']} | {r['occlusion_acc']} | {r['multihop_acc']} | {r['ece']} | {r['composite_faithfulness']} |"
            )
    (out_dir / "end_to_end_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Aggregated journal evaluation reports -> %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
