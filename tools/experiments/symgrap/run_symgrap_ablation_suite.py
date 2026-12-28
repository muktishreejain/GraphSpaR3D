"""Run SymGrap C0-C4 probabilistic symbolic reasoning ablations over predicted 3DPSG scene graphs."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import psutil
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import set_seed
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.symgrap.journal.reasoner import (
    JournalSymGrapConfig,
    JournalSymGrapReasoner,
)

logger = logging.getLogger(__name__)

SUITE_C_CONFIGS: Dict[str, str] = {
    "C0": "configs/experiments/symgrap/c0_original_deterministic.yaml",
    "C1": "configs/experiments/symgrap/c1_confidence_weighted.yaml",
    "C2": "configs/experiments/symgrap/c2_probabilistic_traversal.yaml",
    "C3": "configs/experiments/symgrap/c3_multiple_graph_hypotheses.yaml",
    "C4": "configs/experiments/symgrap/c4_full_symgrap.yaml",
    "C4_comp_occlusion_ops": "configs/experiments/symgrap/c4_comp_occlusion_ops_only.yaml",
    "C4_comp_no_abstention": "configs/experiments/symgrap/c4_comp_no_abstention.yaml",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SymGrap C0-C4 ablations over predicted 3DPSG scene graphs")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--suite", nargs="+", default=None, choices=sorted(SUITE_C_CONFIGS.keys()))
    parser.add_argument("--scene_graphs_dir", type=Path, required=True, help="Root of per-image 3DPSG run folders")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--max_questions", type=int, default=None)
    parser.add_argument(
        "--program_mode",
        type=str,
        default="nl_parser",
        choices=("nl_parser", "benchmark_program"),
        help="`nl_parser` uses strictly NL question text; `benchmark_program` runs IEP/NS-VQA oracle-program protocol.",
    )
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.config is None and not args.suite:
        raise SystemExit("Provide either --config <yaml> or --suite C0 C1 C2 C3 C4")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    adapter = build_dataset_adapter(args.dataset, base_cfg)

    samples = list(
        adapter.iter_inference_samples(
            args.split,
            max_images=args.max_images,
            max_questions=args.max_questions,
        )
    )

    cfg_paths: List[Path] = []
    if args.config is not None:
        cfg_paths.append(args.config.resolve())
    if args.suite:
        for cid in args.suite:
            cfg_paths.append((PROJECT_ROOT / SUITE_C_CONFIGS[cid]).resolve())

    proc = psutil.Process()
    sg_cache: Dict[str, Dict[str, Any]] = {}

    for cfg_path in cfg_paths:
        exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        sg_cfg = JournalSymGrapConfig.from_dict(exp_cfg)
        set_seed(args.seed)

        ab_out = (args.output_root.resolve() / sg_cfg.ablation_id) if args.suite else args.output_root.resolve()
        ab_out.mkdir(parents=True, exist_ok=True)

        predictions: List[Dict[str, Any]] = []
        t0 = time.perf_counter()

        for sample in samples:
            img_key = sample.image_id or sample.image_path.stem
            if img_key not in sg_cache:
                idir = args.scene_graphs_dir.resolve() / img_key / "05_scene_graph"
                j_p = idir / "scene_graph_journal_v1_1.json"
                v1_p = idir / "scene_graph.json"
                target_p = j_p if j_p.is_file() else v1_p
                if not target_p.is_file():
                    continue
                sg_cache[img_key] = json.loads(target_p.read_text(encoding="utf-8"))

            prog = None
            if args.program_mode == "benchmark_program":
                gt_rec = adapter.load_eval_ground_truth(sample, allow_ground_truth=True)
                prog = gt_rec.program

            reasoner = JournalSymGrapReasoner(sg_cache[img_key], sg_cfg)
            q_t0 = time.perf_counter()
            ans_dict, trace_dict = reasoner.reason(sample.question, gold_program=prog)
            q_dt = round(time.perf_counter() - q_t0, 5)

            q_dir = ab_out / "per_question" / f"{sample.question_id}"
            q_dir.mkdir(parents=True, exist_ok=True)
            (q_dir / "answer.json").write_text(json.dumps(ans_dict, indent=2), encoding="utf-8")
            (q_dir / "reasoning_trace.json").write_text(json.dumps(trace_dict, indent=2), encoding="utf-8")

            predictions.append({
                "sample_id": sample.sample_id,
                "question_id": sample.question_id,
                "image_id": img_key,
                "scene_id": sample.scene_id or img_key,
                "question": sample.question,
                "program_mode": args.program_mode,
                "pred_answer": ans_dict["answer"],
                "best_candidate_answer": ans_dict.get("best_candidate_answer", ans_dict["answer"]),
                "abstained": ans_dict.get("abstained", False),
                "abstention_reason": ans_dict.get("abstention_reason"),
                "confidence": ans_dict.get("confidence", 0.5),
                "epistemic_uncertainty": ans_dict.get("epistemic_uncertainty", 0.5),
                "num_graph_hypotheses": ans_dict.get("num_graph_hypotheses", 1),
                "runtime_s": q_dt,
            })

        total_dt = round(time.perf_counter() - t0, 4)
        summary = {
            "ablation_id": sg_cfg.ablation_id,
            "dataset": args.dataset,
            "split": args.split,
            "program_mode": args.program_mode,
            "num_predictions": len(predictions),
            "total_runtime_s": total_dt,
            "mean_question_runtime_ms": round(1000.0 * total_dt / max(len(predictions), 1), 3),
            "ram_rss_mb": round(proc.memory_info().rss / (1024**2), 2),
            "predictions": predictions,
        }
        (ab_out / "symgrap_predictions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("[%s] Completed %d questions in %.2fs", sg_cfg.ablation_id, len(predictions), total_dt)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
