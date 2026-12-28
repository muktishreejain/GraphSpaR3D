"""Run Dual Explainability D0-D4 ablations over 3DPSG scene graphs and SymGrap execution traces."""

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
from graphspar3d.explain.journal.dual_explainability_engine import (
    DualExplainabilityJournalEngine,
    JournalExplainabilityConfig,
)
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.symgrap.journal.reasoner import (
    JournalSymGrapConfig,
    JournalSymGrapReasoner,
)

logger = logging.getLogger(__name__)

SUITE_D_CONFIGS: Dict[str, str] = {
    "D0": "configs/experiments/explainability/d0_original_explainability.yaml",
    "D1": "configs/experiments/explainability/d1_occlusion_counterfactual.yaml",
    "D2": "configs/experiments/explainability/d2_uncertainty_graph_cot.yaml",
    "D3": "configs/experiments/explainability/d3_vlm_explanation_comparison.yaml",
    "D4": "configs/experiments/explainability/d4_full_explainability.yaml",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Dual Explainability D0-D4 ablations")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--suite", nargs="+", default=None, choices=sorted(SUITE_D_CONFIGS.keys()))
    parser.add_argument("--scene_graphs_dir", type=Path, required=True)
    parser.add_argument("--symgrap_dir", type=Path, default=None, help="Optional precomputed SymGrap run dir")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--max_questions", type=int, default=200)
    parser.add_argument("--program_mode", type=str, default="nl_parser", choices=("nl_parser", "benchmark_program"))
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.config is None and not args.suite:
        raise SystemExit("Provide either --config <yaml> or --suite D0 D1 D2 D3 D4")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    adapter = build_dataset_adapter(args.dataset, base_cfg)
    samples = list(adapter.iter_inference_samples(args.split, max_images=args.max_images, max_questions=args.max_questions))

    cfg_paths: List[Path] = []
    if args.config is not None:
        cfg_paths.append(args.config.resolve())
    if args.suite:
        for did in args.suite:
            cfg_paths.append((PROJECT_ROOT / SUITE_D_CONFIGS[did]).resolve())

    proc = psutil.Process()
    sg_cache: Dict[str, Dict[str, Any]] = {}
    default_sym_cfg = JournalSymGrapConfig(
        ablation_id="C4",
        confidence_weighted=True,
        probabilistic_traversal=True,
        occlusion_aware_ops=True,
    )

    for cfg_path in cfg_paths:
        exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        ex_cfg = JournalExplainabilityConfig.from_dict(exp_cfg)
        set_seed(args.seed)
        engine = DualExplainabilityJournalEngine(ex_cfg)

        ab_out = (args.output_root.resolve() / ex_cfg.ablation_id) if args.suite else args.output_root.resolve()
        ab_out.mkdir(parents=True, exist_ok=True)
        bundles: List[Dict[str, Any]] = []
        t0 = time.perf_counter()

        for sample in samples:
            img_key = sample.image_id or sample.image_path.stem
            if img_key not in sg_cache:
                sdir = args.scene_graphs_dir.resolve() / img_key / "05_scene_graph"
                jp = sdir / "scene_graph_journal_v1_1.json"
                vp = sdir / "scene_graph.json"
                tp = jp if jp.is_file() else vp
                if not tp.is_file():
                    continue
                sg_cache[img_key] = json.loads(tp.read_text(encoding="utf-8"))

            prog = None
            if args.program_mode == "benchmark_program":
                prog = adapter.load_eval_ground_truth(sample, allow_ground_truth=True).program

            ans_dict = trace_dict = None
            if args.symgrap_dir is not None:
                q_pre = args.symgrap_dir.resolve() / "per_question" / str(sample.question_id)
                if (q_pre / "answer.json").is_file() and (q_pre / "reasoning_trace.json").is_file():
                    ans_dict = json.loads((q_pre / "answer.json").read_text(encoding="utf-8"))
                    trace_dict = json.loads((q_pre / "reasoning_trace.json").read_text(encoding="utf-8"))
            if ans_dict is None or trace_dict is None:
                ans_dict, trace_dict = JournalSymGrapReasoner(sg_cache[img_key], default_sym_cfg).reason(
                    sample.question, gold_program=prog
                )

            q_out = ab_out / "per_question" / str(sample.question_id)
            bundle = engine.explain(
                sample.question,
                sg_cache[img_key],
                ans_dict,
                trace_dict,
                image_path=sample.image_path,
                gold_program=prog,
                output_dir=q_out,
            )
            bundles.append({
                "question_id": sample.question_id,
                "image_id": img_key,
                "symbolic_answer": bundle["symbolic_answer"],
                "final_answer": bundle["final_answer"],
                "symbolic_answer_overridden": bundle["symbolic_answer_overridden"],
                "faithfulness_metrics": bundle["faithfulness_metrics"],
                "num_occlusion_interventions": bundle["counterfactual_report"].get("num_occlusion_interventions", 0),
                "occlusion_causal_sensitivity_mean": bundle["counterfactual_report"].get("occlusion_causal_sensitivity_mean", 0.0),
                "vlm_comparison_summary": (
                    {
                        k: v.get("faithfulness") or v.get("faithfulness_against_symbolic_trace")
                        for k, v in bundle["vlm_comparison"]["explanations"].items()
                    }
                    if bundle.get("vlm_comparison")
                    else None
                ),
            })

        dt = round(time.perf_counter() - t0, 4)
        (ab_out / "explainability_results.json").write_text(
            json.dumps(
                {
                    "ablation_id": ex_cfg.ablation_id,
                    "dataset": args.dataset,
                    "split": args.split,
                    "num_explained": len(bundles),
                    "total_runtime_s": dt,
                    "ram_rss_mb": round(proc.memory_info().rss / (1024**2), 2),
                    "records": bundles,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info("[%s] Generated explanations for %d questions (%.2fs)", ex_cfg.ablation_id, len(bundles), dt)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
