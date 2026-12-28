"""Run End-to-End GraphSpaR3D journal ablations (E0-E4 and E5 leave-one-module-out suite)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import set_seed
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.pipeline.journal_end_to_end import (
    EndToEndJournalConfig,
    JournalGraphSpaR3DPipeline,
)
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.utils.checkpoint_paths import validate_all_checkpoints
from graphspar3d.utils.offline_env import configure_offline_mode

logger = logging.getLogger(__name__)

SUITE_E_CONFIGS: Dict[str, List[str]] = {
    "E0": ["configs/experiments/end_to_end/e0_original_graphspar3d.yaml"],
    "E1": ["configs/experiments/end_to_end/e1_improved_musep_only.yaml"],
    "E2": ["configs/experiments/end_to_end/e2_improved_musep_and_3dpsg.yaml"],
    "E3": ["configs/experiments/end_to_end/e3_musep_3dpsg_symgrap.yaml"],
    "E4": ["configs/experiments/end_to_end/e4_full_journal_system.yaml"],
    "E5": [
        "configs/experiments/end_to_end/e5a_leave_out_musep.yaml",
        "configs/experiments/end_to_end/e5b_leave_out_3dpsg.yaml",
        "configs/experiments/end_to_end/e5c_leave_out_symgrap.yaml",
        "configs/experiments/end_to_end/e5d_leave_out_explainability.yaml",
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run End-to-End GraphSpaR3D journal ablations (E0-E5)")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--suite", nargs="+", default=None, choices=sorted(SUITE_E_CONFIGS.keys()))
    parser.add_argument("--image", type=Path, default=None, help="Single RGB image path for single-sample inference")
    parser.add_argument("--question", type=str, default=None, help="Natural-language question for --image")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--max_questions", type=int, default=None)
    parser.add_argument("--program_mode", type=str, default="nl_parser", choices=("nl_parser", "benchmark_program"))
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.config is None and not args.suite:
        raise SystemExit("Provide either --config <yaml> or --suite E0 E1 E2 E3 E4 E5")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    offline = bool(base_cfg.get("offline", {}).get("enabled", True))
    configure_offline_mode(offline)
    if offline:
        validate_all_checkpoints(base_cfg)

    cfg_paths: List[Path] = []
    if args.config is not None:
        cfg_paths.append(args.config.resolve())
    if args.suite:
        for eid in args.suite:
            for rel in SUITE_E_CONFIGS[eid]:
                cfg_paths.append((PROJECT_ROOT / rel).resolve())

    for cfg_path in cfg_paths:
        exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        e2e_cfg = EndToEndJournalConfig.from_dict(exp_cfg, project_root=PROJECT_ROOT)
        set_seed(args.seed)
        pipeline = JournalGraphSpaR3DPipeline(e2e_cfg, base_cfg=base_cfg, device=args.device, project_root=PROJECT_ROOT)

        ab_out = args.output_root.resolve() / e2e_cfg.ablation_id
        ab_out.mkdir(parents=True, exist_ok=True)

        if args.image is not None:
            q_str = args.question or "How many objects are partially occluded?"
            res = pipeline.answer_question(args.image.resolve(), q_str, ab_out / "single_query")
            logger.info("[%s] Q: %s -> A: %s (conf=%s)", e2e_cfg.ablation_id, q_str, res["answer"], res["confidence"])
            continue

        adapter = build_dataset_adapter(args.dataset, {**base_cfg, **exp_cfg})
        samples = list(adapter.iter_inference_samples(args.split, max_images=args.max_images, max_questions=args.max_questions))
        scene_cache_root = ab_out / "scenes"
        predictions: List[Dict[str, Any]] = []
        t0 = time.perf_counter()

        for idx, sample in enumerate(samples, start=1):
            img_key = sample.image_id or sample.image_path.stem
            prog = None
            if args.program_mode == "benchmark_program":
                prog = adapter.load_eval_ground_truth(sample, allow_ground_truth=True).program

            res = pipeline.answer_question(
                sample.image_path,
                sample.question,
                ab_out / "questions" / str(sample.question_id),
                scene_cache_dir=scene_cache_root / img_key,
                gold_program=prog,
            )
            predictions.append({
                "question_id": sample.question_id,
                "image_id": img_key,
                "scene_id": sample.scene_id or img_key,
                "question": sample.question,
                "pred_answer": res["answer"],
                "best_candidate_answer": res["best_candidate_answer"],
                "abstained": res["abstained"],
                "confidence": res["confidence"],
                "faithfulness_metrics": res["explainable_evidence"]["faithfulness_metrics"],
                "runtime_s": res["runtime_s"],
            })
            if idx % 25 == 0 or idx == len(samples):
                logger.info("[%s %d/%d] Processed single-image VQA sample", e2e_cfg.ablation_id, idx, len(samples))

        (ab_out / "e2e_predictions.json").write_text(
            json.dumps(
                {
                    "ablation_id": e2e_cfg.ablation_id,
                    "dataset": args.dataset,
                    "split": args.split,
                    "program_mode": args.program_mode,
                    "total_runtime_s": round(time.perf_counter() - t0, 4),
                    "predictions": predictions,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
