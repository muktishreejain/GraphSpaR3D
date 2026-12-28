"""Run and evaluate component-level amodal segmentation architecture and occlusion-ratio ablations."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import set_seed
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.musep.amodal.base import ExternalAdapterNotReadyError
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.utils.checkpoint_paths import validate_all_checkpoints
from graphspar3d.utils.offline_env import configure_offline_mode
from tools.experiments.musep.evaluate_musep_a0_a1 import evaluate_musep_run_dir
from tools.experiments.musep.run_musep_a0_a1 import run_single_image_musep

logger = logging.getLogger(__name__)

DEFAULT_ABLATION_CONFIGS = (
    "a0_baseline.yaml",
    "a1_amodal_segmentation.yaml",
    "a1_arch_no_occluder_context.yaml",
    "a1_ratio_unclamped.yaml",
    "a1_ratio_probabilistic_expected.yaml",
    "a1_arch_cobl.yaml",
    "a1_arch_eureka_irais.yaml",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute amodal architecture & occlusion-ratio component ablations")
    parser.add_argument(
        "--config_dir",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiments" / "musep",
    )
    parser.add_argument("--configs", nargs="*", default=list(DEFAULT_ABLATION_CONFIGS))
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--skip_unavailable_external", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    offline = bool(base_cfg.get("offline", {}).get("enabled", True))
    configure_offline_mode(offline)
    if offline:
        validate_all_checkpoints(base_cfg)

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    comparison_table: Dict[str, Any] = {}
    for cfg_name in args.configs:
        cfg_path = args.config_dir / cfg_name
        if not cfg_path.is_file():
            logger.warning("Skipping missing config: %s", cfg_path)
            continue
        exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        ablation_id = str(exp_cfg.get("experiment", {}).get("ablation_id", cfg_path.stem))
        set_seed(args.seed)

        adapter = build_dataset_adapter(args.dataset, {**base_cfg, **exp_cfg})
        images = list(adapter.iter_inference_images(args.split, max_images=args.max_images))
        ablation_dir = output_root / ablation_id
        ablation_dir.mkdir(parents=True, exist_ok=True)

        try:
            for img_id, img_path in images:
                run_dir = ablation_dir / img_id
                if not (run_dir / "musep_run_manifest.json").is_file():
                    run_single_image_musep(img_path, run_dir, base_cfg, exp_cfg, device=args.device)
            metrics = evaluate_musep_run_dir(
                ablation_dir, exp_cfg, base_cfg, dataset_override=args.dataset, split_override=args.split
            )
            comparison_table[ablation_id] = metrics
        except ExternalAdapterNotReadyError as exc:
            if args.skip_unavailable_external:
                logger.warning("External backend unavailable for %s: %s", ablation_id, exc)
                comparison_table[ablation_id] = {"status": "skipped_external_unavailable", "reason": str(exc)}
            else:
                raise

    report_path = output_root / "amodal_component_ablations_report.json"
    report_path.write_text(json.dumps(comparison_table, indent=2), encoding="utf-8")
    logger.info("Wrote amodal component ablation report -> %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
