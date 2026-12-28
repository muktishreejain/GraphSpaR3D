"""Dataset preprocessing, split-disjointness audit, ScanQA single-RGB-frame manifest builder,
and synthetic CLEVR visible/amodal supervision cache generator.

Modality & Non-Leakage Guarantees:
- Verifies zero image/scene overlap across train/val/test splits (`verify_split_disjointness`).
- For ScanQA, selects 1 RGB frame per question using an answer-free reproducible strategy
  (`sharpness_entropy_keyframe`, `middle_frame`, or `uniform_hash`) and audits 2D target observability
  separately under `allow_ground_truth=True`, marking results with `SINGLE_FRAME_SCANQA_PROTOCOL`.
- Never injects ground-truth masks, depth, or scene JSON into `SingleImageVQASample` inference inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import set_seed
from graphspar3d.datasets.base import verify_split_disjointness
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.datasets.scanqa_single_frame_adapter import SINGLE_FRAME_SCANQA_PROTOCOL
from graphspar3d.pipeline_io.config import load_merged_config

logger = logging.getLogger(__name__)


def _audit_single_dataset(
    dataset_name: str,
    cfg: Dict[str, Any],
    splits: List[str],
    *,
    max_images: int | None,
    export_scanqa_manifest: Path | None,
    cache_amodal_dir: Path | None,
) -> Dict[str, Any]:
    adapter = build_dataset_adapter(dataset_name, cfg)
    caps = adapter.capabilities
    split_image_ids: Dict[str, List[str]] = {}
    split_summaries: Dict[str, Any] = {}

    for sp in splits:
        try:
            imgs = list(adapter.iter_inference_images(sp, max_images=max_images))
        except FileNotFoundError as exc:
            split_summaries[sp] = {"available": False, "reason": str(exc)}
            continue

        split_image_ids[sp] = [img_id for img_id, _ in imgs]
        n_vqa = 0
        if caps.supports_vqa:
            samples = list(adapter.iter_inference_samples(sp, max_images=max_images))
            n_vqa = len(samples)

            if adapter.family.value == "scanqa_single_frame" and export_scanqa_manifest is not None:
                manifest_rows: List[Dict[str, Any]] = []
                n_observable = 0
                n_audited = 0
                for s in samples:
                    gt = adapter.load_eval_ground_truth(s, allow_ground_truth=True)
                    obs = gt.extra_eval_metadata.get("target_observable_in_selected_frame")
                    if obs is not None:
                        n_audited += 1
                        if obs:
                            n_observable += 1
                    manifest_rows.append({
                        "question_id": s.question_id,
                        "scene_id": s.scene_id,
                        "selected_frame_id": s.image_id,
                        "selected_rgb_path": str(s.image_path),
                        "frame_selection_audit": s.protocol_metadata.get("frame_selection"),
                        "eval_only_target_observable": obs,
                    })
                out_m = export_scanqa_manifest.resolve() / f"scanqa_single_frame_{sp}_manifest.json"
                out_m.parent.mkdir(parents=True, exist_ok=True)
                out_m.write_text(
                    json.dumps(
                        {
                            "protocol_id": SINGLE_FRAME_SCANQA_PROTOCOL,
                            "comparable_to_full_3d_scanqa_benchmark": False,
                            "split": sp,
                            "num_questions": len(manifest_rows),
                            "observability_audited_questions": n_audited,
                            "observable_target_questions": n_observable,
                            "observable_coverage_rate": round(n_observable / max(n_audited, 1), 4) if n_audited else None,
                            "entries": manifest_rows,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        cached_count = 0
        if cache_amodal_dir is not None and caps.supports_amodal_masks_gt:
            sp_cache = cache_amodal_dir.resolve() / adapter.family.value / sp
            sp_cache.mkdir(parents=True, exist_ok=True)
            for img_id, _ in imgs:
                gt_am = adapter.load_image_amodal_gt(img_id, sp, allow_ground_truth=True)
                if gt_am is None:
                    continue
                img_out = sp_cache / img_id
                img_out.mkdir(parents=True, exist_ok=True)
                obj_meta: List[Dict[str, Any]] = []
                for idx, obj in enumerate(gt_am.objects):
                    if obj.visible_mask is not None:
                        Image.fromarray(obj.visible_mask.astype(np.uint8) * 255).save(img_out / f"obj_{idx:02d}_vis.png")
                    if obj.amodal_mask is not None:
                        Image.fromarray(obj.amodal_mask.astype(np.uint8) * 255).save(img_out / f"obj_{idx:02d}_amo.png")
                    obj_meta.append({
                        "object_index": idx,
                        "occlusion_ratio_gt": obj.occlusion_ratio_gt,
                        "attributes": obj.attributes,
                    })
                (img_out / "amodal_gt_summary.json").write_text(json.dumps(obj_meta, indent=2), encoding="utf-8")
                cached_count += 1

        split_summaries[sp] = {
            "available": True,
            "num_images": len(imgs),
            "num_vqa_questions": n_vqa if caps.supports_vqa else None,
            "cached_amodal_gt_images": cached_count if cache_amodal_dir is not None else None,
        }

    disjoint_ok = True
    disjoint_error = None
    if len(split_image_ids) >= 2:
        try:
            verify_split_disjointness(split_image_ids)
        except ValueError as exc:
            disjoint_ok = False
            disjoint_error = str(exc)

    return {
        "dataset": adapter.family.value,
        "capabilities": {
            "supports_vqa": caps.supports_vqa,
            "supports_visible_masks_gt": caps.supports_visible_masks_gt,
            "supports_amodal_masks_gt": caps.supports_amodal_masks_gt,
            "supports_occlusion_ratio_gt": caps.supports_occlusion_ratio_gt,
            "supports_3d_geometry_gt": caps.supports_3d_geometry_gt,
            "supports_object_parts_gt": caps.supports_object_parts_gt,
            "supports_3d_pose_gt": caps.supports_3d_pose_gt,
            "supports_symbolic_programs_gt": caps.supports_symbolic_programs_gt,
            "is_single_frame_adaptation": caps.is_single_frame_adaptation,
        },
        "split_disjointness_verified": disjoint_ok,
        "split_disjointness_error": disjoint_error,
        "splits": split_summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess and audit GraphSpaR3D journal datasets")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name (e.g. clevr, super_clevr_3d, scanqa_single_frame, kins, cocoa, d2sa)")
    parser.add_argument("--dataset_config", type=Path, default=None, help="Path to configs/experiments/datasets/<name>.yaml")
    parser.add_argument("--splits", nargs="+", default=None, help="Override splits to audit")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--export_scanqa_keyframe_manifest", type=Path, default=None, help="Output dir for single-frame ScanQA manifest")
    parser.add_argument("--cache_synthetic_amodal_gt", type=Path, default=None, help="Optional dir to cache training/eval amodal GT PNGs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    if args.dataset is None and args.dataset_config is None:
        raise SystemExit("Provide either --dataset <name> or --dataset_config <yaml>")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    set_seed(args.seed)
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    ds_yaml: Dict[str, Any] = {}
    if args.dataset_config is not None:
        ds_yaml = yaml.safe_load(args.dataset_config.resolve().read_text(encoding="utf-8")) or {}

    merged = {**base_cfg, **ds_yaml}
    ds_name = args.dataset or str(ds_yaml.get("dataset_adapter", {}).get("name", "clevr"))
    splits = args.splits or list(ds_yaml.get("dataset_adapter", {}).get("splits", ["val"]))

    report = _audit_single_dataset(
        ds_name,
        merged,
        splits,
        max_images=args.max_images,
        export_scanqa_manifest=args.export_scanqa_keyframe_manifest,
        cache_amodal_dir=args.cache_synthetic_amodal_gt,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved dataset preparation & audit report -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
