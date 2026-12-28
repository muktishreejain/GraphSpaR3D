"""Run MuSeP A0 (SAM 2.1 + VGGT baseline) or A1 (+ amodal segmentation) single-image perception.

Strict single-image inference constraint:
- Consumes ONLY one RGB image at a time (`--image` or `dataset_adapter.iter_inference_images()`).
- Never accesses ground-truth scene JSON, ground-truth masks, depth maps, or multi-view scans.
- Leaves baseline `Stage01Masks`, `Stage02Attributes`, `Stage03VGGT`, and `Stage04MaskProjection`
  untouched, writing versioned `01_masks/amodal_masks.json` alongside `01_masks/masks.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import set_seed
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.musep.amodal.identity_tracker import (
    ObjectIdentityLineage,
    remap_amodal_artifacts_on_renumber,
    validate_amodal_identity_consistency,
)
from graphspar3d.musep.amodal.stage01_amodal import AmodalStageConfig, Stage01AmodalMasks
from graphspar3d.musep.perception.apply import apply_perception_refinement
from graphspar3d.musep.perception.background_filter import (
    BackgroundFilterConfig,
    reject_background_fragments,
)
from graphspar3d.musep.perception.dedup import deduplicate_objects
from graphspar3d.musep.perception.phantom_filter import (
    PhantomFilterConfig,
    reject_harmful_phantoms,
)
from graphspar3d.pipeline_io.config import load_merged_config, load_perception_config
from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.psg3d.graph.node_identity import renumber_pipeline_objects
from graphspar3d.psg3d.uncertainty.pipeline.stage01_masks import Stage01Masks
from graphspar3d.psg3d.uncertainty.pipeline.stage02_attributes import Stage02Attributes
from graphspar3d.psg3d.uncertainty.pipeline.stage03_vggt import Stage03VGGT
from graphspar3d.psg3d.uncertainty.pipeline.stage04_mask_projection import Stage04MaskProjection
from graphspar3d.utils.checkpoint_paths import (
    resolve_color_classifier,
    resolve_dinov2_dir,
    resolve_material_classifier,
    resolve_sam2_checkpoint,
    resolve_shape_classifier,
    resolve_vggt_cache,
    validate_all_checkpoints,
)
from graphspar3d.utils.memory_report import MemoryTracker
from graphspar3d.utils.object_registry import build_object_registry
from graphspar3d.utils.offline_env import configure_offline_mode
from graphspar3d.utils.runtime_profile import RuntimeProfiler
from graphspar3d.utils.spatial_relations import load_masks_for_objects

logger = logging.getLogger(__name__)


def _build_stage01_visible(base_cfg: Dict[str, Any], device: str) -> Stage01Masks:
    sam_cfg = base_cfg.get("sam2", {})
    s01_cfg = base_cfg.get("stage01_masks", {})
    depth_split_cfg = base_cfg.get("depth_split", {})
    small_obj_cfg = base_cfg.get("small_object", {})
    under_det_cfg = base_cfg.get("under_detection_recovery", {})

    _depth_keys = (
        "depth_split_min_gap",
        "depth_split_min_gap_abs",
        "min_fragment_area",
        "min_fragment_area_frac",
        "compactness_min",
        "merge_overlap_min",
        "sibling_overlap_merge_min",
    )
    _small_keys = (
        "second_pass_enabled",
        "small_object_area_floor",
        "second_pass_iou_max",
        "second_pass_containment_max",
        "second_pass_chromatic_min",
        "shadow_preserve_compactness_min",
        "multiscale_enabled",
        "multiscale_scale",
        "multiscale_grid",
        "multiscale_sparse_ratio",
        "cc_proposals_enabled",
        "cc_min_saturation",
        "cc_min_area_frac",
        "coverage_recovery_enabled",
        "coverage_min_ratio",
        "coverage_recovery_iou_max",
    )
    _under_keys = (
        "depth_variance_pass_enabled",
        "depth_std_grid",
        "depth_std_thresh",
        "depth_gap_coverage_max",
        "depth_gap_recovery_iou_max",
        "occlusion_proxy_pass_enabled",
        "occlusion_proxy_iou_min",
        "occlusion_proxy_iou_max",
    )
    _reserved = {
        "points_per_side",
        "vggt_before_attributes",
        "multiscale_enabled",
        "multiscale_scale",
        "multiscale_grid",
        "multiscale_sparse_ratio",
        "cc_proposals_enabled",
        "cc_min_saturation",
        "cc_min_area_frac",
        "coverage_recovery_enabled",
        "coverage_min_ratio",
        "coverage_recovery_iou_max",
    }
    kwargs: Dict[str, Any] = {k: v for k, v in s01_cfg.items() if k not in _reserved}
    kwargs.update({k: depth_split_cfg[k] for k in _depth_keys if k in depth_split_cfg})
    kwargs.update({k: small_obj_cfg[k] for k in _small_keys if k in small_obj_cfg})
    kwargs.update({k: under_det_cfg[k] for k in _under_keys if k in under_det_cfg})
    if "min_mask_area" in small_obj_cfg:
        kwargs["min_mask_area"] = small_obj_cfg["min_mask_area"]

    return Stage01Masks(
        checkpoint=str(resolve_sam2_checkpoint(base_cfg)),
        model_cfg=sam_cfg.get("model_cfg", "configs/sam2.1/sam2.1_hiera_s.yaml"),
        points_per_side=int(s01_cfg.get("points_per_side", 32)),
        device=device,
        **kwargs,
    )


def _sync_amodal_json_after_filtering(
    amodal_json_path: Path,
    kept_ids_or_map: Dict[str, str],
    surviving_ids_before_map: set,
) -> None:
    """Keep `amodal_masks.json` object IDs synchronized with post-filter / renumbered node IDs."""
    if not amodal_json_path.is_file():
        return
    payload = json.loads(amodal_json_path.read_text(encoding="utf-8"))
    new_objs: List[dict] = []
    for obj in payload.get("objects", []):
        old_id = obj.get("id", "")
        if old_id not in surviving_ids_before_map:
            continue
        new_id = kept_ids_or_map.get(old_id, old_id)
        updated = dict(obj)
        updated["id"] = new_id
        new_objs.append(updated)
    new_objs.sort(key=lambda x: x["id"])
    payload["objects"] = new_objs
    payload["num_masks"] = len(new_objs)
    amodal_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_single_image_musep(
    image_path: Path,
    run_dir: Path,
    base_cfg: Dict[str, Any],
    exp_cfg: Dict[str, Any],
    *,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Execute MuSeP A0 or A1 on one RGB image and save versioned artifacts to `run_dir`."""
    runner_cfg = exp_cfg.get("musep_runner", {})
    skip_viz = bool(runner_cfg.get("skip_visualizations", True))
    run_vggt = bool(runner_cfg.get("run_vggt_and_depth_split", True))
    run_attrs = bool(runner_cfg.get("run_attributes_and_lifting", True))
    run_filters = bool(runner_cfg.get("run_post_perception_filters", True))

    amodal_cfg = AmodalStageConfig.from_dict(exp_cfg)
    out = OutputManager(run_dir)
    mem = MemoryTracker()
    prof = RuntimeProfiler()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    prof.start("musep_total")

    stage01_vis = _build_stage01_visible(base_cfg, device=device)
    stage01_amodal = Stage01AmodalMasks(stage01_vis, amodal_cfg, device=device)

    point_map: Optional[np.ndarray] = None
    vggt_cfg = base_cfg.get("vggt", {})
    s01_cfg = base_cfg.get("stage01_masks", {})

    # 1. SAM 2.1 visible discovery
    visible_masks = stage01_amodal.run_visible_discovery(
        image_path,
        out,
        point_map=None,
        enable_depth_split=False,
        memory_tracker=mem,
        skip_visualization=skip_viz,
        runtime_profiler=prof,
    )

    # 2. Early VGGT + depth-cluster mask refinement (identical to baseline pipeline)
    if run_vggt:
        point_map = Stage03VGGT(
            hf_model_id=vggt_cfg.get("hf_model_id", "facebook/VGGT-1B"),
            local_cache=str(resolve_vggt_cache(base_cfg)),
            dtype=vggt_cfg.get("dtype", "float16"),
            device=device,
        ).run(
            image_path,
            out.geometry_dir,
            memory_tracker=mem,
            skip_visualization=skip_viz,
            runtime_profiler=prof,
        )
        if bool(s01_cfg.get("split_enable_depth", True)):
            visible_masks = stage01_vis.refine_with_pointmap(
                visible_masks,
                image_path,
                point_map,
                out,
                skip_visualization=skip_viz,
                runtime_profiler=prof,
            )

    # 3. Amodal segmentation completion (no-op baseline tag for A0; configured backend for A1)
    t_am0 = time.perf_counter()
    amodal_payload = stage01_amodal.complete_amodal_from_visible(
        image_path,
        visible_masks,
        out,
        memory_tracker=mem,
        skip_visualization=skip_viz,
        runtime_profiler=prof,
    )
    amodal_time_s = round(time.perf_counter() - t_am0, 4)

    # 4. Optional Stage 02 Attributes + Stage 04 3D Lifting + Post-filters (keeping observed crops pure)
    num_final_objects = len(visible_masks)
    if run_attrs and run_vggt:
        attr_cfg = base_cfg.get("attributes", {})
        Stage02Attributes(
            dinov2_path=str(resolve_dinov2_dir(base_cfg)),
            shape_checkpoint=resolve_shape_classifier(base_cfg),
            color_checkpoint=resolve_color_classifier(base_cfg),
            material_checkpoint=resolve_material_classifier(base_cfg),
            device=device,
            small_bbox_ratio=float(attr_cfg.get("small_bbox_ratio", 0.65)),
            debug_dir=out.attributes_dir,
            use_crop_hygiene=bool(attr_cfg.get("use_crop_hygiene", True)),
            crop_mode=str(attr_cfg.get("crop_mode", "scene_bbox")),
            color_reliable_threshold=float(attr_cfg.get("color_reliable_threshold", 0.55)),
            material_reliable_threshold=float(attr_cfg.get("material_reliable_threshold", 0.55)),
            predict_material=bool(attr_cfg.get("predict_material", False)),
        ).run(
            out=out,
            image_path=image_path,
            memory_tracker=mem,
            skip_visualization=skip_viz,
            runtime_profiler=prof,
        )

        objects_3d = Stage04MaskProjection(
            min_points_threshold=base_cfg.get("stage04_mask_projection", {}).get("min_points_threshold", 50),
            fallback_to_2d=base_cfg.get("stage04_mask_projection", {}).get("fallback_to_2d", True),
        ).run(
            masks_json_path=out.masks_json,
            npz_path=out.point_map_npz,
            output_dir=out.geometry_dir,
            image_path=image_path,
            attributes_json_path=out.attributes_json,
        )

        attr_payload = out.read_json(out.attributes_json)
        masks_payload = out.read_json(out.masks_json)
        masks_list = masks_payload["masks"]
        masks_by_id = {m["id"]: m for m in masks_list}
        img_h, img_w = masks_payload["image_size"]
        objects_3d_dict = {oid: o.to_dict() for oid, o in objects_3d.items()}

        perc_cfg = load_perception_config(base_cfg)
        if perc_cfg.any_enabled() and point_map is not None:
            refined, _ = apply_perception_refinement(
                attr_payload["objects"],
                objects_3d_dict,
                masks_by_id,
                point_map,
                (img_h, img_w),
                out.masks_dir,
                {**perc_cfg.__dict__, "size_estimation": base_cfg.get("size_estimation", {})},
            )
            attr_payload["objects"] = refined
            out.write_json(attr_payload, out.attributes_json)
        else:
            refined = attr_payload["objects"]

        lift_data = out.read_json(out.objects_3d_json)
        for oid, od in lift_data["objects"].items():
            match = next((a for a in refined if a["id"] == oid), None)
            if match:
                od["label"] = match["object_name"]
        out.write_json(lift_data, out.objects_3d_json)

        if run_filters:
            lineage = ObjectIdentityLineage.from_stage01_ids([m["id"] for m in masks_list])
            object_masks = load_masks_for_objects(masks_list, out.masks_dir, (img_h, img_w))
            bg_cfg = base_cfg.get("background_filter", {})
            objects_3d_dict, refined, bg_rep = reject_background_fragments(
                lift_data["objects"],
                refined,
                masks_by_id,
                object_masks,
                image_size=(img_h, img_w),
                cfg=BackgroundFilterConfig(enabled=bool(bg_cfg.get("enabled", True))),
            )
            bg_removed = set(bg_rep.get("removed_ids", []))
            masks_list = [m for m in masks_list if m["id"] not in bg_removed]
            object_masks = {k: v for k, v in object_masks.items() if k in objects_3d_dict}
            masks_by_id = {m["id"]: m for m in masks_list}

            pf_cfg = base_cfg.get("phantom_filter", {})
            objects_3d_dict, refined, pf_rep = reject_harmful_phantoms(
                objects_3d_dict,
                refined,
                masks_by_id,
                object_masks,
                image_size=(img_h, img_w),
                cfg=PhantomFilterConfig(enabled=bool(pf_cfg.get("enabled", True))),
            )
            pf_removed = set(pf_rep.get("removed_ids", []))
            masks_list = [m for m in masks_list if m["id"] not in pf_removed]
            object_masks = {k: v for k, v in object_masks.items() if k in objects_3d_dict}
            masks_by_id = {m["id"]: m for m in masks_list}

            dedup_cfg = base_cfg.get("dedup", {})
            objects_3d_dict, refined, dedup_rep = deduplicate_objects(
                objects_3d_dict,
                refined,
                masks_by_id,
                object_masks,
                strategy=str(dedup_cfg.get("strategy", "graph_aware")),
            )
            dedup_removed = set(dedup_rep.get("removed_duplicates", []))
            surviving_pre_renumber = set(objects_3d_dict.keys())
            masks_list = [m for m in masks_list if m["id"] in surviving_pre_renumber]

            objects_3d_dict, refined, masks_list, id_map = renumber_pipeline_objects(
                objects_3d_dict, refined, masks_list,
            )
            lineage.record_filter_removals(
                bg_removed=bg_removed,
                phantom_removed=pf_removed,
                dedup_removed=dedup_removed,
                id_map=id_map,
            )
            lift_data["objects"] = objects_3d_dict
            out.write_json(lift_data, out.objects_3d_json)
            attr_payload["objects"] = refined
            out.write_json(attr_payload, out.attributes_json)
            out.write_json(
                {**masks_payload, "masks": masks_list, "num_masks": len(masks_list)},
                out.masks_json,
            )
            remap_amodal_artifacts_on_renumber(
                out.masks_dir,
                id_map,
                surviving_pre_renumber,
            )
            out.write_json(lineage.to_dict(), out.object_registry_dir / "identity_lineage.json")
            out.write_json(
                validate_amodal_identity_consistency(out.run_dir),
                out.object_registry_dir / "identity_consistency_check.json",
            )

        registry = build_object_registry(
            lift_data["objects"],
            refined,
            {m["id"]: m for m in masks_list},
        )
        out.write_json(registry, out.object_registry_json)
        num_final_objects = len(lift_data["objects"])

    total_s = round(time.perf_counter() - t0, 4)
    prof.end("musep_total", num_objects=num_final_objects)
    gpu_peak_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    mem.record("musep_complete", extra={"gpu_peak_mb": gpu_peak_mb, "total_s": total_s})
    mem.write(out.memory_report_json)

    manifest = {
        "ablation_id": amodal_cfg.ablation_id,
        "amodal_enabled": amodal_cfg.enabled,
        "amodal_backend": stage01_amodal.backend.backend_name,
        "image_path": str(image_path),
        "num_objects": num_final_objects,
        "runtime_total_s": total_s,
        "runtime_amodal_s": amodal_time_s,
        "gpu_peak_mb": max(gpu_peak_mb, float(mem.peak_vram_mb)),
        "peak_ram_gb": float(mem.peak_ram_gb),
        "amodal_summary": amodal_payload.summary_stats,
        "profiler": prof.to_profile_dict() if hasattr(prof, "to_profile_dict") else {},
    }
    out.write_json(manifest, out.run_dir / "musep_run_manifest.json")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MuSeP A0 or A1 single-image perception experiment")
    parser.add_argument("--config", type=Path, required=True, help="Path to a0_baseline.yaml or a1_amodal_segmentation.yaml")
    parser.add_argument("--image", type=Path, default=None, help="Run on a single RGB image path")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset_adapter.name")
    parser.add_argument("--split", type=str, default=None, help="Override dataset_adapter.split")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--backend", type=str, default=None, help="Override amodal.backend (self_contained|cobl|eureka_irais)")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output directory for per-image run folders")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    exp_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.backend:
        exp_cfg.setdefault("amodal", {})["backend"] = args.backend

    seed = int(args.seed if args.seed is not None else exp_cfg.get("experiment", {}).get("seed", 42))
    set_seed(seed)

    base_cfg_dir = PROJECT_ROOT / str(exp_cfg.get("experiment", {}).get("base_config_dir", "configs"))
    base_cfg = load_merged_config(base_cfg_dir)
    offline = bool(base_cfg.get("offline", {}).get("enabled", True))
    configure_offline_mode(offline)
    if offline:
        validate_all_checkpoints(base_cfg)

    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    image_jobs: List[Tuple[str, Path]] = []
    if args.image is not None:
        img_p = args.image.resolve()
        image_jobs.append((img_p.stem, img_p))
    else:
        ds_cfg = exp_cfg.get("dataset_adapter", {})
        ds_name = args.dataset or str(ds_cfg.get("name", "clevr_spatialocc_10k"))
        split = args.split or str(ds_cfg.get("split", "val"))
        adapter = build_dataset_adapter(ds_name, {**base_cfg, **exp_cfg})
        if bool(ds_cfg.get("verify_no_leakage", True)):
            try:
                adapter.verify_splits()
            except Exception as exc:
                logger.warning("Split verification skipped/warned: %s", exc)
        image_jobs = list(adapter.iter_inference_images(split, max_images=args.max_images))

    manifests: List[Dict[str, Any]] = []
    for idx, (image_id, image_path) in enumerate(image_jobs, start=1):
        img_run_dir = output_dir / image_id
        manifest_path = img_run_dir / "musep_run_manifest.json"
        if manifest_path.is_file() and not args.force:
            manifests.append(json.loads(manifest_path.read_text(encoding="utf-8")))
            continue
        logger.info("[%d/%d] Running MuSeP %s on %s", idx, len(image_jobs), exp_cfg.get("experiment", {}).get("ablation_id", "?"), image_path.name)
        manifests.append(
            run_single_image_musep(image_path, img_run_dir, base_cfg, exp_cfg, device=device)
        )

    batch_summary = {
        "ablation_id": exp_cfg.get("experiment", {}).get("ablation_id"),
        "config_path": str(args.config),
        "seed": seed,
        "num_images": len(manifests),
        "mean_runtime_s": round(float(np.mean([m["runtime_total_s"] for m in manifests])), 4) if manifests else 0.0,
        "mean_amodal_runtime_s": round(float(np.mean([m["runtime_amodal_s"] for m in manifests])), 4) if manifests else 0.0,
        "max_gpu_peak_mb": round(float(max((m["gpu_peak_mb"] for m in manifests), default=0.0)), 2),
    }
    (output_dir / "musep_batch_summary.json").write_text(json.dumps(batch_summary, indent=2), encoding="utf-8")
    logger.info("Completed %d image(s). Summary -> %s", len(manifests), output_dir / "musep_batch_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
