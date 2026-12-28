"""Run MuSeP multi-source decoupled uncertainty experiments (A0, A3, and A3 component ablations)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
)
from graphspar3d.musep.amodal.stage01_amodal import AmodalStageConfig, Stage01AmodalMasks
from graphspar3d.musep.geometry.stage04_occlusion_geometry import (
    OcclusionGeometryStageConfig,
    Stage04OcclusionAwareGeometry,
    remap_geometry_artifacts_on_renumber,
)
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
from graphspar3d.musep.uncertainty.estimators import (
    MuSePUncertaintyConfig,
    MuSePUncertaintyEngine,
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
    kwargs = {k: v for k, v in s01_cfg.items() if k not in _reserved}
    return Stage01Masks(
        checkpoint=str(resolve_sam2_checkpoint(base_cfg)),
        model_cfg=sam_cfg.get("model_cfg", "configs/sam2.1/sam2.1_hiera_s.yaml"),
        points_per_side=int(s01_cfg.get("points_per_side", 32)),
        device=device,
        **kwargs,
    )


def run_single_image_uncertainty_experiment(
    image_path: Path,
    run_dir: Path,
    base_cfg: Dict[str, Any],
    exp_cfg: Dict[str, Any],
    *,
    device: str = "cuda",
) -> Dict[str, Any]:
    runner_cfg = exp_cfg.get("musep_runner", {})
    skip_viz = bool(runner_cfg.get("skip_visualizations", True))
    run_filters = bool(runner_cfg.get("run_post_perception_filters", True))

    amodal_cfg = AmodalStageConfig.from_dict(exp_cfg)
    geom_cfg = OcclusionGeometryStageConfig.from_dict(exp_cfg)
    unc_cfg = MuSePUncertaintyConfig.from_dict(exp_cfg)

    out = OutputManager(run_dir)
    mem = MemoryTracker()
    prof = RuntimeProfiler()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    prof.start("musep_uncertainty_total")

    stage01_vis = _build_stage01_visible(base_cfg, device=device)
    stage01_amodal = Stage01AmodalMasks(stage01_vis, amodal_cfg, device=device)

    visible_masks = stage01_amodal.run_visible_discovery(
        image_path, out, enable_depth_split=False, memory_tracker=mem,
        skip_visualization=skip_viz, runtime_profiler=prof,
    )

    vggt_cfg = base_cfg.get("vggt", {})
    point_map = Stage03VGGT(
        hf_model_id=vggt_cfg.get("hf_model_id", "facebook/VGGT-1B"),
        local_cache=str(resolve_vggt_cache(base_cfg)),
        dtype=vggt_cfg.get("dtype", "float16"),
        device=device,
    ).run(
        image_path, out.geometry_dir, memory_tracker=mem,
        skip_visualization=skip_viz, runtime_profiler=prof,
    )

    if bool(base_cfg.get("stage01_masks", {}).get("split_enable_depth", True)):
        visible_masks = stage01_vis.refine_with_pointmap(
            visible_masks, image_path, point_map, out,
            skip_visualization=skip_viz, runtime_profiler=prof,
        )

    stage01_amodal.complete_amodal_from_visible(
        image_path, visible_masks, out, memory_tracker=mem,
        skip_visualization=skip_viz, runtime_profiler=prof,
    )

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
    ).run(
        out=out, image_path=image_path, memory_tracker=mem,
        skip_visualization=skip_viz, runtime_profiler=prof,
    )

    if geom_cfg.enabled:
        Stage04OcclusionAwareGeometry(geom_cfg).run(
            masks_json_path=out.masks_json,
            npz_path=out.point_map_npz,
            output_dir=out.geometry_dir,
            image_path=image_path,
            amodal_masks_json_path=out.masks_dir / "amodal_masks.json",
            attributes_json_path=out.attributes_json,
        )
    else:
        Stage04MaskProjection(
            min_points_threshold=base_cfg.get("stage04_mask_projection", {}).get("min_points_threshold", 50),
            fallback_to_2d=base_cfg.get("stage04_mask_projection", {}).get("fallback_to_2d", True),
        ).run(
            masks_json_path=out.masks_json,
            npz_path=out.point_map_npz,
            output_dir=out.geometry_dir,
            image_path=image_path,
            attributes_json_path=out.attributes_json,
        )

    lift_data = out.read_json(out.objects_3d_json)
    attr_payload = out.read_json(out.attributes_json)
    masks_payload = out.read_json(out.masks_json)
    masks_list = masks_payload["masks"]
    masks_by_id = {m["id"]: m for m in masks_list}
    img_h, img_w = masks_payload["image_size"]

    perc_cfg = load_perception_config(base_cfg)
    if perc_cfg.any_enabled():
        refined, _ = apply_perception_refinement(
            attr_payload["objects"],
            lift_data["objects"],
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

    for oid, od in lift_data["objects"].items():
        match = next((a for a in refined if a["id"] == oid), None)
        if match:
            od["label"] = match["object_name"]
    out.write_json(lift_data, out.objects_3d_json)

    if run_filters:
        lineage = ObjectIdentityLineage.from_stage01_ids([m["id"] for m in masks_list])
        object_masks = load_masks_for_objects(masks_list, out.masks_dir, (img_h, img_w))
        objects_3d_dict, refined, bg_rep = reject_background_fragments(
            lift_data["objects"], refined, masks_by_id, object_masks,
            image_size=(img_h, img_w), cfg=BackgroundFilterConfig(enabled=True),
        )
        bg_rem = set(bg_rep.get("removed_ids", []))
        masks_list = [m for m in masks_list if m["id"] not in bg_rem]
        object_masks = {k: v for k, v in object_masks.items() if k in objects_3d_dict}
        masks_by_id = {m["id"]: m for m in masks_list}

        objects_3d_dict, refined, pf_rep = reject_harmful_phantoms(
            objects_3d_dict, refined, masks_by_id, object_masks,
            image_size=(img_h, img_w), cfg=PhantomFilterConfig(enabled=True),
        )
        pf_rem = set(pf_rep.get("removed_ids", []))
        masks_list = [m for m in masks_list if m["id"] not in pf_rem]
        object_masks = {k: v for k, v in object_masks.items() if k in objects_3d_dict}
        masks_by_id = {m["id"]: m for m in masks_list}

        objects_3d_dict, refined, dedup_rep = deduplicate_objects(
            objects_3d_dict, refined, masks_by_id, object_masks, strategy="graph_aware",
        )
        surviving = set(objects_3d_dict.keys())
        masks_list = [m for m in masks_list if m["id"] in surviving]

        objects_3d_dict, refined, masks_list, id_map = renumber_pipeline_objects(
            objects_3d_dict, refined, masks_list,
        )
        lineage.record_filter_removals(
            bg_removed=bg_rem, phantom_removed=pf_rem,
            dedup_removed=set(dedup_rep.get("removed_duplicates", [])), id_map=id_map,
        )
        lift_data["objects"] = objects_3d_dict
        out.write_json(lift_data, out.objects_3d_json)
        attr_payload["objects"] = refined
        out.write_json(attr_payload, out.attributes_json)
        out.write_json({**masks_payload, "masks": masks_list, "num_masks": len(masks_list)}, out.masks_json)
        remap_amodal_artifacts_on_renumber(out.masks_dir, id_map, surviving)
        remap_geometry_artifacts_on_renumber(out.geometry_dir, id_map, surviving)
        out.write_json(lineage.to_dict(), out.object_registry_dir / "identity_lineage.json")

    registry = build_object_registry(lift_data["objects"], refined, {m["id"]: m for m in masks_list})
    out.write_json(registry, out.object_registry_json)

    t_unc = time.perf_counter()
    if unc_cfg.enabled:
        prof.start("musep_uncertainty_engine")
        MuSePUncertaintyEngine(unc_cfg, project_root=PROJECT_ROOT).run_on_directory(run_dir)
        prof.end("musep_uncertainty_engine", num_objects=len(lift_data["objects"]))
    unc_s = round(time.perf_counter() - t_unc, 4)

    total_s = round(time.perf_counter() - t0, 4)
    prof.end("musep_uncertainty_total", num_objects=len(lift_data["objects"]))
    gpu_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    mem.record("complete", extra={"gpu_peak_mb": gpu_peak_mb})
    mem.write(out.memory_report_json)

    manifest = {
        "ablation_id": exp_cfg.get("experiment", {}).get("ablation_id"),
        "uncertainty_enabled": unc_cfg.enabled,
        "amodal_enabled": amodal_cfg.enabled,
        "occlusion_geometry_enabled": geom_cfg.enabled,
        "image_path": str(image_path),
        "num_objects": len(lift_data["objects"]),
        "runtime_total_s": total_s,
        "runtime_uncertainty_s": unc_s,
        "gpu_peak_mb": max(gpu_peak_mb, float(mem.peak_vram_mb)),
        "profiler": prof.to_profile_dict(),
    }
    out.write_json(manifest, out.run_dir / "musep_run_manifest.json")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MuSeP uncertainty experiment (A0/A3 & component ablations)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    exp_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    seed = int(args.seed if args.seed is not None else exp_cfg.get("experiment", {}).get("seed", 42))
    set_seed(seed)

    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    offline = bool(base_cfg.get("offline", {}).get("enabled", True))
    configure_offline_mode(offline)
    if offline:
        validate_all_checkpoints(base_cfg)

    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[str, Path]] = []
    if args.image is not None:
        ip = args.image.resolve()
        jobs.append((ip.stem, ip))
    else:
        ds_cfg = exp_cfg.get("dataset_adapter", {})
        ds_name = args.dataset or str(ds_cfg.get("name", "clevr_spatialocc_10k"))
        split = args.split or str(ds_cfg.get("split", "val"))
        adapter = build_dataset_adapter(ds_name, {**base_cfg, **exp_cfg})
        jobs = list(adapter.iter_inference_images(split, max_images=args.max_images))

    for idx, (img_id, img_path) in enumerate(jobs, start=1):
        rdir = output_dir / img_id
        if (rdir / "musep_run_manifest.json").is_file() and not args.force:
            continue
        logger.info("[%d/%d] Running %s on %s", idx, len(jobs), exp_cfg.get("experiment", {}).get("ablation_id"), img_path.name)
        run_single_image_uncertainty_experiment(img_path, rdir, base_cfg, exp_cfg, device=device)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
