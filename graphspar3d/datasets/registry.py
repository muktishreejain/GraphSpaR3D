"""Dataset registry constructing benchmark adapters from configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from graphspar3d.datasets.base import BenchmarkDatasetAdapter, DatasetFamily
from graphspar3d.datasets.clevr_adapter import ClevrDatasetAdapter
from graphspar3d.datasets.real_amodal_adapters import (
    COCOADatasetAdapter,
    D2SADatasetAdapter,
    KINSDatasetAdapter,
)
from graphspar3d.datasets.scannet_geometry_adapter import ScanNetGeometryEvalAdapter
from graphspar3d.datasets.scanqa_single_frame_adapter import (
    ScanQAFrameSelectionConfig,
    ScanQASingleFrameAdapter,
)
from graphspar3d.datasets.super_clevr_3d_adapter import SuperClevr3DAdapter


def build_dataset_adapter(
    dataset_name: str,
    config: Optional[Dict[str, Any]] = None,
) -> BenchmarkDatasetAdapter:
    """Instantiate a single-image benchmark dataset adapter by name."""
    cfg = config or {}
    ds_section = cfg.get("dataset_adapter", {})
    key = dataset_name.lower().strip()
    data_root = Path(ds_section["data_root"]) if ds_section.get("data_root") else None

    if key in ("clevr", "cogent", "clevr_cogent", "clevr_spatialocc_10k", "spatialocc_10k"):
        q_override = Path(ds_section["questions_file"]) if ds_section.get("questions_file") else None
        amodal_dir = Path(ds_section["amodal_annotations_dir"]) if ds_section.get("amodal_annotations_dir") else None
        return ClevrDatasetAdapter(
            variant=key,
            clevr_config=cfg if "dataset" in cfg else None,
            data_root=data_root,
            questions_override=q_override,
            amodal_annotations_dir=amodal_dir,
            allow_analytic_amodal_gt=bool(ds_section.get("allow_analytic_amodal_gt", True)),
        )

    if key in ("super_clevr_3d", "superclevr3d", "super-clevr-3d"):
        return SuperClevr3DAdapter(
            data_root=data_root,
            questions_subdir=str(ds_section.get("questions_subdir", "questions")),
            scenes_subdir=str(ds_section.get("scenes_subdir", "scenes")),
            images_subdir=str(ds_section.get("images_subdir", "images")),
            amodal_masks_subdir=str(ds_section.get("amodal_masks_subdir", "amodal_masks")),
        )

    if key in ("scanqa", "scanqa_single_frame", "scanqa-single-frame"):
        qa_dir = Path(ds_section["qa_dir"]) if ds_section.get("qa_dir") else None
        frames_dir = Path(ds_section["scannet_frames_dir"]) if ds_section.get("scannet_frames_dir") else None
        fs_cfg_raw = ds_section.get("frame_selection", {})
        fs_cfg = ScanQAFrameSelectionConfig(
            strategy=str(fs_cfg_raw.get("strategy", "sharpness_entropy_keyframe")),
            max_candidate_frames=int(fs_cfg_raw.get("max_candidate_frames", 16)),
            min_laplacian_var=float(fs_cfg_raw.get("min_laplacian_var", 25.0)),
            seed=int(fs_cfg_raw.get("seed", cfg.get("experiment", {}).get("seed", 42))),
            eval_min_visible_pixels=int(fs_cfg_raw.get("eval_min_visible_pixels", 40)),
        )
        return ScanQASingleFrameAdapter(
            data_root=data_root,
            qa_dir=qa_dir,
            scannet_frames_dir=frames_dir,
            frame_selection=fs_cfg,
        )

    if key == "kins":
        return KINSDatasetAdapter(data_root=data_root)

    if key in ("cocoa", "coco_amodal", "coco-amodal"):
        return COCOADatasetAdapter(data_root=data_root)

    if key in ("d2sa", "d2s_amodal", "d2s-amodal"):
        return D2SADatasetAdapter(
            data_root=data_root,
            use_augmented_train=bool(ds_section.get("use_augmented_train", False)),
        )

    if key in ("scannet", "scannet_geometry_eval", "scannetpp", "scannet++", "scannetpp_geometry_eval"):
        return ScanNetGeometryEvalAdapter(
            variant=key,
            data_root=data_root,
            depth_scale_mm=float(ds_section.get("depth_scale_mm", 1000.0)),
            frame_stride=int(ds_section.get("frame_stride", 20)),
        )

    raise ValueError(
        f"Unknown dataset_name {dataset_name!r}. Supported: "
        f"{[d.value for d in DatasetFamily]}"
    )
