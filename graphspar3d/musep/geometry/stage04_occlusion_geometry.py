"""Parallel Stage 04 Occlusion-Aware Monocular Geometry Lifting (retaining VGGT baseline)."""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
from PIL import Image

from graphspar3d.benchmark.analysis.mask_association_strategies import (
    recenter_bbox_on_visible_centroid,
)
from graphspar3d.musep.geometry.amodal_depth_adapter import (
    AmodalDepthCompletionAdapter,
    AmodalDepthConfig,
)
from graphspar3d.musep.geometry.depth_consistency import (
    DepthConsistencyConfig,
    extract_consistent_visible_pointcloud,
)
from graphspar3d.musep.geometry.partial_completion import (
    PartialGeometryConfig,
    compute_observed_bounds,
    estimate_inferred_hidden_geometry,
)
from graphspar3d.musep.geometry.schema import (
    GeometryEvidenceSource,
    ObservedGeometryRecord,
    OcclusionAwareObject3D,
)
from graphspar3d.psg3d.uncertainty.pipeline.stage04_mask_projection import Stage04MaskProjection

logger = logging.getLogger(__name__)


@dataclass
class OcclusionGeometryStageConfig:
    """Top-level configuration for occlusion-aware object geometry (A2, A4, A5)."""

    enabled: bool = True
    min_points_threshold: int = 40
    fallback_to_2d: bool = True
    save_pointclouds_npz: bool = True
    depth_consistency: DepthConsistencyConfig = field(default_factory=DepthConsistencyConfig)
    amodal_depth: AmodalDepthConfig = field(default_factory=AmodalDepthConfig)
    partial_geometry: PartialGeometryConfig = field(default_factory=PartialGeometryConfig)

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "OcclusionGeometryStageConfig":
        cfg = cfg or {}
        has_section = "occlusion_geometry" in cfg
        og = cfg.get("occlusion_geometry", cfg)
        default_enabled = True if has_section else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(og.get("enabled", default_enabled)),
            min_points_threshold=int(og.get("min_points_threshold", 40)),
            fallback_to_2d=bool(og.get("fallback_to_2d", True)),
            save_pointclouds_npz=bool(og.get("save_pointclouds_npz", True)),
            depth_consistency=DepthConsistencyConfig.from_dict(og.get("depth_consistency")),
            amodal_depth=AmodalDepthConfig.from_dict(og.get("amodal_depth")),
            partial_geometry=PartialGeometryConfig.from_dict(og.get("partial_geometry")),
        )


def _load_bool_png(path: Path, target_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    import cv2

    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != target_hw:
        arr = cv2.resize(arr, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


def remap_geometry_artifacts_on_renumber(
    geometry_dir: Path,
    id_map: Mapping[str, str],
    surviving_old_ids: Set[str],
) -> Dict[str, Any]:
    """Keep `objects_3d_journal.json` and `observed_points/` + `inferred_points/` aligned after renumbering."""
    geometry_dir = Path(geometry_dir)
    jpath = geometry_dir / "objects_3d_journal.json"
    if not jpath.is_file():
        return {"updated": False}

    payload = json.loads(jpath.read_text(encoding="utf-8"))
    obs_dir = geometry_dir / "observed_points"
    inf_dir = geometry_dir / "inferred_points"

    staged: List[tuple[Path, Path]] = []
    for old_id in sorted(surviving_old_ids):
        new_id = id_map.get(old_id, old_id)
        if old_id == new_id:
            continue
        for sdir, sfx in ((obs_dir, "_observed.npz"), (inf_dir, "_inferred.npz")):
            src = sdir / f"{old_id}{sfx}"
            if src.is_file():
                tmp = sdir / f"__tmp_{old_id}_to_{new_id}{sfx}"
                shutil.move(str(src), str(tmp))
                staged.append((tmp, sdir / f"{new_id}{sfx}"))
    for tmp, dst in staged:
        shutil.move(str(tmp), str(dst))

    old_objs = payload.get("objects", {})
    new_objs: Dict[str, dict] = {}
    for old_id, rec in old_objs.items():
        if old_id not in surviving_old_ids:
            continue
        new_id = id_map.get(old_id, old_id)
        upd = dict(rec)
        upd["id"] = new_id
        if isinstance(upd.get("observed_geometry"), dict) and upd["observed_geometry"].get("observed_points_path"):
            upd["observed_geometry"] = {
                **upd["observed_geometry"],
                "observed_points_path": str(Path("observed_points") / f"{new_id}_observed.npz"),
            }
        if isinstance(upd.get("inferred_geometry"), dict) and upd["inferred_geometry"].get("inferred_points_path"):
            upd["inferred_geometry"] = {
                **upd["inferred_geometry"],
                "inferred_points_path": str(Path("inferred_points") / f"{new_id}_inferred.npz"),
            }
        new_objs[new_id] = upd

    payload["objects"] = dict(sorted(new_objs.items()))
    payload["num_objects"] = len(new_objs)
    jpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"updated": True, "num_objects": len(new_objs)}


class Stage04OcclusionAwareGeometry:
    """Parallel occlusion-aware 3D lifting stage preserving `Stage04MaskProjection` untouched."""

    def __init__(self, config: Optional[OcclusionGeometryStageConfig] = None):
        self.cfg = config or OcclusionGeometryStageConfig()
        self._baseline_stage04 = Stage04MaskProjection(
            min_points_threshold=self.cfg.min_points_threshold,
            fallback_to_2d=self.cfg.fallback_to_2d,
        )
        self._amodal_depth = AmodalDepthCompletionAdapter(self.cfg.amodal_depth)

    def run(
        self,
        masks_json_path: Path,
        npz_path: Path,
        output_dir: Path,
        image_path: Path,
        *,
        amodal_masks_json_path: Optional[Path] = None,
        attributes_json_path: Optional[Path] = None,
    ) -> Dict[str, OcclusionAwareObject3D]:
        masks_json_path = Path(masks_json_path)
        masks_dir = masks_json_path.parent
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        masks_payload = json.loads(masks_json_path.read_text(encoding="utf-8"))
        masks_data = masks_payload.get("masks", [])
        img_h, img_w = [int(v) for v in masks_payload.get("image_size", [320, 480])]
        point_map = np.load(npz_path)["point_map"]

        amodal_by_id: Dict[str, dict] = {}
        am_path = amodal_masks_json_path or (masks_dir / "amodal_masks.json")
        if am_path.is_file():
            for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", []):
                amodal_by_id[o["id"]] = o

        attrs_by_id: Dict[str, dict] = {}
        if attributes_json_path is not None and Path(attributes_json_path).is_file():
            for a in json.loads(Path(attributes_json_path).read_text(encoding="utf-8")).get("objects", []):
                attrs_by_id[a["id"]] = a

        visible_masks: Dict[str, np.ndarray] = {}
        for m in masks_data:
            oid = m["id"]
            vm = _load_bool_png(masks_dir / m.get("mask_path", f"masks/{oid}_mask.png"), (img_h, img_w))
            if vm is not None:
                visible_masks[oid] = vm

        obs_pts_dir = output_dir / "observed_points"
        inf_pts_dir = output_dir / "inferred_points"
        if self.cfg.save_pointclouds_npz:
            obs_pts_dir.mkdir(parents=True, exist_ok=True)
            inf_pts_dir.mkdir(parents=True, exist_ok=True)

        results: Dict[str, OcclusionAwareObject3D] = {}
        for m in masks_data:
            oid = m["id"]
            vis_mask = visible_masks.get(oid)
            if vis_mask is None:
                continue

            attr = attrs_by_id.get(oid, {})
            label = attr.get("object_name") or m.get("label", "object")
            bbox = recenter_bbox_on_visible_centroid(m["bbox"], vis_mask)

            am_rec = amodal_by_id.get(oid, {})
            am_block = am_rec.get("amodal", {})
            occ_ratio = am_block.get("occlusion_ratio")
            amo_conf = am_block.get("amodal_confidence")
            amo_bbox = am_block.get("amodal_bbox")

            amodal_mask: Optional[np.ndarray] = None
            occluded_mask: Optional[np.ndarray] = None
            if am_block.get("amodal_mask_path"):
                amodal_mask = _load_bool_png(masks_dir / am_block["amodal_mask_path"], (img_h, img_w))
            if am_block.get("inferred_occluded_mask_path"):
                occluded_mask = _load_bool_png(masks_dir / am_block["inferred_occluded_mask_path"], (img_h, img_w))

            if occ_ratio is not None:
                vis_est = float(np.clip(1.0 - float(occ_ratio), 0.0, 1.0))
            else:
                bbox_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                vis_est = float(min(1.0, float(vis_mask.sum()) / bbox_area))

            obs_pts, obs_yx, dc_stats = extract_consistent_visible_pointcloud(
                point_map=point_map,
                target_visible_mask=vis_mask,
                other_visible_masks=visible_masks,
                target_id=oid,
                cfg=self.cfg.depth_consistency,
            )

            if len(obs_pts) >= self.cfg.min_points_threshold:
                vis_c, vis_e = compute_observed_bounds(obs_pts)
                obs_rel_path: Optional[str] = None
                if self.cfg.save_pointclouds_npz:
                    np.savez_compressed(obs_pts_dir / f"{oid}_observed.npz", points=obs_pts)
                    obs_rel_path = str(Path("observed_points") / f"{oid}_observed.npz")
                obs_record = ObservedGeometryRecord(
                    evidence_source=GeometryEvidenceSource.OBSERVED_VGGT.value,
                    num_raw_mask_points=dc_stats["num_raw_mask_points"],
                    num_boundary_desmeared_points=dc_stats["num_boundary_desmeared_points"],
                    num_consistent_inlier_points=dc_stats["num_consistent_inlier_points"],
                    visible_centroid=vis_c,
                    visible_extent=vis_e,
                    depth_median=dc_stats["depth_median"],
                    depth_std=dc_stats["depth_std"],
                    depth_iqr=dc_stats["depth_iqr"],
                    depth_consistency_score=dc_stats["depth_consistency_score"],
                    boundary_cliff_fraction=dc_stats["boundary_cliff_fraction"],
                    geometry_reliability=dc_stats["geometry_reliability"],
                    fallback_used=False,
                    observed_points_path=obs_rel_path,
                )
            elif self.cfg.fallback_to_2d:
                fb_c, fb_e = self._baseline_stage04._fallback_centroid_2d(bbox, point_map, img_h, img_w)
                obs_record = ObservedGeometryRecord(
                    evidence_source=GeometryEvidenceSource.FALLBACK_2D.value,
                    num_raw_mask_points=dc_stats["num_raw_mask_points"],
                    num_boundary_desmeared_points=dc_stats["num_boundary_desmeared_points"],
                    num_consistent_inlier_points=len(obs_pts),
                    visible_centroid=fb_c,
                    visible_extent=fb_e,
                    geometry_reliability=0.30,
                    fallback_used=True,
                )
            else:
                continue

            inf_record, hidden_pts, exp_c, exp_e = estimate_inferred_hidden_geometry(
                point_map=point_map,
                observed_pts=obs_pts,
                observed_yx=obs_yx,
                observed_rec=obs_record,
                visible_mask_orig=vis_mask,
                amodal_mask_orig=amodal_mask,
                inferred_occluded_mask_orig=occluded_mask,
                occlusion_ratio=occ_ratio,
                amodal_confidence=amo_conf,
                partial_cfg=self.cfg.partial_geometry,
                amodal_depth_adapter=self._amodal_depth,
            )
            if self.cfg.save_pointclouds_npz and len(hidden_pts) > 0:
                np.savez_compressed(inf_pts_dir / f"{oid}_inferred.npz", points=hidden_pts)
                inf_record.inferred_points_path = str(Path("inferred_points") / f"{oid}_inferred.npz")

            results[oid] = OcclusionAwareObject3D(
                id=oid,
                label=label,
                bbox=bbox,
                visibility_estimate=vis_est,
                observed=obs_record,
                inferred=inf_record,
                exported_centroid=exp_c,
                exported_extent=exp_e,
                export_policy=self.cfg.partial_geometry.export_policy,
                occlusion_ratio=occ_ratio,
                amodal_bbox=amo_bbox,
            )

        self._canonicalize_labels(results)

        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        v1_payload = {
            "image_path": str(image_path),
            "point_map_shape": list(point_map.shape),
            "objects": {oid: obj.to_v1_dict() for oid, obj in results.items()},
            "num_objects": len(results),
            "timestamp": ts,
        }
        (output_dir / "objects_3d.json").write_text(json.dumps(v1_payload, indent=2), encoding="utf-8")

        journal_payload = {
            "schema_version": "1.1-journal",
            "image_path": str(image_path),
            "point_map_shape": list(point_map.shape),
            "export_policy": self.cfg.partial_geometry.export_policy,
            "objects": {oid: obj.to_journal_dict() for oid, obj in results.items()},
            "num_objects": len(results),
            "timestamp": ts,
        }
        (output_dir / "objects_3d_journal.json").write_text(json.dumps(journal_payload, indent=2), encoding="utf-8")
        return results

    @staticmethod
    def _canonicalize_labels(objects: Dict[str, OcclusionAwareObject3D]) -> None:
        from graphspar3d.utils.object_labeling import bbox_area, canonicalize_object_label

        areas = [bbox_area(o.bbox) for o in objects.values()]
        for obj in objects.values():
            obj.label = canonicalize_object_label(
                obj.label,
                extent=obj.exported_extent,
                bbox=obj.bbox,
                scene_bbox_areas=areas,
            )
