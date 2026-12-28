"""Controlled comparison runner between VGGT baseline, Occlusion-Aware Geometry, and ZeroShape-W (ZS0-ZS3)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from PIL import Image

from graphspar3d.benchmark.analysis.mask_association_strategies import (
    recenter_bbox_on_visible_centroid,
)
from graphspar3d.musep.geometry.amodal_depth_adapter import AmodalDepthCompletionAdapter
from graphspar3d.musep.geometry.depth_consistency import extract_consistent_visible_pointcloud
from graphspar3d.musep.geometry.partial_completion import (
    compute_observed_bounds,
    estimate_inferred_hidden_geometry,
)
from graphspar3d.musep.geometry.schema import (
    GeometryEvidenceSource,
    InferredGeometryRecord,
    ObservedGeometryRecord,
    OcclusionAwareObject3D,
)
from graphspar3d.musep.geometry.stage04_occlusion_geometry import (
    OcclusionGeometryStageConfig,
    Stage04OcclusionAwareGeometry,
)
from graphspar3d.musep.zeroshape.zeroshape_adapter import (
    ZeroShapeWAdapter,
    ZeroShapeWConfig,
)
from graphspar3d.psg3d.uncertainty.pipeline.stage04_mask_projection import Stage04MaskProjection


class ZeroShapeComparisonMode(str, Enum):
    """Supported controlled geometry modes in `experiment/musep/zeroshape-comparison`."""

    ZS0_VGGT_BASELINE = "zs0_vggt_baseline"
    ZS1_VGGT_OCCLUSION_GEOMETRY = "zs1_vggt_occlusion_geometry"
    ZS2_ZEROSHAPE_W_ONLY = "zs2_zeroshape_w_only"
    ZS3_VGGT_ZEROSHAPE_HYBRID = "zs3_vggt_zeroshape_hybrid"


@dataclass
class ZeroShapeComparisonConfig:
    """Unified Stage 04 configuration for ZeroShape-W vs. VGGT geometry comparisons."""

    mode: str = ZeroShapeComparisonMode.ZS1_VGGT_OCCLUSION_GEOMETRY.value
    occlusion_geometry: OcclusionGeometryStageConfig = field(default_factory=OcclusionGeometryStageConfig)
    zeroshape_w: ZeroShapeWConfig = field(default_factory=ZeroShapeWConfig)
    hybrid_max_zeroshape_uncertainty: float = 0.55

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "ZeroShapeComparisonConfig":
        cfg = cfg or {}
        zsc = cfg.get("zeroshape_comparison", cfg)
        return cls(
            mode=str(zsc.get("mode", ZeroShapeComparisonMode.ZS1_VGGT_OCCLUSION_GEOMETRY.value)),
            occlusion_geometry=OcclusionGeometryStageConfig.from_dict(cfg),
            zeroshape_w=ZeroShapeWConfig.from_dict(cfg),
            hybrid_max_zeroshape_uncertainty=float(zsc.get("hybrid_max_zeroshape_uncertainty", 0.55)),
        )


def _load_bool_png(path: Path, target_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    import cv2

    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != target_hw:
        arr = cv2.resize(arr, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


class Stage04ZeroShapeComparator:
    """
    Runs one of `ZS0`, `ZS1`, `ZS2`, or `ZS3` while preserving VGGT as the monocular point-map
    backbone and keeping observed vs. inferred geometry strictly separated.
    """

    def __init__(self, config: Optional[ZeroShapeComparisonConfig] = None, project_root: Optional[Path] = None):
        self.cfg = config or ZeroShapeComparisonConfig()
        self._baseline_s04 = Stage04MaskProjection(
            min_points_threshold=self.cfg.occlusion_geometry.min_points_threshold,
            fallback_to_2d=self.cfg.occlusion_geometry.fallback_to_2d,
        )
        self._occ_s04 = Stage04OcclusionAwareGeometry(self.cfg.occlusion_geometry)
        self._amodal_depth = AmodalDepthCompletionAdapter(self.cfg.occlusion_geometry.amodal_depth)
        self._zeroshape = ZeroShapeWAdapter(self.cfg.zeroshape_w, project_root=project_root)

    def run(
        self,
        masks_json_path: Path,
        npz_path: Path,
        output_dir: Path,
        image_path: Path,
        *,
        amodal_masks_json_path: Optional[Path] = None,
        attributes_json_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        mode = self.cfg.mode
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if mode == ZeroShapeComparisonMode.ZS0_VGGT_BASELINE.value:
            res = self._baseline_s04.run(
                masks_json_path=masks_json_path,
                npz_path=npz_path,
                output_dir=output_dir,
                image_path=image_path,
                attributes_json_path=attributes_json_path,
            )
            meta = {"mode": mode, "num_objects": len(res), "zeroshape_invoked": False}
            (output_dir / "zeroshape_comparison.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return meta

        if mode == ZeroShapeComparisonMode.ZS1_VGGT_OCCLUSION_GEOMETRY.value:
            res = self._occ_s04.run(
                masks_json_path=masks_json_path,
                npz_path=npz_path,
                output_dir=output_dir,
                image_path=image_path,
                amodal_masks_json_path=amodal_masks_json_path,
                attributes_json_path=attributes_json_path,
            )
            meta = {"mode": mode, "num_objects": len(res), "zeroshape_invoked": False}
            (output_dir / "zeroshape_comparison.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return meta

        # Modes ZS2 (ZeroShape-W primary completion) and ZS3 (uncertainty-gated VGGT + ZeroShape-W hybrid).
        image_rgb = np.array(Image.open(image_path).convert("RGB"))
        masks_payload = json.loads(Path(masks_json_path).read_text(encoding="utf-8"))
        masks_dir = Path(masks_json_path).parent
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

        visible_masks = {
            m["id"]: vm
            for m in masks_data
            if (vm := _load_bool_png(masks_dir / m.get("mask_path", f"masks/{m['id']}_mask.png"), (img_h, img_w)))
            is not None
        }

        obs_pts_dir = output_dir / "observed_points"
        inf_pts_dir = output_dir / "inferred_points"
        obs_pts_dir.mkdir(parents=True, exist_ok=True)
        inf_pts_dir.mkdir(parents=True, exist_ok=True)

        results: Dict[str, OcclusionAwareObject3D] = {}
        per_object_diag: Dict[str, Any] = {}

        try:
            for m in masks_data:
                oid = m["id"]
                vis_mask = visible_masks.get(oid)
                if vis_mask is None:
                    continue
                attr = attrs_by_id.get(oid, {})
                label = attr.get("object_name") or m.get("label", "object")
                bbox = recenter_bbox_on_visible_centroid(m["bbox"], vis_mask)

                am_block = amodal_by_id.get(oid, {}).get("amodal", {})
                occ_ratio = am_block.get("occlusion_ratio")
                amo_conf = am_block.get("amodal_confidence")
                amo_bbox = am_block.get("amodal_bbox")
                amo_mask = (
                    _load_bool_png(masks_dir / am_block["amodal_mask_path"], (img_h, img_w))
                    if am_block.get("amodal_mask_path")
                    else None
                )
                occ_mask = (
                    _load_bool_png(masks_dir / am_block["inferred_occluded_mask_path"], (img_h, img_w))
                    if am_block.get("inferred_occluded_mask_path")
                    else None
                )
                vis_est = (
                    float(np.clip(1.0 - float(occ_ratio), 0.0, 1.0))
                    if occ_ratio is not None
                    else float(min(1.0, float(vis_mask.sum()) / max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))))
                )

                obs_pts, obs_yx, dc_stats = extract_consistent_visible_pointcloud(
                    point_map=point_map,
                    target_visible_mask=vis_mask,
                    other_visible_masks=visible_masks,
                    target_id=oid,
                    cfg=self.cfg.occlusion_geometry.depth_consistency,
                )
                if len(obs_pts) >= self.cfg.occlusion_geometry.min_points_threshold:
                    vis_c, vis_e = compute_observed_bounds(obs_pts)
                    np.savez_compressed(obs_pts_dir / f"{oid}_observed.npz", points=obs_pts)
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
                        observed_points_path=str(Path("observed_points") / f"{oid}_observed.npz"),
                    )
                else:
                    fb_c, fb_e = self._baseline_s04._fallback_centroid_2d(bbox, point_map, img_h, img_w)
                    obs_record = ObservedGeometryRecord(
                        evidence_source=GeometryEvidenceSource.FALLBACK_2D.value,
                        num_consistent_inlier_points=len(obs_pts),
                        visible_centroid=fb_c,
                        visible_extent=fb_e,
                        geometry_reliability=0.30,
                        fallback_used=True,
                    )

                zs_pred = self._zeroshape.reconstruct_object(
                    object_id=oid,
                    image_rgb=image_rgb,
                    visible_mask=vis_mask,
                    observed_vggt_pts=obs_pts,
                    amodal_mask=amo_mask,
                    occlusion_ratio=occ_ratio,
                    amodal_confidence=amo_conf,
                )

                vggt_inf_rec, vggt_hid_pts, vggt_exp_c, vggt_exp_e = estimate_inferred_hidden_geometry(
                    point_map=point_map,
                    observed_pts=obs_pts,
                    observed_yx=obs_yx,
                    observed_rec=obs_record,
                    visible_mask_orig=vis_mask,
                    amodal_mask_orig=amo_mask,
                    inferred_occluded_mask_orig=occ_mask,
                    occlusion_ratio=occ_ratio,
                    amodal_confidence=amo_conf,
                    partial_cfg=self.cfg.occlusion_geometry.partial_geometry,
                    amodal_depth_adapter=self._amodal_depth,
                )

                zs_unc = float(zs_pred.shape_completion_uncertainty.get("epistemic_shape_uncertainty", 1.0))
                use_zs = zs_pred.status == "ok" and (
                    mode == ZeroShapeComparisonMode.ZS2_ZEROSHAPE_W_ONLY.value
                    or zs_unc <= self.cfg.hybrid_max_zeroshape_uncertainty
                )

                if use_zs and zs_pred.inferred_amodal_centroid is not None and zs_pred.inferred_amodal_extent is not None:
                    vis_c_arr = np.asarray(obs_record.visible_centroid, dtype=np.float64)
                    zs_c_arr = np.asarray(zs_pred.inferred_amodal_centroid, dtype=np.float64)
                    blend_w = float(np.clip((1.0 - zs_unc) * self.cfg.zeroshape_w.uncertainty_blend_cap, 0.0, 0.85))
                    if mode == ZeroShapeComparisonMode.ZS3_VGGT_ZEROSHAPE_HYBRID.value and vggt_inf_rec.active:
                        vggt_c_arr = np.asarray(vggt_exp_c, dtype=np.float64)
                        exp_c = (0.55 * zs_c_arr + 0.45 * vggt_c_arr).tolist()
                        exp_e = np.maximum(zs_pred.inferred_amodal_extent, vggt_exp_e).tolist()
                        method_tag = "hybrid_vggt_zeroshape_w"
                    else:
                        exp_c = ((1.0 - blend_w) * vis_c_arr + blend_w * zs_c_arr).tolist()
                        exp_e = list(zs_pred.inferred_amodal_extent)
                        method_tag = "zeroshape_w_registered"

                    hid_pts = zs_pred.inferred_hidden_points
                    inf_path: Optional[str] = None
                    if len(hid_pts) > 0:
                        np.savez_compressed(inf_pts_dir / f"{oid}_inferred.npz", points=hid_pts)
                        inf_path = str(Path("inferred_points") / f"{oid}_inferred.npz")

                    inf_record = InferredGeometryRecord(
                        active=True,
                        evidence_source=GeometryEvidenceSource.INFERRED_ZEROSHAPE_W.value,
                        completion_method=method_tag,
                        inferred_amodal_centroid=zs_pred.inferred_amodal_centroid,
                        inferred_amodal_extent=zs_pred.inferred_amodal_extent,
                        num_inferred_hidden_points=int(len(hid_pts)),
                        inferred_hidden_volume_fraction=float(
                            zs_pred.shape_completion_uncertainty.get("hidden_point_fraction", 0.0)
                        ),
                        centroid_shift_l2=float(np.linalg.norm(np.asarray(exp_c) - vis_c_arr)),
                        occluder_clearance_enforced=True,
                        hidden_geometry_uncertainty=zs_pred.shape_completion_uncertainty,
                        inferred_points_path=inf_path,
                    )
                else:
                    # Fallback in ZS3 (or non-strict ZS2) to VGGT occlusion-aware completion / observed geometry.
                    if mode == ZeroShapeComparisonMode.ZS3_VGGT_ZEROSHAPE_HYBRID.value:
                        inf_record, hid_pts, exp_c, exp_e = vggt_inf_rec, vggt_hid_pts, vggt_exp_c, vggt_exp_e
                        if len(hid_pts) > 0:
                            np.savez_compressed(inf_pts_dir / f"{oid}_inferred.npz", points=hid_pts)
                            inf_record.inferred_points_path = str(Path("inferred_points") / f"{oid}_inferred.npz")
                    else:
                        inf_record = InferredGeometryRecord(
                            active=False,
                            completion_method=f"zeroshape_{zs_pred.status}",
                            hidden_geometry_uncertainty={"diagnostic": zs_pred.diagnostic_note},
                        )
                        exp_c = list(obs_record.visible_centroid)
                        exp_e = list(obs_record.visible_extent)

                results[oid] = OcclusionAwareObject3D(
                    id=oid,
                    label=label,
                    bbox=bbox,
                    visibility_estimate=vis_est,
                    observed=obs_record,
                    inferred=inf_record,
                    exported_centroid=exp_c,
                    exported_extent=exp_e,
                    export_policy=mode,
                    occlusion_ratio=occ_ratio,
                    amodal_bbox=amo_bbox,
                )
                per_object_diag[oid] = {
                    "zeroshape_status": zs_pred.status,
                    "selected_completion": inf_record.completion_method,
                    "registration_scale": zs_pred.registration_scale,
                    "registration_residual_l2": zs_pred.registration_residual_l2,
                    "shape_completion_uncertainty": zs_pred.shape_completion_uncertainty,
                }
        finally:
            self._zeroshape.unload_model()

        Stage04OcclusionAwareGeometry._canonicalize_labels(results)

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
            "export_policy": mode,
            "objects": {oid: obj.to_journal_dict() for oid, obj in results.items()},
            "num_objects": len(results),
            "timestamp": ts,
        }
        (output_dir / "objects_3d_journal.json").write_text(json.dumps(journal_payload, indent=2), encoding="utf-8")

        comp_meta = {
            "schema_version": "1.1-journal",
            "mode": mode,
            "zeroshape_availability": self._zeroshape.check_availability(),
            "num_objects": len(results),
            "objects": per_object_diag,
            "timestamp": ts,
        }
        (output_dir / "zeroshape_comparison.json").write_text(json.dumps(comp_meta, indent=2), encoding="utf-8")
        return comp_meta
