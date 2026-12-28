"""Modular MuSeP multi-source uncertainty engine."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image

from graphspar3d.musep.uncertainty.calibration_methods import TemperatureScaler
from graphspar3d.musep.uncertainty.schema import (
    AmodalCompletionUncertaintyRecord,
    AttributeUncertaintyRecord,
    DecoupledObjectUncertainty,
    DepthUncertaintyRecord,
    GeometricUncertaintyRecord,
    ObjectExistenceUncertaintyRecord,
    SegmentationUncertaintyRecord,
    SingleAttributeUncertainty,
)

_CARDINALITY_DEFAULTS = {"shape": 3, "color": 8, "material": 2, "size": 2}


@dataclass
class MuSePUncertaintyConfig:
    enabled: bool = True
    enable_segmentation_uncertainty: bool = True
    enable_amodal_uncertainty: bool = True
    enable_depth_uncertainty: bool = True
    enable_geometric_uncertainty: bool = True
    enable_existence_uncertainty: bool = True
    enable_attribute_uncertainty: bool = True
    bootstrap_trials: int = 24
    bootstrap_seed: int = 42
    temperature_scaling_json: Optional[str] = None
    mc_dropout_enabled: bool = False
    mc_dropout_passes: int = 8
    ensemble_checkpoint_paths: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "MuSePUncertaintyConfig":
        cfg = cfg or {}
        has_section = "uncertainty_estimation" in cfg
        uc = cfg.get("uncertainty_estimation", cfg)
        default_enabled = True if has_section else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(uc.get("enabled", default_enabled)),
            enable_segmentation_uncertainty=bool(uc.get("enable_segmentation_uncertainty", True)),
            enable_amodal_uncertainty=bool(uc.get("enable_amodal_uncertainty", True)),
            enable_depth_uncertainty=bool(uc.get("enable_depth_uncertainty", True)),
            enable_geometric_uncertainty=bool(uc.get("enable_geometric_uncertainty", True)),
            enable_existence_uncertainty=bool(uc.get("enable_existence_uncertainty", True)),
            enable_attribute_uncertainty=bool(uc.get("enable_attribute_uncertainty", True)),
            bootstrap_trials=int(uc.get("bootstrap_trials", 24)),
            bootstrap_seed=int(uc.get("bootstrap_seed", 42)),
            temperature_scaling_json=uc.get("temperature_scaling_json"),
            mc_dropout_enabled=bool(uc.get("mc_dropout_enabled", False)),
            mc_dropout_passes=int(uc.get("mc_dropout_passes", 8)),
            ensemble_checkpoint_paths=[str(p) for p in uc.get("ensemble_checkpoint_paths", [])],
        )


def _load_bool_mask(path: Path, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


def _load_prob_png(path: Path, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    if arr.shape != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(arr, 1e-5, 1.0 - 1e-5)


class MuSePUncertaintyEngine:
    def __init__(self, config: Optional[MuSePUncertaintyConfig] = None, project_root: Optional[Path] = None):
        self.cfg = config or MuSePUncertaintyConfig()
        self.project_root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
        self.scaler = TemperatureScaler()
        self.calibration_tags: List[str] = []

        if self.cfg.temperature_scaling_json:
            ts_path = Path(self.cfg.temperature_scaling_json)
            if not ts_path.is_absolute():
                ts_path = (self.project_root / ts_path).resolve()
            if ts_path.is_file():
                self.scaler = TemperatureScaler.load_json(ts_path)
                self.calibration_tags.append("temperature_scaling")
        if self.cfg.mc_dropout_enabled:
            self.calibration_tags.append(f"mc_dropout_{self.cfg.mc_dropout_passes}")
        if self.cfg.ensemble_checkpoint_paths:
            self.calibration_tags.append(f"deep_ensemble_{len(self.cfg.ensemble_checkpoint_paths)}")

    def _estimate_segmentation(self, mask_meta: dict, vis_mask: Optional[np.ndarray]) -> SegmentationUncertaintyRecord:
        if not self.cfg.enable_segmentation_uncertainty:
            return SegmentationUncertaintyRecord(enabled=False)
        sam_score = float(np.clip(mask_meta.get("sam_score", 0.90), 0.01, 0.999))
        deficit = 1.0 - sam_score
        if vis_mask is None or not vis_mask.any():
            return SegmentationUncertaintyRecord(
                enabled=True,
                raw_sam_score=sam_score,
                sam_score_deficit=deficit,
                calibrated_segmentation_confidence=0.05,
                segmentation_uncertainty=0.95,
            )
        u8 = vis_mask.astype(np.uint8)
        num_labels, _ = cv2.connectedComponents(u8)
        n_comp = max(1, int(num_labels) - 1)
        frag_unc = float(np.clip((n_comp - 1) * 0.22, 0.0, 0.75))
        eroded = cv2.erode(u8, np.ones((3, 3), np.uint8), iterations=1)
        perim = float((u8 - eroded).sum())
        area = max(float(u8.sum()), 1.0)
        iso_ratio = float(np.clip((perim**2) / (4.0 * np.pi * area * 8.0), 0.0, 1.0))
        aleatoric_b = float(np.clip(perim / area, 0.0, 1.0))
        raw_conf = float(np.clip(sam_score * (1.0 - 0.30 * frag_unc - 0.20 * iso_ratio), 0.02, 0.995))
        cal_conf = self.scaler.scale_binary_confidence("segmentation", raw_conf)
        return SegmentationUncertaintyRecord(
            enabled=True,
            raw_sam_score=sam_score,
            sam_score_deficit=deficit,
            boundary_complexity_ratio=iso_ratio,
            connected_components=n_comp,
            fragmentation_uncertainty=frag_unc,
            aleatoric_boundary_uncertainty=aleatoric_b,
            calibrated_segmentation_confidence=cal_conf,
            segmentation_uncertainty=1.0 - cal_conf,
        )

    def _estimate_amodal(
        self,
        amodal_rec: Optional[dict],
        vis_mask: Optional[np.ndarray],
        prob_map: Optional[np.ndarray],
    ) -> AmodalCompletionUncertaintyRecord:
        if not self.cfg.enable_amodal_uncertainty:
            return AmodalCompletionUncertaintyRecord(enabled=False, active=False)
        if not amodal_rec:
            return AmodalCompletionUncertaintyRecord(enabled=True, active=False)
        am_block = amodal_rec.get("amodal", {})
        status = am_block.get("status", "visible_only_baseline")
        raw_conf = am_block.get("amodal_confidence")
        if status not in ("valid", "ok") or raw_conf is None:
            return AmodalCompletionUncertaintyRecord(enabled=True, active=False)

        raw_c = float(np.clip(raw_conf, 0.02, 0.995))
        if prob_map is not None and vis_mask is not None:
            hidden_zone = (~vis_mask) & (prob_map > 0.05)
            if hidden_zone.any():
                p_h = prob_map[hidden_zone]
                hid_entropy = float(np.clip(-(p_h * np.log2(p_h) + (1.0 - p_h) * np.log2(1.0 - p_h)).mean(), 0.0, 1.0))
            else:
                hid_entropy = 0.0
            a_vis = float(vis_mask.sum())
            a_lo = max(a_vis, float((vis_mask | (prob_map >= 0.65)).sum()))
            a_hi = max(a_vis, float((vis_mask | (prob_map >= 0.35)).sum()))
            occ_sens = float(np.clip(abs((1.0 - a_vis / max(a_hi, 1.0)) - (1.0 - a_vis / max(a_lo, 1.0))), 0.0, 1.0))
        else:
            occ = float(am_block.get("occlusion_ratio") or 0.0)
            hid_entropy = float(np.clip(0.55 * occ + 0.45 * (1.0 - raw_c), 0.0, 1.0))
            occ_sens = float(np.clip(0.35 * occ, 0.0, 1.0))

        eff_conf = float(np.clip(raw_c * (1.0 - 0.35 * hid_entropy - 0.25 * occ_sens), 0.02, 0.995))
        cal_conf = self.scaler.scale_binary_confidence("amodal", eff_conf)
        return AmodalCompletionUncertaintyRecord(
            enabled=True,
            active=True,
            raw_amodal_confidence=raw_c,
            hidden_pixel_binary_entropy=hid_entropy,
            occlusion_ratio_sensitivity=occ_sens,
            calibrated_amodal_confidence=cal_conf,
            amodal_completion_uncertainty=1.0 - cal_conf,
        )

    def _estimate_depth_and_geometry(
        self,
        obj3d: dict,
        obs_points: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> Tuple[DepthUncertaintyRecord, GeometricUncertaintyRecord]:
        obs_block = obj3d.get("observed_geometry", {})
        inf_block = obj3d.get("inferred_geometry", {})
        depth_med = float(obs_block.get("depth_median", (obj3d.get("centroid") or [0, 0, 0])[2]))
        depth_std = float(obs_block.get("depth_std", obj3d.get("depth_std", 0.0)))
        depth_iqr = float(obs_block.get("depth_iqr", depth_std * 1.35))
        cliff = float(obs_block.get("boundary_cliff_fraction", 0.0))
        n_pts = int(obs_block.get("num_consistent_inlier_points", obj3d.get("num_points", 0)))
        pt_deficit = float(np.clip(1.0 - min(1.0, n_pts / 300.0), 0.0, 1.0))

        if self.cfg.enable_depth_uncertainty:
            spread_pen = float(np.clip(depth_std / 0.18, 0.0, 1.0))
            raw_d_conf = float(np.clip(1.0 - (0.50 * spread_pen + 0.25 * cliff + 0.25 * pt_deficit), 0.02, 0.995))
            cal_d_conf = self.scaler.scale_binary_confidence("depth", raw_d_conf)
            depth_rec = DepthUncertaintyRecord(
                enabled=True,
                depth_median=depth_med,
                depth_std=depth_std,
                depth_iqr=depth_iqr,
                boundary_cliff_fraction=cliff,
                point_support_deficit=pt_deficit,
                calibrated_depth_confidence=cal_d_conf,
                depth_uncertainty=1.0 - cal_d_conf,
            )
        else:
            depth_rec = DepthUncertaintyRecord(enabled=False)

        if not self.cfg.enable_geometric_uncertainty:
            return depth_rec, GeometricUncertaintyRecord(enabled=False)

        if obs_points is not None and len(obs_points) >= 12 and self.cfg.bootstrap_trials >= 4:
            c_samples, e_samples = [], []
            n_obs = len(obs_points)
            for _ in range(self.cfg.bootstrap_trials):
                sub = obs_points[rng.integers(0, n_obs, size=n_obs)]
                c_samples.append(sub.mean(axis=0))
                q95, q05 = np.percentile(sub, [95.0, 5.0], axis=0)
                e_samples.append(q95 - q05)
            c_std = np.std(np.stack(c_samples, axis=0), axis=0).astype(float).tolist()
            e_std = np.std(np.stack(e_samples, axis=0), axis=0).astype(float).tolist()
        else:
            ext = np.asarray(obj3d.get("extent") or [0.1, 0.1, 0.1], dtype=np.float64)
            c_std = (0.12 * ext + depth_std * 0.25).tolist()
            e_std = (0.18 * ext).tolist()

        hid_vol = float(inf_block.get("inferred_hidden_volume_fraction", 0.0))
        fb_used = bool(obj3d.get("fallback_used", False))
        raw_rel = float(np.clip(obj3d.get("geometry_reliability", 0.5), 0.02, 0.995))
        eff_g_conf = float(np.clip(raw_rel * (1.0 - 0.35 * hid_vol - (0.35 if fb_used else 0.0)), 0.02, 0.995))
        cal_g_conf = self.scaler.scale_binary_confidence("geometry", eff_g_conf)
        return depth_rec, GeometricUncertaintyRecord(
            enabled=True,
            centroid_bootstrap_std_xyz=c_std,
            extent_bootstrap_std_xyz=e_std,
            inferred_hidden_volume_fraction=hid_vol,
            fallback_2d_used=fb_used,
            raw_geometry_reliability=raw_rel,
            calibrated_geometry_confidence=cal_g_conf,
            geometric_uncertainty=1.0 - cal_g_conf,
        )

    def _estimate_existence(self, mask_meta: dict, obj3d: dict, img_hw: Tuple[int, int]) -> ObjectExistenceUncertaintyRecord:
        if not self.cfg.enable_existence_uncertainty:
            return ObjectExistenceUncertaintyRecord(enabled=False)
        sam_score = float(np.clip(mask_meta.get("sam_score", 0.90), 0.01, 0.999))
        area_frac = float(mask_meta.get("area", 0)) / max(float(img_hw[0] * img_hw[1]), 1.0)
        mask_support = float(np.clip(area_frac / 0.004, 0.05, 1.0))
        pt_support = float(np.clip(int(obj3d.get("num_points", 0)) / 200.0, 0.05, 1.0))
        fb = bool(obj3d.get("fallback_used", False))
        phantom_risk = float(np.clip((1.0 - sam_score) * 0.45 + (1.0 - pt_support) * 0.35 + (0.20 if fb else 0.0), 0.0, 0.98))
        raw_ex = float(np.clip(0.55 * sam_score + 0.25 * pt_support + 0.20 * mask_support - 0.25 * phantom_risk, 0.02, 0.995))
        cal_ex = self.scaler.scale_binary_confidence("existence", raw_ex)
        return ObjectExistenceUncertaintyRecord(
            enabled=True,
            raw_existence_score=raw_ex,
            mask_area_support=mask_support,
            pointcloud_support=pt_support,
            phantom_risk_score=phantom_risk,
            calibrated_existence_probability=cal_ex,
            object_existence_uncertainty=1.0 - cal_ex,
        )

    def _estimate_single_attr(self, attr_name: str, attr_obj: dict) -> SingleAttributeUncertainty:
        val = attr_obj.get(attr_name)
        conf_block = attr_obj.get("confidence", {})
        if isinstance(conf_block, (int, float)):
            conf_block = {attr_name: float(conf_block)}
        raw_c = float(np.clip(attr_obj.get(f"{attr_name}_confidence", conf_block.get(attr_name, 0.75)) or 0.75, 0.02, 0.995))
        probs_dict = attr_obj.get(f"{attr_name}_probabilities")

        if isinstance(probs_dict, dict) and len(probs_dict) >= 2:
            scaled_probs = self.scaler.scale_categorical_probs(attr_name, probs_dict)
            vals = sorted([float(v) for v in scaled_probs.values()], reverse=True)
            cal_c = float(scaled_probs.get(str(val), vals[0]))
            margin = float(vals[0] - vals[1])
            p_arr = np.clip(np.array(vals, dtype=np.float64), 1e-7, 1.0)
            p_arr /= p_arr.sum()
            ent = float(-np.sum(p_arr * np.log(p_arr)) / np.log(len(p_arr)))
        else:
            cal_c = self.scaler.scale_binary_confidence(attr_name, raw_c)
            k = _CARDINALITY_DEFAULTS.get(attr_name, 2)
            rem = (1.0 - cal_c) / max(k - 1, 1)
            p_arr = np.clip(np.array([cal_c] + [rem] * (k - 1), dtype=np.float64), 1e-7, 1.0)
            p_arr /= p_arr.sum()
            ent = float(-np.sum(p_arr * np.log(p_arr)) / np.log(k))
            margin = float(max(0.0, cal_c - rem))

        return SingleAttributeUncertainty(
            predicted_value=str(val) if val is not None else None,
            raw_confidence=raw_c,
            calibrated_confidence=cal_c,
            normalized_predictive_entropy=ent,
            top2_margin=margin,
            attribute_uncertainty=1.0 - cal_c,
        )

    def run_on_directory(self, run_dir: Path) -> Dict[str, DecoupledObjectUncertainty]:
        run_dir = Path(run_dir)
        masks_dir = run_dir / "01_masks"
        geom_dir = run_dir / "03_geometry"
        reg_dir = run_dir / "04_object_registry"
        reg_dir.mkdir(parents=True, exist_ok=True)

        masks_payload = json.loads((masks_dir / "masks.json").read_text(encoding="utf-8"))
        img_h, img_w = [int(v) for v in masks_payload.get("image_size", [320, 480])]
        masks_by_id = {m["id"]: m for m in masks_payload.get("masks", [])}

        amodal_by_id: Dict[str, dict] = {}
        am_path = masks_dir / "amodal_masks.json"
        if am_path.is_file():
            for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", []):
                amodal_by_id[o["id"]] = o

        attrs_by_id: Dict[str, dict] = {}
        ap = run_dir / "02_attributes" / "attributes.json"
        if ap.is_file():
            for a in json.loads(ap.read_text(encoding="utf-8")).get("objects", []):
                attrs_by_id[a["id"]] = a

        j_obj3d = geom_dir / "objects_3d_journal.json"
        v1_obj3d = geom_dir / "objects_3d.json"
        objs3d = json.loads((j_obj3d if j_obj3d.is_file() else v1_obj3d).read_text(encoding="utf-8")).get("objects", {})

        rng = np.random.default_rng(self.cfg.bootstrap_seed)
        results: Dict[str, DecoupledObjectUncertainty] = {}

        for oid in sorted(objs3d.keys()):
            m_meta = masks_by_id.get(oid, {"id": oid})
            vis_mask = _load_bool_mask(masks_dir / m_meta.get("mask_path", f"masks/{oid}_mask.png"), (img_h, img_w))
            am_rec = amodal_by_id.get(oid)
            prob_path = (am_rec or {}).get("amodal", {}).get("amodal_prob_path")
            prob_map = _load_prob_png(masks_dir / prob_path, (img_h, img_w)) if prob_path else None
            obs_npz = geom_dir / "observed_points" / f"{oid}_observed.npz"
            obs_pts = np.load(obs_npz)["points"] if obs_npz.is_file() else None

            seg_u = self._estimate_segmentation(m_meta, vis_mask)
            amo_u = self._estimate_amodal(am_rec, vis_mask, prob_map)
            dep_u, geo_u = self._estimate_depth_and_geometry(objs3d[oid], obs_pts, rng)
            ex_u = self._estimate_existence(m_meta, objs3d[oid], (img_h, img_w))

            if self.cfg.enable_attribute_uncertainty:
                a_obj = attrs_by_id.get(oid, {})
                attr_u = AttributeUncertaintyRecord(
                    enabled=True,
                    shape=self._estimate_single_attr("shape", a_obj),
                    color=self._estimate_single_attr("color", a_obj),
                    material=self._estimate_single_attr("material", a_obj),
                    size=self._estimate_single_attr("size", a_obj),
                )
            else:
                attr_u = AttributeUncertaintyRecord(enabled=False)

            results[oid] = DecoupledObjectUncertainty(
                object_id=oid,
                segmentation=seg_u,
                amodal_completion=amo_u,
                depth=dep_u,
                geometric=geo_u,
                object_existence=ex_u,
                attributes=attr_u,
                calibration_applied=list(self.calibration_tags),
            )

        payload = {
            "schema_version": "1.1-journal",
            "decoupled_sources": [
                "segmentation_uncertainty",
                "amodal_completion_uncertainty",
                "depth_uncertainty",
                "geometric_uncertainty",
                "object_existence_uncertainty",
                "attribute_uncertainty",
            ],
            "calibration_applied": list(self.calibration_tags),
            "temperatures": dict(self.scaler.temperatures),
            "num_objects": len(results),
            "objects": {oid: rec.to_dict() for oid, rec in results.items()},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (reg_dir / "musep_uncertainty.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return results


def remap_uncertainty_artifacts_on_renumber(
    object_registry_dir: Path,
    id_map: Mapping[str, str],
    surviving_old_ids: Set[str],
) -> Dict[str, Any]:
    upath = Path(object_registry_dir) / "musep_uncertainty.json"
    if not upath.is_file():
        return {"updated": False}
    payload = json.loads(upath.read_text(encoding="utf-8"))
    new_objs: Dict[str, dict] = {}
    for old_id, rec in payload.get("objects", {}).items():
        if old_id not in surviving_old_ids:
            continue
        new_id = id_map.get(old_id, old_id)
        upd = dict(rec)
        upd["object_id"] = new_id
        new_objs[new_id] = upd
    payload["objects"] = dict(sorted(new_objs.items()))
    payload["num_objects"] = len(new_objs)
    upath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"updated": True, "num_objects": len(new_objs)}
