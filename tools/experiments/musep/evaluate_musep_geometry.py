"""Evaluate MuSeP Occlusion-Aware Monocular Geometry runs (A0 vs A2 vs A4 & component ablations)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.datasets.base import ObjectAmodalAnnotation
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.musep.geometry.metrics import evaluate_matched_3d_geometry
from graphspar3d.pipeline_io.config import load_merged_config

logger = logging.getLogger(__name__)


def _load_mask(path: Path, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


def _match_objects(
    pred_objs: Dict[str, dict],
    pred_masks: Dict[str, np.ndarray],
    gt_objs: List[ObjectAmodalAnnotation],
    max_dist_px: float = 28.0,
) -> List[Tuple[dict, ObjectAmodalAnnotation]]:
    pids = sorted(pred_objs.keys())
    if not pids or not gt_objs:
        return []
    cost = np.full((len(pids), len(gt_objs)), 1e6, dtype=np.float64)
    for i, pid in enumerate(pids):
        pobj = pred_objs[pid]
        pm = pred_masks.get(pid)
        bb = pobj.get("bbox", [0, 0, 1, 1])
        cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        for j, gobj in enumerate(gt_objs):
            if pm is not None and gobj.visible_mask is not None:
                union = int((pm | gobj.visible_mask).sum())
                iou = int((pm & gobj.visible_mask).sum()) / float(max(union, 1))
                if iou > 0.05:
                    cost[i, j] = 1.0 - iou
            elif gobj.pixel_center is not None:
                d = float(np.hypot(cx - gobj.pixel_center[0], cy - gobj.pixel_center[1]))
                if d <= max_dist_px:
                    cost[i, j] = d / max_dist_px
    ri, ci = linear_sum_assignment(cost)
    return [(pred_objs[pids[r]], gt_objs[c]) for r, c in zip(ri, ci) if cost[r, c] < 1e5]


def evaluate_geometry_dir(
    run_root: Path,
    dataset_name: str,
    split: str,
    base_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    adapter = build_dataset_adapter(dataset_name, base_cfg)
    exp_l2_all: List[float] = []
    obs_l2_all: List[float] = []
    depth_mae_all: List[float] = []
    extent_mae_all: List[float] = []
    occ_exp_l2: List[float] = []
    occ_obs_l2: List[float] = []
    size_hits = size_total = 0
    occ_size_hits = occ_size_total = 0
    runtimes: List[float] = []
    vram_peaks: List[float] = []
    n_images = 0

    for img_id, _ in adapter.iter_inference_images(split):
        idir = run_root / img_id
        j_obj3d = idir / "03_geometry" / "objects_3d_journal.json"
        v1_obj3d = idir / "03_geometry" / "objects_3d.json"
        masks_json = idir / "01_masks" / "masks.json"
        if not masks_json.is_file() or (not j_obj3d.is_file() and not v1_obj3d.is_file()):
            continue

        gt = adapter.load_image_amodal_gt(img_id, split, allow_ground_truth=True)
        if gt is None:
            continue
        n_images += 1

        mf = idir / "musep_run_manifest.json"
        if mf.is_file():
            mdata = json.loads(mf.read_text(encoding="utf-8"))
            runtimes.append(float(mdata.get("runtime_total_s", 0.0)))
            vram_peaks.append(float(mdata.get("gpu_peak_mb", 0.0)))

        obj3d_payload = json.loads((j_obj3d if j_obj3d.is_file() else v1_obj3d).read_text(encoding="utf-8"))
        pred_objs = obj3d_payload.get("objects", {})
        mp = json.loads(masks_json.read_text(encoding="utf-8"))
        hw = (int(mp["image_size"][0]), int(mp["image_size"][1]))
        pred_masks = {
            m["id"]: m_arr
            for m in mp.get("masks", [])
            if (m_arr := _load_mask(idir / "01_masks" / m.get("mask_path", ""), hw)) is not None
        }

        attrs_by_id: Dict[str, dict] = {}
        ap = idir / "02_attributes" / "attributes.json"
        if ap.is_file():
            attrs_by_id = {a["id"]: a for a in json.loads(ap.read_text(encoding="utf-8")).get("objects", [])}

        matches = _match_objects(pred_objs, pred_masks, gt.objects)
        scene_geo = evaluate_matched_3d_geometry(matches, allow_ground_truth=True)
        if scene_geo is not None:
            exp_l2_all.append(scene_geo["exported_centroid_l2_mean"])
            obs_l2_all.append(scene_geo["observed_only_centroid_l2_mean"])
            depth_mae_all.append(scene_geo["exported_depth_mae"])
            extent_mae_all.append(scene_geo["scaled_lateral_extent_mae"])
            if scene_geo["occluded_exported_centroid_l2"] is not None:
                occ_exp_l2.append(scene_geo["occluded_exported_centroid_l2"])
            if scene_geo["occluded_observed_centroid_l2"] is not None:
                occ_obs_l2.append(scene_geo["occluded_observed_centroid_l2"])

        for pobj, gobj in matches:
            pid = pobj["id"]
            psize = str(attrs_by_id.get(pid, {}).get("size", "")).lower()
            gsize = str(gobj.attributes.get("size", "")).lower()
            if psize and gsize:
                size_total += 1
                hit = int(psize == gsize)
                size_hits += hit
                if (gobj.occlusion_ratio_gt or 0.0) >= 0.05:
                    occ_size_total += 1
                    occ_size_hits += hit

    return {
        "evaluated_images": n_images,
        "geometry_3d": {
            "exported_centroid_l2_mean": round(float(np.mean(exp_l2_all)), 5) if exp_l2_all else None,
            "observed_only_centroid_l2_mean": round(float(np.mean(obs_l2_all)), 5) if obs_l2_all else None,
            "exported_depth_mae": round(float(np.mean(depth_mae_all)), 5) if depth_mae_all else None,
            "scaled_lateral_extent_mae": round(float(np.mean(extent_mae_all)), 5) if extent_mae_all else None,
            "occluded_subset_exported_centroid_l2": round(float(np.mean(occ_exp_l2)), 5) if occ_exp_l2 else None,
            "occluded_subset_observed_centroid_l2": round(float(np.mean(occ_obs_l2)), 5) if occ_obs_l2 else None,
        },
        "size_attribute": {
            "overall_size_accuracy": round(size_hits / size_total, 4) if size_total else None,
            "occluded_subset_size_accuracy": round(occ_size_hits / occ_size_total, 4) if occ_size_total else None,
        },
        "efficiency": {
            "mean_runtime_s": round(float(np.mean(runtimes)), 4) if runtimes else None,
            "peak_gpu_memory_mb": round(float(max(vram_peaks)), 2) if vram_peaks else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MuSeP geometry runs (A0/A2/A4)")
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs of LABEL=PATH, e.g. A0=outputs/a0 A2=outputs/a2")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    report: Dict[str, Any] = {}
    for spec in args.runs:
        if "=" not in spec:
            raise SystemExit(f"Expected LABEL=PATH, got {spec!r}")
        label, path_str = spec.split("=", 1)
        report[label] = evaluate_geometry_dir(Path(path_str).resolve(), args.dataset, args.split, base_cfg)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved geometry evaluation -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
