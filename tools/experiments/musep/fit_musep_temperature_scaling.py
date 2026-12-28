"""Fit post-hoc per-source TemperatureScaler parameters on a held-out MuSeP validation split."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.datasets.base import ObjectAmodalAnnotation
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.musep.uncertainty.calibration_methods import TemperatureScaler
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.utils.umeyama_alignment import apply_alignment, umeyama_alignment

logger = logging.getLogger(__name__)


def _load_mask(path: Path, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit MuSeP per-source temperature scaling on calibration split")
    parser.add_argument("--run_dir", type=Path, required=True, help="Directory of uncalibrated MuSeP runs")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--max_images", type=int, default=500)
    parser.add_argument("--output_json", type=Path, default=Path("checkpoints/calibration/musep_temperatures.json"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    adapter = build_dataset_adapter(args.dataset, base_cfg)

    obs_pairs: Dict[str, List[Tuple[float, int]]] = {
        "segmentation": [],
        "amodal": [],
        "depth": [],
        "geometry": [],
        "existence": [],
        "shape": [],
        "color": [],
        "material": [],
        "size": [],
    }

    for img_id, _ in adapter.iter_inference_images(args.split, max_images=args.max_images):
        idir = args.run_dir / img_id
        upath = idir / "04_object_registry" / "musep_uncertainty.json"
        mpath = idir / "01_masks" / "masks.json"
        if not upath.is_file() or not mpath.is_file():
            continue
        gt = adapter.load_image_amodal_gt(img_id, args.split, allow_ground_truth=True)
        if gt is None or not gt.objects:
            continue

        u_objs = json.loads(upath.read_text(encoding="utf-8")).get("objects", {})
        mp = json.loads(mpath.read_text(encoding="utf-8"))
        hw = (int(mp["image_size"][0]), int(mp["image_size"][1]))
        pred_masks = {
            m["id"]: arr
            for m in mp.get("masks", [])
            if (arr := _load_mask(idir / "01_masks" / m.get("mask_path", ""), hw)) is not None
        }
        obj3d = json.loads((idir / "03_geometry" / "objects_3d.json").read_text(encoding="utf-8")).get("objects", {})

        pids = sorted(u_objs.keys())
        if not pids:
            continue
        cost = np.full((len(pids), len(gt.objects)), 1e6, dtype=np.float64)
        iou_mat = np.zeros((len(pids), len(gt.objects)), dtype=np.float64)
        for i, pid in enumerate(pids):
            pm = pred_masks.get(pid)
            for j, gobj in enumerate(gt.objects):
                if pm is not None and gobj.visible_mask is not None:
                    union = int((pm | gobj.visible_mask).sum())
                    iou = int((pm & gobj.visible_mask).sum()) / float(max(union, 1))
                    iou_mat[i, j] = iou
                    if iou > 0.05:
                        cost[i, j] = 1.0 - iou

        ri, ci = linear_sum_assignment(cost)
        matched_pids = set()
        scene_pred_pts, scene_gt_pts, scene_matched_ids = [], [], []

        for r, c in zip(ri, ci):
            if cost[r, c] >= 1e5:
                continue
            pid = pids[r]
            gobj: ObjectAmodalAnnotation = gt.objects[c]
            u = u_objs[pid]
            matched_pids.add(pid)

            seg_c = float(u["segmentation_uncertainty"]["calibrated_segmentation_confidence"])
            obs_pairs["segmentation"].append((seg_c, int(iou_mat[r, c] >= 0.50)))
            obs_pairs["existence"].append((float(u["object_existence_uncertainty"]["raw_existence_score"]), 1))

            am_u = u["amodal_completion_uncertainty"]
            if am_u.get("active") and gobj.occlusion_ratio_gt is not None:
                am_path = idir / "01_masks" / "amodal_masks.json"
                if am_path.is_file():
                    am_by_id = {o["id"]: o for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", [])}
                    p_occ = am_by_id.get(pid, {}).get("amodal", {}).get("occlusion_ratio")
                    if p_occ is not None:
                        obs_pairs["amodal"].append(
                            (float(am_u["raw_amodal_confidence"]), int(abs(float(p_occ) - float(gobj.occlusion_ratio_gt)) <= 0.12))
                        )

            for aname in ("shape", "color", "material", "size"):
                au = u["attribute_uncertainty"][aname]
                gval = gobj.attributes.get(aname)
                pval = au.get("predicted_value")
                if gval and pval:
                    obs_pairs[aname].append((float(au["raw_confidence"]), int(str(pval).lower() == str(gval).lower())))

            gt_3d = (gobj.pose_3d or {}).get("3d_coords")
            p_3d = obj3d.get(pid, {}).get("centroid")
            if gt_3d is not None and p_3d is not None:
                scene_pred_pts.append(np.asarray(p_3d, dtype=np.float64))
                scene_gt_pts.append(np.asarray(gt_3d, dtype=np.float64))
                scene_matched_ids.append(pid)

        for pid in pids:
            if pid not in matched_pids:
                obs_pairs["existence"].append((float(u_objs[pid]["object_existence_uncertainty"]["raw_existence_score"]), 0))

        if len(scene_pred_pts) >= 3:
            p_arr = np.stack(scene_pred_pts, axis=0)
            g_arr = np.stack(scene_gt_pts, axis=0)
            sc, rot, tr = umeyama_alignment(p_arr, g_arr, estimate_scale=True)
            al = apply_alignment(p_arr, sc, rot, tr)
            l2_err = np.linalg.norm(al - g_arr, axis=1)
            z_err = np.abs(al[:, 2] - g_arr[:, 2])
            for idx, pid in enumerate(scene_matched_ids):
                u = u_objs[pid]
                obs_pairs["geometry"].append(
                    (float(u["geometric_uncertainty"]["calibrated_geometry_confidence"]), int(l2_err[idx] <= 0.45))
                )
                obs_pairs["depth"].append(
                    (float(u["depth_uncertainty"]["calibrated_depth_confidence"]), int(z_err[idx] <= 0.35))
                )

    scaler = TemperatureScaler()
    for src, rows in obs_pairs.items():
        if rows:
            confs = [r[0] for r in rows]
            ys = [r[1] for r in rows]
            t_val = scaler.fit_binary_head(src, confs, ys)
            logger.info("Fitted T[%s] = %.4f (N=%d)", src, t_val, len(rows))

    scaler.save_json(args.output_json)
    logger.info("Saved fitted temperatures -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
