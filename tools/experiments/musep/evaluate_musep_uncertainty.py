"""Evaluate MuSeP decoupled uncertainty calibration (`ECE`, `Brier`, reliability diagrams, accuracy-at-threshold)."""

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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.datasets.base import ObjectAmodalAnnotation
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.musep.uncertainty.evaluation_plots import (
    compute_binary_calibration_metrics,
    render_accuracy_at_threshold_curve,
    render_reliability_diagram,
)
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


def evaluate_uncertainty_dir(
    run_root: Path,
    dataset_name: str,
    split: str,
    base_cfg: Dict[str, Any],
    plots_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    adapter = build_dataset_adapter(dataset_name, base_cfg)
    buckets: Dict[str, List[Tuple[float, int]]] = {
        "segmentation": [],
        "amodal_completion": [],
        "depth": [],
        "geometry": [],
        "object_existence": [],
        "attribute_shape": [],
        "attribute_color": [],
        "attribute_material": [],
        "attribute_size": [],
    }
    runtimes: List[float] = []
    vram_peaks: List[float] = []
    n_images = 0

    for img_id, _ in adapter.iter_inference_images(split):
        idir = run_root / img_id
        reg_path = idir / "04_object_registry" / "object_registry.json"
        upath = idir / "04_object_registry" / "musep_uncertainty.json"
        mpath = idir / "01_masks" / "masks.json"
        if not reg_path.is_file() or not mpath.is_file():
            continue

        gt = adapter.load_image_amodal_gt(img_id, split, allow_ground_truth=True)
        if gt is None or not gt.objects:
            continue
        n_images += 1

        mf = idir / "musep_run_manifest.json"
        if mf.is_file():
            md = json.loads(mf.read_text(encoding="utf-8"))
            runtimes.append(float(md.get("runtime_total_s", 0.0)))
            vram_peaks.append(float(md.get("gpu_peak_mb", 0.0)))

        reg_objs = json.loads(reg_path.read_text(encoding="utf-8")).get("objects", {})
        u_objs = json.loads(upath.read_text(encoding="utf-8")).get("objects", {}) if upath.is_file() else {}
        mp = json.loads(mpath.read_text(encoding="utf-8"))
        hw = (int(mp["image_size"][0]), int(mp["image_size"][1]))
        masks_meta = {m["id"]: m for m in mp.get("masks", [])}
        pred_masks = {
            m["id"]: arr
            for m in mp.get("masks", [])
            if (arr := _load_mask(idir / "01_masks" / m.get("mask_path", ""), hw)) is not None
        }

        pids = sorted(reg_objs.keys())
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
        scene_pred_pts, scene_gt_pts, scene_ids = [], [], []

        am_by_id: Dict[str, dict] = {}
        am_path = idir / "01_masks" / "amodal_masks.json"
        if am_path.is_file():
            am_by_id = {o["id"]: o for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", [])}

        for r, c in zip(ri, ci):
            if cost[r, c] >= 1e5:
                continue
            pid = pids[r]
            gobj: ObjectAmodalAnnotation = gt.objects[c]
            robj = reg_objs[pid]
            uobj = u_objs.get(pid)
            matched_pids.add(pid)

            seg_conf = (
                float(uobj["segmentation_uncertainty"]["calibrated_segmentation_confidence"])
                if uobj and uobj["segmentation_uncertainty"].get("enabled")
                else float(masks_meta.get(pid, {}).get("sam_score", 0.90))
            )
            buckets["segmentation"].append((seg_conf, int(iou_mat[r, c] >= 0.50)))

            ex_conf = (
                float(uobj["object_existence_uncertainty"]["calibrated_existence_probability"])
                if uobj and uobj["object_existence_uncertainty"].get("enabled")
                else float(robj.get("confidence", {}).get("existence", 0.85))
            )
            buckets["object_existence"].append((ex_conf, 1))

            if uobj and uobj["amodal_completion_uncertainty"].get("active") and gobj.occlusion_ratio_gt is not None:
                p_occ = am_by_id.get(pid, {}).get("amodal", {}).get("occlusion_ratio")
                if p_occ is not None:
                    buckets["amodal_completion"].append(
                        (
                            float(uobj["amodal_completion_uncertainty"]["calibrated_amodal_confidence"]),
                            int(abs(float(p_occ) - float(gobj.occlusion_ratio_gt)) <= 0.12),
                        )
                    )

            for aname in ("shape", "color", "material", "size"):
                gval = gobj.attributes.get(aname)
                pval = robj.get(aname)
                if not gval or not pval:
                    continue
                if uobj and uobj["attribute_uncertainty"].get("enabled"):
                    aconf = float(uobj["attribute_uncertainty"][aname]["calibrated_confidence"])
                else:
                    aconf = float(robj.get("confidence", {}).get(aname, 0.75))
                buckets[f"attribute_{aname}"].append((aconf, int(str(pval).lower() == str(gval).lower())))

            gt_3d = (gobj.pose_3d or {}).get("3d_coords")
            p_3d = robj.get("centroid")
            if gt_3d is not None and p_3d is not None:
                scene_pred_pts.append(np.asarray(p_3d, dtype=np.float64))
                scene_gt_pts.append(np.asarray(gt_3d, dtype=np.float64))
                scene_ids.append(pid)

        for pid in pids:
            if pid not in matched_pids:
                uobj = u_objs.get(pid)
                robj = reg_objs[pid]
                ex_conf = (
                    float(uobj["object_existence_uncertainty"]["calibrated_existence_probability"])
                    if uobj and uobj["object_existence_uncertainty"].get("enabled")
                    else float(robj.get("confidence", {}).get("existence", 0.85))
                )
                buckets["object_existence"].append((ex_conf, 0))

        if len(scene_pred_pts) >= 3:
            p_arr = np.stack(scene_pred_pts, axis=0)
            g_arr = np.stack(scene_gt_pts, axis=0)
            sc, rot, tr = umeyama_alignment(p_arr, g_arr, estimate_scale=True)
            al = apply_alignment(p_arr, sc, rot, tr)
            l2_err = np.linalg.norm(al - g_arr, axis=1)
            z_err = np.abs(al[:, 2] - g_arr[:, 2])
            for idx, pid in enumerate(scene_ids):
                uobj = u_objs.get(pid)
                robj = reg_objs[pid]
                g_conf = (
                    float(uobj["geometric_uncertainty"]["calibrated_geometry_confidence"])
                    if uobj and uobj["geometric_uncertainty"].get("enabled")
                    else float(robj.get("geometry_reliability", 0.5))
                )
                d_conf = (
                    float(uobj["depth_uncertainty"]["calibrated_depth_confidence"])
                    if uobj and uobj["depth_uncertainty"].get("enabled")
                    else float(robj.get("geometry_reliability", 0.5))
                )
                buckets["geometry"].append((g_conf, int(l2_err[idx] <= 0.45)))
                buckets["depth"].append((d_conf, int(z_err[idx] <= 0.35)))

    sources_report: Dict[str, Any] = {}
    plot_files: Dict[str, Dict[str, str]] = {}
    for src_name, rows in buckets.items():
        metrics = compute_binary_calibration_metrics(
            [r[0] for r in rows],
            [r[1] for r in rows],
        )
        sources_report[src_name] = metrics
        if plots_dir is not None and metrics["num_samples"] > 0:
            rel_png = render_reliability_diagram(metrics, src_name, plots_dir / f"reliability_diagram_{src_name}.png")
            thr_png = render_accuracy_at_threshold_curve(
                metrics, src_name, plots_dir / f"accuracy_at_threshold_{src_name}.png"
            )
            plot_files[src_name] = {
                "reliability_diagram": str(rel_png) if rel_png else "",
                "accuracy_at_threshold": str(thr_png) if thr_png else "",
            }

    return {
        "evaluated_images": n_images,
        "decoupled_calibration": sources_report,
        "plots": plot_files,
        "efficiency": {
            "mean_runtime_s": round(float(np.mean(runtimes)), 4) if runtimes else None,
            "peak_gpu_memory_mb": round(float(max(vram_peaks)), 2) if vram_peaks else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MuSeP decoupled uncertainty & calibration (A0 vs A3)")
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs of LABEL=PATH, e.g. A0=outputs/a0 A3=outputs/a3")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--plots_dir", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    report: Dict[str, Any] = {}
    for spec in args.runs:
        if "=" not in spec:
            raise SystemExit(f"Expected LABEL=PATH, got {spec!r}")
        label, path_str = spec.split("=", 1)
        pdir = (args.plots_dir / label) if args.plots_dir is not None else None
        report[label] = evaluate_uncertainty_dir(Path(path_str).resolve(), args.dataset, args.split, base_cfg, pdir)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved uncertainty calibration report -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
