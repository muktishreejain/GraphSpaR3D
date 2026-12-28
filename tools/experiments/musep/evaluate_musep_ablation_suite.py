"""Comprehensive evaluator for the complete MuSeP A0-A5 & SEV0-SEV2 ablation suite.

Evaluates:
1. Visible segmentation quality (mIoU)
2. Amodal segmentation & inferred occluded-region quality (mIoU)
3. Occlusion ratio estimation error (MAE, RMSE)
4. 4-class Occlusion Severity classification (Accuracy, Macro-F1, Quadratic-Weighted Kappa, Confusion Matrix)
5. Object detection recall, precision, and F1
6. 3D Depth & Geometry error (Umeyama centroid L2, depth MAE, scaled extent MAE)
7. Semantic attribute accuracy (shape, color, material, size)
8. Decoupled 6-source calibration (ECE, Brier score, reliability diagrams, accuracy-at-threshold curves)
9. Single-frame ScanQA protocol metadata & observability coverage (when evaluating `scanqa_single_frame`)
10. Runtime and peak GPU memory
"""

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
from graphspar3d.datasets.scanqa_single_frame_adapter import SINGLE_FRAME_SCANQA_PROTOCOL
from graphspar3d.musep.amodal.severity_interface import OcclusionSeverityThresholds
from graphspar3d.musep.geometry.metrics import evaluate_matched_3d_geometry
from graphspar3d.musep.severity.evaluation import evaluate_severity_predictions
from graphspar3d.musep.uncertainty.evaluation_plots import (
    compute_binary_calibration_metrics,
    render_accuracy_at_threshold_curve,
    render_reliability_diagram,
)
from graphspar3d.pipeline_io.config import load_merged_config

logger = logging.getLogger(__name__)


def _load_mask(path: Path, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


def _mask_iou(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    u = int((a | b).sum())
    if u == 0:
        return 1.0
    return float(int((a & b).sum()) / float(u))


def evaluate_single_ablation_dir(
    run_root: Path,
    dataset_name: str,
    split: str,
    base_cfg: Dict[str, Any],
    *,
    plots_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    adapter = build_dataset_adapter(dataset_name, base_cfg)

    vis_ious: List[float] = []
    amo_ious: List[float] = []
    occ_reg_ious: List[float] = []
    occ_abs_errs: List[float] = []
    occ_sq_errs: List[float] = []

    sev_preds: List[str] = []
    sev_confs: List[float] = []
    sev_gt_ratios: List[float] = []
    active_thresholds = OcclusionSeverityThresholds()

    tp_total = fp_total = fn_total = 0
    exp_l2_all: List[float] = []
    obs_l2_all: List[float] = []
    depth_mae_all: List[float] = []
    extent_mae_all: List[float] = []

    attr_hits = {"shape": 0, "color": 0, "material": 0, "size": 0}
    attr_totals = {"shape": 0, "color": 0, "material": 0, "size": 0}

    cal_buckets: Dict[str, List[Tuple[float, int]]] = {
        "segmentation": [],
        "amodal_completion": [],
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
        mpath = idir / "01_masks" / "masks.json"
        reg_path = idir / "04_object_registry" / "object_registry.json"
        if not mpath.is_file() or not reg_path.is_file():
            continue

        gt = adapter.load_image_amodal_gt(img_id, split, allow_ground_truth=True)
        if gt is None:
            continue
        n_images += 1

        mf = idir / "musep_run_manifest.json"
        if mf.is_file():
            md = json.loads(mf.read_text(encoding="utf-8"))
            runtimes.append(float(md.get("runtime_total_s", 0.0)))
            vram_peaks.append(float(md.get("gpu_peak_mb", 0.0)))

        mp = json.loads(mpath.read_text(encoding="utf-8"))
        hw = (int(mp["image_size"][0]), int(mp["image_size"][1]))
        masks_meta = {m["id"]: m for m in mp.get("masks", [])}
        vis_masks = {
            oid: arr
            for oid, m in masks_meta.items()
            if (arr := _load_mask(idir / "01_masks" / m.get("mask_path", ""), hw)) is not None
        }
        reg_objs = json.loads(reg_path.read_text(encoding="utf-8")).get("objects", {})

        am_by_id: Dict[str, dict] = {}
        am_path = idir / "01_masks" / "amodal_masks.json"
        if am_path.is_file():
            am_by_id = {o["id"]: o for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", [])}

        j_geom = idir / "03_geometry" / "objects_3d_journal.json"
        v1_geom = idir / "03_geometry" / "objects_3d.json"
        pred_geom = json.loads((j_geom if j_geom.is_file() else v1_geom).read_text(encoding="utf-8")).get("objects", {})

        upath = idir / "04_object_registry" / "musep_uncertainty.json"
        u_objs = json.loads(upath.read_text(encoding="utf-8")).get("objects", {}) if upath.is_file() else {}

        spath = idir / "04_object_registry" / "musep_occlusion_severity.json"
        sev_objs: Dict[str, dict] = {}
        if spath.is_file():
            sdata = json.loads(spath.read_text(encoding="utf-8"))
            sev_objs = sdata.get("objects", {})
            if sdata.get("thresholds"):
                active_thresholds = OcclusionSeverityThresholds.from_dict(sdata["thresholds"])

        pids = sorted(reg_objs.keys())
        cost = np.full((len(pids), len(gt.objects)), 1e6, dtype=np.float64)
        iou_mat = np.zeros((len(pids), len(gt.objects)), dtype=np.float64)
        for i, pid in enumerate(pids):
            pm = vis_masks.get(pid)
            bb = reg_objs[pid].get("bbox") or [0, 0, 1, 1]
            cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
            for j, gobj in enumerate(gt.objects):
                if pm is not None and gobj.visible_mask is not None:
                    iou = _mask_iou(pm, gobj.visible_mask) or 0.0
                    iou_mat[i, j] = iou
                    if iou > 0.05:
                        cost[i, j] = 1.0 - iou
                elif gobj.pixel_center is not None:
                    d = float(np.hypot(cx - gobj.pixel_center[0], cy - gobj.pixel_center[1]))
                    if d <= 28.0:
                        cost[i, j] = d / 28.0

        ri, ci = linear_sum_assignment(cost) if (pids and gt.objects) else (np.array([], int), np.array([], int))
        matched_pairs: List[Tuple[dict, ObjectAmodalAnnotation]] = []
        matched_pids = set()

        for r, c in zip(ri, ci):
            if cost[r, c] >= 1e5:
                continue
            pid = pids[r]
            gobj = gt.objects[c]
            robj = reg_objs[pid]
            uobj = u_objs.get(pid)
            matched_pids.add(pid)
            if pid in pred_geom:
                matched_pairs.append((pred_geom[pid], gobj))

            if gobj.visible_mask is not None and pid in vis_masks:
                viou = _mask_iou(vis_masks[pid], gobj.visible_mask)
                if viou is not None:
                    vis_ious.append(viou)
                    seg_c = (
                        float(uobj["segmentation_uncertainty"]["calibrated_segmentation_confidence"])
                        if uobj and uobj["segmentation_uncertainty"].get("enabled")
                        else float(masks_meta.get(pid, {}).get("sam_score", 0.90))
                    )
                    cal_buckets["segmentation"].append((seg_c, int(viou >= 0.50)))

            ex_c = (
                float(uobj["object_existence_uncertainty"]["calibrated_existence_probability"])
                if uobj and uobj["object_existence_uncertainty"].get("enabled")
                else float(robj.get("confidence", {}).get("existence", 0.85))
            )
            cal_buckets["object_existence"].append((ex_c, 1))

            am_block = am_by_id.get(pid, {}).get("amodal", {})
            if am_block.get("amodal_mask_path") and gobj.amodal_mask is not None:
                p_amo = _load_mask(idir / "01_masks" / am_block["amodal_mask_path"], hw)
                aiou = _mask_iou(p_amo, gobj.amodal_mask)
                if aiou is not None:
                    amo_ious.append(aiou)
            if am_block.get("inferred_occluded_mask_path") and gobj.occluded_mask is not None and gobj.occluded_mask.any():
                p_occ_m = _load_mask(idir / "01_masks" / am_block["inferred_occluded_mask_path"], hw)
                oiou = _mask_iou(p_occ_m, gobj.occluded_mask)
                if oiou is not None:
                    occ_reg_ious.append(oiou)

            p_ratio = am_block.get("occlusion_ratio")
            if p_ratio is not None and gobj.occlusion_ratio_gt is not None:
                diff = float(p_ratio) - float(gobj.occlusion_ratio_gt)
                occ_abs_errs.append(abs(diff))
                occ_sq_errs.append(diff * diff)
                if uobj and uobj["amodal_completion_uncertainty"].get("active"):
                    cal_buckets["amodal_completion"].append(
                        (float(uobj["amodal_completion_uncertainty"]["calibrated_amodal_confidence"]), int(abs(diff) <= 0.12))
                    )

            if pid in sev_objs and gobj.occlusion_ratio_gt is not None:
                srec = sev_objs[pid]
                sev_preds.append(str(srec.get("level", "unknown")))
                sev_confs.append(float(srec.get("severity_confidence", 0.5)))
                sev_gt_ratios.append(float(gobj.occlusion_ratio_gt))

            for aname in ("shape", "color", "material", "size"):
                gval = gobj.attributes.get(aname)
                pval = robj.get(aname)
                if gval and pval:
                    hit = int(str(pval).lower() == str(gval).lower())
                    attr_totals[aname] += 1
                    attr_hits[aname] += hit
                    aconf = (
                        float(uobj["attribute_uncertainty"][aname]["calibrated_confidence"])
                        if uobj and uobj["attribute_uncertainty"].get("enabled")
                        else float(robj.get("confidence", {}).get(aname, 0.75))
                    )
                    cal_buckets[f"attribute_{aname}"].append((aconf, hit))

        tp = len(matched_pids)
        fp = len(pids) - tp
        fn = max(0, len(gt.objects) - tp)
        tp_total += tp
        fp_total += fp
        fn_total += fn

        for pid in pids:
            if pid not in matched_pids:
                uobj = u_objs.get(pid)
                ex_c = (
                    float(uobj["object_existence_uncertainty"]["calibrated_existence_probability"])
                    if uobj and uobj["object_existence_uncertainty"].get("enabled")
                    else float(reg_objs[pid].get("confidence", {}).get("existence", 0.85))
                )
                cal_buckets["object_existence"].append((ex_c, 0))

        scene_geo = evaluate_matched_3d_geometry(matched_pairs, allow_ground_truth=True)
        if scene_geo is not None:
            exp_l2_all.append(scene_geo["exported_centroid_l2_mean"])
            obs_l2_all.append(scene_geo["observed_only_centroid_l2_mean"])
            depth_mae_all.append(scene_geo["exported_depth_mae"])
            extent_mae_all.append(scene_geo["scaled_lateral_extent_mae"])

    prec = tp_total / float(tp_total + fp_total) if (tp_total + fp_total) else 0.0
    rec = tp_total / float(tp_total + fn_total) if (tp_total + fn_total) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    cal_summary: Dict[str, Any] = {}
    for src, rows in cal_buckets.items():
        cm = compute_binary_calibration_metrics([r[0] for r in rows], [r[1] for r in rows])
        cal_summary[src] = {
            "num_samples": cm["num_samples"],
            "ece": cm["ece"],
            "brier_score": cm["brier_score"],
            "aurc": cm["aurc"],
            "accuracy_at_thresholds": cm["accuracy_at_thresholds"],
        }
        if plots_dir is not None and cm["num_samples"] > 0:
            render_reliability_diagram(cm, src, plots_dir / f"reliability_diagram_{src}.png")
            render_accuracy_at_threshold_curve(cm, src, plots_dir / f"accuracy_at_threshold_{src}.png")

    result: Dict[str, Any] = {
        "dataset": dataset_name,
        "split": split,
        "evaluated_images": n_images,
        "segmentation_and_occlusion": {
            "visible_miou": round(float(np.mean(vis_ious)), 4) if vis_ious else None,
            "amodal_miou": round(float(np.mean(amo_ious)), 4) if amo_ious else None,
            "occluded_region_miou": round(float(np.mean(occ_reg_ious)), 4) if occ_reg_ious else None,
            "occlusion_ratio_mae": round(float(np.mean(occ_abs_errs)), 4) if occ_abs_errs else None,
            "occlusion_ratio_rmse": round(float(np.sqrt(np.mean(occ_sq_errs))), 4) if occ_sq_errs else None,
        },
        "occlusion_severity": evaluate_severity_predictions(sev_preds, sev_confs, sev_gt_ratios, active_thresholds),
        "object_detection": {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp_total,
            "fp": fp_total,
            "fn": fn_total,
        },
        "geometry_3d": {
            "exported_centroid_l2_mean": round(float(np.mean(exp_l2_all)), 5) if exp_l2_all else None,
            "observed_only_centroid_l2_mean": round(float(np.mean(obs_l2_all)), 5) if obs_l2_all else None,
            "exported_depth_mae": round(float(np.mean(depth_mae_all)), 5) if depth_mae_all else None,
            "scaled_lateral_extent_mae": round(float(np.mean(extent_mae_all)), 5) if extent_mae_all else None,
        },
        "attributes": {
            k: (round(attr_hits[k] / attr_totals[k], 4) if attr_totals[k] else None)
            for k in ("shape", "color", "material", "size")
        },
        "calibration": cal_summary,
        "efficiency": {
            "mean_runtime_s": round(float(np.mean(runtimes)), 4) if runtimes else None,
            "peak_gpu_memory_mb": round(float(max(vram_peaks)), 2) if vram_peaks else None,
        },
    }
    if dataset_name in ("scanqa", "scanqa_single_frame"):
        result["scanqa_protocol_declaration"] = {
            "protocol_id": SINGLE_FRAME_SCANQA_PROTOCOL,
            "comparable_to_full_3d_scanqa_benchmark": False,
            "note": "Evaluated strictly under single-RGB-frame GraphSpaR3D constraint; must not be reported as full-3D RGB-D ScanQA.",
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate complete MuSeP A0-A5 and SEV0-SEV2 ablation suite")
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs LABEL=PATH, e.g. A0=out/A0 A5=out/A5")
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
        report[label] = evaluate_single_ablation_dir(
            Path(path_str).resolve(), args.dataset, args.split, base_cfg, plots_dir=pdir
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved MuSeP ablation suite evaluation -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
