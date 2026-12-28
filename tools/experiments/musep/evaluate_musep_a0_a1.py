"""Evaluate MuSeP A0 vs A1 outputs on visible/amodal quality, occlusion error, calibration, and efficiency.

Reads saved MuSeP run directories produced by `run_musep_a0_a1.py` and compares them against
ground-truth annotations via `allow_ground_truth=True` (strictly post-hoc evaluation).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.datasets.base import ImageAmodalGroundTruth, ObjectAmodalAnnotation
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.datasets.scanqa_single_frame_adapter import (
    SINGLE_FRAME_SCANQA_PROTOCOL,
    ScanQASingleFrameAdapter,
)
from graphspar3d.musep.amodal.severity_interface import build_severity_estimator
from graphspar3d.musep.amodal.stage01_amodal import load_musep_masks_unified
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.psg3d.uncertainty.calibration import (
    auroc,
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
)

logger = logging.getLogger(__name__)


def _binary_iou(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None or a.shape != b.shape:
        return None
    ab = a.astype(bool)
    bb = b.astype(bool)
    union = int((ab | bb).sum())
    if union == 0:
        return 1.0
    return float(int((ab & bb).sum()) / float(union))


def _load_png_mask(path: Path, shape: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != shape:
        arr = cv2.resize(arr, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


def _match_pred_to_gt_objects(
    pred_objs: Sequence[Dict[str, Any]],
    pred_vis_masks: Dict[str, np.ndarray],
    gt_objs: Sequence[ObjectAmodalAnnotation],
    *,
    max_center_dist_px: float = 28.0,
) -> List[Tuple[Dict[str, Any], ObjectAmodalAnnotation, float]]:
    """Hungarian matching using visible mask IoU when GT masks exist, else 2D pixel center distance."""
    if not pred_objs or not gt_objs:
        return []

    has_gt_vis = any(g.visible_mask is not None for g in gt_objs)
    cost = np.full((len(pred_objs), len(gt_objs)), 1e6, dtype=np.float64)
    vis_ious = np.zeros_like(cost)

    for i, pobj in enumerate(pred_objs):
        pid = pobj["id"]
        pmask = pred_vis_masks.get(pid)
        pbbox = pobj.get("bbox", [0, 0, 1, 1])
        pcx, pcy = 0.5 * (pbbox[0] + pbbox[2]), 0.5 * (pbbox[1] + pbbox[3])

        for j, gobj in enumerate(gt_objs):
            if has_gt_vis and pmask is not None and gobj.visible_mask is not None:
                iou = _binary_iou(pmask, gobj.visible_mask) or 0.0
                vis_ious[i, j] = iou
                if iou > 0.05:
                    cost[i, j] = 1.0 - iou
            elif gobj.pixel_center is not None:
                d = float(np.hypot(pcx - gobj.pixel_center[0], pcy - gobj.pixel_center[1]))
                if d <= max_center_dist_px:
                    cost[i, j] = d / max(max_center_dist_px, 1.0)

    ri, ci = linear_sum_assignment(cost)
    matches: List[Tuple[Dict[str, Any], ObjectAmodalAnnotation, float]] = []
    for r, c in zip(ri, ci):
        if cost[r, c] < 1e5:
            matches.append((pred_objs[r], gt_objs[c], float(vis_ious[r, c])))
    return matches


def evaluate_musep_run_dir(
    run_root: Path,
    exp_cfg: Dict[str, Any],
    base_cfg: Dict[str, Any],
    *,
    dataset_override: Optional[str] = None,
    split_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute comprehensive MuSeP perception metrics over an experiment output directory."""
    ds_cfg = exp_cfg.get("dataset_adapter", {})
    eval_cfg = exp_cfg.get("evaluation", {})
    ds_name = dataset_override or str(ds_cfg.get("name", "clevr_spatialocc_10k"))
    split = split_override or str(ds_cfg.get("split", "val"))
    iou_good_thresh = float(eval_cfg.get("match_iou_threshold", 0.50))
    max_center_px = float(eval_cfg.get("match_center_dist_px", 28.0))
    occ_subset_min = float(eval_cfg.get("occluded_subset_min_gt_ratio", 0.05))
    ece_bins = int(eval_cfg.get("ece_bins", 10))

    adapter = build_dataset_adapter(ds_name, {**base_cfg, **exp_cfg})
    sev_estimator = build_severity_estimator(exp_cfg.get("amodal", {}).get("occlusion_severity"))

    vis_ious: List[float] = []
    amodal_ious: List[float] = []
    occluded_region_ious: List[float] = []
    occ_abs_errors: List[float] = []
    occ_sq_errors: List[float] = []
    severity_correct: List[bool] = []

    seg_confs: List[float] = []
    seg_correct: List[bool] = []
    amodal_confs: List[float] = []
    amodal_correct: List[bool] = []

    attr_hits = {"shape": 0, "color": 0, "size": 0}
    attr_counts = {"shape": 0, "color": 0, "size": 0}
    geom_reliabilities: List[float] = []
    geom_fallbacks: List[bool] = []

    total_tp = total_fp = total_fn = 0
    runtimes_total: List[float] = []
    runtimes_amodal: List[float] = []
    gpu_peaks_mb: List[float] = []
    evaluated_images = 0

    for image_id, _ in adapter.iter_inference_images(split):
        img_dir = run_root / image_id
        masks_dir = img_dir / "01_masks"
        if not masks_dir.is_dir():
            continue

        unified = load_musep_masks_unified(masks_dir)
        img_h, img_w = [int(x) for x in unified.get("image_size", [320, 480])]
        pred_objs = unified.get("objects", [])

        manifest_path = img_dir / "musep_run_manifest.json"
        if manifest_path.is_file():
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            if "runtime_total_s" in mf:
                runtimes_total.append(float(mf["runtime_total_s"]))
            if "runtime_amodal_s" in mf:
                runtimes_amodal.append(float(mf["runtime_amodal_s"]))
            if "gpu_peak_mb" in mf:
                gpu_peaks_mb.append(float(mf["gpu_peak_mb"]))

        gt: Optional[ImageAmodalGroundTruth] = adapter.load_image_amodal_gt(
            image_id, split, allow_ground_truth=True
        )
        if gt is None:
            continue
        evaluated_images += 1

        pred_vis_masks: Dict[str, np.ndarray] = {}
        pred_amodal_masks: Dict[str, Optional[np.ndarray]] = {}
        pred_occ_masks: Dict[str, Optional[np.ndarray]] = {}

        for pobj in pred_objs:
            pid = pobj["id"]
            obs_reg = pobj.get("observed_region", {})
            v_rel = obs_reg.get("visible_mask_path") or pobj.get("mask_path", f"masks/{pid}_mask.png")
            vm = _load_png_mask(masks_dir / v_rel, (img_h, img_w))
            if vm is not None:
                pred_vis_masks[pid] = vm

            am_block = pobj.get("amodal", {})
            a_rel = am_block.get("amodal_mask_path")
            o_rel = am_block.get("inferred_occluded_mask_path")
            pred_amodal_masks[pid] = _load_png_mask(masks_dir / a_rel, (img_h, img_w)) if a_rel else None
            pred_occ_masks[pid] = _load_png_mask(masks_dir / o_rel, (img_h, img_w)) if o_rel else None

        attrs_by_id: Dict[str, dict] = {}
        attr_path = img_dir / "02_attributes" / "attributes.json"
        if attr_path.is_file():
            for a in json.loads(attr_path.read_text(encoding="utf-8")).get("objects", []):
                attrs_by_id[a["id"]] = a

        obj3d_by_id: Dict[str, dict] = {}
        obj3d_path = img_dir / "03_geometry" / "objects_3d.json"
        if obj3d_path.is_file():
            obj3d_by_id = json.loads(obj3d_path.read_text(encoding="utf-8")).get("objects", {})
            for od in obj3d_by_id.values():
                geom_reliabilities.append(float(od.get("geometry_reliability", 0.0)))
                geom_fallbacks.append(bool(od.get("fallback_used", False)))

        matches = _match_pred_to_gt_objects(pred_objs, pred_vis_masks, gt.objects, max_center_dist_px=max_center_px)
        tp = len(matches)
        total_tp += tp
        total_fp += max(0, len(pred_objs) - tp)
        total_fn += max(0, len(gt.objects) - tp)

        for pobj, gobj, v_iou in matches:
            pid = pobj["id"]
            if gobj.visible_mask is not None and pid in pred_vis_masks:
                vis_ious.append(v_iou)
                seg_confs.append(float(pobj.get("segmentation_confidence", pobj.get("sam_score", 0.5))))
                seg_correct.append(v_iou >= iou_good_thresh)

            am_block = pobj.get("amodal", {})
            pred_amo = pred_amodal_masks.get(pid)
            # For A0 baseline comparison against amodal GT, evaluate visible mask as its implicit amodal proxy in `amodal_ious`
            # ONLY if explicitly requested; otherwise evaluate actual amodal predictions when present, and fall back to visible mask
            # so A0 vs A1 amodal mIoU directly measures the completion gain on the exact same matched objects.
            eval_amo_mask = pred_amo if pred_amo is not None else pred_vis_masks.get(pid)
            if gobj.amodal_mask is not None and eval_amo_mask is not None:
                a_iou = _binary_iou(eval_amo_mask, gobj.amodal_mask)
                if a_iou is not None:
                    amodal_ious.append(a_iou)
                    if am_block.get("amodal_confidence") is not None:
                        amodal_confs.append(float(am_block["amodal_confidence"]))
                        amodal_correct.append(a_iou >= iou_good_thresh)

            if (
                gobj.occluded_mask is not None
                and gobj.occlusion_ratio_gt is not None
                and gobj.occlusion_ratio_gt >= occ_subset_min
            ):
                pred_occ = pred_occ_masks.get(pid)
                if pred_occ is None and pid in pred_vis_masks:
                    pred_occ = np.zeros_like(pred_vis_masks[pid], dtype=bool)
                occ_iou = _binary_iou(pred_occ, gobj.occluded_mask)
                if occ_iou is not None:
                    occluded_region_ious.append(occ_iou)

            pred_ratio = am_block.get("occlusion_ratio")
            # In A0 visible-only baseline, implicit predicted occlusion ratio from visible==amodal is 0.0.
            effective_pred_ratio = float(pred_ratio) if pred_ratio is not None else 0.0
            if gobj.occlusion_ratio_gt is not None:
                err = abs(effective_pred_ratio - float(gobj.occlusion_ratio_gt))
                occ_abs_errors.append(err)
                occ_sq_errors.append(err * err)

                gt_sev = sev_estimator.estimate(gobj.occlusion_ratio_gt, amodal_confidence=1.0).level.value
                pred_sev = (pobj.get("occlusion_severity") or {}).get("level")
                if pred_sev in (None, "unknown"):
                    pred_sev = sev_estimator.estimate(effective_pred_ratio, amodal_confidence=1.0).level.value
                severity_correct.append(pred_sev == gt_sev)

            if pid in attrs_by_id and gobj.attributes:
                pattr = attrs_by_id[pid]
                for akey in ("shape", "color", "size"):
                    if akey in gobj.attributes and pattr.get(akey):
                        attr_counts[akey] += 1
                        if str(pattr[akey]).lower() == str(gobj.attributes[akey]).lower():
                            attr_hits[akey] += 1

    recall = total_tp / max(total_tp + total_fn, 1)
    precision = total_tp / max(total_tp + total_fp, 1)
    f1 = (2.0 * recall * precision / (recall + precision)) if (recall + precision) > 0 else 0.0

    total_attr_n = sum(attr_counts.values())
    total_attr_hits = sum(attr_hits.values())

    protocol_info: Dict[str, Any] = {
        "dataset": ds_name,
        "split": split,
        "inference_protocol": "single_rgb_image",
        "comparable_to_full_3d_benchmark": not isinstance(adapter, ScanQASingleFrameAdapter),
    }
    if isinstance(adapter, ScanQASingleFrameAdapter):
        protocol_info["benchmark_protocol"] = SINGLE_FRAME_SCANQA_PROTOCOL
        protocol_info["coverage_audit"] = adapter.audit_split_single_frame_coverage(split, allow_ground_truth=True)

    return {
        "ablation_id": exp_cfg.get("experiment", {}).get("ablation_id"),
        "evaluated_images": evaluated_images,
        "protocol": protocol_info,
        "object_detection": {
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "object_recall": round(recall, 4),
            "object_precision": round(precision, 4),
            "object_f1": round(f1, 4),
        },
        "segmentation_and_occlusion": {
            "visible_mIoU": round(float(np.mean(vis_ious)), 4) if vis_ious else None,
            "amodal_mIoU": round(float(np.mean(amodal_ious)), 4) if amodal_ious else None,
            "occluded_region_mIoU": round(float(np.mean(occluded_region_ious)), 4) if occluded_region_ious else None,
            "occlusion_ratio_mae": round(float(np.mean(occ_abs_errors)), 4) if occ_abs_errors else None,
            "occlusion_ratio_rmse": round(float(np.sqrt(np.mean(occ_sq_errors))), 4) if occ_sq_errors else None,
            "occlusion_severity_accuracy": round(float(np.mean(severity_correct)), 4) if severity_correct else None,
            "num_matched_objects": total_tp,
            "num_occluded_subset_objects": len(occluded_region_ious),
        },
        "attributes": {
            "shape_accuracy": round(attr_hits["shape"] / attr_counts["shape"], 4) if attr_counts["shape"] else None,
            "color_accuracy": round(attr_hits["color"] / attr_counts["color"], 4) if attr_counts["color"] else None,
            "size_accuracy": round(attr_hits["size"] / attr_counts["size"], 4) if attr_counts["size"] else None,
            "overall_attribute_accuracy": round(total_attr_hits / total_attr_n, 4) if total_attr_n else None,
        },
        "geometry_baseline_diagnostics": {
            "mean_geometry_reliability": round(float(np.mean(geom_reliabilities)), 4) if geom_reliabilities else None,
            "fallback_2d_rate": round(float(np.mean(geom_fallbacks)), 4) if geom_fallbacks else None,
        },
        "calibration": {
            "visible_segmentation": {
                "ece": expected_calibration_error(seg_confs, seg_correct, n_bins=ece_bins) if seg_confs else None,
                "brier": brier_score(seg_confs, seg_correct) if seg_confs else None,
                "nll": negative_log_likelihood(seg_confs, seg_correct) if seg_confs else None,
                "auroc": auroc(seg_confs, seg_correct) if seg_confs else None,
                "n": len(seg_confs),
            },
            "amodal_completion": {
                "ece": expected_calibration_error(amodal_confs, amodal_correct, n_bins=ece_bins) if amodal_confs else None,
                "brier": brier_score(amodal_confs, amodal_correct) if amodal_confs else None,
                "nll": negative_log_likelihood(amodal_confs, amodal_correct) if amodal_confs else None,
                "auroc": auroc(amodal_confs, amodal_correct) if amodal_confs else None,
                "n": len(amodal_confs),
            },
        },
        "efficiency": {
            "mean_runtime_total_s": round(float(np.mean(runtimes_total)), 4) if runtimes_total else None,
            "median_runtime_total_s": round(float(np.median(runtimes_total)), 4) if runtimes_total else None,
            "mean_runtime_amodal_s": round(float(np.mean(runtimes_amodal)), 4) if runtimes_amodal else None,
            "peak_gpu_memory_mb": round(float(max(gpu_peaks_mb)), 2) if gpu_peaks_mb else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MuSeP A0 and/or A1 perception runs")
    parser.add_argument("--a0_dir", type=Path, default=None, help="Output directory of A0 run")
    parser.add_argument("--a1_dir", type=Path, default=None, help="Output directory of A1 run")
    parser.add_argument(
        "--a0_config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiments" / "musep" / "a0_baseline.yaml",
    )
    parser.add_argument(
        "--a1_config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiments" / "musep" / "a1_amodal_segmentation.yaml",
    )
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    if args.a0_dir is None and args.a1_dir is None:
        raise SystemExit("Provide at least one of --a0_dir or --a1_dir.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    results: Dict[str, Any] = {}

    if args.a0_dir is not None:
        cfg0 = yaml.safe_load(args.a0_config.read_text(encoding="utf-8")) or {}
        results["A0"] = evaluate_musep_run_dir(
            args.a0_dir.resolve(), cfg0, base_cfg, dataset_override=args.dataset, split_override=args.split
        )

    if args.a1_dir is not None:
        cfg1 = yaml.safe_load(args.a1_config.read_text(encoding="utf-8")) or {}
        results["A1"] = evaluate_musep_run_dir(
            args.a1_dir.resolve(), cfg1, base_cfg, dataset_override=args.dataset, split_override=args.split
        )

    if "A0" in results and "A1" in results:
        s0 = results["A0"]["segmentation_and_occlusion"]
        s1 = results["A1"]["segmentation_and_occlusion"]
        results["delta_A1_minus_A0"] = {
            "amodal_mIoU_delta": (
                round(s1["amodal_mIoU"] - s0["amodal_mIoU"], 4)
                if (s1["amodal_mIoU"] is not None and s0["amodal_mIoU"] is not None)
                else None
            ),
            "occlusion_ratio_mae_delta": (
                round(s1["occlusion_ratio_mae"] - s0["occlusion_ratio_mae"], 4)
                if (s1["occlusion_ratio_mae"] is not None and s0["occlusion_ratio_mae"] is not None)
                else None
            ),
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved MuSeP A0/A1 evaluation report -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
