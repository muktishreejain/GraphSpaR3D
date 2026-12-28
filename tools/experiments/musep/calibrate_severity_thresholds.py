"""Calibrate dataset-specific occlusion severity thresholds and optionally train OrdinalSeverityHead."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import set_seed
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.musep.severity.estimators import (
    SEVERITY_ORDERED_LEVELS,
    OrdinalSeverityHead,
    calibrate_empirical_quantile_thresholds,
    compute_mask_concavity_deficit,
)
from graphspar3d.musep.severity.evaluation import classify_ratio_with_thresholds
from graphspar3d.pipeline_io.config import load_merged_config

logger = logging.getLogger(__name__)


def _load_mask(path: Path, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate MuSeP severity thresholds & train OrdinalSeverityHead")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--max_images", type=int, default=1000)
    parser.add_argument("--zero_tolerance", type=float, default=0.04)
    parser.add_argument("--train_runs_dir", type=Path, default=None, help="Optional MuSeP run dir to train OrdinalSeverityHead")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_thresholds_json",
        type=Path,
        default=Path("checkpoints/severity/calibrated_severity_thresholds.json"),
    )
    parser.add_argument(
        "--output_head_ckpt",
        type=Path,
        default=Path("checkpoints/severity/ordinal_severity_head.pt"),
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    set_seed(args.seed)
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    adapter = build_dataset_adapter(args.dataset, base_cfg)

    gt_ratios: List[float] = []
    for img_id, _ in adapter.iter_inference_images(args.split, max_images=args.max_images):
        gt = adapter.load_image_amodal_gt(img_id, args.split, allow_ground_truth=True)
        if gt is None:
            continue
        for obj in gt.objects:
            if obj.occlusion_ratio_gt is not None:
                gt_ratios.append(float(obj.occlusion_ratio_gt))

    thresholds = calibrate_empirical_quantile_thresholds(
        gt_ratios,
        zero_tolerance=args.zero_tolerance,
    )
    args.output_thresholds_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_thresholds_json.write_text(
        json.dumps(
            {
                "schema_version": "1.1-journal",
                "dataset": args.dataset,
                "calibration_split": args.split,
                "num_gt_objects": len(gt_ratios),
                "thresholds": thresholds.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Calibrated severity thresholds -> %s: %s", args.output_thresholds_json, thresholds.to_dict())

    if args.train_runs_dir is None:
        return 0

    level_to_idx = {lvl.value: i for i, lvl in enumerate(SEVERITY_ORDERED_LEVELS)}
    feats: List[List[float]] = []
    targets: List[int] = []

    for img_id, _ in adapter.iter_inference_images(args.split, max_images=args.max_images):
        idir = args.train_runs_dir / img_id
        mpath = idir / "01_masks" / "masks.json"
        am_path = idir / "01_masks" / "amodal_masks.json"
        j_geom = idir / "03_geometry" / "objects_3d_journal.json"
        if not mpath.is_file() or not am_path.is_file():
            continue
        gt = adapter.load_image_amodal_gt(img_id, args.split, allow_ground_truth=True)
        if gt is None or not gt.objects:
            continue

        mp = json.loads(mpath.read_text(encoding="utf-8"))
        hw = (int(mp["image_size"][0]), int(mp["image_size"][1]))
        m_by_id = {m["id"]: m for m in mp.get("masks", [])}
        am_by_id = {o["id"]: o for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", [])}
        g_by_id = json.loads(j_geom.read_text(encoding="utf-8")).get("objects", {}) if j_geom.is_file() else {}
        pmasks = {
            oid: arr
            for oid, m in m_by_id.items()
            if (arr := _load_mask(idir / "01_masks" / m.get("mask_path", ""), hw)) is not None
        }

        pids = sorted(pmasks.keys())
        if not pids:
            continue
        cost = np.full((len(pids), len(gt.objects)), 1e6, dtype=np.float64)
        for i, pid in enumerate(pids):
            for j, gobj in enumerate(gt.objects):
                if gobj.visible_mask is not None:
                    u = int((pmasks[pid] | gobj.visible_mask).sum())
                    iou = int((pmasks[pid] & gobj.visible_mask).sum()) / float(max(u, 1))
                    if iou > 0.10:
                        cost[i, j] = 1.0 - iou
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            if cost[r, c] >= 1e5:
                continue
            pid = pids[r]
            gobj = gt.objects[c]
            if gobj.occlusion_ratio_gt is None:
                continue
            am = am_by_id.get(pid, {}).get("amodal", {})
            p_occ = am.get("occlusion_ratio")
            if p_occ is None:
                continue
            obs_g = g_by_id.get(pid, {}).get("observed_geometry", {})
            feats.append([
                float(p_occ),
                float(am.get("amodal_confidence") or 0.75),
                float(obs_g.get("boundary_cliff_fraction", 0.0)),
                compute_mask_concavity_deficit(pmasks[pid]),
                float(obs_g.get("depth_consistency_score", 0.80)),
                float(m_by_id[pid].get("sam_score", 0.90)),
            ])
            gt_lbl = classify_ratio_with_thresholds(float(gobj.occlusion_ratio_gt), thresholds)
            targets.append(level_to_idx[gt_lbl])

    if len(feats) < 16:
        logger.warning("Only %d matched training objects found; skipping OrdinalSeverityHead fit.", len(feats))
        return 0

    x_t = torch.tensor(feats, dtype=torch.float32)
    y_t = torch.tensor(targets, dtype=torch.long)
    # Cumulative binary targets: y_cum[i, k] = 1 if y_t[i] > k for k in {0, 1, 2}.
    y_cum = torch.stack([(y_t > k).float() for k in range(3)], dim=-1)

    model = OrdinalSeverityHead(in_features=6)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    model.train()
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        cum_probs, _ = model(x_t)
        loss = F.binary_cross_entropy(torch.clamp(cum_probs, 1e-6, 1.0 - 1e-6), y_cum)
        loss.backward()
        opt.step()
        if ep in (1, args.epochs) or ep % 5 == 0:
            logger.info("OrdinalSeverityHead epoch %d/%d loss=%.5f", ep, args.epochs, float(loss.item()))

    args.output_head_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "thresholds": thresholds.to_dict(),
            "seed": args.seed,
        },
        args.output_head_ckpt,
    )
    logger.info("Saved OrdinalSeverityHead checkpoint -> %s", args.output_head_ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
