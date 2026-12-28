"""Train the self-contained DINOv2 + SAM2-mask PyTorch amodal completion head.

Supervision protocol:
- Uses training/validation split annotations (`allow_ground_truth=True` during training/val only).
- Explicitly verifies zero split leakage between `train_split` and `val_split` before training.
- At inference time, the trained checkpoint consumes ONLY one RGB image + SAM 2.1 visible masks.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import set_seed
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.musep.amodal.self_contained import (
    AmodalCompletionNet,
    compute_expanded_roi_box,
    extract_dinov2_patch_grid,
    prepare_roi_spatial_inputs,
)
from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir

logger = logging.getLogger(__name__)


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + eps) / (denom + eps)
    return (1.0 - dice).mean()


def _batch_binary_iou(probs: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5) -> torch.Tensor:
    pred = (probs >= thresh).float()
    tgt = (targets >= 0.5).float()
    inter = (pred * tgt).sum(dim=(1, 2, 3))
    union = ((pred + tgt) > 0).float().sum(dim=(1, 2, 3)).clamp_min(1.0)
    return inter / union


class AmodalROISupervisionDataset(Dataset):
    """Per-object ROI amodal completion dataset built from authorized training/val GT annotations."""

    def __init__(
        self,
        adapter: Any,
        split: str,
        *,
        max_images: Optional[int] = None,
        roi_size: int = 224,
        roi_expand_factor: float = 2.2,
        synthetic_occluder_prob: float = 0.0,
        seed: int = 42,
    ):
        self.adapter = adapter
        self.split = split
        self.roi_size = roi_size
        self.roi_expand_factor = roi_expand_factor
        self.synthetic_occluder_prob = synthetic_occluder_prob
        self.rng = random.Random(seed)
        self.records: List[Tuple[str, Path, int]] = []

        for image_id, image_path in adapter.iter_inference_images(split, max_images=max_images):
            gt = adapter.load_image_amodal_gt(image_id, split, allow_ground_truth=True)
            if gt is None:
                continue
            for obj_idx, obj in enumerate(gt.objects):
                if obj.visible_mask is None or obj.amodal_mask is None:
                    continue
                if int(obj.visible_mask.sum()) < 15 or int(obj.amodal_mask.sum()) < 20:
                    continue
                self.records.append((image_id, image_path, obj_idx))

        if not self.records:
            raise RuntimeError(f"No valid visible+amodal supervision objects found for split={split!r}")

    def __len__(self) -> int:
        return len(self.records)

    def _apply_synthetic_cutout_occlusion(
        self,
        vis_mask: np.ndarray,
        other_union: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Random rectangular/elliptical occluder cutout preserving >=30% of visible pixels."""
        ys, xs = np.where(vis_mask)
        if xs.size < 40:
            return vis_mask, other_union
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bw, bh = max(4, x2 - x1), max(4, y2 - y1)
        occ_w = max(3, int(bw * self.rng.uniform(0.20, 0.55)))
        occ_h = max(3, int(bh * self.rng.uniform(0.20, 0.55)))
        ox = self.rng.randint(x1, max(x1, x2 - occ_w // 2))
        oy = self.rng.randint(y1, max(y1, y2 - occ_h // 2))

        synth_occ = np.zeros_like(vis_mask, dtype=bool)
        synth_occ[oy : min(vis_mask.shape[0], oy + occ_h), ox : min(vis_mask.shape[1], ox + occ_w)] = True
        new_vis = vis_mask & (~synth_occ)
        if int(new_vis.sum()) < int(0.30 * vis_mask.sum()):
            return vis_mask, other_union
        return new_vis, (other_union | synth_occ)

    def __getitem__(self, idx: int) -> Tuple[Image.Image, torch.Tensor, torch.Tensor, torch.Tensor]:
        image_id, image_path, obj_idx = self.records[idx]
        image_rgb = np.array(Image.open(image_path).convert("RGB"))
        gt = self.adapter.load_image_amodal_gt(image_id, self.split, allow_ground_truth=True)
        assert gt is not None
        target = gt.objects[obj_idx]
        assert target.visible_mask is not None and target.amodal_mask is not None

        vis = target.visible_mask.astype(bool).copy()
        amo = (target.amodal_mask.astype(bool) | vis).copy()
        other_union = np.zeros_like(vis, dtype=bool)
        for j, other in enumerate(gt.objects):
            if j != obj_idx and other.visible_mask is not None:
                other_union |= other.visible_mask.astype(bool)

        if self.synthetic_occluder_prob > 0.0 and self.rng.random() < self.synthetic_occluder_prob:
            vis, other_union = self._apply_synthetic_cutout_occlusion(vis, other_union)

        ys, xs = np.where(vis)
        vis_bbox = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        roi_box = compute_expanded_roi_box(vis_bbox, image_rgb.shape[:2], expand_factor=self.roi_expand_factor)
        pil_crop, spatial_t = prepare_roi_spatial_inputs(
            image_rgb, vis, other_union, roi_box, roi_size=self.roi_size,
        )

        rx1, ry1, rx2, ry2 = roi_box
        amo_crop = cv2.resize(
            amo[ry1:ry2, rx1:rx2].astype(np.uint8),
            (self.roi_size, self.roi_size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.float32)
        occ_crop = cv2.resize(
            (amo & (~vis))[ry1:ry2, rx1:rx2].astype(np.uint8),
            (self.roi_size, self.roi_size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.float32)

        return (
            pil_crop,
            spatial_t,
            torch.from_numpy(amo_crop).unsqueeze(0),
            torch.from_numpy(occ_crop).unsqueeze(0),
        )


def _collate_roi_batch(batch: list) -> Tuple[List[Image.Image], torch.Tensor, torch.Tensor, torch.Tensor]:
    pils = [b[0] for b in batch]
    spatial = torch.stack([b[1] for b in batch], dim=0)
    amo = torch.stack([b[2] for b in batch], dim=0)
    occ = torch.stack([b[3] for b in batch], dim=0)
    return pils, spatial, amo, occ


def main() -> int:
    parser = argparse.ArgumentParser(description="Train self-contained MuSeP amodal completion model")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiments" / "musep" / "a1_amodal_segmentation.yaml",
    )
    parser.add_argument("--dataset", type=str, default=None, help="Override training dataset (clevr | super_clevr_3d)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_checkpoint", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    exp_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    train_cfg = dict(exp_cfg.get("training", {}))
    sc_cfg = dict(exp_cfg.get("amodal", {}).get("self_contained", {}))

    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", exp_cfg.get("experiment", {}).get("seed", 42)))
    set_seed(seed)

    dataset_name = args.dataset or str(train_cfg.get("dataset", "clevr"))
    train_split = str(train_cfg.get("train_split", "train"))
    val_split = str(train_cfg.get("val_split", "val"))

    adapter = build_dataset_adapter(dataset_name, exp_cfg)
    leak_report = adapter.verify_splits((train_split, val_split))
    logger.info("Verified split disjointness: %s", leak_report)

    roi_size = int(sc_cfg.get("roi_size", 224))
    roi_expand = float(sc_cfg.get("roi_expand_factor", 2.2))
    train_ds = AmodalROISupervisionDataset(
        adapter,
        train_split,
        max_images=train_cfg.get("max_train_images"),
        roi_size=roi_size,
        roi_expand_factor=roi_expand,
        synthetic_occluder_prob=float(train_cfg.get("synthetic_occluder_prob", 0.35)),
        seed=seed,
    )
    val_ds = AmodalROISupervisionDataset(
        adapter,
        val_split,
        max_images=train_cfg.get("max_val_images", 1000),
        roi_size=roi_size,
        roi_expand_factor=roi_expand,
        synthetic_occluder_prob=0.0,
        seed=seed + 1,
    )

    batch_size = int(args.batch_size or train_cfg.get("batch_size", 16))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=_collate_roi_batch)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=_collate_roi_batch)

    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    dino_dir = Path(sc_cfg["dinov2_dir"]) if sc_cfg.get("dinov2_dir") else resolve_dinov2_dir()
    if not dino_dir.is_absolute():
        dino_dir = PROJECT_ROOT / dino_dir

    from transformers import AutoImageProcessor, Dinov2Model

    processor = AutoImageProcessor.from_pretrained(str(dino_dir), local_files_only=True)
    backbone = Dinov2Model.from_pretrained(str(dino_dir), local_files_only=True).to(device).eval()
    for p in backbone.parameters():
        p.requires_grad = False

    hidden_dim = int(sc_cfg.get("hidden_dim", 128))
    num_heads = int(sc_cfg.get("num_attention_heads", 4))
    model = AmodalCompletionNet(
        dino_dim=int(backbone.config.hidden_size),
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        dropout=float(sc_cfg.get("dropout", 0.10)),
    ).to(device)

    lr = float(args.lr or train_cfg.get("lr", 1e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = int(args.epochs or train_cfg.get("epochs", 20))
    w_bce = float(train_cfg.get("bce_weight", 1.0))
    w_dice = float(train_cfg.get("dice_weight", 1.0))
    w_occ = float(train_cfg.get("occluded_region_weight", 1.5))
    w_qual = float(train_cfg.get("quality_mse_weight", 0.5))

    out_ckpt = args.output_checkpoint or (PROJECT_ROOT / str(train_cfg.get("output_checkpoint", "checkpoints/experiments/musep/amodal_completer_best.pth")))
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    history: Dict[str, List[float]] = {"train_loss": [], "val_amodal_iou": [], "val_occluded_iou": []}
    best_val_iou = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for pils, spatial, amo_gt, occ_gt in train_loader:
            dino_grid = extract_dinov2_patch_grid(backbone, processor, pils, device)
            spatial = spatial.to(device)
            amo_gt = amo_gt.to(device)
            occ_gt = occ_gt.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(spatial, dino_grid)
            amo_logits = out["amodal_logits"]
            occ_logits = out["occluded_logits"]
            qual_pred = out["quality_score"].squeeze(1)

            loss_amo = w_bce * F.binary_cross_entropy_with_logits(amo_logits, amo_gt) + w_dice * _soft_dice_loss(
                amo_logits, amo_gt
            )
            loss_occ = w_bce * F.binary_cross_entropy_with_logits(occ_logits, occ_gt) + w_dice * _soft_dice_loss(
                occ_logits, occ_gt
            )
            with torch.no_grad():
                actual_iou = _batch_binary_iou(torch.sigmoid(amo_logits), amo_gt)
            loss_qual = F.mse_loss(qual_pred, actual_iou)

            loss = loss_amo + w_occ * loss_occ + w_qual * loss_qual
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        train_loss = running_loss / max(n_batches, 1)

        model.eval()
        amo_ious: List[float] = []
        occ_ious: List[float] = []
        with torch.no_grad():
            for pils, spatial, amo_gt, occ_gt in val_loader:
                dino_grid = extract_dinov2_patch_grid(backbone, processor, pils, device)
                spatial = spatial.to(device)
                amo_gt = amo_gt.to(device)
                occ_gt = occ_gt.to(device)
                out = model(spatial, dino_grid)
                amo_ious.extend(_batch_binary_iou(torch.sigmoid(out["amodal_logits"]), amo_gt).cpu().tolist())
                has_occ = occ_gt.sum(dim=(1, 2, 3)) > 4.0
                if has_occ.any():
                    occ_ious.extend(
                        _batch_binary_iou(torch.sigmoid(out["occluded_logits"][has_occ]), occ_gt[has_occ]).cpu().tolist()
                    )

        val_amo_iou = float(np.mean(amo_ious)) if amo_ious else 0.0
        val_occ_iou = float(np.mean(occ_ious)) if occ_ious else 0.0
        history["train_loss"].append(round(train_loss, 6))
        history["val_amodal_iou"].append(round(val_amo_iou, 6))
        history["val_occluded_iou"].append(round(val_occ_iou, 6))
        logger.info(
            "Epoch %d/%d — train_loss=%.4f val_amodal_mIoU=%.4f val_occluded_mIoU=%.4f",
            epoch,
            epochs,
            train_loss,
            val_amo_iou,
            val_occ_iou,
        )

        if val_amo_iou > best_val_iou:
            best_val_iou = val_amo_iou
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hidden_dim": hidden_dim,
                    "num_attention_heads": num_heads,
                    "roi_size": roi_size,
                    "roi_expand_factor": roi_expand,
                    "val_amodal_iou": best_val_iou,
                    "val_occluded_iou": val_occ_iou,
                    "epoch": epoch,
                    "seed": seed,
                    "dataset": dataset_name,
                    "backbone": "facebook/dinov2-base",
                },
                out_ckpt,
            )

    hist_path = out_ckpt.with_suffix(".history.json")
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("Training complete. Best val_amodal_mIoU=%.4f -> %s", best_val_iou, out_ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
