"""Self-contained PyTorch amodal completion model using frozen DINOv2 spatial tokens + SAM 2.1 masks.

Design properties:
- Inference input is strictly ONE RGB image + SAM 2.1 visible masks from that same image.
- Uses frozen DINOv2 ViT-B/14 spatial patch tokens (`last_hidden_state[:, 1:, :]`) together with
  target visible mask, co-occurring SAM visible masks (candidate front occluders), normalized RGB,
  and relative ROI coordinate channels.
- Shape-agnostic convolutional + spatial self-attention decoder predicting both hidden occluded
  regions and full amodal probability maps plus calibrated IoU/confidence scores.
- Inferred pixels are strictly separated from observed visible mask evidence.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from graphspar3d.musep.amodal.base import (
    AmodalCompletionBackend,
    RawAmodalPrediction,
    VisibleObjectInput,
)
from graphspar3d.musep.amodal.schema import AmodalPredictionStatus
from graphspar3d.paths import PROJECT_ROOT
from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir
from graphspar3d.utils.gpu_memory import release_gpu_memory

logger = logging.getLogger(__name__)


@dataclass
class SelfContainedAmodalConfig:
    """Configuration for the trainable DINOv2 + SAM2-mask amodal completion head."""

    dinov2_dir: Optional[Path] = None
    checkpoint_path: Path = PROJECT_ROOT / "checkpoints" / "experiments" / "musep" / "amodal_completer_best.pth"
    device: str = "cuda"
    roi_size: int = 224
    roi_expand_factor: float = 2.2
    hidden_dim: int = 128
    num_attention_heads: int = 4
    dropout: float = 0.1
    amodal_prob_threshold: float = 0.50
    occluded_prob_threshold: float = 0.45
    use_occluder_context: bool = True
    untrained_checkpoint_policy: str = "strict"  # strict | allow_uninitialized

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]], *, device: str = "cuda") -> "SelfContainedAmodalConfig":
        cfg = cfg or {}
        dino_dir = Path(cfg["dinov2_dir"]) if cfg.get("dinov2_dir") else None
        ckpt_raw = cfg.get(
            "checkpoint_path",
            "checkpoints/experiments/musep/amodal_completer_best.pth",
        )
        ckpt_path = Path(ckpt_raw)
        if not ckpt_path.is_absolute():
            ckpt_path = PROJECT_ROOT / ckpt_path
        return cls(
            dinov2_dir=dino_dir,
            checkpoint_path=ckpt_path,
            device=str(cfg.get("device", device)),
            roi_size=int(cfg.get("roi_size", 224)),
            roi_expand_factor=float(cfg.get("roi_expand_factor", 2.2)),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            num_attention_heads=int(cfg.get("num_attention_heads", 4)),
            dropout=float(cfg.get("dropout", 0.1)),
            amodal_prob_threshold=float(cfg.get("amodal_prob_threshold", 0.50)),
            occluded_prob_threshold=float(cfg.get("occluded_prob_threshold", 0.45)),
            use_occluder_context=bool(cfg.get("use_occluder_context", True)),
            untrained_checkpoint_policy=str(cfg.get("untrained_checkpoint_policy", "strict")),
        )


def compute_expanded_roi_box(
    visible_bbox: Sequence[float],
    image_hw: Tuple[int, int],
    expand_factor: float = 2.2,
) -> Tuple[int, int, int, int]:
    """Compute a square expanded ROI [x1, y1, x2, y2] clamped to image bounds."""
    h, w = int(image_hw[0]), int(image_hw[1])
    bx1, by1, bx2, by2 = [float(v) for v in visible_bbox[:4]]
    cx = 0.5 * (bx1 + bx2)
    cy = 0.5 * (by1 + by2)
    side = max(bx2 - bx1, by2 - by1, 16.0) * max(1.1, float(expand_factor))
    half = 0.5 * side
    x1 = max(0, int(np.floor(cx - half)))
    y1 = max(0, int(np.floor(cy - half)))
    x2 = min(w, int(np.ceil(cx + half)))
    y2 = min(h, int(np.ceil(cy + half)))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def prepare_roi_spatial_inputs(
    image_rgb: np.ndarray,
    target_visible_mask: np.ndarray,
    other_visible_union: np.ndarray,
    roi_box: Tuple[int, int, int, int],
    roi_size: int = 224,
) -> Tuple[Image.Image, torch.Tensor]:
    """
    Build ROI PIL crop (for DINOv2) and dense 7-channel spatial tensor `(7, R, R)`:
      [rgb_norm(3), target_visible(1), other_visible_occluders(1), rel_coord_x(1), rel_coord_y(1)].
    """
    x1, y1, x2, y2 = roi_box
    crop_rgb = image_rgb[y1:y2, x1:x2]
    crop_vis = target_visible_mask[y1:y2, x1:x2].astype(np.uint8)
    crop_other = other_visible_union[y1:y2, x1:x2].astype(np.uint8)

    pil_crop = Image.fromarray(crop_rgb).convert("RGB").resize((roi_size, roi_size), resample=Image.BILINEAR)
    rgb_resized = np.asarray(pil_crop, dtype=np.float32) / 255.0
    vis_resized = cv2.resize(crop_vis, (roi_size, roi_size), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    other_resized = cv2.resize(crop_other, (roi_size, roi_size), interpolation=cv2.INTER_NEAREST).astype(np.float32)

    ys, xs = np.where(vis_resized > 0.5)
    if xs.size > 0:
        cx_norm = float(xs.mean()) / max(roi_size - 1, 1)
        cy_norm = float(ys.mean()) / max(roi_size - 1, 1)
    else:
        cx_norm, cy_norm = 0.5, 0.5

    grid_lin = np.linspace(0.0, 1.0, roi_size, dtype=np.float32)
    gy, gx = np.meshgrid(grid_lin, grid_lin, indexing="ij")
    rel_x = (gx - cx_norm) * 2.0
    rel_y = (gy - cy_norm) * 2.0

    stacked = np.concatenate(
        [
            np.transpose(rgb_resized, (2, 0, 1)),  # (3, R, R)
            vis_resized[None, ...],                # (1, R, R)
            other_resized[None, ...],              # (1, R, R)
            rel_x[None, ...],                      # (1, R, R)
            rel_y[None, ...],                      # (1, R, R)
        ],
        axis=0,
    )
    return pil_crop, torch.from_numpy(stacked).float()


class _ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        groups = min(16, channels)
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class AmodalCompletionNet(nn.Module):
    """
    Shape-agnostic amodal completion network fusing DINOv2 spatial patch tokens
    with high-resolution visible-mask & occluder-context features.
    """

    def __init__(
        self,
        dino_dim: int = 768,
        spatial_in_channels: int = 7,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dino_dim = dino_dim
        self.hidden_dim = hidden_dim

        # High-res spatial stem: R -> R/2 -> R/4
        half_dim = max(32, hidden_dim // 2)
        self.stem_full = nn.Sequential(
            nn.Conv2d(spatial_in_channels, half_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, half_dim), half_dim),
            nn.GELU(),
            _ResidualConvBlock(half_dim, dropout=dropout * 0.5),
        )
        self.down_half = nn.Sequential(
            nn.Conv2d(half_dim, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(16, hidden_dim), hidden_dim),
            nn.GELU(),
            _ResidualConvBlock(hidden_dim, dropout=dropout * 0.5),
        )
        self.down_quarter = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(16, hidden_dim), hidden_dim),
            nn.GELU(),
        )

        # DINOv2 patch token projection + self-attention reasoning over occluded regions
        self.dino_proj = nn.Sequential(
            nn.Conv2d(dino_dim, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, hidden_dim), hidden_dim),
            nn.GELU(),
        )
        self.token_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.token_norm = nn.LayerNorm(hidden_dim)

        # Fusion bottleneck at R/4
        self.fuse_quarter = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, hidden_dim), hidden_dim),
            nn.GELU(),
            _ResidualConvBlock(hidden_dim, dropout=dropout),
            _ResidualConvBlock(hidden_dim, dropout=dropout),
        )

        # U-Net style decoder back to R
        self.up_half = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(16, hidden_dim), hidden_dim),
            nn.GELU(),
            _ResidualConvBlock(hidden_dim, dropout=dropout * 0.5),
        )
        self.up_full = nn.Sequential(
            nn.Conv2d(hidden_dim + half_dim, half_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, half_dim), half_dim),
            nn.GELU(),
            _ResidualConvBlock(half_dim, dropout=0.0),
        )

        # Dual heads: (1) inferred occluded region logits, (2) full amodal mask logits
        self.occluded_head = nn.Conv2d(half_dim, 1, kernel_size=1)
        self.amodal_head = nn.Conv2d(half_dim, 1, kernel_size=1)

        # IoU / quality confidence predictor (analogous to SAM IoU head)
        self.quality_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        spatial_inputs: torch.Tensor,
        dino_patch_grid: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            spatial_inputs: `(B, 7, R, R)` float32 ROI tensor.
            dino_patch_grid: `(B, C_dino, H_p, W_p)` float32 spatial patch tokens.

        Returns:
            Dict with `amodal_logits (B, 1, R, R)`, `occluded_logits (B, 1, R, R)`,
            and `quality_score (B, 1)` in `[0, 1]`.
        """
        f_full = self.stem_full(spatial_inputs)       # (B, half, R, R)
        f_half = self.down_half(f_full)               # (B, hid, R/2, R/2)
        f_quarter = self.down_quarter(f_half)         # (B, hid, R/4, R/4)

        d_proj = self.dino_proj(dino_patch_grid)      # (B, hid, H_p, W_p)
        b, c, hp, wp = d_proj.shape
        tokens = d_proj.flatten(2).transpose(1, 2)    # (B, H_p*W_p, hid)
        attn_out, _ = self.token_attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.token_norm(tokens + attn_out)
        d_ctx = tokens.transpose(1, 2).reshape(b, c, hp, wp)

        d_up = F.interpolate(d_ctx, size=f_quarter.shape[-2:], mode="bilinear", align_corners=False)
        fused_q = self.fuse_quarter(torch.cat([f_quarter, d_up], dim=1))

        u_half = F.interpolate(fused_q, size=f_half.shape[-2:], mode="bilinear", align_corners=False)
        u_half = self.up_half(torch.cat([u_half, f_half], dim=1))

        u_full = F.interpolate(u_half, size=f_full.shape[-2:], mode="bilinear", align_corners=False)
        u_full = self.up_full(torch.cat([u_full, f_full], dim=1))

        occluded_logits = self.occluded_head(u_full)
        amodal_logits = self.amodal_head(u_full)

        global_pool = fused_q.mean(dim=(-2, -1))
        max_pool = fused_q.amax(dim=(-2, -1))
        quality_score = torch.sigmoid(self.quality_head(torch.cat([global_pool, max_pool], dim=1)))

        return {
            "amodal_logits": amodal_logits,
            "occluded_logits": occluded_logits,
            "quality_score": quality_score,
        }


def extract_dinov2_patch_grid(
    backbone: nn.Module,
    processor: Any,
    pil_crops: Sequence[Image.Image],
    device: str,
) -> torch.Tensor:
    """Extract spatial DINOv2 patch tokens `(B, C, H_p, W_p)` from frozen ViT-B/14."""
    inputs = processor(images=list(pil_crops), return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    with torch.no_grad():
        outputs = backbone(pixel_values=pixel_values)
    hidden = outputs.last_hidden_state  # (B, 1 + N_patches, C)
    patch_tokens = hidden[:, 1:, :]
    b, n_tok, c = patch_tokens.shape
    side = int(round(n_tok**0.5))
    if side * side != n_tok:
        # Handle non-square patch grids cleanly using input tensor dimensions (patch_size = 14).
        patch_sz = int(getattr(backbone.config, "patch_size", 14))
        hp = pixel_values.shape[-2] // patch_sz
        wp = pixel_values.shape[-1] // patch_sz
        patch_tokens = patch_tokens[:, : hp * wp, :]
        return patch_tokens.transpose(1, 2).reshape(b, c, hp, wp)
    return patch_tokens.transpose(1, 2).reshape(b, c, side, side)


class Dinov2Sam2AmodalBackend(AmodalCompletionBackend):
    """Self-contained single-image amodal completion backend."""

    backend_name = "self_contained"

    def __init__(self, config: Optional[SelfContainedAmodalConfig] = None):
        self.cfg = config or SelfContainedAmodalConfig()
        self._processor = None
        self._backbone: Optional[nn.Module] = None
        self._decoder: Optional[AmodalCompletionNet] = None
        self._is_trained_checkpoint = False

    def load_model(self) -> None:
        from transformers import AutoImageProcessor, Dinov2Model

        dino_dir = self.cfg.dinov2_dir or resolve_dinov2_dir()
        if not dino_dir.exists():
            raise FileNotFoundError(
                f"DINOv2 checkpoint directory missing: {dino_dir}. "
                "Run `python tools/setup/download_checkpoints.py` when authorized."
            )

        ckpt_exists = self.cfg.checkpoint_path.is_file()
        if not ckpt_exists and self.cfg.untrained_checkpoint_policy == "strict":
            raise FileNotFoundError(
                f"Amodal completion checkpoint not found at {self.cfg.checkpoint_path}. "
                "Train it via `python tools/experiments/musep/train_amodal_completer.py` "
                "or set `amodal.self_contained.untrained_checkpoint_policy: allow_uninitialized` "
                "for dry-run architecture testing."
            )

        device = self.cfg.device if (self.cfg.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self._processor = AutoImageProcessor.from_pretrained(str(dino_dir), local_files_only=True)
        self._backbone = Dinov2Model.from_pretrained(str(dino_dir), local_files_only=True).to(device).eval()
        for p in self._backbone.parameters():
            p.requires_grad = False

        embed_dim = int(self._backbone.config.hidden_size)
        hidden_dim = self.cfg.hidden_dim
        num_heads = self.cfg.num_attention_heads
        if ckpt_exists:
            ckpt = torch.load(self.cfg.checkpoint_path, map_location="cpu", weights_only=False)
            hidden_dim = int(ckpt.get("hidden_dim", hidden_dim))
            num_heads = int(ckpt.get("num_attention_heads", num_heads))
            self._decoder = AmodalCompletionNet(
                dino_dim=embed_dim,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=self.cfg.dropout,
            )
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self._decoder.load_state_dict(state)
            self._is_trained_checkpoint = True
            logger.info("[MuSeP-Amodal] Loaded trained AmodalCompletionNet from %s", self.cfg.checkpoint_path)
        else:
            self._decoder = AmodalCompletionNet(
                dino_dim=embed_dim,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=self.cfg.dropout,
            )
            self._is_trained_checkpoint = False
            logger.warning(
                "[MuSeP-Amodal] Initialized UNTRAINED AmodalCompletionNet (policy=%s)",
                self.cfg.untrained_checkpoint_policy,
            )

        self._decoder = self._decoder.to(device).eval()

    def unload_model(self) -> None:
        self._decoder = None
        self._backbone = None
        self._processor = None
        release_gpu_memory("MuSeP self_contained amodal unload")

    @torch.no_grad()
    def predict_image(
        self,
        image_rgb: np.ndarray,
        visible_objects: Sequence[VisibleObjectInput],
    ) -> Dict[str, RawAmodalPrediction]:
        if self._decoder is None or self._backbone is None or self._processor is None:
            raise RuntimeError("Call load_model() before predict_image().")
        if not visible_objects:
            return {}

        device = next(self._decoder.parameters()).device
        h, w = image_rgb.shape[:2]

        all_vis = {obj.id: obj.visible_mask.astype(bool) for obj in visible_objects}
        pil_crops: List[Image.Image] = []
        spatial_tensors: List[torch.Tensor] = []
        roi_boxes: List[Tuple[int, int, int, int]] = []
        valid_objs: List[VisibleObjectInput] = []
        predictions: Dict[str, RawAmodalPrediction] = {}

        for obj in visible_objects:
            vis = all_vis[obj.id]
            if int(vis.sum()) == 0:
                predictions[obj.id] = RawAmodalPrediction(
                    id=obj.id,
                    amodal_mask=None,
                    status_hint=AmodalPredictionStatus.INVALID_VISIBLE_MASK,
                    diagnostic_note="empty visible_mask",
                )
                continue

            other_union = np.zeros((h, w), dtype=bool)
            if self.cfg.use_occluder_context:
                for oid, omask in all_vis.items():
                    if oid != obj.id:
                        other_union |= omask

            roi_box = compute_expanded_roi_box(
                obj.visible_bbox, (h, w), expand_factor=self.cfg.roi_expand_factor,
            )
            pil_crop, spatial_t = prepare_roi_spatial_inputs(
                image_rgb, vis, other_union, roi_box, roi_size=self.cfg.roi_size,
            )
            pil_crops.append(pil_crop)
            spatial_tensors.append(spatial_t)
            roi_boxes.append(roi_box)
            valid_objs.append(obj)

        if not valid_objs:
            return predictions

        dino_grid = extract_dinov2_patch_grid(self._backbone, self._processor, pil_crops, str(device))
        spatial_batch = torch.stack(spatial_tensors, dim=0).to(device)
        out = self._decoder(spatial_batch, dino_grid)

        amodal_probs_roi = torch.sigmoid(out["amodal_logits"]).squeeze(1).cpu().numpy()
        occluded_probs_roi = torch.sigmoid(out["occluded_logits"]).squeeze(1).cpu().numpy()
        quality_scores = out["quality_score"].squeeze(1).cpu().numpy()

        for idx, obj in enumerate(valid_objs):
            x1, y1, x2, y2 = roi_boxes[idx]
            rw, rh = max(1, x2 - x1), max(1, y2 - y1)

            amo_roi = cv2.resize(amodal_probs_roi[idx], (rw, rh), interpolation=cv2.INTER_LINEAR)
            occ_roi = cv2.resize(occluded_probs_roi[idx], (rw, rh), interpolation=cv2.INTER_LINEAR)

            full_prob = np.zeros((h, w), dtype=np.float32)
            full_occ_prob = np.zeros((h, w), dtype=np.float32)
            full_prob[y1:y2, x1:x2] = amo_roi
            full_occ_prob[y1:y2, x1:x2] = occ_roi

            vis = all_vis[obj.id]
            inferred_occ = (~vis) & (
                (full_occ_prob >= self.cfg.occluded_prob_threshold)
                | (full_prob >= self.cfg.amodal_prob_threshold)
            )
            amodal_mask = vis | inferred_occ

            # Confidence combines learned quality score with pixelwise certainty over predicted amodal support.
            support = amodal_mask
            if int(support.sum()) > 0:
                p_sup = np.clip(np.maximum(full_prob[support], vis[support].astype(np.float32)), 1e-5, 1.0 - 1e-5)
                bin_entropy = -(p_sup * np.log2(p_sup) + (1.0 - p_sup) * np.log2(1.0 - p_sup))
                pixel_certainty = float(1.0 - np.mean(bin_entropy))
            else:
                pixel_certainty = 0.0
            quality = float(quality_scores[idx])
            conf = float(np.clip(0.55 * quality + 0.45 * pixel_certainty, 0.0, 1.0))
            if not self._is_trained_checkpoint:
                conf *= 0.25

            predictions[obj.id] = RawAmodalPrediction(
                id=obj.id,
                amodal_mask=amodal_mask,
                amodal_prob_map=np.maximum(full_prob, vis.astype(np.float32)),
                amodal_confidence=round(conf, 4),
                diagnostic_note="" if self._is_trained_checkpoint else "untrained_weights",
            )

        return predictions
