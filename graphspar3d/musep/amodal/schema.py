"""Versioned MuSeP v1.1-journal visible & amodal mask representations and occlusion ratio logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MUSEP_AMODAL_SCHEMA_VERSION = "1.1-journal"


class AmodalPredictionStatus(str, Enum):
    """Explicit validity status for visible and amodal mask predictions."""

    VALID = "valid"
    VISIBLE_ONLY_BASELINE = "visible_only_baseline"
    MISSING_PREDICTION = "missing_prediction"
    INVALID_VISIBLE_MASK = "invalid_visible_mask"
    INVALID_AMODAL_MASK = "invalid_amodal_mask"
    DEGENERATE_AREA = "degenerate_area"


class EvidenceSource(str, Enum):
    """Strict provenance tag separating observed pixels from inferred hidden regions."""

    OBSERVED_RGB = "observed_rgb"
    INFERRED_AMODAL = "inferred_amodal"


@dataclass
class OcclusionComputationResult:
    """Validated visible/amodal/occluded masks and occlusion ratio O_i = 1 - A_vis / A_amodal."""

    status: AmodalPredictionStatus
    visible_mask: Optional[np.ndarray]
    amodal_mask: Optional[np.ndarray]
    inferred_occluded_mask: Optional[np.ndarray]
    visible_area: int
    amodal_area: Optional[int]
    inferred_occluded_area: Optional[int]
    occlusion_ratio: Optional[float]
    was_clamped_to_visible_superset: bool = False
    diagnostic_note: str = ""


def _mask_to_bbox(mask: Optional[np.ndarray]) -> Optional[List[float]]:
    if mask is None or mask.ndim != 2:
        return None
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return [
        round(float(xs.min()), 2),
        round(float(ys.min()), 2),
        round(float(xs.max() + 1), 2),
        round(float(ys.max() + 1), 2),
    ]


def compute_occlusion_from_masks(
    visible_mask: Optional[np.ndarray],
    amodal_mask: Optional[np.ndarray],
    *,
    enforce_visible_superset: bool = True,
    min_valid_pixels: int = 1,
    is_visible_only_baseline: bool = False,
) -> OcclusionComputationResult:
    """
    Compute validated visible, amodal, and inferred-occluded regions plus occlusion ratio:

        O_i = 1 - (A_i^visible / A_i^amodal)

    Explicitly handles missing predictions and invalid/empty masks without conflating
    inferred hidden pixels with observed visible image pixels.
    """
    if visible_mask is None or not isinstance(visible_mask, np.ndarray) or visible_mask.ndim != 2:
        return OcclusionComputationResult(
            status=AmodalPredictionStatus.INVALID_VISIBLE_MASK,
            visible_mask=None,
            amodal_mask=None,
            inferred_occluded_mask=None,
            visible_area=0,
            amodal_area=None,
            inferred_occluded_area=None,
            occlusion_ratio=None,
            diagnostic_note="visible_mask is None or not a 2D array",
        )

    vis_bool = visible_mask.astype(bool)
    vis_area = int(vis_bool.sum())
    if vis_area < max(1, int(min_valid_pixels)):
        return OcclusionComputationResult(
            status=AmodalPredictionStatus.INVALID_VISIBLE_MASK,
            visible_mask=vis_bool,
            amodal_mask=None,
            inferred_occluded_mask=np.zeros_like(vis_bool, dtype=bool),
            visible_area=vis_area,
            amodal_area=None,
            inferred_occluded_area=None,
            occlusion_ratio=None,
            diagnostic_note=f"visible_area={vis_area} < min_valid_pixels={min_valid_pixels}",
        )

    if is_visible_only_baseline:
        return OcclusionComputationResult(
            status=AmodalPredictionStatus.VISIBLE_ONLY_BASELINE,
            visible_mask=vis_bool,
            amodal_mask=None,
            inferred_occluded_mask=None,
            visible_area=vis_area,
            amodal_area=None,
            inferred_occluded_area=None,
            occlusion_ratio=None,
            diagnostic_note="A0 visible-only baseline (amodal completion disabled)",
        )

    if amodal_mask is None:
        return OcclusionComputationResult(
            status=AmodalPredictionStatus.MISSING_PREDICTION,
            visible_mask=vis_bool,
            amodal_mask=None,
            inferred_occluded_mask=None,
            visible_area=vis_area,
            amodal_area=None,
            inferred_occluded_area=None,
            occlusion_ratio=None,
            diagnostic_note="amodal_mask prediction missing",
        )

    if not isinstance(amodal_mask, np.ndarray) or amodal_mask.shape != vis_bool.shape:
        return OcclusionComputationResult(
            status=AmodalPredictionStatus.INVALID_AMODAL_MASK,
            visible_mask=vis_bool,
            amodal_mask=None,
            inferred_occluded_mask=None,
            visible_area=vis_area,
            amodal_area=None,
            inferred_occluded_area=None,
            occlusion_ratio=None,
            diagnostic_note=(
                f"amodal_mask shape {getattr(amodal_mask, 'shape', None)} != visible_mask shape {vis_bool.shape}"
            ),
        )

    raw_amodal = amodal_mask.astype(bool)
    raw_amodal_area = int(raw_amodal.sum())
    if raw_amodal_area < max(1, int(min_valid_pixels)):
        return OcclusionComputationResult(
            status=AmodalPredictionStatus.DEGENERATE_AREA,
            visible_mask=vis_bool,
            amodal_mask=raw_amodal,
            inferred_occluded_mask=np.zeros_like(vis_bool, dtype=bool),
            visible_area=vis_area,
            amodal_area=raw_amodal_area,
            inferred_occluded_area=0,
            occlusion_ratio=None,
            diagnostic_note="predicted amodal mask has zero/degenerate area",
        )

    # Inferred hidden pixels are strictly outside the observed visible mask.
    inferred_occluded = raw_amodal & (~vis_bool)
    missing_vis_pixels = int((vis_bool & (~raw_amodal)).sum())
    was_clamped = False

    if enforce_visible_superset:
        effective_amodal = vis_bool | inferred_occluded
        was_clamped = missing_vis_pixels > 0
    else:
        effective_amodal = raw_amodal
        if int(effective_amodal.sum()) < vis_area:
            return OcclusionComputationResult(
                status=AmodalPredictionStatus.DEGENERATE_AREA,
                visible_mask=vis_bool,
                amodal_mask=effective_amodal,
                inferred_occluded_mask=inferred_occluded,
                visible_area=vis_area,
                amodal_area=int(effective_amodal.sum()),
                inferred_occluded_area=int(inferred_occluded.sum()),
                occlusion_ratio=None,
                diagnostic_note="raw amodal_area < visible_area while enforce_visible_superset=False",
            )

    amodal_area = int(effective_amodal.sum())
    occluded_area = int(inferred_occluded.sum())
    ratio = float(np.clip(1.0 - (float(vis_area) / float(amodal_area)), 0.0, 1.0))

    return OcclusionComputationResult(
        status=AmodalPredictionStatus.VALID,
        visible_mask=vis_bool,
        amodal_mask=effective_amodal,
        inferred_occluded_mask=inferred_occluded,
        visible_area=vis_area,
        amodal_area=amodal_area,
        inferred_occluded_area=occluded_area,
        occlusion_ratio=round(ratio, 6),
        was_clamped_to_visible_superset=was_clamped,
    )


@dataclass
class AmodalObjectRecord:
    """
    Per-object MuSeP v1.1-journal record keeping observed and inferred regions distinct.

    Compatible with v1.0 MaskRecord via `to_v1_mask_dict()` while exposing amodal fields
    and forward-compatible slots for Phase-1 geometry/uncertainty experiments (A2-A5).
    """

    id: str
    visible_bbox: List[float]
    visible_area: int
    segmentation_confidence: float
    visible_mask_path: str = ""
    visible_crop_path: str = ""
    label: str = "object"
    visible_evidence_source: str = EvidenceSource.OBSERVED_RGB.value

    # Amodal extension fields (populated in A1, None/baseline in A0)
    status: AmodalPredictionStatus = AmodalPredictionStatus.VISIBLE_ONLY_BASELINE
    amodal_backend: str = "sam2_visible_only"
    amodal_bbox: Optional[List[float]] = None
    amodal_area: Optional[int] = None
    inferred_occluded_area: Optional[int] = None
    occlusion_ratio: Optional[float] = None
    amodal_confidence: Optional[float] = None
    amodal_mask_path: Optional[str] = None
    inferred_occluded_mask_path: Optional[str] = None
    inferred_evidence_source: Optional[str] = None
    was_clamped_to_visible_superset: bool = False
    layer_order: Optional[int] = None
    diagnostic_note: str = ""
    occlusion_severity: Optional[Dict[str, Any]] = None

    # Reserved optional slots for subsequent Phase-1 worktrees (A2-A5)
    observed_geometry: Optional[Dict[str, Any]] = None
    inferred_geometry: Optional[Dict[str, Any]] = None
    uncertainties: Optional[Dict[str, Any]] = None

    # Transient in-memory masks (not serialized directly into JSON)
    visible_mask: Optional[np.ndarray] = field(default=None, repr=False)
    amodal_mask: Optional[np.ndarray] = field(default=None, repr=False)
    inferred_occluded_mask: Optional[np.ndarray] = field(default=None, repr=False)
    amodal_prob_map: Optional[np.ndarray] = field(default=None, repr=False)

    def to_v1_mask_dict(self) -> Dict[str, Any]:
        """Exact v1.0 `masks.json` record preserving compatibility with MasksPayload.from_dict."""
        return {
            "id": self.id,
            "mask_area": int(self.visible_area),
            "bbox": [round(float(v), 2) for v in self.visible_bbox],
            "area": int(self.visible_area),
            "mask_path": self.visible_mask_path,
            "crop_path": self.visible_crop_path,
            "sam_score": round(float(self.segmentation_confidence), 4),
            "label": self.label,
        }

    def to_journal_dict(self) -> Dict[str, Any]:
        """Versioned v1.1-journal representation separating observed and inferred evidence."""
        payload: Dict[str, Any] = {
            **self.to_v1_mask_dict(),
            "segmentation_confidence": round(float(self.segmentation_confidence), 4),
            "observed_region": {
                "evidence_source": self.visible_evidence_source,
                "visible_mask_path": self.visible_mask_path,
                "visible_crop_path": self.visible_crop_path,
                "visible_bbox": [round(float(v), 2) for v in self.visible_bbox],
                "visible_area": int(self.visible_area),
            },
            "amodal": {
                "status": self.status.value,
                "backend": self.amodal_backend,
                "amodal_mask_path": self.amodal_mask_path,
                "inferred_occluded_mask_path": self.inferred_occluded_mask_path,
                "inferred_evidence_source": self.inferred_evidence_source,
                "amodal_bbox": [round(float(v), 2) for v in self.amodal_bbox] if self.amodal_bbox else None,
                "visible_area": int(self.visible_area),
                "amodal_area": int(self.amodal_area) if self.amodal_area is not None else None,
                "inferred_occluded_area": (
                    int(self.inferred_occluded_area) if self.inferred_occluded_area is not None else None
                ),
                "occlusion_ratio": (
                    round(float(self.occlusion_ratio), 4) if self.occlusion_ratio is not None else None
                ),
                "amodal_confidence": (
                    round(float(self.amodal_confidence), 4) if self.amodal_confidence is not None else None
                ),
                "was_clamped_to_visible_superset": bool(self.was_clamped_to_visible_superset),
                "layer_order": self.layer_order,
                "diagnostic_note": self.diagnostic_note,
            },
            "occlusion_severity": self.occlusion_severity,
        }
        if self.observed_geometry is not None:
            payload["observed_geometry"] = self.observed_geometry
        if self.inferred_geometry is not None:
            payload["inferred_geometry"] = self.inferred_geometry
        if self.uncertainties is not None:
            payload["uncertainties"] = self.uncertainties
        return payload


@dataclass
class AmodalMasksPayload:
    """Top-level `01_masks/amodal_masks.json` payload."""

    image_path: str
    image_size: Tuple[int, int]  # (H, W)
    ablation_id: str
    amodal_enabled: bool
    amodal_backend: str
    objects: List[AmodalObjectRecord]
    discovery: str = "sam2_amg"
    schema_version: str = MUSEP_AMODAL_SCHEMA_VERSION
    timestamp: str = ""
    summary_stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "ablation_id": self.ablation_id,
            "image_path": self.image_path,
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "discovery": self.discovery,
            "amodal_enabled": self.amodal_enabled,
            "amodal_backend": self.amodal_backend,
            "num_masks": len(self.objects),
            "objects": [o.to_journal_dict() for o in self.objects],
            "summary_stats": self.summary_stats,
            "timestamp": self.timestamp,
        }
