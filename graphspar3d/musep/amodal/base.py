"""Common backend contract for self-contained and external amodal segmentation models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from graphspar3d.musep.amodal.schema import AmodalPredictionStatus


class ExternalAdapterNotReadyError(RuntimeError):
    """Raised when an external adapter's repository, dependencies, or checkpoint are not installed."""


@dataclass(frozen=True)
class ExternalModelSpec:
    """Declarative specification for external perception backends (CObL, EUREKA/IRAIS, ZeroShape-W)."""

    name: str
    task: str
    expected_repo_relpath: str
    expected_checkpoint_relpath: str
    required_packages: Tuple[str, ...]
    inference_inputs: Tuple[str, ...]
    inference_outputs: Tuple[str, ...]
    single_image_compliant: bool = True
    notes: str = ""


COBL_EXTERNAL_SPEC = ExternalModelSpec(
    name="cobl",
    task="layered_amodal_instance_segmentation",
    expected_repo_relpath="external/CObL",
    expected_checkpoint_relpath="checkpoints/amodal/cobl/cobl_best.pth",
    required_packages=("torch", "torchvision", "opencv-python"),
    inference_inputs=("rgb_image_uint8[H,W,3]", "optional_sam2_visible_masks[N,H,W]"),
    inference_outputs=("amodal_mask_bool[H,W]", "amodal_prob_float32[H,W]", "layer_order_int", "amodal_confidence"),
    notes="Concurrent Object Layers adapter; aligns predicted object layers to SAM 2.1 visible instances via visible-region IoU.",
)

EUREKA_IRAIS_EXTERNAL_SPEC = ExternalModelSpec(
    name="eureka_irais",
    task="visible_mask_conditioned_amodal_segmentation",
    expected_repo_relpath="external/EUREKA_IRAIS",
    expected_checkpoint_relpath="checkpoints/amodal/eureka_irais/amodal_best.pth",
    required_packages=("torch", "torchvision", "opencv-python"),
    inference_inputs=("rgb_image_uint8[H,W,3]", "visible_mask_bool[H,W]", "visible_bbox_xyxy[4]"),
    inference_outputs=("amodal_mask_bool[H,W]", "amodal_prob_float32[H,W]", "amodal_confidence"),
    notes="Visible-mask-prompted amodal completion adapter for EUREKA / IRAIS architectures.",
)

# Interface specification reserved for the later `experiment/musep/zeroshape-comparison` worktree.
ZEROSHAPE_W_EXTERNAL_SPEC = ExternalModelSpec(
    name="zeroshape_w",
    task="single_image_amodal_3d_shape_reconstruction",
    expected_repo_relpath="external/ZeroShape",
    expected_checkpoint_relpath="checkpoints/geometry/zeroshape_w/zeroshape_w.pt",
    required_packages=("torch", "torchvision", "einops", "timm"),
    inference_inputs=("rgb_image_uint8[H,W,3]", "observed_visible_mask_bool[H,W]", "optional_amodal_mask_bool[H,W]"),
    inference_outputs=("observed_surface_points[M,3]", "inferred_amodal_shape_points[K,3]", "shape_completion_uncertainty"),
    notes=(
        "Declarative spec only in experiment/musep/amodal-segmentation; "
        "full 3D geometry adapter belongs to experiment/musep/zeroshape-comparison."
    ),
)


@dataclass
class VisibleObjectInput:
    """Strictly single-image visible segmentation evidence passed to amodal completion backends."""

    id: str
    visible_mask: np.ndarray        # bool (H, W), strictly observed image evidence
    visible_bbox: List[float]       # [x1, y1, x2, y2]
    segmentation_confidence: float  # SAM 2.1 score


@dataclass
class RawAmodalPrediction:
    """Raw output from an AmodalCompletionBackend for a single visible object."""

    id: str
    amodal_mask: Optional[np.ndarray]
    amodal_prob_map: Optional[np.ndarray] = None
    amodal_confidence: Optional[float] = None
    layer_order: Optional[int] = None
    status_hint: Optional[AmodalPredictionStatus] = None
    diagnostic_note: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


class AmodalCompletionBackend(ABC):
    """
    Common pluggable interface for A0 (visible-only), self-contained PyTorch completion,
    CObL, and EUREKA/IRAIS adapters.
    """

    backend_name: str = "abstract"

    @abstractmethod
    def load_model(self) -> None:
        """Load weights onto target device."""

    @abstractmethod
    def unload_model(self) -> None:
        """Release weights and clear GPU cache."""

    @abstractmethod
    def predict_image(
        self,
        image_rgb: np.ndarray,
        visible_objects: Sequence[VisibleObjectInput],
    ) -> Dict[str, RawAmodalPrediction]:
        """
        Predict amodal masks from ONE RGB image and its SAM 2.1 visible masks.

        Must never read ground-truth scene JSON, depth maps, or multi-view inputs.
        """


class VisibleOnlyBaselineBackend(AmodalCompletionBackend):
    """No-op backend representing the A0 SAM 2.1 visible-only baseline."""

    backend_name = "sam2_visible_only"

    def load_model(self) -> None:
        return None

    def unload_model(self) -> None:
        return None

    def predict_image(
        self,
        image_rgb: np.ndarray,
        visible_objects: Sequence[VisibleObjectInput],
    ) -> Dict[str, RawAmodalPrediction]:
        return {
            obj.id: RawAmodalPrediction(
                id=obj.id,
                amodal_mask=None,
                amodal_prob_map=None,
                amodal_confidence=None,
                status_hint=AmodalPredictionStatus.VISIBLE_ONLY_BASELINE,
                diagnostic_note="A0 visible-only baseline",
            )
            for obj in visible_objects
        }
