"""Inference-safe single-image dataset contracts and separated GT evaluation records."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np


class DatasetFamily(str, Enum):
    """Supported benchmark families for the GraphSpaR3D journal extension."""

    CLEVR = "clevr"
    CLEVR_COGENT = "cogent"
    CLEVR_SPATIALOCC_10K = "clevr_spatialocc_10k"
    SUPER_CLEVR_3D = "super_clevr_3d"
    SCANQA_SINGLE_FRAME = "scanqa_single_frame"
    KINS = "kins"
    COCOA = "cocoa"
    D2SA = "d2sa"
    SCANNET_GEOMETRY_EVAL = "scannet_geometry_eval"
    SCANNETPP_GEOMETRY_EVAL = "scannetpp_geometry_eval"


@dataclass(frozen=True)
class DatasetCapabilities:
    """Explicitly declares which annotations and tasks a dataset genuinely supports."""

    supports_vqa: bool
    supports_visible_masks_gt: bool
    supports_amodal_masks_gt: bool
    supports_occlusion_order_gt: bool
    supports_3d_geometry_gt: bool
    single_rgb_inference_only: bool = True
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "supports_vqa": self.supports_vqa,
            "supports_visible_masks_gt": self.supports_visible_masks_gt,
            "supports_amodal_masks_gt": self.supports_amodal_masks_gt,
            "supports_occlusion_order_gt": self.supports_occlusion_order_gt,
            "supports_3d_geometry_gt": self.supports_3d_geometry_gt,
            "single_rgb_inference_only": self.single_rgb_inference_only,
            "notes": self.notes,
        }


class InferenceProtocol(str, Enum):
    """Non-negotiable inference input protocol."""

    SINGLE_RGB_IMAGE = "single_rgb_image"


class SplitLeakageError(RuntimeError):
    """Raised when image or scene identifiers overlap across disjoint splits."""


class GroundTruthAccessError(PermissionError):
    """Raised when ground-truth annotations are accessed without explicit eval/supervision authorization."""


_PROHIBITED_INFERENCE_KEYS = frozenset({
    "answer",
    "answers",
    "ground_truth",
    "program",
    "gt_scene_graph",
    "amodal_mask_gt",
    "visible_mask_gt",
    "depth_gt",
    "point_cloud_gt",
    "rgbd",
    "multi_view_images",
    "3d_coords",
    "pixel_coords",
    "object_ids_gt",
})


def require_ground_truth_authorization(allow_ground_truth: bool, caller: str) -> None:
    """Guard ensuring GT loaders are never invoked silently from inference code."""
    if not allow_ground_truth:
        raise GroundTruthAccessError(
            f"{caller} accesses ground-truth supervision/evaluation data and requires "
            "allow_ground_truth=True. Ground-truth inputs are prohibited during single-image inference."
        )


def verify_split_disjointness(
    splits_to_ids: Mapping[str, Iterable[str]],
) -> Dict[str, Any]:
    """Verify pairwise disjointness of image/scene identifiers across dataset splits."""
    normalized: Dict[str, Set[str]] = {
        split: {str(item) for item in ids}
        for split, ids in splits_to_ids.items()
    }
    names = sorted(normalized.keys())
    overlaps: Dict[str, List[str]] = {}
    for i, s_a in enumerate(names):
        for s_b in names[i + 1 :]:
            shared = sorted(normalized[s_a] & normalized[s_b])
            if shared:
                overlaps[f"{s_a}_vs_{s_b}"] = shared[:20]
    if overlaps:
        raise SplitLeakageError(f"Detected split leakage across splits: {overlaps}")
    return {
        "disjoint": True,
        "split_counts": {k: len(v) for k, v in normalized.items()},
    }


@dataclass(frozen=True)
class SingleImageVQASample:
    """
    Strictly inference-safe sample: one RGB image path + one natural-language question.

    Contains zero ground-truth answers, functional programs, depth maps, or 3D geometry.
    """

    sample_id: str
    dataset_family: DatasetFamily
    split: str
    image_path: Path
    question: str
    question_id: str
    image_id: str = ""
    scene_id: Optional[str] = None
    category: Optional[str] = None
    protocol: InferenceProtocol = InferenceProtocol.SINGLE_RGB_IMAGE
    protocol_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bad = set(self.protocol_metadata.keys()) & _PROHIBITED_INFERENCE_KEYS
        if bad:
            raise GroundTruthAccessError(
                f"Prohibited ground-truth keys {sorted(bad)} found in SingleImageVQASample.protocol_metadata"
            )

    def to_inference_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "dataset_family": self.dataset_family.value,
            "split": self.split,
            "image_path": str(self.image_path),
            "image_id": self.image_id or self.image_path.stem,
            "scene_id": self.scene_id,
            "question_id": self.question_id,
            "question": self.question,
            "category": self.category,
            "protocol": self.protocol.value,
            "protocol_metadata": dict(self.protocol_metadata),
        }


@dataclass
class PartMaskAnnotation:
    """Supervision/evaluation part annotation (e.g., Super-CLEVR-3D object parts)."""

    part_name: str
    visible_mask: Optional[np.ndarray] = None
    amodal_mask: Optional[np.ndarray] = None


@dataclass
class ObjectAmodalAnnotation:
    """Per-object visible/amodal/3D ground-truth annotations for training or evaluation only."""

    object_id: str
    category_label: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    visible_mask: Optional[np.ndarray] = None
    amodal_mask: Optional[np.ndarray] = None
    occluded_mask: Optional[np.ndarray] = None
    visible_bbox: Optional[List[float]] = None
    amodal_bbox: Optional[List[float]] = None
    occlusion_ratio_gt: Optional[float] = None
    layer_order_gt: Optional[int] = None
    pixel_center: Optional[Tuple[float, float]] = None
    pose_3d: Optional[Dict[str, Any]] = None
    parts: List[PartMaskAnnotation] = field(default_factory=list)
    annotation_source: str = "ground_truth"

    def compute_areas_and_ratio(self) -> Tuple[int, int, Optional[float]]:
        vis_area = int(self.visible_mask.sum()) if self.visible_mask is not None else 0
        amo_area = int(self.amodal_mask.sum()) if self.amodal_mask is not None else 0
        if self.amodal_mask is not None and amo_area > 0:
            ratio = float(np.clip(1.0 - (vis_area / float(amo_area)), 0.0, 1.0))
        else:
            ratio = self.occlusion_ratio_gt
        return vis_area, amo_area, ratio


@dataclass
class ImageAmodalGroundTruth:
    """Per-image ground-truth object annotations (strictly non-inference)."""

    image_id: str
    image_path: Path
    dataset_family: DatasetFamily
    split: str
    image_size: Tuple[int, int]  # (H, W)
    objects: List[ObjectAmodalAnnotation] = field(default_factory=list)
    occlusion_edges_gt: List[Tuple[str, str]] = field(default_factory=list)  # (occluder_id, occludee_id)
    depth_map_gt: Optional[np.ndarray] = None
    annotation_quality: str = "exact"  # exact | analytic_projection | visible_only | rgbd_backprojected
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GroundTruthEvalRecord:
    """Evaluation-only ground truth corresponding to a SingleImageVQASample."""

    sample_id: str
    question_id: str
    dataset_family: DatasetFamily
    split: str
    answer: Optional[str] = None
    answers_all: List[str] = field(default_factory=list)
    program: Optional[List[Dict[str, Any]]] = None
    scene_id: Optional[str] = None
    scene_metadata: Dict[str, Any] = field(default_factory=dict)
    amodal_gt: Optional[ImageAmodalGroundTruth] = None
    benchmark_protocol: str = "standard_single_image"
    comparable_to_full_3d_benchmark: bool = True
    coverage_status: str = "covered"
    coverage_notes: Dict[str, Any] = field(default_factory=dict)


def decode_rle_mask(rle: Mapping[str, Any], default_shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Decode uncompressed or COCO compressed-LEB128 RLE mask into a boolean (H, W) array."""
    size = rle.get("size") or default_shape
    if not size or len(size) != 2:
        raise ValueError(f"RLE mask missing valid [H, W] size: {rle}")
    h, w = int(size[0]), int(size[1])
    counts = rle.get("counts")
    if counts is None:
        raise ValueError("RLE mask missing 'counts'")
    if isinstance(counts, (bytes, bytearray)):
        counts = counts.decode("ascii")
    if isinstance(counts, str):
        nums = _decode_coco_leb128_counts(counts)
    elif isinstance(counts, Sequence):
        nums = [int(x) for x in counts]
    else:
        raise TypeError(f"Unsupported RLE counts type: {type(counts)!r}")

    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    val = 0
    for run in nums:
        run_i = max(0, int(run))
        end = min(h * w, pos + run_i)
        if val == 1 and end > pos:
            flat[pos:end] = 1
        pos = end
        val = 1 - val
        if pos >= h * w:
            break
    order = str(rle.get("order", "F")).upper()
    return flat.reshape((h, w), order="F" if order == "F" else "C").astype(bool)


def decode_polygon_or_rle_mask(seg: Any, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    """Decode COCO polygon list `[[x1,y1,...], ...]` or RLE dict into boolean `(H, W)` mask."""
    if seg is None:
        return None
    if isinstance(seg, Mapping) and "counts" in seg:
        return decode_rle_mask(seg, default_shape=hw)
    if isinstance(seg, list) and seg:
        if isinstance(seg[0], Mapping) and "counts" in seg[0]:
            out = np.zeros(hw, dtype=bool)
            for item in seg:
                out |= decode_rle_mask(item, default_shape=hw)
            return out
        canvas = np.zeros(hw, dtype=np.uint8)
        polys = []
        for poly in seg:
            if isinstance(poly, (list, tuple)) and len(poly) >= 6:
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                polys.append(np.round(pts).astype(np.int32))
        if polys:
            cv2.fillPoly(canvas, polys, 1)
            return canvas.astype(bool)
    return None


def _decode_coco_leb128_counts(s: str) -> List[int]:
    cnts: List[int] = []
    p = 0
    n = len(s)
    while p < n:
        x = 0
        k = 0
        more = 1
        while more:
            if p >= n:
                break
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(int(x))
    return cnts


def mask_to_xyxy_bbox(mask: np.ndarray) -> Optional[List[float]]:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0]


class BenchmarkDatasetAdapter(ABC):
    """Unified dataset interface keeping single-image inference isolated from GT annotations."""

    dataset_family: DatasetFamily

    def capabilities(self) -> DatasetCapabilities:
        """Default capability declaration; overridden by perception-only real-world datasets."""
        return DatasetCapabilities(
            supports_vqa=True,
            supports_visible_masks_gt=True,
            supports_amodal_masks_gt=True,
            supports_occlusion_order_gt=True,
            supports_3d_geometry_gt=True,
            single_rgb_inference_only=True,
        )

    @abstractmethod
    def iter_inference_samples(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> Iterator[SingleImageVQASample]:
        """Yield strictly inference-safe (RGB image, NL question) samples."""

    @abstractmethod
    def iter_inference_images(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
    ) -> Iterator[Tuple[str, Path]]:
        """Yield unique (image_id, image_path) pairs for single-image perception experiments."""

    @abstractmethod
    def load_eval_ground_truth(
        self,
        sample: SingleImageVQASample,
        *,
        allow_ground_truth: bool = False,
    ) -> GroundTruthEvalRecord:
        """Load GT answer/scene annotations for evaluation only (requires allow_ground_truth=True)."""

    @abstractmethod
    def load_image_amodal_gt(
        self,
        image_id: str,
        split: str,
        *,
        allow_ground_truth: bool = False,
    ) -> Optional[ImageAmodalGroundTruth]:
        """Load per-object visible/amodal/3D GT annotations for training or evaluation only."""

    @abstractmethod
    def verify_splits(self, splits: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Verify official split structure and absence of train/val/test leakage."""
