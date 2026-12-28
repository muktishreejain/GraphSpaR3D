"""Unified single-image dataset adapters across synthetic and real-world benchmarks."""

from __future__ import annotations

from graphspar3d.datasets.base import (
    BenchmarkDatasetAdapter,
    DatasetCapabilities,
    DatasetFamily,
    GroundTruthAccessError,
    GroundTruthEvalRecord,
    ImageAmodalGroundTruth,
    InferenceProtocol,
    ObjectAmodalAnnotation,
    PartMaskAnnotation,
    SingleImageVQASample,
    SplitLeakageError,
    decode_polygon_or_rle_mask,
    decode_rle_mask,
    mask_to_xyxy_bbox,
    require_ground_truth_authorization,
    verify_split_disjointness,
)
from graphspar3d.datasets.clevr_adapter import ClevrDatasetAdapter
from graphspar3d.datasets.real_amodal_adapters import (
    COCOADatasetAdapter,
    D2SADatasetAdapter,
    KINSDatasetAdapter,
)
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.datasets.scannet_geometry_adapter import ScanNetGeometryEvalAdapter
from graphspar3d.datasets.scanqa_single_frame_adapter import (
    SINGLE_FRAME_SCANQA_PROTOCOL,
    ScanQAFrameSelectionConfig,
    ScanQASingleFrameAdapter,
)
from graphspar3d.datasets.super_clevr_3d_adapter import (
    SuperClevr3DAdapter,
    classify_super_clevr_3d_question,
)

__all__ = [
    "BenchmarkDatasetAdapter",
    "COCOADatasetAdapter",
    "ClevrDatasetAdapter",
    "D2SADatasetAdapter",
    "DatasetCapabilities",
    "DatasetFamily",
    "GroundTruthAccessError",
    "GroundTruthEvalRecord",
    "ImageAmodalGroundTruth",
    "InferenceProtocol",
    "KINSDatasetAdapter",
    "ObjectAmodalAnnotation",
    "PartMaskAnnotation",
    "SINGLE_FRAME_SCANQA_PROTOCOL",
    "ScanNetGeometryEvalAdapter",
    "ScanQAFrameSelectionConfig",
    "ScanQASingleFrameAdapter",
    "SingleImageVQASample",
    "SplitLeakageError",
    "SuperClevr3DAdapter",
    "build_dataset_adapter",
    "classify_super_clevr_3d_question",
    "decode_polygon_or_rle_mask",
    "decode_rle_mask",
    "mask_to_xyxy_bbox",
    "require_ground_truth_authorization",
    "verify_split_disjointness",
]
