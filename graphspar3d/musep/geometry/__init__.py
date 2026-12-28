"""MuSeP Phase-1 Occlusion-Aware Monocular Geometry Extension (`experiment/musep/zeroshape-comparison`)."""

from __future__ import annotations

from graphspar3d.musep.geometry.amodal_depth_adapter import (
    AmodalDepthCompletionAdapter,
    AmodalDepthConfig,
)
from graphspar3d.musep.geometry.depth_consistency import (
    DepthConsistencyConfig,
    extract_consistent_visible_pointcloud,
    resize_bool_mask,
)
from graphspar3d.musep.geometry.metrics import compute_chamfer_l2, evaluate_matched_3d_geometry
from graphspar3d.musep.geometry.partial_completion import (
    PartialGeometryConfig,
    compute_observed_bounds,
    estimate_inferred_hidden_geometry,
)
from graphspar3d.musep.geometry.schema import (
    GeometryEvidenceSource,
    InferredGeometryRecord,
    ObservedGeometryRecord,
    OcclusionAwareObject3D,
)
from graphspar3d.musep.geometry.stage04_occlusion_geometry import (
    OcclusionGeometryStageConfig,
    Stage04OcclusionAwareGeometry,
    remap_geometry_artifacts_on_renumber,
)

__all__ = [
    "AmodalDepthCompletionAdapter",
    "AmodalDepthConfig",
    "DepthConsistencyConfig",
    "GeometryEvidenceSource",
    "InferredGeometryRecord",
    "ObservedGeometryRecord",
    "OcclusionAwareObject3D",
    "OcclusionGeometryStageConfig",
    "PartialGeometryConfig",
    "Stage04OcclusionAwareGeometry",
    "compute_chamfer_l2",
    "compute_observed_bounds",
    "estimate_inferred_hidden_geometry",
    "evaluate_matched_3d_geometry",
    "extract_consistent_visible_pointcloud",
    "remap_geometry_artifacts_on_renumber",
    "resize_bool_mask",
]
