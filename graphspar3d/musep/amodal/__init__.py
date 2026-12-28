"""MuSeP Phase-1 Amodal Segmentation Extension (`experiment/musep/amodal-segmentation`)."""

from __future__ import annotations

from graphspar3d.musep.amodal.base import (
    COBL_EXTERNAL_SPEC,
    EUREKA_IRAIS_EXTERNAL_SPEC,
    ZEROSHAPE_W_EXTERNAL_SPEC,
    AmodalCompletionBackend,
    ExternalAdapterNotReadyError,
    ExternalModelSpec,
    RawAmodalPrediction,
    VisibleObjectInput,
    VisibleOnlyBaselineBackend,
)
from graphspar3d.musep.amodal.cobl_adapter import CObLAmodalAdapter, CObLAdapterConfig
from graphspar3d.musep.amodal.eureka_irais_adapter import (
    EurekaIraisAdapterConfig,
    EurekaIraisAmodalAdapter,
)
from graphspar3d.musep.amodal.identity_tracker import (
    IdentityLineageEntry,
    ObjectIdentityLineage,
    remap_amodal_artifacts_on_renumber,
    validate_amodal_identity_consistency,
)
from graphspar3d.musep.amodal.schema import (
    MUSEP_AMODAL_SCHEMA_VERSION,
    AmodalMasksPayload,
    AmodalObjectRecord,
    AmodalPredictionStatus,
    EvidenceSource,
    OcclusionComputationResult,
    compute_occlusion_from_masks,
)
from graphspar3d.musep.amodal.self_contained import (
    AmodalCompletionNet,
    Dinov2Sam2AmodalBackend,
    SelfContainedAmodalConfig,
    compute_expanded_roi_box,
    prepare_roi_spatial_inputs,
)
from graphspar3d.musep.amodal.severity_interface import (
    ConfigurableThresholdSeverityEstimator,
    OcclusionSeverityEstimate,
    OcclusionSeverityEstimator,
    OcclusionSeverityLevel,
    OcclusionSeverityThresholds,
    build_severity_estimator,
)
from graphspar3d.musep.amodal.stage01_amodal import (
    AmodalStageConfig,
    Stage01AmodalMasks,
    build_amodal_backend,
    load_musep_masks_unified,
)

__all__ = [
    "AmodalCompletionBackend",
    "AmodalCompletionNet",
    "AmodalMasksPayload",
    "AmodalObjectRecord",
    "AmodalPredictionStatus",
    "AmodalStageConfig",
    "COBL_EXTERNAL_SPEC",
    "CObLAmodalAdapter",
    "CObLAdapterConfig",
    "ConfigurableThresholdSeverityEstimator",
    "Dinov2Sam2AmodalBackend",
    "EUREKA_IRAIS_EXTERNAL_SPEC",
    "EurekaIraisAdapterConfig",
    "EurekaIraisAmodalAdapter",
    "EvidenceSource",
    "ExternalAdapterNotReadyError",
    "ExternalModelSpec",
    "IdentityLineageEntry",
    "MUSEP_AMODAL_SCHEMA_VERSION",
    "ObjectIdentityLineage",
    "OcclusionComputationResult",
    "OcclusionSeverityEstimate",
    "OcclusionSeverityEstimator",
    "OcclusionSeverityLevel",
    "OcclusionSeverityThresholds",
    "RawAmodalPrediction",
    "SelfContainedAmodalConfig",
    "Stage01AmodalMasks",
    "VisibleObjectInput",
    "VisibleOnlyBaselineBackend",
    "ZEROSHAPE_W_EXTERNAL_SPEC",
    "build_amodal_backend",
    "build_severity_estimator",
    "compute_expanded_roi_box",
    "compute_occlusion_from_masks",
    "load_musep_masks_unified",
    "prepare_roi_spatial_inputs",
    "remap_amodal_artifacts_on_renumber",
    "validate_amodal_identity_consistency",
]
