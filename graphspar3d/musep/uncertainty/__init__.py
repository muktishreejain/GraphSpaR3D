"""MuSeP Phase-1 Decoupled Uncertainty Estimation & Calibration Module (`experiment/musep/uncertainty-estimation`)."""

from __future__ import annotations

from graphspar3d.musep.uncertainty.calibration_methods import (
    DeepEnsembleAggregator,
    MCDropoutEstimator,
    TemperatureScaler,
)
from graphspar3d.musep.uncertainty.estimators import (
    MuSePUncertaintyConfig,
    MuSePUncertaintyEngine,
    remap_uncertainty_artifacts_on_renumber,
)
from graphspar3d.musep.uncertainty.evaluation_plots import (
    DEFAULT_CONFIDENCE_THRESHOLDS,
    compute_binary_calibration_metrics,
    render_accuracy_at_threshold_curve,
    render_reliability_diagram,
)
from graphspar3d.musep.uncertainty.schema import (
    AmodalCompletionUncertaintyRecord,
    AttributeUncertaintyRecord,
    DecoupledObjectUncertainty,
    DepthUncertaintyRecord,
    GeometricUncertaintyRecord,
    ObjectExistenceUncertaintyRecord,
    SegmentationUncertaintyRecord,
    SingleAttributeUncertainty,
)

__all__ = [
    "AmodalCompletionUncertaintyRecord",
    "AttributeUncertaintyRecord",
    "DEFAULT_CONFIDENCE_THRESHOLDS",
    "DecoupledObjectUncertainty",
    "DeepEnsembleAggregator",
    "DepthUncertaintyRecord",
    "GeometricUncertaintyRecord",
    "MCDropoutEstimator",
    "MuSePUncertaintyConfig",
    "MuSePUncertaintyEngine",
    "ObjectExistenceUncertaintyRecord",
    "SegmentationUncertaintyRecord",
    "SingleAttributeUncertainty",
    "TemperatureScaler",
    "compute_binary_calibration_metrics",
    "remap_uncertainty_artifacts_on_renumber",
    "render_accuracy_at_threshold_curve",
    "render_reliability_diagram",
]
