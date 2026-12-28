"""Decoupled multi-source MuSeP perception uncertainty schemas (`experiment/musep/uncertainty-estimation`).

Strictly represents six independent perception uncertainty sources separately without collapsing
them into a single arbitrary scalar:
1. Segmentation uncertainty
2. Amodal completion uncertainty
3. Depth uncertainty
4. Geometric uncertainty
5. Object-existence uncertainty
6. Attribute uncertainty (shape, color, material, size)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SegmentationUncertaintyRecord:
    """Visible segmentation uncertainty derived from SAM 2.1 scores and mask morphology."""

    enabled: bool = True
    raw_sam_score: float = 0.0
    sam_score_deficit: float = 0.0
    boundary_complexity_ratio: float = 0.0
    connected_components: int = 1
    fragmentation_uncertainty: float = 0.0
    aleatoric_boundary_uncertainty: float = 0.0
    calibrated_segmentation_confidence: float = 0.0
    segmentation_uncertainty: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass
class AmodalCompletionUncertaintyRecord:
    """Uncertainty over inferred hidden/amodal regions (kept inactive when amodal is disabled)."""

    enabled: bool = True
    active: bool = False
    raw_amodal_confidence: Optional[float] = None
    hidden_pixel_binary_entropy: Optional[float] = None
    occlusion_ratio_sensitivity: Optional[float] = None
    mc_dropout_epistemic_mi: Optional[float] = None
    ensemble_disagreement: Optional[float] = None
    calibrated_amodal_confidence: Optional[float] = None
    amodal_completion_uncertainty: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in asdict(self).items():
            out[k] = round(v, 5) if isinstance(v, float) else v
        return out


@dataclass
class DepthUncertaintyRecord:
    """Monocular VGGT object-level depth uncertainty."""

    enabled: bool = True
    depth_median: float = 0.0
    depth_std: float = 0.0
    depth_iqr: float = 0.0
    boundary_cliff_fraction: float = 0.0
    point_support_deficit: float = 0.0
    calibrated_depth_confidence: float = 0.0
    depth_uncertainty: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass
class GeometricUncertaintyRecord:
    """3D object centroid and extent spatial uncertainty (observed bootstrap + hidden completion)."""

    enabled: bool = True
    centroid_bootstrap_std_xyz: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    extent_bootstrap_std_xyz: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    inferred_hidden_volume_fraction: float = 0.0
    fallback_2d_used: bool = False
    raw_geometry_reliability: float = 0.0
    calibrated_geometry_confidence: float = 0.0
    geometric_uncertainty: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "centroid_bootstrap_std_xyz": [round(float(x), 6) for x in self.centroid_bootstrap_std_xyz],
            "extent_bootstrap_std_xyz": [round(float(x), 6) for x in self.extent_bootstrap_std_xyz],
            "inferred_hidden_volume_fraction": round(float(self.inferred_hidden_volume_fraction), 5),
            "fallback_2d_used": bool(self.fallback_2d_used),
            "raw_geometry_reliability": round(float(self.raw_geometry_reliability), 5),
            "calibrated_geometry_confidence": round(float(self.calibrated_geometry_confidence), 5),
            "geometric_uncertainty": round(float(self.geometric_uncertainty), 5),
        }


@dataclass
class ObjectExistenceUncertaintyRecord:
    """Object-existence (true object vs. phantom/fragment) uncertainty."""

    enabled: bool = True
    raw_existence_score: float = 0.0
    mask_area_support: float = 0.0
    pointcloud_support: float = 0.0
    phantom_risk_score: float = 0.0
    calibrated_existence_probability: float = 0.0
    object_existence_uncertainty: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass
class SingleAttributeUncertainty:
    """Per-attribute (`shape`, `color`, `material`, `size`) uncertainty metrics."""

    predicted_value: Optional[str] = None
    raw_confidence: float = 0.0
    calibrated_confidence: float = 0.0
    normalized_predictive_entropy: float = 0.0
    top2_margin: float = 0.0
    mc_dropout_epistemic_mi: Optional[float] = None
    ensemble_js_divergence: Optional[float] = None
    attribute_uncertainty: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in asdict(self).items():
            out[k] = round(v, 5) if isinstance(v, float) else v
        return out


@dataclass
class AttributeUncertaintyRecord:
    """Structured per-attribute uncertainties (never collapsed across attribute families)."""

    enabled: bool = True
    shape: SingleAttributeUncertainty = field(default_factory=SingleAttributeUncertainty)
    color: SingleAttributeUncertainty = field(default_factory=SingleAttributeUncertainty)
    material: SingleAttributeUncertainty = field(default_factory=SingleAttributeUncertainty)
    size: SingleAttributeUncertainty = field(default_factory=SingleAttributeUncertainty)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "shape": self.shape.to_dict(),
            "color": self.color.to_dict(),
            "material": self.material.to_dict(),
            "size": self.size.to_dict(),
        }


@dataclass
class DecoupledObjectUncertainty:
    """Complete six-channel decoupled MuSeP uncertainty vector for one detected object."""

    object_id: str
    segmentation: SegmentationUncertaintyRecord
    amodal_completion: AmodalCompletionUncertaintyRecord
    depth: DepthUncertaintyRecord
    geometric: GeometricUncertaintyRecord
    object_existence: ObjectExistenceUncertaintyRecord
    attributes: AttributeUncertaintyRecord
    calibration_applied: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "schema_version": "1.1-journal",
            "calibration_applied": list(self.calibration_applied),
            "segmentation_uncertainty": self.segmentation.to_dict(),
            "amodal_completion_uncertainty": self.amodal_completion.to_dict(),
            "depth_uncertainty": self.depth.to_dict(),
            "geometric_uncertainty": self.geometric.to_dict(),
            "object_existence_uncertainty": self.object_existence.to_dict(),
            "attribute_uncertainty": self.attributes.to_dict(),
        }
