"""Versioned MuSeP v1.1-journal schemas separating observed visible 3D geometry from inferred hidden geometry."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class GeometryEvidenceSource(str, Enum):
    """Explicit provenance tag distinguishing observed 3D surface points from inferred hidden geometry."""

    OBSERVED_VGGT = "observed_vggt"
    INFERRED_OCCLUSION_COMPLETION = "inferred_occlusion_completion"
    INFERRED_AMODAL_DEPTH = "inferred_amodal_depth"
    INFERRED_ZEROSHAPE_W = "inferred_zeroshape_w"
    FALLBACK_2D = "fallback_2d"


@dataclass
class ObservedGeometryRecord:
    """3D geometry derived strictly from observed visible pixels on the VGGT point map."""

    evidence_source: str = GeometryEvidenceSource.OBSERVED_VGGT.value
    num_raw_mask_points: int = 0
    num_boundary_desmeared_points: int = 0
    num_consistent_inlier_points: int = 0
    visible_centroid: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    visible_extent: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    depth_median: float = 0.0
    depth_std: float = 0.0
    depth_iqr: float = 0.0
    depth_consistency_score: float = 0.0
    boundary_cliff_fraction: float = 0.0
    geometry_reliability: float = 0.0
    fallback_used: bool = False
    observed_points_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_source": self.evidence_source,
            "num_raw_mask_points": int(self.num_raw_mask_points),
            "num_boundary_desmeared_points": int(self.num_boundary_desmeared_points),
            "num_consistent_inlier_points": int(self.num_consistent_inlier_points),
            "visible_centroid": [round(float(v), 6) for v in self.visible_centroid],
            "visible_extent": [round(float(v), 6) for v in self.visible_extent],
            "depth_median": round(float(self.depth_median), 6),
            "depth_std": round(float(self.depth_std), 6),
            "depth_iqr": round(float(self.depth_iqr), 6),
            "depth_consistency_score": round(float(self.depth_consistency_score), 4),
            "boundary_cliff_fraction": round(float(self.boundary_cliff_fraction), 4),
            "geometry_reliability": round(float(self.geometry_reliability), 4),
            "fallback_used": bool(self.fallback_used),
            "observed_points_path": self.observed_points_path,
        }


@dataclass
class InferredGeometryRecord:
    """Inferred hidden/amodal 3D geometry represented separately with explicit uncertainty."""

    active: bool = False
    evidence_source: Optional[str] = None
    completion_method: str = "disabled"
    inferred_amodal_centroid: Optional[List[float]] = None
    inferred_amodal_extent: Optional[List[float]] = None
    num_inferred_hidden_points: int = 0
    inferred_hidden_volume_fraction: float = 0.0
    centroid_shift_l2: float = 0.0
    occluder_clearance_enforced: bool = False
    hidden_geometry_uncertainty: Dict[str, Any] = field(default_factory=dict)
    inferred_points_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "active": bool(self.active),
            "evidence_source": self.evidence_source,
            "completion_method": self.completion_method,
            "inferred_amodal_centroid": (
                [round(float(v), 6) for v in self.inferred_amodal_centroid]
                if self.inferred_amodal_centroid is not None
                else None
            ),
            "inferred_amodal_extent": (
                [round(float(v), 6) for v in self.inferred_amodal_extent]
                if self.inferred_amodal_extent is not None
                else None
            ),
            "num_inferred_hidden_points": int(self.num_inferred_hidden_points),
            "inferred_hidden_volume_fraction": round(float(self.inferred_hidden_volume_fraction), 4),
            "centroid_shift_l2": round(float(self.centroid_shift_l2), 6),
            "occluder_clearance_enforced": bool(self.occluder_clearance_enforced),
            "hidden_geometry_uncertainty": dict(self.hidden_geometry_uncertainty),
            "inferred_points_path": self.inferred_points_path,
        }


@dataclass
class OcclusionAwareObject3D:
    """
    Per-object 3D representation maintaining separate observed and inferred geometry
    while exporting backward-compatible v1.0 `objects_3d.json` records.
    """

    id: str
    label: str
    bbox: List[float]
    visibility_estimate: float
    observed: ObservedGeometryRecord
    inferred: InferredGeometryRecord
    exported_centroid: List[float]
    exported_extent: List[float]
    export_policy: str = "uncertainty_weighted_amodal"
    occlusion_ratio: Optional[float] = None
    amodal_bbox: Optional[List[float]] = None

    def to_v1_dict(self) -> Dict[str, Any]:
        """Exact v1.0 `objects_3d.json` contract expected by Stage05SceneGraph and perception filters."""
        return {
            "id": self.id,
            "label": self.label,
            "centroid": [round(float(v), 6) for v in self.exported_centroid],
            "extent": [round(float(v), 6) for v in self.exported_extent],
            "visibility_estimate": round(float(self.visibility_estimate), 4),
            "num_points": int(self.observed.num_consistent_inlier_points),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "fallback_used": bool(self.observed.fallback_used),
            "geometry_reliability": round(float(self.observed.geometry_reliability), 4),
            "depth_std": round(float(self.observed.depth_std), 6),
            "scale_is_metric": False,
        }

    def to_journal_dict(self) -> Dict[str, Any]:
        """Extended v1.1-journal object geometry record keeping observed vs. inferred distinct."""
        return {
            **self.to_v1_dict(),
            "schema_version": "1.1-journal",
            "export_policy": self.export_policy,
            "occlusion_ratio": round(float(self.occlusion_ratio), 4) if self.occlusion_ratio is not None else None,
            "amodal_bbox": [round(float(v), 2) for v in self.amodal_bbox] if self.amodal_bbox else None,
            "observed_geometry": self.observed.to_dict(),
            "inferred_geometry": self.inferred.to_dict(),
        }
