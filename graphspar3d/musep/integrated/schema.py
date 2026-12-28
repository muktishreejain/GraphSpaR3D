"""Integrated MuSeP v1.1-journal output representation combining Components A, B, C, and D.

Preserves 100% backward compatibility with the v1.0 `object_registry.json`, `masks.json`,
`attributes.json`, and `objects_3d.json` interfaces expected by 3DPSG, SymGrap, and Dual Explainability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


MUSEP_INTEGRATED_SCHEMA_VERSION = "1.1-journal"


@dataclass
class MuSePIntegratedObject:
    """Complete perception representation for one object at the MuSeP -> 3DPSG boundary."""

    id: str
    object_name: str
    identity_lineage: Dict[str, Any]
    observed_visible_region: Dict[str, Any]
    inferred_amodal_region: Dict[str, Any]
    occlusion_severity: Dict[str, Any]
    observed_geometry: Dict[str, Any]
    inferred_geometry: Dict[str, Any]
    exported_geometry_v1: Dict[str, Any]
    attributes: Dict[str, Any]
    decoupled_uncertainties: Dict[str, Any]
    v1_confidence_compat: Dict[str, float] = field(default_factory=dict)

    def to_v1_registry_entry(self) -> Dict[str, Any]:
        """Exact v1.0 `object_registry.json` entry format for untouched downstream compatibility."""
        return {
            "id": self.id,
            "object_name": self.object_name,
            "color": self.attributes.get("color"),
            "shape": self.attributes.get("shape"),
            "material": self.attributes.get("material"),
            "size": self.attributes.get("size"),
            "shape_source": self.attributes.get("shape_source", "unknown"),
            "shape_reliable": self.attributes.get("shape_reliable", True),
            "shape_confidence": self.attributes.get("shape_confidence", 0.0),
            "shape_probabilities": self.attributes.get("shape_probabilities"),
            "centroid": self.exported_geometry_v1.get("centroid"),
            "extent": self.exported_geometry_v1.get("extent"),
            "visibility": self.exported_geometry_v1.get("visibility", 1.0),
            "num_points": self.exported_geometry_v1.get("num_points", 0),
            "geometry_reliability": self.exported_geometry_v1.get("geometry_reliability", 0.0),
            "bbox": self.observed_visible_region.get("visible_bbox"),
            "confidence": dict(self.v1_confidence_compat),
        }

    def to_journal_dict(self) -> Dict[str, Any]:
        """Extended v1.1-journal object dictionary keeping observed vs. inferred evidence separated."""
        return {
            **self.to_v1_registry_entry(),
            "schema_version": MUSEP_INTEGRATED_SCHEMA_VERSION,
            "identity_lineage": dict(self.identity_lineage),
            "observed_visible_region": dict(self.observed_visible_region),
            "inferred_amodal_region": dict(self.inferred_amodal_region),
            "occlusion_severity": dict(self.occlusion_severity),
            "observed_geometry": dict(self.observed_geometry),
            "inferred_geometry": dict(self.inferred_geometry),
            "decoupled_uncertainties": dict(self.decoupled_uncertainties),
        }


@dataclass
class MuSePIntegratedPayload:
    """Top-level `04_object_registry/musep_integrated_v1_1.json` payload."""

    ablation_id: str
    image_path: str
    image_size: List[int]
    active_components: Dict[str, bool]
    objects: Dict[str, MuSePIntegratedObject]
    identity_verified: bool = True
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": MUSEP_INTEGRATED_SCHEMA_VERSION,
            "single_image_inference_compliant": True,
            "ablation_id": self.ablation_id,
            "image_path": self.image_path,
            "image_size": list(self.image_size),
            "active_components": dict(self.active_components),
            "identity_verified": bool(self.identity_verified),
            "num_objects": len(self.objects),
            "objects": {oid: obj.to_journal_dict() for oid, obj in self.objects.items()},
            "timestamp": self.timestamp,
        }
