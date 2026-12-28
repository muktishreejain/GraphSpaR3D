"""Versioned 3DPSG v1.1-journal schemas for probabilistic object association, explicit occlusion edges,
adaptive graph refinement, and conservative missing-object hypotheses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


PSG3D_JOURNAL_SCHEMA_VERSION = "1.1-journal"


class ObservationTier(str, Enum):
    """Strict distinction between observed objects, partially observed objects, and unconfirmed hypotheses."""

    DIRECTLY_OBSERVED = "directly_observed"
    PARTIALLY_OBSERVED = "partially_observed"
    PLAUSIBLE_UNCONFIRMED = "plausible_unconfirmed"


@dataclass
class AssociationPairDecision:
    """Explicit probabilistic association decision between two candidate object detections."""

    id_a: str
    id_b: str
    decision: str  # merged_duplicate | merged_split_fragments | kept_distinct_occluder_occludee | kept_distinct
    association_probability: float
    association_confidence: float
    occluder_veto_triggered: bool
    signals: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id_a": self.id_a,
            "id_b": self.id_b,
            "decision": self.decision,
            "association_probability": round(float(self.association_probability), 5),
            "association_confidence": round(float(self.association_confidence), 5),
            "occluder_veto_triggered": bool(self.occluder_veto_triggered),
            "signals": {k: round(float(v), 5) for k, v in self.signals.items()},
        }


@dataclass
class OcclusionEdgeRecord:
    """
    Directed occluder -> occludee relationship kept strictly separate from spatial edges.

    An occlusion edge indicates line-of-sight blocking in the camera projection and must NEVER
    be automatically equated to general `front_of`/`behind` or `left_of`/`right_of` spatial relations.
    """

    occluder_id: str
    occludee_id: str
    occlusion_probability: float
    occlusion_confidence: float
    occlusion_uncertainty: float
    supporting_visible_evidence: Dict[str, Any]
    supporting_amodal_evidence: Dict[str, Any]
    geometric_evidence: Dict[str, Any]
    is_ambiguous: bool = False
    ambiguity_group_id: Optional[str] = None
    alternative_occluders: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_family": "occlusion",
            "relation": "occludes",
            "occluder": self.occluder_id,
            "occludee": self.occludee_id,
            "occlusion_probability": round(float(self.occlusion_probability), 5),
            "occlusion_confidence": round(float(self.occlusion_confidence), 5),
            "occlusion_uncertainty": round(float(self.occlusion_uncertainty), 5),
            "supporting_visible_evidence": dict(self.supporting_visible_evidence),
            "supporting_amodal_evidence": dict(self.supporting_amodal_evidence),
            "geometric_evidence": dict(self.geometric_evidence),
            "is_ambiguous": bool(self.is_ambiguous),
            "ambiguity_group_id": self.ambiguity_group_id,
            "alternative_occluders": list(self.alternative_occluders),
        }


@dataclass
class SpatialRelationDistributionEdge:
    """Probabilistic spatial edge storing calibrated posterior probabilities and epistemic uncertainty."""

    source: str
    target: str
    primary_relation: str
    probability: float
    confidence: float
    uncertainty: float
    relation_probs: Dict[str, float]
    features: Dict[str, float] = field(default_factory=dict)
    refined: bool = False

    def to_v1_edge(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.primary_relation,
            "edge_family": "spatial",
            "confidence": round(float(self.confidence), 4),
            "relation_confidence": round(float(self.probability), 4),
            "uncertainty": round(float(self.uncertainty), 4),
            "relation_probs": {k: round(float(v), 5) for k, v in self.relation_probs.items()},
            "refined": bool(self.refined),
            "features": {k: round(float(v), 5) for k, v in self.features.items()},
        }


@dataclass
class MissingObjectHypothesis:
    """
    Conservative hypothesis for a plausible but unconfirmed occluded object.

    Stored separately in `unconfirmed_hypotheses` and NEVER injected as a verified node in `nodes`.
    """

    hypothesis_id: str
    observation_tier: str = ObservationTier.PLAUSIBLE_UNCONFIRMED.value
    verified_node: bool = False
    trigger_type: str = "filtered_low_visibility_fragment"
    occluder_node_id: Optional[str] = None
    existence_probability: float = 0.0
    existence_uncertainty: float = 1.0
    estimated_centroid: Optional[List[float]] = None
    estimated_bbox: Optional[List[float]] = None
    candidate_attributes: Dict[str, Any] = field(default_factory=dict)
    supporting_evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["existence_probability"] = round(float(self.existence_probability), 5)
        out["existence_uncertainty"] = round(float(self.existence_uncertainty), 5)
        if self.estimated_centroid is not None:
            out["estimated_centroid"] = [round(float(x), 5) for x in self.estimated_centroid]
        if self.estimated_bbox is not None:
            out["estimated_bbox"] = [round(float(x), 2) for x in self.estimated_bbox]
        return out
