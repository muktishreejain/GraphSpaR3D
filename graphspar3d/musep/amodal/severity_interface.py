"""Occlusion-severity estimation interface and configurable threshold implementation.

This module defines the pluggable contract between amodal segmentation (`experiment/musep/amodal-segmentation`)
and full occlusion-severity modeling (`experiment/musep/occlusion-severity`). Thresholds are
explicitly configurable experiment parameters and are not hardcoded as universal standards.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Mapping, Optional


class OcclusionSeverityLevel(str, Enum):
    """Four-tier occlusion severity taxonomy plus explicit UNKNOWN for missing/invalid predictions."""

    NO_OCCLUSION = "no_occlusion"
    MILD_OCCLUSION = "mild_occlusion"
    MODERATE_OCCLUSION = "moderate_occlusion"
    SEVERE_OCCLUSION = "severe_occlusion"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class OcclusionSeverityThresholds:
    """
    User-configurable decision boundaries over occlusion ratio O_i in [0, 1].

    Intervals:
      - [0.0, no_occlusion_max]                 -> no_occlusion
      - (no_occlusion_max, mild_occlusion_max]  -> mild_occlusion
      - (mild_occlusion_max, moderate_max]      -> moderate_occlusion
      - (moderate_max, 1.0]                     -> severe_occlusion
    """

    no_occlusion_max: float = 0.05
    mild_occlusion_max: float = 0.25
    moderate_occlusion_max: float = 0.55
    min_amodal_confidence: float = 0.30

    def __post_init__(self) -> None:
        if not (0.0 <= self.no_occlusion_max < self.mild_occlusion_max < self.moderate_occlusion_max < 1.0):
            raise ValueError(
                "OcclusionSeverityThresholds must satisfy "
                "0.0 <= no_occlusion_max < mild_occlusion_max < moderate_occlusion_max < 1.0; "
                f"got ({self.no_occlusion_max}, {self.mild_occlusion_max}, {self.moderate_occlusion_max})"
            )
        if not (0.0 <= self.min_amodal_confidence <= 1.0):
            raise ValueError(f"min_amodal_confidence must be in [0, 1], got {self.min_amodal_confidence}")

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "OcclusionSeverityThresholds":
        cfg = cfg or {}
        return cls(
            no_occlusion_max=float(cfg.get("no_occlusion_max", 0.05)),
            mild_occlusion_max=float(cfg.get("mild_occlusion_max", 0.25)),
            moderate_occlusion_max=float(cfg.get("moderate_occlusion_max", 0.55)),
            min_amodal_confidence=float(cfg.get("min_amodal_confidence", 0.30)),
        )

    def to_dict(self) -> Dict[str, float]:
        return {
            "no_occlusion_max": self.no_occlusion_max,
            "mild_occlusion_max": self.mild_occlusion_max,
            "moderate_occlusion_max": self.moderate_occlusion_max,
            "min_amodal_confidence": self.min_amodal_confidence,
        }


@dataclass(frozen=True)
class OcclusionSeverityEstimate:
    """Structured severity prediction for one object."""

    level: OcclusionSeverityLevel
    occlusion_ratio: Optional[float]
    amodal_confidence: Optional[float]
    reliable: bool
    estimator: str
    thresholds: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "level": self.level.value,
            "occlusion_ratio": round(float(self.occlusion_ratio), 4) if self.occlusion_ratio is not None else None,
            "amodal_confidence": (
                round(float(self.amodal_confidence), 4) if self.amodal_confidence is not None else None
            ),
            "reliable": self.reliable,
            "estimator": self.estimator,
            "thresholds": dict(self.thresholds),
        }


class OcclusionSeverityEstimator(ABC):
    """Abstract interface for classifying per-object occlusion severity."""

    estimator_name: str = "abstract"

    @abstractmethod
    def estimate(
        self,
        occlusion_ratio: Optional[float],
        *,
        amodal_confidence: Optional[float] = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> OcclusionSeverityEstimate:
        """Map an object's occlusion ratio and optional confidence/context to a severity estimate."""


class ConfigurableThresholdSeverityEstimator(OcclusionSeverityEstimator):
    """Configurable 4-tier threshold estimator implementing OcclusionSeverityEstimator."""

    estimator_name = "configurable_ratio_thresholds"

    def __init__(self, thresholds: Optional[OcclusionSeverityThresholds] = None):
        self.thresholds = thresholds or OcclusionSeverityThresholds()

    def estimate(
        self,
        occlusion_ratio: Optional[float],
        *,
        amodal_confidence: Optional[float] = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> OcclusionSeverityEstimate:
        th_dict = self.thresholds.to_dict()
        if occlusion_ratio is None:
            return OcclusionSeverityEstimate(
                level=OcclusionSeverityLevel.UNKNOWN,
                occlusion_ratio=None,
                amodal_confidence=amodal_confidence,
                reliable=False,
                estimator=self.estimator_name,
                thresholds=th_dict,
            )

        r = float(occlusion_ratio)
        if r <= self.thresholds.no_occlusion_max:
            level = OcclusionSeverityLevel.NO_OCCLUSION
        elif r <= self.thresholds.mild_occlusion_max:
            level = OcclusionSeverityLevel.MILD_OCCLUSION
        elif r <= self.thresholds.moderate_occlusion_max:
            level = OcclusionSeverityLevel.MODERATE_OCCLUSION
        else:
            level = OcclusionSeverityLevel.SEVERE_OCCLUSION

        reliable = (
            amodal_confidence is not None
            and float(amodal_confidence) >= self.thresholds.min_amodal_confidence
        )
        return OcclusionSeverityEstimate(
            level=level,
            occlusion_ratio=r,
            amodal_confidence=amodal_confidence,
            reliable=reliable,
            estimator=self.estimator_name,
            thresholds=th_dict,
        )


def build_severity_estimator(cfg: Optional[Mapping[str, Any]] = None) -> OcclusionSeverityEstimator:
    """Factory building an OcclusionSeverityEstimator from config."""
    cfg = cfg or {}
    thresholds = OcclusionSeverityThresholds.from_dict(cfg.get("thresholds", cfg))
    return ConfigurableThresholdSeverityEstimator(thresholds=thresholds)
