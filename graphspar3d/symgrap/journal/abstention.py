"""Answer confidence calibration and evidence-driven abstention policy (`C1`–`C4`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np

from graphspar3d.symgrap.journal.confidence_weighted_executor import ProbabilisticExecutionResult


ABSTAIN_TOKEN = "abstain_insufficient_evidence"


@dataclass
class AbstentionConfig:
    """Configurable thresholds preventing forced answers when single-image evidence is insufficient."""

    enabled: bool = False
    min_answer_confidence: float = 0.38
    min_referent_support_mass: float = 0.25
    abstain_on_unconfirmed_only: bool = True
    temperature: float = 1.0

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "AbstentionConfig":
        cfg = cfg or {}
        has_sec = "abstention" in cfg
        ac = cfg.get("abstention", cfg)
        default_en = True if has_sec else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(ac.get("enabled", default_en)),
            min_answer_confidence=float(ac.get("min_answer_confidence", 0.38)),
            min_referent_support_mass=float(ac.get("min_referent_support_mass", 0.25)),
            abstain_on_unconfirmed_only=bool(ac.get("abstain_on_unconfirmed_only", True)),
            temperature=float(ac.get("temperature", 1.0)),
        )


@dataclass
class AbstentionDecision:
    """Structured abstention decision preserving both final emitted answer and best candidate answer."""

    abstained: bool
    final_answer: str
    best_candidate_answer: str
    calibrated_confidence: float
    abstention_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "abstained": bool(self.abstained),
            "final_answer": self.final_answer,
            "best_candidate_answer": self.best_candidate_answer,
            "calibrated_confidence": round(float(self.calibrated_confidence), 5),
            "abstention_reason": self.abstention_reason,
        }


def evaluate_abstention_policy(
    exec_result: ProbabilisticExecutionResult,
    cfg: AbstentionConfig,
) -> AbstentionDecision:
    raw_c = float(np.clip(exec_result.answer_confidence, 1e-5, 1.0 - 1e-5))
    temp = max(float(cfg.temperature), 0.1)
    logit = float(np.log(raw_c / (1.0 - raw_c)))
    cal_c = float(1.0 / (1.0 + np.exp(-np.clip(logit / temp, -30.0, 30.0))))

    if not cfg.enabled:
        return AbstentionDecision(
            abstained=False,
            final_answer=exec_result.answer,
            best_candidate_answer=exec_result.answer,
            calibrated_confidence=cal_c,
        )

    reason: Optional[str] = None
    if exec_result.answer in ("cannot compile", "unknown"):
        reason = "uncompilable_or_unresolved_query"
    elif exec_result.referent_support_mass < cfg.min_referent_support_mass:
        reason = f"insufficient_referent_evidence(mass={exec_result.referent_support_mass:.3f}<{cfg.min_referent_support_mass:.3f})"
    elif cfg.abstain_on_unconfirmed_only and exec_result.relies_on_unconfirmed_hypothesis:
        reason = "answer_depends_on_unconfirmed_missing_object_hypothesis"
    elif cal_c < cfg.min_answer_confidence:
        reason = f"low_posterior_confidence(conf={cal_c:.3f}<{cfg.min_answer_confidence:.3f})"

    if reason is not None:
        return AbstentionDecision(
            abstained=True,
            final_answer=ABSTAIN_TOKEN,
            best_candidate_answer=exec_result.answer,
            calibrated_confidence=cal_c,
            abstention_reason=reason,
        )

    return AbstentionDecision(
        abstained=False,
        final_answer=exec_result.answer,
        best_candidate_answer=exec_result.answer,
        calibrated_confidence=cal_c,
    )
