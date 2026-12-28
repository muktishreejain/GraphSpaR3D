"""Phase-4 Dual Explainability and Reasoning Journal Extension (`graphspar3d.explain.journal`)."""

from __future__ import annotations

from graphspar3d.explain.journal.counterfactual_occlusion import (
    OcclusionCounterfactualConfig,
    OcclusionCounterfactualValidator,
)
from graphspar3d.explain.journal.dual_explainability_engine import (
    DualExplainabilityJournalEngine,
    JournalExplainabilityConfig,
)
from graphspar3d.explain.journal.faithfulness_metrics import (
    evaluate_explanation_faithfulness,
    extract_claims_from_explanation,
)
from graphspar3d.explain.journal.uncertainty_graph_cot import (
    build_uncertainty_aware_graph_cot,
)
from graphspar3d.explain.journal.vlm_comparison import (
    VLMExplanationComparator,
    VLMExplanationComparisonConfig,
    build_locked_refinement_prompt,
)

__all__ = [
    "DualExplainabilityJournalEngine",
    "JournalExplainabilityConfig",
    "OcclusionCounterfactualConfig",
    "OcclusionCounterfactualValidator",
    "VLMExplanationComparator",
    "VLMExplanationComparisonConfig",
    "build_locked_refinement_prompt",
    "build_uncertainty_aware_graph_cot",
    "evaluate_explanation_faithfulness",
    "extract_claims_from_explanation",
]
