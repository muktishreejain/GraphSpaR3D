"""SymGrap Phase-3 Probabilistic Symbolic Graph Reasoning Extension (`graphspar3d.symgrap.journal`)."""

from __future__ import annotations

from graphspar3d.symgrap.journal.abstention import (
    ABSTAIN_TOKEN,
    AbstentionConfig,
    AbstentionDecision,
    evaluate_abstention_policy,
)
from graphspar3d.symgrap.journal.confidence_weighted_executor import (
    ConfidenceWeightedSymbolicExecutor,
    ProbabilisticExecutionResult,
)
from graphspar3d.symgrap.journal.evaluation import (
    classify_question_categories,
    evaluate_symgrap_predictions,
    normalize_vqa_answer,
)
from graphspar3d.symgrap.journal.multi_hypothesis import (
    GraphHypothesisSampler,
    GraphWorldHypothesis,
    MultiHypothesisConfig,
    marginalize_over_graph_hypotheses,
)
from graphspar3d.symgrap.journal.occlusion_operations import (
    extract_occlusion_edge_map,
    node_occlusion_degree_belief,
    query_hidden_hypotheses_behind,
    query_most_occluded_distribution,
)
from graphspar3d.symgrap.journal.probabilistic_traversal import (
    traverse_relation_probabilistic,
)
from graphspar3d.symgrap.journal.reasoner import (
    JournalSymGrapConfig,
    JournalSymGrapReasoner,
)

__all__ = [
    "ABSTAIN_TOKEN",
    "AbstentionConfig",
    "AbstentionDecision",
    "ConfidenceWeightedSymbolicExecutor",
    "GraphHypothesisSampler",
    "GraphWorldHypothesis",
    "JournalSymGrapConfig",
    "JournalSymGrapReasoner",
    "MultiHypothesisConfig",
    "ProbabilisticExecutionResult",
    "classify_question_categories",
    "evaluate_abstention_policy",
    "evaluate_symgrap_predictions",
    "extract_occlusion_edge_map",
    "marginalize_over_graph_hypotheses",
    "node_occlusion_degree_belief",
    "normalize_vqa_answer",
    "query_hidden_hypotheses_behind",
    "query_most_occluded_distribution",
    "traverse_relation_probabilistic",
]
