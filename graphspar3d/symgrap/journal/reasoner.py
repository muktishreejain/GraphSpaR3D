"""Unified Phase-3 SymGrap Journal Reasoner (`C0`–`C4`) preserving baseline `GraphReasoner` (`C0`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from graphspar3d.core.reproducibility import write_json
from graphspar3d.core.scene_graph_io import load_scene_graph
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.symgrap.journal.abstention import (
    AbstentionConfig,
    evaluate_abstention_policy,
)
from graphspar3d.symgrap.journal.confidence_weighted_executor import (
    ConfidenceWeightedSymbolicExecutor,
)
from graphspar3d.symgrap.journal.multi_hypothesis import (
    GraphHypothesisSampler,
    MultiHypothesisConfig,
    marginalize_over_graph_hypotheses,
)


@dataclass
class JournalSymGrapConfig:
    """Configuration for SymGrap ablations `C0`–`C4`."""

    ablation_id: str = "C0"
    confidence_weighted: bool = False
    probabilistic_traversal: bool = False
    occlusion_aware_ops: bool = False
    multi_hypothesis: MultiHypothesisConfig = field(default_factory=MultiHypothesisConfig)
    abstention: AbstentionConfig = field(default_factory=AbstentionConfig)

    def is_deterministic_baseline(self) -> bool:
        return not (
            self.confidence_weighted
            or self.probabilistic_traversal
            or self.occlusion_aware_ops
            or self.multi_hypothesis.enabled
            or self.abstention.enabled
        )

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "JournalSymGrapConfig":
        cfg = cfg or {}
        sg = cfg.get("symgrap_journal", cfg)
        return cls(
            ablation_id=str(sg.get("ablation_id", cfg.get("experiment", {}).get("ablation_id", "C0"))),
            confidence_weighted=bool(sg.get("confidence_weighted", False)),
            probabilistic_traversal=bool(sg.get("probabilistic_traversal", False)),
            occlusion_aware_ops=bool(sg.get("occlusion_aware_ops", False)),
            multi_hypothesis=MultiHypothesisConfig.from_dict(sg),
            abstention=AbstentionConfig.from_dict(sg),
        )


class JournalSymGrapReasoner:
    """
    Executes either `C0` (untouched deterministic `GraphReasoner`) or `C1`–`C4` probabilistic
    symbolic reasoning, returning backward-compatible `(answer_dict, trace_dict)` enriched with
    `schema_version = "1.1-journal"` fields.
    """

    def __init__(self, scene_graph: Dict[str, Any], config: Optional[JournalSymGrapConfig] = None):
        self.scene_graph = scene_graph
        self.cfg = config or JournalSymGrapConfig()

    @classmethod
    def from_file(cls, path: Path, config: Optional[JournalSymGrapConfig] = None) -> "JournalSymGrapReasoner":
        return cls(load_scene_graph(path), config=config)

    def reason(
        self,
        question: str,
        *,
        gold_program: Optional[List[dict]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if self.cfg.is_deterministic_baseline():
            ans_dict, trace_dict = GraphReasoner(self.scene_graph).reason(question, gold_program=gold_program)
            ans_dict = {
                **ans_dict,
                "schema_version": "1.1-journal",
                "ablation_id": self.cfg.ablation_id,
                "abstained": False,
                "best_candidate_answer": ans_dict.get("answer"),
                "answer_distribution": {str(ans_dict.get("answer")): float(ans_dict.get("confidence") or 1.0)},
            }
            trace_dict = {**trace_dict, "schema_version": "1.1-journal", "ablation_id": self.cfg.ablation_id}
            return ans_dict, trace_dict

        if self.cfg.multi_hypothesis.enabled:
            sampler = GraphHypothesisSampler(self.cfg.multi_hypothesis)
            hyps = sampler.sample_hypotheses(self.scene_graph)
            exec_res, world_reports = marginalize_over_graph_hypotheses(
                hyps,
                question,
                gold_program=gold_program,
                probabilistic_traversal=self.cfg.probabilistic_traversal,
                occlusion_aware_ops=self.cfg.occlusion_aware_ops,
            )
        else:
            executor = ConfidenceWeightedSymbolicExecutor(
                self.scene_graph,
                probabilistic_traversal=self.cfg.probabilistic_traversal,
                occlusion_aware_ops=self.cfg.occlusion_aware_ops,
            )
            exec_res = executor.execute_program(question, gold_program=gold_program)
            world_reports = [{"hypothesis_id": "G0_map", "prior_weight": 1.0, "top_answer": exec_res.answer}]

        abst_dec = evaluate_abstention_policy(exec_res, self.cfg.abstention)

        trace_dict: Dict[str, Any] = {
            "schema_version": "1.1-journal",
            "ablation_id": self.cfg.ablation_id,
            "question": question,
            "num_steps": len(exec_res.trace_steps),
            "steps": exec_res.trace_steps,
            "used_node_ids": exec_res.used_node_ids,
            "used_edges": exec_res.used_edges,
            "evidence_provenance": exec_res.evidence_provenance,
            "graph_hypotheses": world_reports,
            "answer_confidence": abst_dec.calibrated_confidence,
            "epistemic_uncertainty": exec_res.epistemic_uncertainty,
            "referent_support_mass": exec_res.referent_support_mass,
            "abstention": abst_dec.to_dict(),
        }
        answer_dict: Dict[str, Any] = {
            "schema_version": "1.1-journal",
            "ablation_id": self.cfg.ablation_id,
            "question": question,
            "answer": abst_dec.final_answer,
            "best_candidate_answer": abst_dec.best_candidate_answer,
            "abstained": abst_dec.abstained,
            "abstention_reason": abst_dec.abstention_reason,
            "confidence": abst_dec.calibrated_confidence,
            "epistemic_uncertainty": exec_res.epistemic_uncertainty,
            "answer_distribution": exec_res.answer_distribution,
            "evidence_provenance": exec_res.evidence_provenance,
            "num_graph_hypotheses": len(world_reports),
        }
        return answer_dict, trace_dict

    def run_and_save(
        self,
        question: str,
        output_dir: Path,
        *,
        gold_program: Optional[List[dict]] = None,
    ) -> Tuple[Path, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        ans, tr = self.reason(question, gold_program=gold_program)
        ap = write_json(ans, output_dir / "answer.json")
        tp = write_json(tr, output_dir / "reasoning_trace.json")
        return ap, tp
