"""Unified Phase-4 Dual Explainability Engine (`D0`–`D4`) preserving baseline explainability (`D0`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from graphspar3d.core.reproducibility import write_json
from graphspar3d.explain.journal.counterfactual_occlusion import (
    OcclusionCounterfactualConfig,
    OcclusionCounterfactualValidator,
)
from graphspar3d.explain.journal.faithfulness_metrics import evaluate_explanation_faithfulness
from graphspar3d.explain.journal.uncertainty_graph_cot import build_uncertainty_aware_graph_cot
from graphspar3d.explain.journal.vlm_comparison import (
    VLMExplanationComparator,
    VLMExplanationComparisonConfig,
)
from graphspar3d.explain.xai.subgraph_extractor import SubgraphExtractor


@dataclass
class JournalExplainabilityConfig:
    """Configuration for Dual Explainability ablations `D0`–`D4`."""

    ablation_id: str = "D0"
    uncertainty_graph_cot_enabled: bool = False
    occlusion_counterfactual: OcclusionCounterfactualConfig = field(default_factory=OcclusionCounterfactualConfig)
    vlm_comparison: VLMExplanationComparisonConfig = field(default_factory=VLMExplanationComparisonConfig)

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "JournalExplainabilityConfig":
        cfg = cfg or {}
        ec = cfg.get("explainability_journal", cfg)
        return cls(
            ablation_id=str(ec.get("ablation_id", cfg.get("experiment", {}).get("ablation_id", "D0"))),
            uncertainty_graph_cot_enabled=bool(ec.get("uncertainty_graph_cot_enabled", False)),
            occlusion_counterfactual=OcclusionCounterfactualConfig.from_dict(ec),
            vlm_comparison=VLMExplanationComparisonConfig.from_dict(ec),
        )


class DualExplainabilityJournalEngine:
    """
    Executes counterfactual causal validation, Graph-CoT generation, 7-metric faithfulness
    auditing, and optional 4-way VLM explanation comparison while locking the symbolic answer.
    """

    def __init__(self, config: Optional[JournalExplainabilityConfig] = None):
        self.cfg = config or JournalExplainabilityConfig()
        self._vlm_cmp = VLMExplanationComparator(self.cfg.vlm_comparison)
        self._extractor = SubgraphExtractor(method="trace_guided")

    def explain(
        self,
        question: str,
        scene_graph: Mapping[str, Any],
        answer_dict: Mapping[str, Any],
        trace_dict: Mapping[str, Any],
        *,
        image_path: Optional[Path] = None,
        gold_program: Optional[List[dict]] = None,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        locked_symbolic_answer = str(answer_dict.get("answer", "unknown"))

        evidence_obj = self._extractor.extract(dict(scene_graph), dict(trace_dict))
        evidence_dict = {**evidence_obj.to_dict(), "question": question}

        cf_validator = OcclusionCounterfactualValidator(
            scene_graph,
            config=self.cfg.occlusion_counterfactual,
        )
        cf_report = cf_validator.validate(
            question,
            answer_dict,
            trace_dict,
            evidence_dict,
            gold_program=gold_program,
        )

        cot_payload = build_uncertainty_aware_graph_cot(
            scene_graph,
            trace_dict,
            answer_dict,
            enabled=self.cfg.uncertainty_graph_cot_enabled,
        )

        faithfulness = evaluate_explanation_faithfulness(
            question,
            str(cot_payload.get("summary", "")),
            locked_symbolic_answer,
            scene_graph,
            trace_dict,
            answer_dict,
            structured_cot=cot_payload if self.cfg.uncertainty_graph_cot_enabled else None,
            counterfactual_report=cf_report,
            gold_program=gold_program,
        )

        vlm_cmp_report = (
            self._vlm_cmp.compare(
                question,
                scene_graph,
                trace_dict,
                answer_dict,
                image_path=image_path,
                counterfactual_report=cf_report,
                gold_program=gold_program,
            )
            if self.cfg.vlm_comparison.enabled
            else None
        )

        # Guarantee symbolic answer immutability!
        assert cot_payload["final_answer"] == locked_symbolic_answer

        bundle = {
            "schema_version": "1.1-journal",
            "ablation_id": self.cfg.ablation_id,
            "question": question,
            "symbolic_answer": locked_symbolic_answer,
            "final_answer": locked_symbolic_answer,
            "symbolic_answer_overridden": False,
            "evidence_subgraph": evidence_dict,
            "counterfactual_report": cf_report,
            "graph_cot": cot_payload,
            "faithfulness_metrics": faithfulness,
            "vlm_comparison": vlm_cmp_report,
        }

        if output_dir is not None:
            od = Path(output_dir)
            write_json(cf_report, od / "07_counterfactual" / "counterfactual_report_journal.json")
            write_json(cot_payload, od / "08_graph_cot" / "graph_cot_journal.json")
            write_json(faithfulness, od / "08_graph_cot" / "faithfulness_metrics.json")
            if vlm_cmp_report is not None:
                write_json(vlm_cmp_report, od / "09_qwen" / "vlm_explanation_comparison.json")

        return bundle
