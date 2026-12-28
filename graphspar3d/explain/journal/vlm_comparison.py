"""Four-way VLM explanation comparison framework (`experiment/explainability/vlm-comparison`).

Compares:
1. Original deterministic Graph-CoT (`original_graph_cot`)
2. Proposed Uncertainty-Aware Graph-CoT (`uncertainty_aware_graph_cot`)
3. Qwen-VL-refined explanation (`qwen_vl_refined`, supporting Qwen2.5-VL / Qwen3-VL checkpoints)
4. Independent image-only VLM baseline (`independent_vlm_baseline`, receiving ONLY `(RGB image, question)`)

Non-negotiable invariant:
- In GraphSpaR3D modes (1, 2, and 3), the language model NEVER overrides `locked_symbolic_answer`.
  `symbolic_answer` is stored separately from `explanation_text` and asserted immutable.
- Mode 4 (`independent_vlm_baseline`) is stored strictly in its own comparison record as an external
  reference baseline and never overwrites GraphSpaR3D's symbolic prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from graphspar3d.explain.journal.faithfulness_metrics import evaluate_explanation_faithfulness
from graphspar3d.explain.journal.uncertainty_graph_cot import build_uncertainty_aware_graph_cot
from graphspar3d.explain.llm.qwen_adapter import QwenAdapter
from graphspar3d.symgrap.graph_cot import build_graph_cot


@dataclass
class VLMExplanationComparisonConfig:
    """Configuration for optional Qwen-VL refinement and independent VLM baseline comparison."""

    enabled: bool = False
    enable_qwen_refinement: bool = False
    enable_independent_vlm_baseline: bool = False
    qwen_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    qwen_local_path: Optional[str] = "checkpoints/qwen/Qwen2.5-VL-3B"
    independent_vlm_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    independent_vlm_local_path: Optional[str] = "checkpoints/qwen/Qwen2.5-VL-3B"
    device: str = "cuda"

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "VLMExplanationComparisonConfig":
        cfg = cfg or {}
        has_sec = "vlm_comparison" in cfg
        vc = cfg.get("vlm_comparison", cfg)
        default_en = True if has_sec else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(vc.get("enabled", default_en)),
            enable_qwen_refinement=bool(vc.get("enable_qwen_refinement", False)),
            enable_independent_vlm_baseline=bool(vc.get("enable_independent_vlm_baseline", False)),
            qwen_model_id=str(vc.get("qwen_model_id", "Qwen/Qwen2.5-VL-3B-Instruct")),
            qwen_local_path=vc.get("qwen_local_path", "checkpoints/qwen/Qwen2.5-VL-3B"),
            independent_vlm_model_id=str(vc.get("independent_vlm_model_id", "Qwen/Qwen2.5-VL-3B-Instruct")),
            independent_vlm_local_path=vc.get("independent_vlm_local_path", "checkpoints/qwen/Qwen2.5-VL-3B"),
            device=str(vc.get("device", "cuda")),
        )


def build_locked_refinement_prompt(
    question: str,
    locked_symbolic_answer: str,
    uncertainty_cot_summary: str,
) -> str:
    """Prompt instructing Qwen-VL to polish rationale fluently WITHOUT changing the locked symbolic answer."""
    return (
        "You are the explanation verbalizer for a neuro-symbolic 3D scene-graph reasoner.\n"
        f"Question: {question}\n"
        f"LOCKED_SYMBOLIC_ANSWER (DO NOT CHANGE OR CONTRADICT): {locked_symbolic_answer}\n"
        "Structured Graph-CoT Execution Trace & Provenance:\n"
        f"{uncertainty_cot_summary}\n\n"
        "Write a concise, faithful explanation that cites the exact object IDs, distinguishes directly "
        "observed visible evidence from inferred hidden regions and uncertain relations, and concludes "
        f"with the exact locked symbolic answer: {locked_symbolic_answer}."
    )


class VLMExplanationComparator:
    """Runs and evaluates all four explanation modes while guaranteeing symbolic-answer immutability."""

    def __init__(self, config: Optional[VLMExplanationComparisonConfig] = None):
        self.cfg = config or VLMExplanationComparisonConfig()
        self._qwen: Optional[QwenAdapter] = None

    def _get_qwen(self) -> Optional[QwenAdapter]:
        if self._qwen is None:
            self._qwen = QwenAdapter(
                model_id=self.cfg.qwen_model_id,
                local_path=self.cfg.qwen_local_path,
                device=self.cfg.device,
                load_on_init=True,
            )
        return self._qwen if self._qwen.available else None

    def _query_independent_image_vlm(self, image_path: Optional[Path], question: str) -> Dict[str, Any]:
        """
        Independent VLM baseline receiving ONLY `(one RGB image, one question)` with zero graph access.
        """
        if not self.cfg.enable_independent_vlm_baseline:
            return {"status": "disabled", "vlm_answer": None, "vlm_explanation": ""}
        adapter = self._get_qwen()
        if adapter is None or image_path is None or not Path(image_path).is_file():
            return {
                "status": "checkpoint_or_image_unavailable",
                "model_id": self.cfg.independent_vlm_model_id,
                "vlm_answer": None,
                "vlm_explanation": "",
            }
        prompt = (
            f"Question: {question}\n"
            "First state a short direct answer on line 1, then explain your spatial reasoning from the image."
        )
        raw = adapter.generate(prompt, max_new_tokens=160)
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        vlm_ans = lines[0] if lines else ""
        return {
            "status": "ok",
            "model_id": self.cfg.independent_vlm_model_id,
            "single_image_only": True,
            "vlm_answer": vlm_ans,
            "vlm_explanation": raw,
        }

    def compare(
        self,
        question: str,
        scene_graph: Mapping[str, Any],
        trace_dict: Mapping[str, Any],
        answer_dict: Mapping[str, Any],
        *,
        image_path: Optional[Path] = None,
        counterfactual_report: Optional[Mapping[str, Any]] = None,
        gold_program: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        locked_symbolic_answer = str(answer_dict.get("answer", "unknown"))

        # 1. Mode 1: Original deterministic Graph-CoT.
        orig_cot = build_graph_cot(dict(trace_dict), dict(answer_dict))
        orig_text = str(orig_cot.get("summary", ""))
        orig_faith = evaluate_explanation_faithfulness(
            question, orig_text, locked_symbolic_answer, scene_graph, trace_dict, answer_dict,
            structured_cot=orig_cot, counterfactual_report=counterfactual_report, gold_program=gold_program,
        )

        # 2. Mode 2: Proposed Uncertainty-Aware Graph-CoT.
        unc_cot = build_uncertainty_aware_graph_cot(scene_graph, trace_dict, answer_dict, enabled=True)
        unc_text = str(unc_cot.get("summary", ""))
        unc_faith = evaluate_explanation_faithfulness(
            question, unc_text, locked_symbolic_answer, scene_graph, trace_dict, answer_dict,
            structured_cot=unc_cot, counterfactual_report=counterfactual_report, gold_program=gold_program,
        )

        # 3. Mode 3: Qwen-VL-refined explanation (symbolic answer strictly locked!).
        qwen_status = "disabled"
        qwen_text = unc_text
        if self.cfg.enable_qwen_refinement:
            adapter = self._get_qwen()
            if adapter is not None:
                prompt = build_locked_refinement_prompt(question, locked_symbolic_answer, unc_text)
                gen = adapter.generate(prompt, max_new_tokens=192)
                if gen:
                    qwen_status = "refined_by_qwen_vl"
                    qwen_text = f"{gen.strip()}\n[Locked Symbolic Answer: {locked_symbolic_answer}]"
                else:
                    qwen_status = "qwen_empty_fallback_to_uncertainty_cot"
            else:
                qwen_status = "qwen_checkpoint_unavailable_fallback_to_uncertainty_cot"

        qwen_faith = evaluate_explanation_faithfulness(
            question, qwen_text, locked_symbolic_answer, scene_graph, trace_dict, answer_dict,
            structured_cot=unc_cot, counterfactual_report=counterfactual_report, gold_program=gold_program,
        )

        # 4. Mode 4: Independent VLM baseline (image + question only; stored separately).
        ind_vlm = self._query_independent_image_vlm(image_path, question)
        ind_faith = (
            evaluate_explanation_faithfulness(
                question, ind_vlm["vlm_explanation"], locked_symbolic_answer, scene_graph, trace_dict, answer_dict,
                structured_cot=None, counterfactual_report=counterfactual_report, gold_program=gold_program,
            )
            if ind_vlm.get("vlm_explanation")
            else None
        )

        # Enforce strict non-override invariant!
        assert unc_cot["final_answer"] == locked_symbolic_answer, "Symbolic answer override detected!"

        return {
            "schema_version": "1.1-journal",
            "question": question,
            "locked_symbolic_answer": locked_symbolic_answer,
            "emitted_answer": locked_symbolic_answer,
            "symbolic_answer_overridden": False,
            "explanations": {
                "original_graph_cot": {
                    "symbolic_answer": locked_symbolic_answer,
                    "text": orig_text,
                    "faithfulness": orig_faith,
                },
                "uncertainty_aware_graph_cot": {
                    "symbolic_answer": locked_symbolic_answer,
                    "text": unc_text,
                    "structured_payload": unc_cot,
                    "faithfulness": unc_faith,
                },
                "qwen_vl_refined": {
                    "status": qwen_status,
                    "symbolic_answer": locked_symbolic_answer,
                    "text": qwen_text,
                    "faithfulness": qwen_faith,
                },
                "independent_vlm_baseline": {
                    **ind_vlm,
                    "faithfulness_against_symbolic_trace": ind_faith,
                },
            },
        }
