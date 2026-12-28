# Dual Explainability Journal Extension — Experimental Suite & Execution Guide

> **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`  
> All Dual Explainability modules, 7-metric faithfulness evaluators, 4-way VLM comparison adapters, and `D0`–`D4` scripts are prepared for future execution. Zero scripts have been executed.

---

## 1. Research Objective

Phase 4 extends **Dual Explainability and Reasoning** with occlusion-specific counterfactual validation, provenance-grounded Uncertainty-Aware Graph-CoT, formal causal/structural faithfulness metrics, and a 4-way VLM explanation comparator where **the language model is strictly forbidden from overriding the symbolic answer**.

## 2. Architecture

Implemented under `graphspar3d/explain/journal/`:
- **Occlusion-Specific Counterfactual Validator (`counterfactual_occlusion.py`):** Executes 5 targeted counterfactual interventions (`remove_occluding_object`, `remove_occluded_object_hypothesis`, `flip_occlusion_ordering`, `remove_uncertain_relation`, `alter_inferred_geometry_hypothesis`), tagging every mutated graph with `is_actual_observation: false` so simulated states are never presented as observed image evidence.
- **Uncertainty-Aware Graph-CoT (`uncertainty_graph_cot.py`):** Verbalizes the exact symbolic trace while explicitly separating directly observed objects, partially visible objects, inferred amodal/3D properties, uncertain relations, and alternative graph-world interpretations.
- **Seven-Metric Faithfulness Evaluator (`faithfulness_metrics.py`):** Computes `evidence_precision`, `evidence_recall`, `sufficiency`, `comprehensiveness`, `counterfactual_consistency`, `symbolic_trace_agreement`, and `composite_faithfulness_score` (requiring directed relational step agreement and zero answer contradiction—never rewarding mere noun mention).
- **Four-Way VLM Explanation Comparator (`vlm_comparison.py`):** Evaluates (1) Original Graph-CoT, (2) Uncertainty-Aware Graph-CoT, (3) Qwen-VL-refined explanation with immutable `locked_symbolic_answer`, and (4) an independent image-only VLM baseline stored separately.

## 3. Branch and Worktree Details

| Branch | Dedicated Worktree | Focus |
|---|---|---|
| `experiment/explainability/counterfactual-occlusion` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\explainability-counterfactual-occlusion` | Occlusion counterfactuals (`D1`) |
| `experiment/explainability/graph-cot-faithfulness` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\explainability-graph-cot-faithfulness` | 7-metric faithfulness audit |
| `experiment/explainability/uncertainty-explanations` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\explainability-uncertainty-explanations` | Uncertainty-Aware Graph-CoT (`D2`) |
| `experiment/explainability/vlm-comparison` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\explainability-vlm-comparison` | 4-way VLM explanation comparison (`D3`) |
| `feature/journal` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\feature-journal` | Consolidated `D0`–`D4` suite |

## 4. Files Created

- `graphspar3d/explain/journal/counterfactual_occlusion.py`
- `graphspar3d/explain/journal/uncertainty_graph_cot.py`
- `graphspar3d/explain/journal/faithfulness_metrics.py`
- `graphspar3d/explain/journal/vlm_comparison.py`
- `graphspar3d/explain/journal/dual_explainability_engine.py`
- `graphspar3d/explain/journal/__init__.py`
- `configs/experiments/explainability/{d0_original_explainability,d1_occlusion_counterfactual,d2_uncertainty_graph_cot,d3_vlm_explanation_comparison,d4_full_explainability}.yaml`
- `tools/experiments/explainability/{run_explainability_ablation_suite,evaluate_explainability_ablation_suite}.py`

## 5. Existing Modules Reused

- `CausalValidator` (`graphspar3d/explain/counterfactual/causal_validation.py`)
- `SubgraphExtractor` (`graphspar3d/explain/xai/subgraph_extractor.py`)
- `build_graph_cot` (`graphspar3d/symgrap/graph_cot.py`)
- `QwenAdapter` (`graphspar3d/explain/llm/qwen_adapter.py`)

## 6. Dependencies and Versions

Uses only pinned baseline dependencies (`python=3.10`, `torch==2.5.1`, `transformers==4.57.6`, `numpy==1.26.4`, `matplotlib==3.10.9`, `PyYAML==6.0.3`, `psutil==7.2.2`).

## 7. External Repositories and Checkpoint Requirements

- `D0`, `D1`, and `D2` run completely without VLM weights.
- `D3` and `D4` optionally load local Qwen-VL weights (`checkpoints/qwen/Qwen2.5-VL-3B` or a configured Qwen3-VL local directory via `qwen_local_path`) and fall back cleanly to deterministic Uncertainty-Aware Graph-CoT if the VLM checkpoint is absent.

## 8. Dataset Preparation

Supports all VQA datasets (`clevr`, `cogent`, `clevr_spatialocc_10k`, `super_clevr_3d`, `scanqa_single_frame`).

## 9. Dataset Directory Structure

Uses standard `data/{CLEVR_v1.0, CLEVR_CoGenT_v1.0, Super_CLEVR_3D, ScanQA}/` layouts.

## 10. Configuration Descriptions

- `d0_original_explainability.yaml`: Baseline node/edge removal + deterministic Graph-CoT.
- `d1_occlusion_counterfactual.yaml`: Adds 5 occlusion-specific counterfactual intervention families.
- `d2_uncertainty_graph_cot.yaml`: Adds provenance-separated Uncertainty-Aware Graph-CoT.
- `d3_vlm_explanation_comparison.yaml`: Runs 4-way explanation comparison (`original_graph_cot`, `uncertainty_aware_graph_cot`, `qwen_vl_refined`, `independent_vlm_baseline`).
- `d4_full_explainability.yaml`: Complete Dual Explainability system (`D1 + D2 + D3`).

## 11. Training Commands

No model training is required; counterfactual and subgraph faithfulness verification execute symbolically over the predicted scene graph.

## 12. Inference Commands

```powershell
python tools/experiments/explainability/run_explainability_ablation_suite.py `
  --config configs/experiments/explainability/d4_full_explainability.yaml `
  --scene_graphs_dir outputs/experiments/3dpsg/suite_spatialocc/B5 `
  --symgrap_dir outputs/experiments/symgrap/suite_benchmark_program/C4 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --program_mode benchmark_program `
  --output_root outputs/experiments/explainability/d4_val `
  --seed 42
```

## 13. Ablation Commands

```powershell
python tools/experiments/explainability/run_explainability_ablation_suite.py `
  --suite D0 D1 D2 D3 D4 `
  --scene_graphs_dir outputs/experiments/3dpsg/suite_spatialocc/B5 `
  --symgrap_dir outputs/experiments/symgrap/suite_benchmark_program/C4 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --program_mode benchmark_program `
  --output_root outputs/experiments/explainability/suite_spatialocc `
  --seed 42
```

## 14. Evaluation Commands

```powershell
python tools/experiments/explainability/evaluate_explainability_ablation_suite.py `
  --runs `
    D0=outputs/experiments/explainability/suite_spatialocc/D0 `
    D1=outputs/experiments/explainability/suite_spatialocc/D1 `
    D2=outputs/experiments/explainability/suite_spatialocc/D2 `
    D3=outputs/experiments/explainability/suite_spatialocc/D3 `
    D4=outputs/experiments/explainability/suite_spatialocc/D4 `
  --output_json outputs/experiments/explainability/reports/d0_d4_eval.json
```

## 15. Expected Outputs

- `<output_root>/<ablation_id>/explainability_results.json`
- `<output_root>/<ablation_id>/per_question/<question_id>/07_counterfactual/counterfactual_report_journal.json`
- `<output_root>/<ablation_id>/per_question/<question_id>/08_graph_cot/{graph_cot_journal.json, faithfulness_metrics.json}`
- `<output_root>/<ablation_id>/per_question/<question_id>/09_qwen/vlm_explanation_comparison.json`

## 16. Metrics

- `evidence_precision`, `evidence_recall`, `evidence_f1`, `sufficiency`, `comprehensiveness`, `counterfactual_consistency`, `symbolic_trace_agreement`, `composite_faithfulness_score`, `symbolic_answer_override_violations` (must equal `0`), and `total_hallucinated_edges`.

## 17. Reproducibility Instructions

Deterministic greedy VLM decoding (`do_sample=False`) and seeded counterfactual execution (`--seed 42`).

## 18. GPU and Memory Considerations

`D0`–`D2` run on CPU ($< 1\text{ GB}$ RAM). `D3`/`D4` with Qwen2.5-VL-3B (`float16`) require $\approx 7\text{ GB}$ VRAM.

## 19. Known Limitations

- Free-form text extraction for the independent VLM baseline (`mode 4`) aligns unique `(color, shape)` descriptions to scene nodes; in scenes with multiple identical objects where the independent VLM gives no spatial disambiguator, edge-level precision is conservatively scored `0`.

## 20. Unresolved Dependencies

- Optional local Qwen-VL checkpoint (`checkpoints/qwen/Qwen2.5-VL-3B`) for `D3`/`D4` VLM modes. Status: `CODE_GENERATED_NOT_EXECUTED`.
