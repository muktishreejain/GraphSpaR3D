# SymGrap Journal Extension — Experimental Suite & Execution Guide

> **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`  
> All SymGrap probabilistic symbolic reasoning modules, `C0`–`C4` configurations, runners, and evaluators are prepared for future execution. Zero scripts have been executed.

---

## 1. Research Objective

Phase 3 extends **SymGrap (Symbolic Graph Reasoning)** to reason over uncertain nodes, probabilistic spatial relations, explicit occlusion edges, and multiple plausible 3D scene-graph hypotheses while preserving the deterministic `GraphReasoner` / `GraphExecutor` (`C0`) untouched and abstaining when single-image evidence is insufficient.

## 2. Architecture

Implemented under `graphspar3d/symgrap/journal/`:
- **Confidence-Weighted Symbolic Executor (`confidence_weighted_executor.py`):** Propagates node existence priors and per-attribute categorical distributions via exact **Poisson-binomial dynamic programming** (`count`), **noisy-OR** (`exist`), Gödel/product t-norms (`intersect`/`union`), and referent-marginalized posteriors (`query_*`)—never multiplying arbitrary unrelated confidences.
- **Probabilistic Relation Traversal (`probabilistic_traversal.py`):** Preserves multi-target relational ambiguity across multi-hop `relate` chains via noisy-OR path belief aggregation.
- **Pruned Multiple Graph Hypotheses (`multi_hypothesis.py`):** Evaluates $P(y \mid I, Q) = \sum_{G_m \in \mathcal{G}(I)} P(y \mid G_m, Q) P(G_m \mid I)$ over up to `max_hypotheses` pruned worlds branching on highest-entropy occlusion ambiguities, uncertain spatial edges, and conservative unconfirmed object hypotheses.
- **Occlusion-Aware Symbolic Operations (`occlusion_operations.py`):** Traverses explicit `occlusion_edges` (`occludes` / `occluded_by`) separately from `front_of`/`behind` and distinguishes `directly_observed`, `partially_observed`, and `plausible_unconfirmed` tiers.
- **Calibrated Confidence & Abstention (`abstention.py`):** Emits `abstain_insufficient_evidence` (while retaining `best_candidate_answer` for risk-coverage analysis) when posterior confidence or referent belief mass falls below configured thresholds or depends solely on unconfirmed hypotheses.

## 3. Branch and Worktree Details

| Branch | Dedicated Worktree | Focus |
|---|---|---|
| `experiment/symgrap/confidence-weighted` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\symgrap-confidence-weighted` | Confidence-weighted execution (`C1`) |
| `experiment/symgrap/probabilistic-execution` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\symgrap-probabilistic-execution` | Probabilistic relation traversal (`C2`) |
| `experiment/symgrap/occlusion-reasoning` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\symgrap-occlusion-reasoning` | Occlusion-aware symbolic operators (`C4_comp_occlusion_ops`) |
| `experiment/symgrap/multi-hypothesis` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\symgrap-multi-hypothesis` | Multi-hypothesis marginalization & abstention (`C3`, `C4`) |
| `feature/journal` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\feature-journal` | Consolidated `C0`–`C4` suite |

## 4. Files Created

- `graphspar3d/symgrap/journal/occlusion_operations.py`
- `graphspar3d/symgrap/journal/probabilistic_traversal.py`
- `graphspar3d/symgrap/journal/confidence_weighted_executor.py`
- `graphspar3d/symgrap/journal/multi_hypothesis.py`
- `graphspar3d/symgrap/journal/abstention.py`
- `graphspar3d/symgrap/journal/reasoner.py`
- `graphspar3d/symgrap/journal/evaluation.py`
- `graphspar3d/symgrap/journal/__init__.py`
- `configs/experiments/symgrap/{c0_original_deterministic,c1_confidence_weighted,c2_probabilistic_traversal,c3_multiple_graph_hypotheses,c4_full_symgrap,c4_comp_occlusion_ops_only,c4_comp_no_abstention}.yaml`
- `tools/experiments/symgrap/{run_symgrap_ablation_suite,evaluate_symgrap_ablation_suite}.py`

## 5. Existing Modules Reused

- `GraphReasoner`, `GraphExecutor`, `parse_question`, `clevr_gold_program`, and `spatial_program` under `graphspar3d/symgrap/`.

## 6. Dependencies and Versions

Requires only pinned baseline packages (`python=3.10`, `numpy==1.26.4`, `scipy==1.15.3`, `PyYAML==6.0.3`, `matplotlib==3.10.9`, `psutil==7.2.2`).

## 7. External Repositories and Checkpoint Requirements

Symbolic execution is parameter-free at runtime; operates directly on `scene_graph_journal_v1_1.json` (or v1.0 `scene_graph.json`).

## 8. Dataset Preparation

Supports all VQA benchmark adapters: `clevr`, `cogent`, `clevr_spatialocc_10k`, `super_clevr_3d`, and `scanqa_single_frame` (reported strictly separately from full-3D ScanQA).

## 9. Dataset Directory Structure

Uses standard `data/{CLEVR_v1.0, CLEVR_CoGenT_v1.0, Super_CLEVR_3D, ScanQA}/` layouts.

## 10. Configuration Descriptions

- `c0_original_deterministic.yaml`: Original deterministic executor.
- `c1_confidence_weighted.yaml`: Confidence-weighted node/attribute execution + Poisson-binomial counting.
- `c2_probabilistic_traversal.yaml`: `C1` + noisy-OR probabilistic relation traversal.
- `c3_multiple_graph_hypotheses.yaml`: `C2` + pruned multi-hypothesis marginalization ($M \le 6$).
- `c4_full_symgrap.yaml`: `C3` + explicit occlusion-aware symbolic operations + calibrated abstention.
- `c4_comp_occlusion_ops_only.yaml` & `c4_comp_no_abstention.yaml`: Component-level ablations.

## 11. Training Commands

SymGrap uses deterministic/probabilistic algebraic execution over calibrated 3DPSG probabilities and requires no gradient training; temperature `abstention.temperature` can be tuned on validation predictions.

## 12. Inference Commands

```powershell
# Strict natural-language parser mode (image + NL question only)
python tools/experiments/symgrap/run_symgrap_ablation_suite.py `
  --config configs/experiments/symgrap/c4_full_symgrap.yaml `
  --scene_graphs_dir outputs/experiments/3dpsg/suite_spatialocc/B5 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --program_mode nl_parser `
  --output_root outputs/experiments/symgrap/c4_nl_val `
  --seed 42
```

## 13. Ablation Commands

```powershell
# Run C0-C4 under both natural-language parser protocol and IEP/NS-VQA benchmark-program protocol
foreach ($pm in @("nl_parser", "benchmark_program")) {
  python tools/experiments/symgrap/run_symgrap_ablation_suite.py `
    --suite C0 C1 C2 C3 C4 C4_comp_occlusion_ops C4_comp_no_abstention `
    --scene_graphs_dir outputs/experiments/3dpsg/suite_spatialocc/B5 `
    --dataset clevr_spatialocc_10k `
    --split val `
    --program_mode $pm `
    --output_root "outputs/experiments/symgrap/suite_$pm" `
    --seed 42
}
```

## 14. Evaluation Commands

```powershell
python tools/experiments/symgrap/evaluate_symgrap_ablation_suite.py `
  --runs `
    C0=outputs/experiments/symgrap/suite_benchmark_program/C0 `
    C1=outputs/experiments/symgrap/suite_benchmark_program/C1 `
    C2=outputs/experiments/symgrap/suite_benchmark_program/C2 `
    C3=outputs/experiments/symgrap/suite_benchmark_program/C3 `
    C4=outputs/experiments/symgrap/suite_benchmark_program/C4 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --output_json outputs/experiments/symgrap/reports/c0_c4_eval.json
```

## 15. Expected Outputs

- `<output_root>/<ablation_id>/symgrap_predictions.json`
- `<output_root>/<ablation_id>/per_question/<question_id>/{answer.json, reasoning_trace.json}`

## 16. Metrics

- Overall QA accuracy, Spatial QA accuracy, Occlusion-specific QA accuracy, Multi-hop QA accuracy.
- Answer confidence calibration (`ECE`, `Brier score`, `NLL`, accuracy-at-thresholds).
- Abstention rate, coverage, selective accuracy on answered questions, and `AURC`.
- Multi-question scene reasoning consistency, runtime (ms/question), and RAM usage.

## 17. Reproducibility Instructions

Deterministic execution seeded via `set_seed(--seed)` (default `42`) with deterministic hypothesis sorting.

## 18. GPU and Memory Considerations

CPU-only symbolic execution ($< 10\text{ ms}$ per question, $< 1\text{ GB}$ RAM).

## 19. Known Limitations

- In `nl_parser` mode on open-vocabulary ScanQA questions outside the rule-based grammar, uncompilable questions trigger principled abstention (`uncompilable_or_unresolved_query`) rather than guessing.

## 20. Unresolved Dependencies

- Requires predicted 3DPSG scene graphs as input. Status: `CODE_GENERATED_NOT_EXECUTED`.
