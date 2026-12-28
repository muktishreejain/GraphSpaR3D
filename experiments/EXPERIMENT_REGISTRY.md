# GraphSpaR3D Journal Extension — Complete Experiment Registry

> **Global Execution Status:** `CODE_GENERATED_NOT_EXECUTED`  
> Every registered experiment preserves the single-RGB-image inference protocol (`one RGB image + one natural-language question`) and keeps observed evidence separate from inferred hidden geometry and simulated counterfactual states. Zero scripts or experiments have been executed.

---

## Master Summary Table (All 18 Registered Experiment Suites)

| ID | Module | Experiment Name | Branch | Worktree (`C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\...`) | Ablations Included | Status |
|---|---|---|---|---|---|---|
| `MUSEP-EXP-01` | MuSeP | Amodal Segmentation & Occlusion Ratio | `experiment/musep/amodal-segmentation` | `musep-amodal` | `A0`, `A1`, `A1_arch_no_occluder_context`, `A1_arch_cobl`, `A1_arch_eureka_irais`, `A1_ratio_unclamped`, `A1_ratio_probabilistic_expected` | `CODE_GENERATED_NOT_EXECUTED` |
| `MUSEP-EXP-02` | MuSeP | Occlusion-Aware Monocular Geometry | `experiment/musep/occlusion-geometry` | `musep-occlusion-geometry` | `A0`, `A2`, `A4`, `A2_comp_depth_consistency_only`, `A2_comp_observed_only_export`, `A4_comp_no_occluder_clearance` | `CODE_GENERATED_NOT_EXECUTED` |
| `MUSEP-EXP-03` | MuSeP | ZeroShape-W vs. VGGT Comparison | `experiment/musep/zeroshape-comparison` | `musep-zeroshape-comparison` | `ZS0`, `ZS1`, `ZS2`, `ZS3` | `CODE_GENERATED_NOT_EXECUTED` |
| `MUSEP-EXP-04` | MuSeP | Six-Source Decoupled Uncertainty & Calibration | `experiment/musep/uncertainty-estimation` | `musep-uncertainty-estimation` | `A0`, `A3`, `A3_comp_seg_only`, `A3_comp_geom_depth_only`, `A3_comp_temp_scaling`, `A3_comp_mc_ensemble` | `CODE_GENERATED_NOT_EXECUTED` |
| `MUSEP-EXP-05` | MuSeP | Occlusion Severity, Integrated v1.1 & `A0`–`A5` | `experiment/musep/occlusion-severity` | `musep-occlusion-severity` | `A0`, `A1`, `A2`, `A3`, `A4`, `A5`, `SEV0`, `SEV1`, `SEV2` | `CODE_GENERATED_NOT_EXECUTED` |
| `3DPSG-EXP-01` | 3DPSG | Probabilistic Multi-Cue Object Association | `experiment/3dpsg/probabilistic-association` | `3dpsg-probabilistic-association` | `B0`, `B1`, `B1_comp_no_occluder_veto` | `CODE_GENERATED_NOT_EXECUTED` |
| `3DPSG-EXP-02` | 3DPSG | Explicit Directed Occlusion Edges | `experiment/3dpsg/occlusion-edges` | `3dpsg-occlusion-edges` | `B0`, `B2` | `CODE_GENERATED_NOT_EXECUTED` |
| `3DPSG-EXP-03` | 3DPSG | Evidence-Driven Adaptive Graph Refinement | `experiment/3dpsg/adaptive-refinement` | `3dpsg-adaptive-refinement` | `B0`, `B3`, `B3_comp_no_cycle_breaking` | `CODE_GENERATED_NOT_EXECUTED` |
| `3DPSG-EXP-04` | 3DPSG | Conservative Missing-Object Hypotheses & Full `B0`–`B5` | `experiment/3dpsg/missing-object-recovery` | `3dpsg-missing-object-recovery` | `B0`, `B1`, `B2`, `B3`, `B4`, `B5` | `CODE_GENERATED_NOT_EXECUTED` |
| `SYMGRAP-EXP-01` | SymGrap | Confidence-Weighted Symbolic Execution | `experiment/symgrap/confidence-weighted` | `symgrap-confidence-weighted` | `C0`, `C1` | `CODE_GENERATED_NOT_EXECUTED` |
| `SYMGRAP-EXP-02` | SymGrap | Probabilistic Multi-Target Relation Traversal | `experiment/symgrap/probabilistic-execution` | `symgrap-probabilistic-execution` | `C0`, `C2` | `CODE_GENERATED_NOT_EXECUTED` |
| `SYMGRAP-EXP-03` | SymGrap | Occlusion-Aware Symbolic Reasoning | `experiment/symgrap/occlusion-reasoning` | `symgrap-occlusion-reasoning` | `C0`, `C4_comp_occlusion_ops` | `CODE_GENERATED_NOT_EXECUTED` |
| `SYMGRAP-EXP-04` | SymGrap | Multi-Hypothesis Marginalization, Abstention & Full `C0`–`C4` | `experiment/symgrap/multi-hypothesis` | `symgrap-multi-hypothesis` | `C0`, `C1`, `C2`, `C3`, `C4`, `C4_comp_no_abstention` | `CODE_GENERATED_NOT_EXECUTED` |
| `EXPLAIN-EXP-01` | Explainability | Occlusion-Specific Counterfactual Interventions | `experiment/explainability/counterfactual-occlusion` | `explainability-counterfactual-occlusion` | `D0`, `D1` | `CODE_GENERATED_NOT_EXECUTED` |
| `EXPLAIN-EXP-02` | Explainability | Seven-Metric Graph-CoT Faithfulness Audit | `experiment/explainability/graph-cot-faithfulness` | `explainability-graph-cot-faithfulness` | `D0`, `D2`, `D4` faithfulness evaluation | `CODE_GENERATED_NOT_EXECUTED` |
| `EXPLAIN-EXP-03` | Explainability | Uncertainty-Aware Provenance Graph-CoT | `experiment/explainability/uncertainty-explanations` | `explainability-uncertainty-explanations` | `D0`, `D2` | `CODE_GENERATED_NOT_EXECUTED` |
| `EXPLAIN-EXP-04` | Explainability | Four-Way VLM Explanation Comparison & Full `D0`–`D4` | `experiment/explainability/vlm-comparison` | `explainability-vlm-comparison` | `D0`, `D1`, `D2`, `D3`, `D4` | `CODE_GENERATED_NOT_EXECUTED` |
| `E2E-EXP-01` | End-to-End | Consolidated System & Leave-One-Module-Out `E0`–`E5` | `feature/journal` | `feature-journal` | `E0`, `E1`, `E2`, `E3`, `E4`, `E5a`, `E5b`, `E5c`, `E5d` | `CODE_GENERATED_NOT_EXECUTED` |

---

## Detailed Registry Entries by Phase

### Phase 1: MuSeP (`MUSEP-EXP-01` to `MUSEP-EXP-05`)
- **Research Hypothesis:** Explicitly modeling visible vs. amodal regions, front-occluder boundary desmearing, harmonic Jacobian hidden 3D completion, 6 decoupled uncertainty channels, and multi-cue 4-tier occlusion severity reduces monocular 3D perception bias and miscalibration under occlusion.
- **Configuration Files:** `configs/experiments/musep/{a0_baseline,a1_amodal_segmentation,a1_arch_no_occluder_context,a1_arch_cobl,a1_arch_eureka_irais,a1_ratio_unclamped,a1_ratio_probabilistic_expected,a2_occlusion_geometry,a2_comp_depth_consistency_only,a2_comp_observed_only_export,a3_uncertainty_estimation,a3_comp_segmentation_uncertainty,a3_comp_geometry_depth_uncertainty,a3_comp_temperature_scaling,a3_comp_mc_dropout_ensemble,a4_amodal_and_occlusion_geometry,a4_comp_no_occluder_clearance,a5_full_musep,sev0_visible_fill_proxy,sev1_configurable_ratio_thresholds,sev2_multicue_calibrated,zs0_vggt_baseline,zs1_vggt_occlusion_geometry,zs2_zeroshape_w_only,zs3_vggt_zeroshape_hybrid}.yaml`
- **Dataset Requirements:** `clevr`, `cogent`, `clevr_spatialocc_10k`, `super_clevr_3d`, `scanqa_single_frame`, `kins`, `cocoa`, `d2sa`, `scannet_geometry_eval`, `scannetpp_geometry_eval`.
- **Scripts Generated:** `tools/experiments/musep/{train_amodal_completer,run_musep_a0_a1,evaluate_musep_a0_a1,run_amodal_component_ablations,run_musep_geometry_experiment,evaluate_musep_geometry,run_zeroshape_comparison,evaluate_zeroshape_comparison,fit_musep_temperature_scaling,run_musep_uncertainty_experiment,evaluate_musep_uncertainty,calibrate_severity_thresholds,run_musep_ablation_suite,evaluate_musep_ablation_suite}.py`
- **Required Checkpoints:** Baseline (`sam2`, `vggt`, `dinov2_vitb14`, attribute classifiers) + self-contained (`amodal_completer_best.pth`, `musep_temperatures.json`, `calibrated_severity_thresholds.json`, optional `ordinal_severity_head.pt`) + optional external (`cobl_best.pth`, `amodal_best.pth`, `zeroshape_w.pt`).
- **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`

### Phase 2: 3DPSG (`3DPSG-EXP-01` to `3DPSG-EXP-04`)
- **Research Hypothesis:** Multi-cue probabilistic association with an explicit occluder–occludee merge veto, separated directed `occlusion_edges`, cycle-breaking adaptive refinement, and conservative `unconfirmed_hypotheses` reduce duplicate/missing nodes and improve spatial & occlusion relation accuracy and calibration.
- **Configuration Files:** `configs/experiments/3dpsg/{b0_original_3dpsg,b1_probabilistic_association,b2_explicit_occlusion_edges,b3_adaptive_refinement,b4_missing_object_hypotheses,b5_full_3dpsg,b1_comp_no_occluder_veto,b3_comp_no_cycle_breaking}.yaml`
- **Dataset Requirements:** `clevr`, `cogent`, `clevr_spatialocc_10k`, `super_clevr_3d`, `scanqa_single_frame`, `cocoa`, `kins`, `scannet_geometry_eval`, `scannetpp_geometry_eval`.
- **Scripts Generated:** `tools/experiments/3dpsg/{train_3dpsg_graph_scorer,run_3dpsg_ablation_suite,evaluate_3dpsg_ablation_suite}.py`
- **Required Checkpoints:** Upstream MuSeP outputs + optional `checkpoints/experiments/3dpsg/graph_scorer_best.pt`.
- **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`

### Phase 3: SymGrap (`SYMGRAP-EXP-01` to `SYMGRAP-EXP-04`)
- **Research Hypothesis:** Propagating decoupled node/attribute/relation uncertainties via exact Poisson-binomial counting, noisy-OR probabilistic traversal, pruned multi-hypothesis marginalization $P(y\mid I,Q)=\sum_G P(y\mid G,Q)P(G\mid I)$, explicit occlusion operators, and evidence-driven abstention improves occlusion/multi-hop QA accuracy and selective risk-coverage (`AURC`).
- **Configuration Files:** `configs/experiments/symgrap/{c0_original_deterministic,c1_confidence_weighted,c2_probabilistic_traversal,c3_multiple_graph_hypotheses,c4_full_symgrap,c4_comp_occlusion_ops_only,c4_comp_no_abstention}.yaml`
- **Dataset Requirements:** `clevr`, `cogent`, `clevr_spatialocc_10k`, `super_clevr_3d`, `scanqa_single_frame`.
- **Scripts Generated:** `tools/experiments/symgrap/{run_symgrap_ablation_suite,evaluate_symgrap_ablation_suite}.py`
- **Required Checkpoints:** None beyond upstream 3DPSG scene graphs.
- **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`

### Phase 4: Dual Explainability (`EXPLAIN-EXP-01` to `EXPLAIN-EXP-04`)
- **Research Hypothesis:** Occlusion-specific counterfactual interventions and provenance-separated Uncertainty-Aware Graph-CoT yield measurably higher causal sufficiency, comprehensiveness, counterfactual consistency, and trace agreement than unstructured VLM rationales while locking the symbolic answer against VLM override.
- **Configuration Files:** `configs/experiments/explainability/{d0_original_explainability,d1_occlusion_counterfactual,d2_uncertainty_graph_cot,d3_vlm_explanation_comparison,d4_full_explainability}.yaml`
- **Dataset Requirements:** `clevr`, `cogent`, `clevr_spatialocc_10k`, `super_clevr_3d`, `scanqa_single_frame`.
- **Scripts Generated:** `tools/experiments/explainability/{run_explainability_ablation_suite,evaluate_explainability_ablation_suite}.py`
- **Required Checkpoints:** None for `D0`–`D2`; optional local Qwen-VL checkpoint (`checkpoints/qwen/Qwen2.5-VL-3B`) for `D3`/`D4`.
- **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`

### Phase 5: End-to-End Integration (`E2E-EXP-01`)
- **Research Hypothesis:** Joint integration of improved MuSeP (`A5`), 3DPSG (`B5`), SymGrap (`C4`), and Dual Explainability (`D4`) provides super-additive gains in occlusion VQA accuracy, calibration, and explanation faithfulness under single-RGB-image inference.
- **Configuration Files:** `configs/experiments/end_to_end/{e0_original_graphspar3d,e1_improved_musep_only,e2_improved_musep_and_3dpsg,e3_musep_3dpsg_symgrap,e4_full_journal_system,e5a_leave_out_musep,e5b_leave_out_3dpsg,e5c_leave_out_symgrap,e5d_leave_out_explainability,baseline_comparisons}.yaml` and per-dataset configurations `configs/experiments/datasets/{clevr,cogent,clevr_spatialocc_10k,super_clevr_3d,scanqa_single_frame,kins,cocoa,d2sa,scannet_geometry_eval,scannetpp_geometry_eval}.yaml`.
- **Dataset Requirements:** `clevr_spatialocc_10k`, `clevr`, `cogent`, `super_clevr_3d`, `scanqa_single_frame`.
- **Scripts Generated:** `tools/experiments/datasets/prepare_and_audit_datasets.py`, `tools/experiments/end_to_end/{run_end_to_end_ablation_suite,evaluate_end_to_end_ablation_suite,aggregate_journal_results}.py`.
- **Required Checkpoints:** Baseline checkpoints + trained Phase 1–2 self-contained checkpoints (+ optional Qwen-VL).
- **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`
