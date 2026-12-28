# GraphSpaR3D Journal Extension — Comprehensive Requirement Completion Audit

> **Audit Timestamp:** `2026-12-28`  
> **Consolidated Integration Branch:** `feature/journal` (`C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\feature-journal`)  
> **Preserved Baselines:** `main` (`C:\Users\jyash\GraphSpaR3D`) and `graphspar3d_journal_extension` (`C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\graphspar3d_journal_extension`)  
> **Execution Notice:** Per strict execution restrictions, **zero Python scripts, unit tests, trainings, calibrations, inferences, evaluations, ablations, dataset/checkpoint downloads, or package installs have been executed**. No requirement below is marked as experimentally validated.

---

## Status Legend

Every requirement from all prompts in this project is assigned exactly one of the five mandated audit statuses:

- `COMPLETED_CODE_GENERATED` — Complete modular source code, configuration(s), training/inference/evaluation scripts, and documentation generated and consolidated on `feature/journal`.
- `PARTIALLY_IMPLEMENTED` — Partial implementation requiring additional code (`0` items).
- `NOT_IMPLEMENTED` — Requirement not yet generated (`0` items).
- `BLOCKED_EXTERNAL_DEPENDENCY` — Complete adapter/pipeline code, configuration, and execution instructions are generated (`100%` code-complete), while **future runtime execution** requires obtaining third-party repositories, pretrained weights, or benchmark datasets that were prohibited from being downloaded during this code-generation phase.
- `REQUIRES_USER_DECISION` — Code supports configurable alternatives cleanly; flagged only if user policy selection is needed prior to paper reporting (`0` blocking items).

---

## 1. Repository, Baseline Protection & Git Worktree Audit

| Requirement | Status | Implementation Evidence & Notes |
|---|---|---|
| Preserve original GraphSpaR3D baseline (`main` & `graphspar3d_journal_extension`) untouched | `COMPLETED_CODE_GENERATED` | `main` and `graphspar3d_journal_extension` have zero modified or added source files. On `feature/journal`, **zero** baseline `.py` or `.yaml` files were overwritten or deleted (only `README.md` has the journal guide appended below original line 356). |
| Maintain `feature/journal` in its own dedicated worktree | `COMPLETED_CODE_GENERATED` | Consolidated worktree at `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\feature-journal` on branch `feature/journal`. |
| Create and preserve all 17 isolated experimental branches (`experiment/<module>/<approach>`) and dedicated sibling worktrees | `COMPLETED_CODE_GENERATED` | All 17 branches (`5 MuSeP + 4 3DPSG + 4 SymGrap + 4 Dual Explainability`) have dedicated sibling worktrees under `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\` and isolated Git commit histories. |
| Avoid destructive Git commands (`reset --hard`, `clean -fd`, `checkout -- .`, `restore .`, `push --force`, history rewriting) | `COMPLETED_CODE_GENERATED` | Strictly additive commits across all worktrees; zero history rewrites or destructive Git operations performed. |
| Reconcile shared-interface differences modularly when consolidating onto `feature/journal` | `COMPLETED_CODE_GENERATED` | Documented and reconciled two cross-branch details: (1) omitted YAML module sections (`occlusion_geometry`, `uncertainty`, `occlusion_severity`, `psg3d_journal`, `symgrap_journal`, `explain_journal`) default safely to `enabled=False` so partial ablations never activate downstream modules unintentionally; (2) unified `graphspar3d/musep/geometry/metrics.py` on the backward-compatible superset supporting `compute_chamfer_l2` and `pointclouds_by_id=None`. |
| Enforce single-RGB-image inference (`One RGB image + one natural-language question`) across all modules | `COMPLETED_CODE_GENERATED` | Enforced via `SingleImageVQASample` and `require_ground_truth_authorization(allow_ground_truth, caller)` (`graphspar3d/datasets/base.py`), plus explicit provenance tags (`observed_rgb`, `inferred_amodal`, `observed_vggt`, `inferred_hidden`, `unconfirmed_hypotheses`, `is_actual_observation=False`). |

---

## 2. Module-by-Module Requirement Checklist

### 2.1 Phase 1 — MuSeP (`graphspar3d/musep/`)

| Requirement | Status | Implementation Evidence & Notes |
|---|---|---|
| Retain baseline SAM 2.1 visible segmentation + parallel amodal wrapper | `COMPLETED_CODE_GENERATED` | `graphspar3d/musep/amodal/stage01_amodal.py` wraps untouched `Stage01Masks`. |
| Self-contained trainable PyTorch amodal completion (`DINOv2 + SAM 2.1` ROI completer + CLEVR analytic z-buffer supervision) | `COMPLETED_CODE_GENERATED` | `amodal/self_contained.py`, `amodal/clevr_amodal_supervision.py`, `tools/experiments/musep/train_amodal_completer.py`. |
| External CObL and EUREKA/IRAIS amodal adapters | `BLOCKED_EXTERNAL_DEPENDENCY` | Adapter classes `CObLAmodalAdapter` (`amodal/cobl_adapter.py`) and `EurekaIraisAmodalAdapter` (`amodal/eureka_irais_adapter.py`) + configs `a1_arch_cobl.yaml` and `a1_arch_eureka_irais.yaml` are generated in full. Future execution of those two external comparison configs requires placing `external/CObL` (`cobl_best.pth`) and `external/EUREKA_IRAIS` (`amodal_best.pth`), as downloads were prohibited. |
| Visible, amodal, and occluded region masks + $O_i = 1 - A_i^{\text{visible}}/A_i^{\text{amodal}}$ + object identity lineage | `COMPLETED_CODE_GENERATED` | `amodal/schema.py`, `amodal/identity_tracker.py`. |
| Retain VGGT baseline + occlusion-aware monocular geometry (boundary desmearing, MAD depth consistency, centroid/extent, observed vs. inferred 3D separation) | `COMPLETED_CODE_GENERATED` | `geometry/schema.py`, `geometry/depth_consistency.py`, `geometry/partial_completion.py`, `geometry/stage04_occlusion_geometry.py`, `geometry/metrics.py`. |
| Amodal depth-estimation adapter (self-contained harmonic Jacobian solver + configurable external checkpoint hook) | `COMPLETED_CODE_GENERATED` | `geometry/amodal_depth_adapter.py` runs out-of-the-box in self-contained harmonic Jacobian mode without external weights (and optionally loads an external amodal depth checkpoint if configured). |
| ZeroShape-W comparison adapter and `ZS0`–`ZS3` comparison runner | `BLOCKED_EXTERNAL_DEPENDENCY` | `zeroshape/zeroshape_adapter.py`, `zeroshape/comparison_runner.py`, `configs/experiments/musep/zs0..zs3*.yaml`, and `{run,evaluate}_zeroshape_comparison.py` are generated in full. `ZS0` and `ZS1` use VGGT only; future execution of `ZS2`/`ZS3` requires placing `external/ZeroShape` and `checkpoints/external/zeroshape/zeroshape_w.pt`. |
| Independent 6-channel uncertainty modeling (segmentation, amodal, depth, 3D geometry, existence, attribute — never collapsed into one scalar) | `COMPLETED_CODE_GENERATED` | `uncertainty/schema.py`, `uncertainty/estimators.py`. |
| Confidence calibration (Temperature Scaling, MC Dropout, Deep Ensembles) + ECE, Brier score, reliability diagrams, accuracy-at-thresholds | `COMPLETED_CODE_GENERATED` | `uncertainty/calibration_methods.py`, `uncertainty/evaluation_plots.py`, `tools/experiments/musep/fit_musep_temperature_scaling.py`. |
| Configurable 4-tier occlusion severity (`no`, `mild`, `moderate`, `severe`) + empirical threshold calibration + CORAL `OrdinalSeverityHead` (`SEV0`–`SEV2`) | `COMPLETED_CODE_GENERATED` | `severity/estimators.py`, `severity/evaluation.py`, `tools/experiments/musep/calibrate_severity_thresholds.py`. |
| Integrated backward-compatible MuSeP v1.1 output (`musep_integrated_v1_1.json`) + `A0`–`A5` & component ablations | `COMPLETED_CODE_GENERATED` | `integrated/schema.py`, `integrated/integrator.py`, 25 YAML configs in `configs/experiments/musep/`, 14 CLI scripts in `tools/experiments/musep/`. |

### 2.2 Phase 2 — 3DPSG (`graphspar3d/psg3d/journal/`)

| Requirement | Status | Implementation Evidence & Notes |
|---|---|---|
| Preserve baseline `Stage05SceneGraph` (`B0`) | `COMPLETED_CODE_GENERATED` | Untouched baseline wrapped by `stage05_journal_scene_graph.py`. |
| 8-cue probabilistic object association with explicit occluder–occludee merge veto | `COMPLETED_CODE_GENERATED` | `probabilistic_association.py` (`b1_probabilistic_association.yaml`, `b1_comp_no_occluder_veto.yaml`). |
| Separate directed `occlusion_edges` distinct from `spatial_edges` with visible/amodal/3D evidence & ambiguity groups | `COMPLETED_CODE_GENERATED` | `occlusion_edges.py` (`b2_explicit_occlusion_edges.yaml`). |
| Evidence-driven adaptive graph refinement (soft spatial distributions, 2/3-cycle breaking, bounded $1.5\sigma_z$ depth consistency) | `COMPLETED_CODE_GENERATED` | `adaptive_refinement.py` (`b3_adaptive_refinement.yaml`, `b3_comp_no_cycle_breaking.yaml`). |
| Conservative missing-object hypotheses (`directly_observed`, `partially_observed`, `plausible_unconfirmed` isolated in `unconfirmed_hypotheses`) | `COMPLETED_CODE_GENERATED` | `missing_object_hypotheses.py` (`b4_missing_object_hypotheses.yaml`). |
| Modular $\mathcal{L}_{\text{graph}} = \lambda_1\mathcal{L}_{\text{node}} + \lambda_2\mathcal{L}_{\text{relation}} + \lambda_3\mathcal{L}_{\text{occlusion}} + \lambda_4\mathcal{L}_{\text{consistency}}$ & trainer | `COMPLETED_CODE_GENERATED` | `losses.py` + `tools/experiments/3dpsg/train_3dpsg_graph_scorer.py`. |
| Complete `B0`–`B5` ablation configs, runner, and evaluator | `COMPLETED_CODE_GENERATED` | `configs/experiments/3dpsg/b0..b5*.yaml`, `tools/experiments/3dpsg/{run,evaluate}_3dpsg_ablation_suite.py`, `graphspar3d/psg3d/journal/evaluation.py`. |

### 2.3 Phase 3 — SymGrap (`graphspar3d/symgrap/journal/`)

| Requirement | Status | Implementation Evidence & Notes |
|---|---|---|
| Preserve original deterministic symbolic executor (`C0`) | `COMPLETED_CODE_GENERATED` | Untouched `GraphReasoner` / `GraphExecutor` preserved as `C0`. |
| Confidence-weighted symbolic execution (exact Poisson-binomial `count` DP, noisy-OR `exist`, Gödel/product t-norms, referent-marginalized attribute queries) | `COMPLETED_CODE_GENERATED` | `confidence_weighted_executor.py` (`c1_confidence_weighted.yaml`). |
| Ambiguity-preserving probabilistic relation traversal across multi-hop chains | `COMPLETED_CODE_GENERATED` | `probabilistic_traversal.py` (`c2_probabilistic_traversal.yaml`). |
| Pruned multiple graph hypotheses $P(y\mid I,Q)=\sum_G P(y\mid G,Q)P(G\mid I)$ | `COMPLETED_CODE_GENERATED` | `multi_hypothesis.py` (`c3_multiple_graph_hypotheses.yaml`). |
| Occlusion-aware symbolic operations (`filter_occlusion`, `relate_occlusion`, `query_occlusion_severity`, observed vs. inferred provenance tracking) | `COMPLETED_CODE_GENERATED` | `occlusion_operations.py` (`c4_comp_occlusion_ops_only.yaml`). |
| Answer confidence calibration & insufficient-evidence abstention (`abstain_insufficient_evidence`) | `COMPLETED_CODE_GENERATED` | `abstention.py` (`c4_full_symgrap.yaml`, `c4_comp_no_abstention.yaml`). |
| Complete `C0`–`C4` ablation configs, runner, and evaluator | `COMPLETED_CODE_GENERATED` | `configs/experiments/symgrap/c0..c4*.yaml`, `tools/experiments/symgrap/{run,evaluate}_symgrap_ablation_suite.py`, `graphspar3d/symgrap/journal/evaluation.py`. |

### 2.4 Phase 4 — Dual Explainability (`graphspar3d/explain/journal/`)

| Requirement | Status | Implementation Evidence & Notes |
|---|---|---|
| Preserve original counterfactual validation and Graph-CoT (`D0`) | `COMPLETED_CODE_GENERATED` | Baseline `CausalValidator` and `build_graph_cot` preserved untouched. |
| 5 occlusion-specific counterfactual intervention families marking simulated worlds `is_actual_observation: false` | `COMPLETED_CODE_GENERATED` | `counterfactual_occlusion.py` (`d1_occlusion_counterfactual.yaml`). |
| Trace-grounded Uncertainty-Aware Graph-CoT separating directly observed, partially visible, inferred properties, uncertain relations, and alternative worlds | `COMPLETED_CODE_GENERATED` | `uncertainty_graph_cot.py` (`d2_uncertainty_graph_cot.yaml`). |
| 7-metric explanation faithfulness evaluator (evidence precision, recall, sufficiency, comprehensiveness, counterfactual consistency, trace agreement, composite faithfulness) | `COMPLETED_CODE_GENERATED` | `faithfulness_metrics.py`. |
| 4-way VLM explanation comparison locking symbolic answer against VLM override | `COMPLETED_CODE_GENERATED` | `vlm_comparison.py` (`d3_vlm_explanation_comparison.yaml`, `d4_full_explainability.yaml`). Optional local Qwen-VL weights loaded offline when present; deterministic fallback when absent. |
| Complete `D0`–`D4` ablation configs, runner, and evaluator | `COMPLETED_CODE_GENERATED` | `configs/experiments/explainability/d0..d4*.yaml`, `tools/experiments/explainability/{run,evaluate}_explainability_ablation_suite.py`. |

### 2.5 Phase 5 — End-to-End Integration, Baseline Comparison & Documentation

| Requirement | Status | Implementation Evidence & Notes |
|---|---|---|
| Unified single-image pipeline (`JournalGraphSpaR3DPipeline`) | `COMPLETED_CODE_GENERATED` | `graphspar3d/pipeline/journal_end_to_end.py`. |
| End-to-end ablations `E0`–`E4` + leave-one-module-out `E5` (`E5a`–`E5d`) | `COMPLETED_CODE_GENERATED` | `configs/experiments/end_to_end/e0..e5d*.yaml`, `tools/experiments/end_to_end/{run,evaluate}_end_to_end_ablation_suite.py`. |
| Single-image baseline comparison & cross-suite result aggregation infrastructure | `COMPLETED_CODE_GENERATED` | `configs/experiments/end_to_end/baseline_comparisons.yaml`, `tools/experiments/end_to_end/aggregate_journal_results.py`. |
| All 5 experiment READMEs, consolidated top-level `README.md`, `experiments/EXPERIMENT_REGISTRY.md`, and `JOURNAL_EXTENSION_COMPLETION_AUDIT.md` | `COMPLETED_CODE_GENERATED` | All 8 Markdown documents generated with verified CLI flags matching `argparse` definitions. |

---

## 3. Dataset Requirements Audit Matrix (All 10 Specified Dataset Variants)

Every dataset adapter is implemented in `graphspar3d/datasets/`, registered in `registry.py`, configured in `configs/experiments/datasets/<name>.yaml`, and auditable via `tools/experiments/datasets/prepare_and_audit_datasets.py`. Local dataset files must be placed under `data/` prior to future execution (downloads prohibited in this phase).

| Dataset | Loader Class | YAML Configuration | Splits Handled | Honest Supported Annotations / Tasks | Single-Image Modality Enforcement | Audit Status |
|---|---|---|---|---|---|---|
| `CLEVR` | `ClevrDatasetAdapter` (`clevr_adapter.py`) | `configs/experiments/datasets/clevr.yaml` | `train`, `val`, `test` | VQA, programs, 3D scene JSON, visible + analytic z-buffer amodal masks | Only RGB + NL question at inference; GT gated by `allow_ground_truth=True` | `COMPLETED_CODE_GENERATED` |
| `CLEVR-CoGenT` | `ClevrDatasetAdapter` (`variant="cogent"`) | `configs/experiments/datasets/cogent.yaml` | `trainA`, `valA`, `valB`, `testA`, `testB` | Compositional VQA, programs, 3D scene JSON, visible + analytic amodal masks | Only RGB + NL question at inference; GT gated | `COMPLETED_CODE_GENERATED` |
| `CLEVR-SpatialOcc-10K` | `ClevrDatasetAdapter` (`variant="clevr_spatialocc_10k"`) | `configs/experiments/datasets/clevr_spatialocc_10k.yaml` | `val` (19,974 spatial/occlusion QAs) | Spatial/occlusion VQA, programs, 3D scene JSON, visible + analytic amodal masks | Only RGB + NL question at inference; GT gated | `COMPLETED_CODE_GENERATED` |
| `Super-CLEVR-3D` | `SuperClevr3DAdapter` (`super_clevr_3d_adapter.py`) | `configs/experiments/datasets/super_clevr_3d.yaml` | `train`, `val`, `test` | Articulated VQA, **object parts**, **3D poses**, occlusion ratios, visible/amodal masks | Only RGB + NL question at inference; GT gated | `COMPLETED_CODE_GENERATED` |
| `ScanQA` (Single-Frame) | `ScanQASingleFrameAdapter` (`scanqa_single_frame_adapter.py`) | `configs/experiments/datasets/scanqa_single_frame.yaml` | `train`, `val`, `test_w_obj`, `test_wo_obj` | Real 3D VQA + 2D target observability coverage audit (`supports_amodal_masks_gt=False`) | **Answer-free single-RGB-frame selection**; no multi-view/RGB-D/point cloud; tagged `SINGLE_FRAME_SCANQA_PROTOCOL` separate from full-3D ScanQA | `COMPLETED_CODE_GENERATED` |
| `KINS` | `KINSDatasetAdapter` (`real_amodal_adapters.py`) | `configs/experiments/datasets/kins.yaml` | `train`, `val`, `testing` | Real driving visible (`inmodal_seg`) + amodal (`segmentation`) masks (`supports_vqa=False`, `supports_3d_geometry_gt=False`) | Single RGB image only; GT masks gated | `COMPLETED_CODE_GENERATED` |
| `COCOA` | `COCOADatasetAdapter` (`real_amodal_adapters.py`) | `configs/experiments/datasets/cocoa.yaml` | `train`, `val` | Real visible + amodal masks, `occlude_rate`, pairwise depth-layer occlusion edges (`supports_vqa=False`, `supports_3d_geometry_gt=False`) | Single RGB image only; GT masks/orderings gated | `COMPLETED_CODE_GENERATED` |
| `D2SA` | `D2SADatasetAdapter` (`real_amodal_adapters.py`) | `configs/experiments/datasets/d2sa.yaml` | `train`, `val` | Real retail visible + amodal RLE masks (`supports_vqa=False`, `supports_3d_geometry_gt=False`) | Single RGB image only; GT masks gated | `COMPLETED_CODE_GENERATED` |
| `ScanNet` (Geometry) | `ScanNetGeometryEvalAdapter` (`variant="scannet"`) | `configs/experiments/datasets/scannet_geometry_eval.yaml` | `train`, `val` | Single-frame metric depth + intrinsics + 2D instance masks for 3D geometry eval (`supports_vqa=False`, `supports_amodal_masks_gt=False`) | Single RGB frame at inference; depth/intrinsics strictly eval-only (`allow_ground_truth=True`) | `COMPLETED_CODE_GENERATED` |
| `ScanNet++` (Geometry) | `ScanNetGeometryEvalAdapter` (`variant="scannetpp"`) | `configs/experiments/datasets/scannetpp_geometry_eval.yaml` | `train`, `val` | High-precision single-frame metric depth + intrinsics + 2D instance masks (`supports_vqa=False`, `supports_amodal_masks_gt=False`) | Single RGB frame at inference; depth/intrinsics strictly eval-only (`allow_ground_truth=True`) | `COMPLETED_CODE_GENERATED` |

---

## 4. Experiment & Ablation Completeness Matrix

| Suite | Ablation IDs | YAML Configurations (`configs/experiments/...`) | Training / Calibration Script | Inference / Ablation Runner | Evaluation Script | README Guide | Status |
|---|---|---|---|---|---|---|---|
| MuSeP Core | `A0`–`A5` | `musep/a0_baseline.yaml` .. `musep/a5_full_musep.yaml` | `train_amodal_completer.py`, `fit_musep_temperature_scaling.py`, `calibrate_severity_thresholds.py` | `run_musep_ablation_suite.py` | `evaluate_musep_ablation_suite.py` | `experiments/musep/README.md` | `COMPLETED_CODE_GENERATED` |
| MuSeP Amodal Components | `A1_arch_*`, `A1_ratio_*` | `musep/a1_arch_*.yaml` (3), `musep/a1_ratio_*.yaml` (2) | `train_amodal_completer.py` | `run_amodal_component_ablations.py`, `run_musep_a0_a1.py` | `evaluate_musep_a0_a1.py` | `experiments/musep/README.md` | `COMPLETED_CODE_GENERATED` (`CObL`/`EUREKA` runtime: `BLOCKED_EXTERNAL_DEPENDENCY`) |
| MuSeP Geometry & ZeroShape-W | `A2_comp_*`, `A4_comp_*`, `ZS0`–`ZS3` | `musep/a2_comp_*.yaml` (2), `musep/a4_comp_*.yaml` (1), `musep/zs0..zs3*.yaml` (4) | N/A (pretrained VGGT / ZeroShape-W) | `run_musep_geometry_experiment.py`, `run_zeroshape_comparison.py` | `evaluate_musep_geometry.py`, `evaluate_zeroshape_comparison.py` | `experiments/musep/README.md` | `COMPLETED_CODE_GENERATED` (`ZS2`/`ZS3` runtime: `BLOCKED_EXTERNAL_DEPENDENCY`) |
| MuSeP Uncertainty & Severity | `A3_comp_*`, `SEV0`–`SEV2` | `musep/a3_comp_*.yaml` (4), `musep/sev0..sev2*.yaml` (3) | `fit_musep_temperature_scaling.py`, `calibrate_severity_thresholds.py` | `run_musep_uncertainty_experiment.py`, `run_musep_ablation_suite.py` | `evaluate_musep_uncertainty.py`, `evaluate_musep_ablation_suite.py` | `experiments/musep/README.md` | `COMPLETED_CODE_GENERATED` |
| 3DPSG | `B0`–`B5` + `B1_comp`, `B3_comp` | `3dpsg/b0_original_3dpsg.yaml` .. `3dpsg/b5_full_3dpsg.yaml` + 2 component YAMLs | `train_3dpsg_graph_scorer.py` | `run_3dpsg_ablation_suite.py` | `evaluate_3dpsg_ablation_suite.py` | `experiments/3dpsg/README.md` | `COMPLETED_CODE_GENERATED` |
| SymGrap | `C0`–`C4` + 2 component ablations | `symgrap/c0_original_deterministic.yaml` .. `symgrap/c4_full_symgrap.yaml` + 2 component YAMLs | Parameter-free algebraic propagation | `run_symgrap_ablation_suite.py` | `evaluate_symgrap_ablation_suite.py` | `experiments/symgrap/README.md` | `COMPLETED_CODE_GENERATED` |
| Dual Explainability | `D0`–`D4` | `explainability/d0_original_explainability.yaml` .. `explainability/d4_full_explainability.yaml` | Parameter-free counterfactual & trace audit | `run_explainability_ablation_suite.py` | `evaluate_explainability_ablation_suite.py` | `experiments/explainability/README.md` | `COMPLETED_CODE_GENERATED` |
| End-to-End & Leave-One-Out | `E0`–`E4`, `E5a`–`E5d` | `end_to_end/e0..e5d*.yaml` (9) + `baseline_comparisons.yaml` | Upstream Phase 1–2 trainers | `run_end_to_end_ablation_suite.py` | `evaluate_end_to_end_ablation_suite.py`, `aggregate_journal_results.py` | `experiments/end_to_end/README.md` | `COMPLETED_CODE_GENERATED` |

---

## 5. Summary of Remaining Runtime Blockers (Prior to Future Experiment Execution)

Zero code-generation tasks remain (`PARTIALLY_IMPLEMENTED = 0`, `NOT_IMPLEMENTED = 0`). Before running experiments in a future execution phase, the user will need to supply:

1. **Local Benchmark Datasets under `data/`** (downloads prohibited during code generation): `CLEVR_v1.0`, `CLEVR_CoGenT_v1.0`, `CLEVR_SpatialOcc_10K`, `Super_CLEVR_3D`, `ScanQA` + `ScanNet` frames, `KINS`, `COCOA`, `D2SA`, and `ScanNetPP` (plus optional `pycocotools` if compressed COCO RLE strings are used in `KINS`/`COCOA`/`D2SA`).
2. **Baseline & Self-Contained Checkpoints**: Verify local baseline weights (`SAM 2.1`, `VGGT-1B`, `DINOv2-ViT-B/14`, attribute classifiers, optional `Qwen2.5-VL-3B` / `Qwen3-VL`) and run the generated Phase 1–2 training/calibration commands (`train_amodal_completer.py`, `fit_musep_temperature_scaling.py`, `calibrate_severity_thresholds.py`, and optional `train_3dpsg_graph_scorer.py`).
3. **Optional Third-Party External Comparison Repositories/Weights**: Only needed when running external adapter comparisons `A1_arch_cobl` (`external/CObL` + `cobl_best.pth`), `A1_arch_eureka_irais` (`external/EUREKA_IRAIS` + `amodal_best.pth`), or `ZS2`/`ZS3` (`external/ZeroShape` + `zeroshape_w.pt`). All primary GraphSpaR3D journal experiments (`A0`–`A5`, `SEV0`–`SEV2`, `B0`–`B5`, `C0`–`C4`, `D0`–`D4`, `E0`–`E5`) are 100% self-contained in PyTorch without those external repositories.
