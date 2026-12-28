# End-to-End GraphSpaR3D Journal Extension — Experimental Suite & Execution Guide

> **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`  
> Complete end-to-end single-image pipeline (`MuSeP -> 3DPSG -> SymGrap -> Dual Explainability`) and `E0`–`E5` system ablations consolidated on `feature/journal`. Zero scripts have been executed.

---

## 1. Research Objective

Evaluate the cumulative and leave-one-module-out impact of all four journal-extension phases (`MuSeP`, `3DPSG`, `SymGrap`, `Dual Explainability`) under the strict **single-RGB-image VQA protocol**:

$$\text{Input: } (I_{\text{RGB}}, Q) \longrightarrow \text{Output: } (\hat{y}, \mathcal{T}_{\text{trace}}, \hat{c}, \mathcal{E}_{\text{explanation}})$$

## 2. Architecture

`JournalGraphSpaR3DPipeline` (`graphspar3d/pipeline/journal_end_to_end.py`) orchestrates:
1. **MuSeP (`A0` or `A5`):** SAM 2.1 + DINOv2 + VGGT-1B + optional amodal completion, boundary-desmeared/amodal 3D lifting, 6-channel decoupled uncertainty, and multi-cue occlusion severity.
2. **3DPSG (`B0` or `B5`):** Probabilistic association with occluder veto, separate directed `occlusion_edges`, cycle-breaking adaptive refinement, and conservative `unconfirmed_hypotheses`.
3. **SymGrap (`C0` or `C4`):** Confidence-weighted symbolic execution, probabilistic traversal, pruned multi-hypothesis marginalization, occlusion-aware operators, and calibrated abstention.
4. **Dual Explainability (`D0` or `D4`):** Occlusion-specific counterfactual interventions, Uncertainty-Aware Graph-CoT, 7-metric faithfulness verification, and locked-answer VLM comparison.

## 3. Branch and Worktree Details

- Consolidated branch: `feature/journal`
- Worktree: `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\feature-journal`

## 4. Files Created

- `graphspar3d/pipeline/journal_end_to_end.py`
- `configs/experiments/end_to_end/e0_original_graphspar3d.yaml`
- `configs/experiments/end_to_end/e1_improved_musep_only.yaml`
- `configs/experiments/end_to_end/e2_improved_musep_and_3dpsg.yaml`
- `configs/experiments/end_to_end/e3_musep_3dpsg_symgrap.yaml`
- `configs/experiments/end_to_end/e4_full_journal_system.yaml`
- `configs/experiments/end_to_end/e5a_leave_out_musep.yaml`
- `configs/experiments/end_to_end/e5b_leave_out_3dpsg.yaml`
- `configs/experiments/end_to_end/e5c_leave_out_symgrap.yaml`
- `configs/experiments/end_to_end/e5d_leave_out_explainability.yaml`
- `configs/experiments/end_to_end/baseline_comparisons.yaml`
- `configs/experiments/datasets/{clevr,cogent,clevr_spatialocc_10k,super_clevr_3d,scanqa_single_frame,kins,cocoa,d2sa,scannet_geometry_eval,scannetpp_geometry_eval}.yaml`
- `tools/experiments/datasets/prepare_and_audit_datasets.py`
- `tools/experiments/end_to_end/{run_end_to_end_ablation_suite,evaluate_end_to_end_ablation_suite,aggregate_journal_results}.py`

## 5. Existing Modules Reused

Reuses untouched baseline `Stage01Masks`, `Stage02Attributes`, `Stage03VGGT`, `Stage04MaskProjection`, `Stage05SceneGraph`, `GraphReasoner`, `CausalValidator`, `OutputManager`, `MemoryTracker`, and `RuntimeProfiler`.

## 6. Dependencies and Versions

Uses the exact pinned environment in `requirements.txt` (`python=3.10`, `torch==2.5.1`, `torchvision==0.20.1`, `transformers==4.57.6`, `numpy==1.26.4`, `scipy==1.15.3`, `opencv-python==4.11.0.86`, `networkx==3.4.2`, `matplotlib==3.10.9`, `PyYAML==6.0.3`).

## 7. External Repositories and Checkpoint Requirements

- Baseline weights: `checkpoints/sam2/sam2.1_hiera_small.pt`, `checkpoints/vggt/**/model.safetensors`, `checkpoints/dinov2_vitb14/`, `checkpoints/{shape,color,material}_classifier_best.pth`.
- Journal self-contained weights (trained via Phase 1–2 scripts):
  - `checkpoints/experiments/musep/amodal_completer_best.pth`
  - `checkpoints/calibration/musep_temperatures.json`
  - `checkpoints/severity/calibrated_severity_thresholds.json`
- Optional Qwen-VL weights (only when `enable_qwen_refinement: true`): `checkpoints/qwen/Qwen2.5-VL-3B`.

## 8. Dataset Preparation

End-to-end VQA evaluation supports:
- `clevr_spatialocc_10k` (primary spatial & occlusion benchmark)
- `clevr` and `cogent`
- `super_clevr_3d` (parts, 3D poses, occlusion)
- `scanqa_single_frame` (strictly single-RGB-frame protocol, reported separately from full-3D ScanQA)

Audit dataset splits and export the answer-free single-RGB-frame ScanQA keyframe manifest before running experiments:

```powershell
python tools/experiments/datasets/prepare_and_audit_datasets.py `
  --dataset_config configs/experiments/datasets/scanqa_single_frame.yaml `
  --export_scanqa_keyframe_manifest outputs/experiments/datasets/scanqa_manifests `
  --output_json outputs/experiments/datasets/scanqa_audit.json
```

## 9. Dataset Directory Structure

Standard `<worktree>/data/{CLEVR_v1.0, CLEVR_CoGenT_v1.0, Super_CLEVR_3D, ScanQA}/` layout.

## 10. Configuration Descriptions

| ID | Config(s) | Module Matrix (`MuSeP`, `3DPSG`, `SymGrap`, `Explain`) |
|---|---|---|
| `E0` | `e0_original_graphspar3d.yaml` | `(A0, B0, C0, D0)` — Original GraphSpaR3D baseline |
| `E1` | `e1_improved_musep_only.yaml` | `(A5, B0, C0, D0)` — Improved MuSeP only |
| `E2` | `e2_improved_musep_and_3dpsg.yaml` | `(A5, B5, C0, D0)` — Improved MuSeP + 3DPSG |
| `E3` | `e3_musep_3dpsg_symgrap.yaml` | `(A5, B5, C4, D0)` — Improved MuSeP + 3DPSG + SymGrap |
| `E4` | `e4_full_journal_system.yaml` | `(A5, B5, C4, D4)` — Full proposed journal system |
| `E5` | `e5{a,b,c,d}_leave_out_*.yaml` | Leave-one-module-out studies: `(A0,B5,C4,D4)`, `(A5,B0,C4,D4)`, `(A5,B5,C0,D4)`, `(A5,B5,C4,D0)` |

## 11. Training Commands

Train upstream self-contained heads first (see `experiments/musep/README.md` Section 10 and `experiments/3dpsg/README.md` Section 11) before running `E1`–`E5`.

## 12. Single-Image End-to-End Inference Command

```powershell
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\feature-journal
python tools/experiments/end_to_end/run_end_to_end_ablation_suite.py `
  --config configs/experiments/end_to_end/e4_full_journal_system.yaml `
  --image examples/images/CLEVR_val_000000.png `
  --question "What color is the object partially occluded behind the red cube?" `
  --output_root outputs/experiments/end_to_end/demo_e4 `
  --device cuda `
  --seed 42
```

## 13. Full E0–E5 Ablation Commands

```powershell
python tools/experiments/end_to_end/run_end_to_end_ablation_suite.py `
  --suite E0 E1 E2 E3 E4 E5 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --program_mode benchmark_program `
  --output_root outputs/experiments/end_to_end/spatialocc_e0_e5 `
  --device cuda `
  --seed 42
```

## 14. Evaluation Commands

```powershell
python tools/experiments/end_to_end/evaluate_end_to_end_ablation_suite.py `
  --runs `
    E0=outputs/experiments/end_to_end/spatialocc_e0_e5/E0 `
    E1=outputs/experiments/end_to_end/spatialocc_e0_e5/E1 `
    E2=outputs/experiments/end_to_end/spatialocc_e0_e5/E2 `
    E3=outputs/experiments/end_to_end/spatialocc_e0_e5/E3 `
    E4=outputs/experiments/end_to_end/spatialocc_e0_e5/E4 `
    E5a=outputs/experiments/end_to_end/spatialocc_e0_e5/E5a_no_musep_ext `
    E5b=outputs/experiments/end_to_end/spatialocc_e0_e5/E5b_no_3dpsg_ext `
    E5c=outputs/experiments/end_to_end/spatialocc_e0_e5/E5c_no_symgrap_ext `
    E5d=outputs/experiments/end_to_end/spatialocc_e0_e5/E5d_no_explain_ext `
  --dataset clevr_spatialocc_10k `
  --split val `
  --output_json outputs/experiments/end_to_end/reports/e0_e5_eval.json

# Aggregate cross-module & baseline comparison tables (strictly separating single-frame vs. full-3D ScanQA)
python tools/experiments/end_to_end/aggregate_journal_results.py `
  --musep_report outputs/experiments/musep/reports/a0_a5_spatialocc_eval.json `
  --psg3d_report outputs/experiments/3dpsg/reports/b0_b5_eval.json `
  --symgrap_report outputs/experiments/symgrap/reports/c0_c4_eval.json `
  --explainability_report outputs/experiments/explainability/reports/d0_d4_eval.json `
  --e2e_report outputs/experiments/end_to_end/reports/e0_e5_eval.json `
  --output_dir outputs/experiments/end_to_end/reports/consolidated
```

## 15. Expected Outputs

- `<output_root>/<ablation_id>/scenes/<image_id>/` (cached per-image Stage 01–05 MuSeP + 3DPSG artifacts)
- `<output_root>/<ablation_id>/questions/<question_id>/end_to_end_result.json`
- `<output_root>/<ablation_id>/e2e_predictions.json`

## 16. Metrics

- Overall, Spatial, Occlusion, and Multi-hop VQA accuracy.
- Calibration (`ECE`, `Brier score`, `NLL`, `AURC`) and abstention selective accuracy / coverage.
- 7-metric explanation faithfulness (`evidence_precision`, `evidence_recall`, `sufficiency`, `comprehensiveness`, `counterfactual_consistency`, `symbolic_trace_agreement`, `composite_faithfulness_score`).
- Total runtime and per-scene peak VRAM.

## 17. Reproducibility Instructions

All stages share `--seed` (default `42`), offline checkpoint verification, and cached per-image scene representations so multiple questions on the same image evaluate against the exact same 3D scene graph.

## 18. GPU and Memory Considerations

Sequential model residency keeps peak GPU VRAM bounded to the largest single perception model (VGGT-1B `float16`, $\approx 8\text{–}10\text{ GB}$ VRAM; $\ge 12\text{ GB}$ GPU recommended).

## 19. Known Limitations

- Single-frame ScanQA results reflect 2D keyframe observability and are tagged `comparable_to_full_3d_scanqa_benchmark: false`.

## 20. Unresolved Dependencies

- Requires `amodal_completer_best.pth`, `musep_temperatures.json`, and `calibrated_severity_thresholds.json` to be produced by Phase 1 training/calibration commands prior to running `E1`–`E5`. Status: `CODE_GENERATED_NOT_EXECUTED`.
