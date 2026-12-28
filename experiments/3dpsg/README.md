# 3DPSG Journal Extension — Experimental Suite & Execution Guide

> **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`  
> All 3DPSG journal-extension modules, configurations (`B0`–`B5` + component ablations), training scripts, and evaluators are prepared for future execution. Zero scripts or experiments have been executed.

---

## 1. Research Objective

Phase 2 extends **3DPSG (3D Probabilistic Scene Graph)** to construct calibrated, cycle-consistent, occlusion-aware 3D scene graphs from single-RGB-image MuSeP perception outputs while preserving `Stage05SceneGraph` (`B0`) untouched.

## 2. Architecture

Implemented under `graphspar3d/psg3d/journal/`:
- **Probabilistic Object Association (`probabilistic_association.py`):** Evaluates candidate node pairs across 8 cues (visible IoU, amodal IoU, semantic attribute similarity, extent-normalized 3D centroid affinity, 3D extent compatibility, depth consistency, object-existence prior, and an explicit **occluder–occludee merge veto** so an occluder is never merged with its occludee solely due to amodal overlap).
- **Explicit Directed Occlusion Edges (`occlusion_edges.py`):** Emits `OcclusionEdgeRecord` entries in `scene_graph_journal_v1_1.json["occlusion_edges"]` strictly separated from `spatial_edges` (`left_of`, `right_of`, `front_of`, `behind`), tracking observed boundary contact, inferred amodal overlap, 3D line-of-sight geometry, and multi-occluder ambiguity groups.
- **Evidence-Driven Adaptive Graph Refinement (`adaptive_refinement.py`):** Propagates 3D bootstrap uncertainties into soft spatial relation distributions, breaks directed 2-cycles and 3-cycles by removing weakest-confidence links, and enforces bounded ($1.5\sigma_z$) occlusion–depth consistency without inventing unsupported nodes or relations.
- **Conservative Missing-Object Hypotheses (`missing_object_hypotheses.py`):** Separates `directly_observed` and `partially_observed` verified nodes from `plausible_unconfirmed` hypotheses stored exclusively in `unconfirmed_hypotheses`.
- **Probabilistic Graph Loss (`losses.py`):** Defines $\mathcal{L}_{\text{graph}} = \lambda_1\mathcal{L}_{\text{node}} + \lambda_2\mathcal{L}_{\text{relation}} + \lambda_3\mathcal{L}_{\text{occlusion}} + \lambda_4\mathcal{L}_{\text{consistency}}$ optimizing `ProbabilisticSceneGraphScorer`.

## 3. Branch and Worktree Details

| Branch | Dedicated Worktree | Focus |
|---|---|---|
| `experiment/3dpsg/probabilistic-association` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\3dpsg-probabilistic-association` | Multi-cue probabilistic association (`B1`) |
| `experiment/3dpsg/occlusion-edges` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\3dpsg-occlusion-edges` | Explicit directed occlusion edges (`B2`) |
| `experiment/3dpsg/adaptive-refinement` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\3dpsg-adaptive-refinement` | Adaptive graph refinement (`B3`) |
| `experiment/3dpsg/missing-object-recovery` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\3dpsg-missing-object-recovery` | Conservative missing-object hypotheses (`B4`) |
| `feature/journal` | `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\feature-journal` | Consolidated `B0`–`B5` suite |

## 4. Files Created

- `graphspar3d/psg3d/journal/schema.py`
- `graphspar3d/psg3d/journal/probabilistic_association.py`
- `graphspar3d/psg3d/journal/occlusion_edges.py`
- `graphspar3d/psg3d/journal/adaptive_refinement.py`
- `graphspar3d/psg3d/journal/missing_object_hypotheses.py`
- `graphspar3d/psg3d/journal/losses.py`
- `graphspar3d/psg3d/journal/stage05_journal_scene_graph.py`
- `graphspar3d/psg3d/journal/evaluation.py`
- `graphspar3d/psg3d/journal/__init__.py`
- `configs/experiments/3dpsg/{b0_original_3dpsg,b1_probabilistic_association,b2_explicit_occlusion_edges,b3_adaptive_refinement,b4_missing_object_hypotheses,b5_full_3dpsg,b1_comp_no_occluder_veto,b3_comp_no_cycle_breaking}.yaml`
- `tools/experiments/3dpsg/{train_3dpsg_graph_scorer,run_3dpsg_ablation_suite,evaluate_3dpsg_ablation_suite}.py`

## 5. Existing Modules Reused

- `Stage05SceneGraph` (`graphspar3d/psg3d/uncertainty/pipeline/stage05_scene_graph.py`)
- `SceneGraphBuilder` (`graphspar3d/psg3d/graph/scene_graph_builder.py`)
- `GraphReasoner` (`graphspar3d/symgrap/graph_reasoner.py`) for downstream QA evaluation
- `umeyama_alignment` (`graphspar3d/utils/umeyama_alignment.py`) for evaluation-only 3D camera alignment

## 6. Dependencies and Versions

Uses only the repository's verified pinned dependencies (`python=3.10`, `torch==2.5.1`, `numpy==1.26.4`, `scipy==1.15.3`, `opencv-python==4.11.0.86`, `networkx==3.4.2`, `pillow==12.3.0`, `PyYAML==6.0.3`, `psutil==7.2.2`). Zero new third-party packages are required.

## 7. External Repositories and Checkpoint Requirements

- Consumes Stage 01–04 MuSeP outputs produced using the baseline SAM 2.1, VGGT-1B, and DINOv2 checkpoints (+ `checkpoints/experiments/musep/amodal_completer_best.pth` when paired with `A5` MuSeP).
- Optional trained 3DPSG scorer checkpoint: `checkpoints/experiments/3dpsg/graph_scorer_best.pt`.

## 8. Dataset Preparation

Supports all 3D/occlusion scene datasets through `graphspar3d.datasets`:
- `clevr`, `cogent`, `clevr_spatialocc_10k`, `super_clevr_3d` (full 3D + occlusion + downstream QA evaluation)
- `scanqa_single_frame` (single-RGB-frame VQA + 2D instance observability audit)
- `cocoa`, `kins` (real-world directed occlusion-edge and node detection evaluation; `no_qa=True`)
- `scannet_geometry_eval`, `scannetpp_geometry_eval` (real-world metric 3D spatial relation evaluation; `no_qa=True`)

## 9. Dataset Directory Structure

Follows `<worktree>/data/{CLEVR_v1.0, CLEVR_CoGenT_v1.0, Super_CLEVR_3D, ScanQA, COCOA, KINS, ScanNet, ScanNetPP}/` (see `experiments/musep/README.md` Section 8).

## 10. Configuration Descriptions

- `b0_original_3dpsg.yaml`: Untouched baseline `Stage05SceneGraph`.
- `b1_probabilistic_association.yaml`: Multi-cue association + occluder merge veto.
- `b2_explicit_occlusion_edges.yaml`: Separate directed `occlusion_edges` with multi-occluder ambiguity tracking.
- `b3_adaptive_refinement.yaml`: Soft spatial edge distributions + cycle breaking + bounded occlusion–depth refinement.
- `b4_missing_object_hypotheses.yaml`: Observation tiers + conservative `unconfirmed_hypotheses`.
- `b5_full_3dpsg.yaml`: Complete proposed 3DPSG (`B1 + B2 + B3 + B4`).
- `b1_comp_no_occluder_veto.yaml` & `b3_comp_no_cycle_breaking.yaml`: Component-level ablations.

## 11. Training Commands

```powershell
python tools/experiments/3dpsg/train_3dpsg_graph_scorer.py `
  --config configs/experiments/3dpsg/b5_full_3dpsg.yaml `
  --musep_train_dir outputs/experiments/musep/a5_train `
  --dataset clevr `
  --train_split train `
  --val_split val `
  --epochs 20 `
  --lr 1e-3 `
  --seed 42 `
  --output_checkpoint checkpoints/experiments/3dpsg/graph_scorer_best.pt
```

## 12. Inference Commands

```powershell
python tools/experiments/3dpsg/run_3dpsg_ablation_suite.py `
  --config configs/experiments/3dpsg/b5_full_3dpsg.yaml `
  --musep_runs_dir outputs/experiments/musep/suite_spatialocc/A5 `
  --output_root outputs/experiments/3dpsg/single_b5 `
  --seed 42
```

## 13. Ablation Commands

```powershell
python tools/experiments/3dpsg/run_3dpsg_ablation_suite.py `
  --suite B0 B1 B2 B3 B4 B5 B1_comp_no_occluder_veto B3_comp_no_cycle_breaking `
  --musep_runs_dir outputs/experiments/musep/suite_spatialocc/A5 `
  --output_root outputs/experiments/3dpsg/suite_spatialocc `
  --seed 42
```

## 14. Evaluation Commands

```powershell
python tools/experiments/3dpsg/evaluate_3dpsg_ablation_suite.py `
  --runs `
    B0=outputs/experiments/3dpsg/suite_spatialocc/B0 `
    B1=outputs/experiments/3dpsg/suite_spatialocc/B1 `
    B2=outputs/experiments/3dpsg/suite_spatialocc/B2 `
    B3=outputs/experiments/3dpsg/suite_spatialocc/B3 `
    B4=outputs/experiments/3dpsg/suite_spatialocc/B4 `
    B5=outputs/experiments/3dpsg/suite_spatialocc/B5 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --output_json outputs/experiments/3dpsg/reports/b0_b5_eval.json
```

## 15. Expected Outputs

Each scene folder `<output_root>/<ablation_id>/<image_id>/` writes:
- `05_scene_graph/scene_graph.json` (v1.0 backward-compatible graph)
- `05_scene_graph/scene_graph_journal_v1_1.json` (v1.1 graph with separated `spatial_edges`, `occlusion_edges`, `node_observation_tiers`, `unconfirmed_hypotheses`, `association_report`, and `refinement_report`)
- `psg3d_run_manifest.json`

## 16. Metrics

- Node precision, recall, F1, duplicate rate, and missing-object rate.
- Spatial relation accuracy (`left_of`, `right_of`, `front_of`, `behind`).
- Directed occlusion-edge precision, recall, and F1.
- Graph structural consistency rate (antisymmetry & 3-cycle transitivity).
- Relation confidence calibration (`ECE`, `Brier score`).
- Downstream QA accuracy, runtime, and peak memory.

## 17. Reproducibility Instructions

Controlled via `set_seed(--seed)` (default `42`) with deterministic Hungarian matching and cycle-breaking tie-breakers.

## 18. GPU and Memory Considerations

Stage 05 operates on pre-extracted Stage 01–04 JSON/PNG artifacts and requires $< 2\text{ GB}$ RAM/VRAM ($< 50\text{ ms}$ per scene on CPU/GPU).

## 19. Known Limitations

- Conservative `unconfirmed_hypotheses` intentionally cannot recover attributes (`color`, `material`) of 100% occluded objects invisible in a single RGB frame; they flag potential hidden existence with high uncertainty rather than guessing attributes.

## 20. Unresolved Dependencies

- Requires Stage 01–04 MuSeP outputs to be generated first when executed standalone. All experiments remain `CODE_GENERATED_NOT_EXECUTED`.
