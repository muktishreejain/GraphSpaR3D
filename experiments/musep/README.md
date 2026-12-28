# MuSeP Journal Extension — Experimental Suite & Execution Guide

> **Execution Status:** `CODE_GENERATED_NOT_EXECUTED`  
> All modules, dataset adapters, configurations, training scripts, ablation runners, and evaluators documented below have been generated in isolated Git worktrees without modifying the original GraphSpaR3D baseline or executing project scripts.

---

## 1. Research Objective

Phase 1 of the **GraphSpaR3D** journal extension extends **MuSeP (Multi-stage Scene Perception)** to handle partial visibility, inter-object occlusion, and monocular 3D ambiguity while strictly preserving the **single-RGB-image inference constraint** (`one RGB image + one natural-language question`).

The research hypothesis is that explicitly separating **observed visible evidence** from **inferred hidden/amodal regions**, decoupling object-level perception uncertainties across six distinct sources, and estimating calibrated occlusion severity will reduce centroid/extent bias and downstream spatial relation errors under occlusion without breaking backward compatibility with 3DPSG, SymGrap, or Dual Explainability.

Non-negotiable protocol invariants enforced in code:
- **Single-image inference only:** Inference pipelines never accept multiple RGB views, RGB-D frames, point-cloud scans, ground-truth masks, ground-truth depth, or scene JSON annotations.
- **Ground-truth authorization guard:** Every training/evaluation loader that reads annotations requires `allow_ground_truth=True` via `require_ground_truth_authorization(...)` and raises `PermissionError` if called from an inference code path.
- **Observed vs. inferred separation:** Inferred amodal pixels (`amodal & ~visible`) and inferred hidden 3D points carry `evidence_source = "inferred_*"` tags and are never stored as observed image or VGGT surface evidence.

---

## 2. Architecture and Module Descriptions

All experimental code resides under the canonical `graphspar3d/` package alongside the untouched baseline stages (`Stage01Masks`, `Stage02Attributes`, `Stage03VGGT`, `Stage04MaskProjection`):

1. **Unified Single-Image Dataset Adapters (`graphspar3d/datasets/`)**
   - Standardized `BenchmarkDatasetAdapter` yielding `SingleImageVQASample` (`image_id`, `image_path`, `question_id`, `question`) for inference and `ImageAmodalGroundTruth` / `GroundTruthEvalRecord` strictly for authorized supervision or evaluation.
   - Supports **CLEVR v1.0**, **CLEVR-CoGenT v1.0**, **CLEVR-SpatialOcc-10K**, **Super-CLEVR-3D**, **ScanQA (single-RGB-frame protocol)**, real-world amodal benchmarks (**KINS**, **COCOA**, **D2SA**; perception/occlusion-only with `supports_vqa=False`), and **ScanNet / ScanNet++** single-frame 3D geometry evaluation (`scannet_geometry_eval`, `scannetpp_geometry_eval`).
2. **Component A — Amodal Segmentation (`graphspar3d/musep/amodal/`)**
   - Wraps untouched SAM 2.1 visible discovery (`Stage01Masks`) via `Stage01AmodalMasks`.
   - Computes visible mask, predicted amodal mask, inferred occluded mask, areas, segmentation confidence, amodal confidence, and occlusion ratio $O_i = 1 - A_i^{\text{visible}} / A_i^{\text{amodal}}$ with explicit status handling (`valid`, `visible_only_baseline`, `missing_prediction`, `invalid_visible_mask`, `invalid_amodal_mask`, `degenerate_area`).
   - Provides three independently selectable backends:
     - `self_contained`: Trainable PyTorch `AmodalCompletionNet` using frozen DINOv2 ViT-B/14 ROI tokens + spatial visible/occluder-context stem + multi-head self-attention + IoU quality head (`Dinov2Sam2AmodalBackend`).
     - `cobl`: External adapter (`CObLAmodalAdapter`) with Hungarian visible-region IoU matching.
     - `eureka_irais`: External visible-mask-prompted adapter (`EurekaIraisAmodalAdapter`).
   - Tracks object IDs across background, phantom, and deduplication filters via `ObjectIdentityLineage` and two-phase file renumbering (`remap_amodal_artifacts_on_renumber`).
3. **Component B — Occlusion-Aware Monocular Geometry & ZeroShape-W Comparison (`graphspar3d/musep/geometry/`, `graphspar3d/musep/zeroshape/`)**
   - Retains VGGT-1B (`Stage03VGGT`) as the monocular point-map backbone and `Stage04MaskProjection` as the untouched baseline.
   - `Stage04OcclusionAwareGeometry` strips front-occluder depth-cliff ray-smearing on visible boundaries, applies quantile + MAD intra-mask depth filtering, extracts observed point clouds (`observed_points/<id>_observed.npz`), and infers hidden 3D geometry on `amodal & ~visible` via `AmodalDepthCompletionAdapter` (`inferred_points/<id>_inferred.npz`) with front-occluder depth-clearance enforcement.
   - `ZeroShapeWAdapter` & `Stage04ZeroShapeComparator` (`ZS0`–`ZS3`) register external ZeroShape-W canonical 3D reconstructions onto observed VGGT front-surface points via inference-safe observed-span + front-surface ICP alignment (never using ground-truth Umeyama alignment at inference).
4. **Component C — Decoupled Multi-Source Uncertainty & Calibration (`graphspar3d/musep/uncertainty/`)**
   - Represents **six independent uncertainty channels** without collapsing them into one scalar:
     1. `segmentation_uncertainty`
     2. `amodal_completion_uncertainty`
     3. `depth_uncertainty`
     4. `geometric_uncertainty` (spatial 3D bootstrap std over observed inliers + hidden-volume fraction)
     5. `object_existence_uncertainty`
     6. `attribute_uncertainty` (separate `shape`, `color`, `material`, `size` distributions)
   - Supports per-source post-hoc `TemperatureScaler`, stochastic `MCDropoutEstimator` (BALD mutual information), and `DeepEnsembleAggregator` (Jensen-Shannon divergence).
5. **Component D — Occlusion Severity Estimation (`graphspar3d/musep/severity/`)**
   - Classifies objects into `no_occlusion`, `mild_occlusion`, `moderate_occlusion`, or `severe_occlusion` (plus `unknown` when unobservable) with configurable thresholds (`OcclusionSeverityThresholds`), empirical training-quantile calibration, and `MultiCueCalibratedSeverityEstimator` / trainable CORAL `OrdinalSeverityHead`.
6. **Component E — Integrated MuSeP v1.1 Output (`graphspar3d/musep/integrated/`)**
   - `MuSePOutputIntegrator` assembles all four components into `04_object_registry/musep_integrated_v1_1.json` while keeping v1.0 `01_masks/masks.json`, `02_attributes/attributes.json`, `03_geometry/objects_3d.json`, and `04_object_registry/object_registry.json` 100% intact for downstream 3DPSG consumption.

---

## 3. Branch and Worktree Locations

- **Parent repository (`main` baseline — untouched):** `C:\Users\jyash\GraphSpaR3D`
- **Baseline inspection worktree (untouched):** `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\graphspar3d_journal_extension`
- **Reserved integration branch (unmerged at baseline HEAD `c64b91b`):** `feature/journal`

| Worktree Directory | Git Branch | Primary Scope |
|---|---|---|
| `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-amodal` | `experiment/musep/amodal-segmentation` | Component A (Amodal segmentation, self-contained net, CObL/EUREKA adapters, `A0`/`A1` & component ablations) |
| `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-occlusion-geometry` | `experiment/musep/occlusion-geometry` | Component B (Boundary desmearing, depth consistency, amodal depth completion, `A0`/`A2`/`A4` & geometry ablations) |
| `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-zeroshape-comparison` | `experiment/musep/zeroshape-comparison` | Component B external comparison (`ZeroShapeWAdapter`, `ZS0`–`ZS3` VGGT vs. ZeroShape-W comparator) |
| `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-uncertainty-estimation` | `experiment/musep/uncertainty-estimation` | Component C (6-channel decoupled uncertainty, Temperature Scaling, MC Dropout, Ensembles, `A0`/`A3` & ablations) |
| `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-occlusion-severity` | `experiment/musep/occlusion-severity` | Component D (Occlusion severity `SEV0`–`SEV2`), Component E (Integrated v1.1 output), and unified `A0`–`A5` suite |

---

## 4. Files Created and Their Purposes

Zero baseline files were modified in any worktree. All generated files are additive:

### Core Dataset Adapters (`graphspar3d/datasets/` — present in all worktrees)
- `graphspar3d/datasets/base.py`: Single-image VQA sample contract, `DatasetCapabilities`, GT authorization guard, split-disjointness verifier, pure-NumPy COCO RLE & polygon decoder.
- `graphspar3d/datasets/clevr_adapter.py`: Loader for `clevr`, `cogent`, and `clevr_spatialocc_10k`.
- `graphspar3d/datasets/super_clevr_3d_adapter.py`: Loader for `super_clevr_3d` (parts, 3D poses, occlusion).
- `graphspar3d/datasets/scanqa_single_frame_adapter.py`: GT-free single-RGB-frame selector and post-hoc observability coverage auditor for ScanQA.
- `graphspar3d/datasets/real_amodal_adapters.py`: Real-world visible/amodal adapters for `KINS`, `COCOA`, and `D2SA` (`supports_vqa=False`, `supports_3d_geometry_gt=False`).
- `graphspar3d/datasets/scannet_geometry_adapter.py`: Single-RGB-frame metric 3D geometry supervision/evaluation adapter for `ScanNet` and `ScanNet++` (`supports_vqa=False`, `supports_3d_geometry_gt=True`).
- `graphspar3d/datasets/registry.py` & `__init__.py`: Factory `build_dataset_adapter(...)`.

### MuSeP Component Packages (`graphspar3d/musep/`)
- `amodal/schema.py`: Versioned `1.1-journal` visible/amodal/occluded mask records and $O_i$ computation.
- `amodal/severity_interface.py`: `OcclusionSeverityEstimator` ABC and configurable `OcclusionSeverityThresholds`.
- `amodal/base.py`: `AmodalCompletionBackend` ABC and declarative `ExternalModelSpec` definitions.
- `amodal/self_contained.py`: Trainable `AmodalCompletionNet` and `Dinov2Sam2AmodalBackend`.
- `amodal/clevr_amodal_supervision.py`: Supervision-only camera-calibrated 3D primitive z-buffer rasterizer for CLEVR training splits.
- `amodal/cobl_adapter.py`: Configurable external adapter for CObL.
- `amodal/eureka_irais_adapter.py`: Configurable external adapter for EUREKA / IRAIS.
- `amodal/identity_tracker.py`: Object lineage tracking and two-phase file rename across post-perception filters.
- `amodal/stage01_amodal.py`: Parallel `Stage01AmodalMasks` wrapper over `Stage01Masks`.
- `geometry/schema.py`: `ObservedGeometryRecord`, `InferredGeometryRecord`, and `OcclusionAwareObject3D`.
- `geometry/depth_consistency.py`: Front-occluder depth-cliff boundary desmearing and quantile/MAD inlier extraction.
- `geometry/amodal_depth_adapter.py`: Harmonic/planar Jacobian hidden 3D point lifting with occluder clearance.
- `geometry/partial_completion.py`: Observed bounds + uncertainty-weighted hidden geometry completion.
- `geometry/stage04_occlusion_geometry.py`: Parallel `Stage04OcclusionAwareGeometry` + artifact renumber remapper.
- `geometry/metrics.py`: Post-hoc evaluation-only Umeyama 3D centroid/depth/extent/Chamfer metrics.
- `zeroshape/zeroshape_adapter.py`: Single-image `ZeroShapeWAdapter` with observed-VGGT surface ICP registration (`musep-zeroshape-comparison`).
- `zeroshape/comparison_runner.py`: `Stage04ZeroShapeComparator` supporting `ZS0`–`ZS3` (`musep-zeroshape-comparison`).
- `uncertainty/schema.py`: Six decoupled uncertainty dataclasses (`musep-uncertainty-estimation`, `musep-occlusion-severity`).
- `uncertainty/calibration_methods.py`: `TemperatureScaler`, `MCDropoutEstimator`, `DeepEnsembleAggregator`.
- `uncertainty/estimators.py`: `MuSePUncertaintyEngine` writing `04_object_registry/musep_uncertainty.json`.
- `uncertainty/evaluation_plots.py`: `ECE`, `MCE`, `Brier`, `NLL`, `AURC`, reliability diagram PNGs, and accuracy-at-threshold PNGs.
- `severity/estimators.py`: `VisibleFillProxySeverityEstimator`, `MultiCueCalibratedSeverityEstimator`, trainable `OrdinalSeverityHead`, empirical threshold calibrator, and `MuSePSeverityEngine` (`musep-occlusion-severity`).
- `severity/evaluation.py`: 4-class accuracy, adjacent accuracy, macro-F1, quadratic-weighted Cohen's $\kappa$, confusion matrix (`musep-occlusion-severity`).
- `integrated/schema.py` & `integrated/integrator.py`: `MuSePOutputIntegrator` writing `04_object_registry/musep_integrated_v1_1.json` (`musep-occlusion-severity`).

### Configurations (`configs/experiments/musep/`) & CLI Scripts (`tools/experiments/musep/`)
- Detailed per worktree in Sections 9–14 below.

---

## 5. Dependencies and Exact Versions

### Verified Baseline Dependencies (Pinned in `requirements.txt` / `environment.yml`)
 All self-contained MuSeP modules (`amodal`, `geometry`, `uncertainty`, `severity`, `integrated`, and `datasets`) require **only** the repository's existing pinned environment (`python=3.10`, CUDA 12.1):

| Package | Exact Pinned Version | Role in MuSeP Suite |
|---|---|---|
| `torch` | `2.5.1` (`cu121`) | `AmodalCompletionNet`, `OrdinalSeverityHead`, MC Dropout, SAM 2.1, DINOv2, VGGT |
| `torchvision` | `0.20.1` (`cu121`) | Image tensor transforms |
| `numpy` | `1.26.4` | Mask algebra, RLE decoding, point-cloud processing, bootstrap covariance |
| `scipy` | `1.15.3` | Hungarian matching (`linear_sum_assignment`), temperature NLL optimization (`minimize_scalar`) |
| `opencv-python` | `4.11.0.86` | Morphology, boundary rings, connected components, convex-hull concavity |
| `pillow` | `12.3.0` | RGB image and 8-bit PNG mask I/O |
| `transformers` | `4.57.6` | Local offline `Dinov2Model` & `AutoImageProcessor` loading |
| `safetensors` | `0.7.0` | Local VGGT-1B weight loading |
| `huggingface-hub` | `0.36.2` | Offline cache resolution |
| `accelerate` | `1.13.0` | Model device placement |
| `einops` | `0.8.2` | Tensor reshaping |
| `timm` | `1.0.27` | Vision backbone utilities |
| `hydra-core` | `1.3.2` | SAM 2.1 config loading |
| `iopath` | `0.1.10` | SAM 2.1 file I/O |
| `matplotlib` | `3.10.9` | Reliability diagrams & accuracy-vs-threshold curves (`Agg` backend) |
| `PyYAML` | `6.0.3` | Experiment YAML loading |
| `psutil` | `7.2.2` | Process RAM tracking (`MemoryTracker`) |
| `tqdm` | `4.68.1` | Progress reporting |
| `pytest` | `9.0.3` | Test runner (not executed in this phase) |

### Unverified Optional External Dependencies (Required Only for External Adapter Ablations)
- **SAM 2.1 & VGGT local packages:** Already expected in the baseline GraphSpaR3D environment (`sam2`, `vggt`).
- **CObL / EUREKA / IRAIS / ZeroShape-W third-party repositories:** Not installed in the repository by default; lazy-imported inside their respective adapter classes so standard imports never fail when absent.

---

## 6. External Model Repositories and Checkpoint Requirements

### A. Baseline Checkpoints (Required by All MuSeP Runs)
Resolved via `graphspar3d/utils/checkpoint_paths.py` with offline mode enabled (`configs/offline.yaml`):
- SAM 2.1 Hiera-Small: `checkpoints/sam2/sam2.1_hiera_small.pt`
- VGGT-1B local HF cache (`model.safetensors`): `checkpoints/vggt/`
- DINOv2 ViT-B/14 local HF directory: `checkpoints/dinov2_vitb14/`
- DINOv2 attribute linear heads:
  - `checkpoints/shape_classifier_best.pth`
  - `checkpoints/color_classifier_best.pth`
  - `checkpoints/material_classifier_best.pth`

### B. Self-Contained MuSeP Checkpoints (Produced by Provided Training/Calibration Scripts)
- Self-contained amodal completion head: `checkpoints/experiments/musep/amodal_completer_best.pth` (trained via `train_amodal_completer.py`)
- Optional deep-ensemble members (`A3_comp_mc_ensemble`): `checkpoints/experiments/musep/amodal_completer_seed{42,43,44}.pth`
- Per-source temperature scaling parameters: `checkpoints/calibration/musep_temperatures.json` (fitted via `fit_musep_temperature_scaling.py`)
- Calibrated severity thresholds & optional ordinal head:
  - `checkpoints/severity/calibrated_severity_thresholds.json`
  - `checkpoints/severity/ordinal_severity_head.pt` (fitted via `calibrate_severity_thresholds.py`)

### C. External Comparison Repositories & Checkpoints (Not Installed — User Must Supply for External Ablations)
No external URLs are fabricated here; obtain weights from each method's official release and place them at the configured paths (or override `repo_path` / `checkpoint_path` in YAML):
1. **CObL (`CObLAmodalAdapter`)**
   - Expected repository path: `external/CObL`
   - Expected checkpoint path: `checkpoints/amodal/cobl/cobl_best.pth`
2. **EUREKA / IRAIS (`EurekaIraisAmodalAdapter`)**
   - Expected repository path: `external/EUREKA_IRAIS`
   - Expected checkpoint path: `checkpoints/amodal/eureka_irais/amodal_best.pth`
3. **ZeroShape-W (`ZeroShapeWAdapter`, `ZS2`/`ZS3`)**
   - Expected repository path: `external/ZeroShape`
   - Expected checkpoint path: `checkpoints/geometry/zeroshape_w/zeroshape_w.pt`

If any external repository or checkpoint is missing, the adapter raises `ExternalAdapterNotReadyError` with exact missing-path diagnostics.

---

## 7. Dataset Download and Preparation Instructions

1. **CLEVR v1.0 & CLEVR-CoGenT v1.0**
   - Place official `CLEVR_v1.0` and `CLEVR_CoGenT_v1.0` archives under `data/` (or update `configs/clevr.yaml`).
   - Official splits (`train`, `val`, `test` for CLEVR; `trainA`, `valA`, `valB`, `testA`, `testB` for CoGenT) are verified for zero image leakage via `adapter.verify_splits()`.
2. **CLEVR-SpatialOcc-10K**
   - Uses the repository's spatial-occlusion benchmark question subset over CLEVR validation images (`clevr_spatialocc_10k`). If pre-rendered amodal PNGs/RLEs are unavailable, `clevr_amodal_supervision.py` derives analytic camera-calibrated visible/amodal masks strictly when `allow_ground_truth=True`.
3. **Super-CLEVR-3D**
   - Extract the official Super-CLEVR-3D release under `data/Super_CLEVR_3D/` preserving official `train`, `val`, and `test` splits, object/part RLE or PNG masks, 3D pose metadata, and occlusion annotations.
4. **ScanQA (Single-RGB-Frame Protocol)**
   - Place official `ScanQA_v1.0_{train,val,test_w_obj,test_wo_obj}.json` files under `data/ScanQA/qa/`.
   - Export 2D ScanNet RGB color frames (`color/*.jpg` or `*.png`)—and optional evaluation-only 2D `instance-filt/*.png` masks—under `data/ScanQA/scannet_frames/<scene_id>/`.
   - **Protocol separation:** At inference, `ScanQASingleFrameAdapter` selects **one** RGB frame per scene using a deterministic, answer-free 2D image-quality policy (`sharpness_entropy_keyframe`, `trajectory_midpoint`, or `seeded_hash`) and feeds **only** `(selected_rgb_frame, question)` to MuSeP. No RGB-D depth frames, 3D meshes, or multi-view aggregates enter inference. Results are tagged `graphspar3d_single_frame_scanqa` (`comparable_to_full_3d_benchmark: false`).

---

## 8. Dataset Directory Structures

```text
<worktree_root>/
└── data/
    ├── CLEVR_v1.0/
    │   ├── images/{train,val,test}/CLEVR_<split>_000000.png
    │   ├── questions/CLEVR_{train,val,test}_questions.json
    │   └── scenes/CLEVR_{train,val}_scenes.json              # train/eval only; blocked at inference
    ├── CLEVR_CoGenT_v1.0/
    │   ├── images/{trainA,valA,valB,testA,testB}/...
    │   ├── questions/CLEVR_CoGenT_{trainA,valA,valB,...}_questions.json
    │   └── scenes/CLEVR_CoGenT_{trainA,valA,valB}_scenes.json
    ├── Super_CLEVR_3D/
    │   ├── images/{train,val,test}/*.png
    │   ├── questions/super_clevr_3d_{train,val,test}_questions.json
    │   ├── scenes/super_clevr_3d_{train,val}_scenes.json     # train/eval only; blocked at inference
    │   └── amodal_masks/{train,val}/<image_id>/*.png         # optional pre-rendered GT masks
    └── ScanQA/
        ├── qa/
        │   ├── ScanQA_v1.0_train.json
        │   ├── ScanQA_v1.0_val.json
        │   ├── ScanQA_v1.0_test_w_obj.json
        │   └── ScanQA_v1.0_test_wo_obj.json
        └── scannet_frames/
            └── scene0000_00/
                ├── color/000000.jpg                          # single selected RGB frame fed to inference
                └── instance-filt/000000.png                  # optional post-hoc observability audit only
```

---

## 9. Configuration Descriptions

| Config File | Worktree(s) | Purpose |
|---|---|---|
| `configs/experiments/musep/a0_baseline.yaml` | `musep-amodal`, `musep-occlusion-geometry`, `musep-uncertainty-estimation`, `musep-occlusion-severity` | `A0`: Original SAM 2.1 + VGGT-1B baseline |
| `configs/experiments/musep/a1_amodal_segmentation.yaml` | `musep-amodal`, `musep-occlusion-severity` | `A1`: Baseline + self-contained DINOv2/SAM2 amodal completion |
| `configs/experiments/musep/a1_arch_no_occluder_context.yaml` | `musep-amodal` | Component ablation removing front-occluder union mask channel |
| `configs/experiments/musep/a1_arch_cobl.yaml` | `musep-amodal` | External CObL amodal backend configuration |
| `configs/experiments/musep/a1_arch_eureka_irais.yaml` | `musep-amodal` | External EUREKA/IRAIS amodal backend configuration |
| `configs/experiments/musep/a1_ratio_unclamped.yaml` | `musep-amodal` | Raw unclamped amodal mask ratio (`enforce_visible_superset: false`) |
| `configs/experiments/musep/a1_ratio_probabilistic_expected.yaml` | `musep-amodal` | Expected soft-probability area occlusion ratio estimator |
| `configs/experiments/musep/a2_occlusion_geometry.yaml` | `musep-occlusion-geometry`, `musep-occlusion-severity` | `A2`: Baseline + boundary desmearing & MAD depth consistency |
| `configs/experiments/musep/a2_comp_depth_consistency_only.yaml` | `musep-occlusion-geometry` | Geometry ablation isolating visible depth consistency without partial completion |
| `configs/experiments/musep/a2_comp_observed_only_export.yaml` | `musep-occlusion-geometry` | Geometry ablation exporting strictly observed visible centroids (`observed_only`) |
| `configs/experiments/musep/a4_amodal_and_occlusion_geometry.yaml` | `musep-occlusion-geometry`, `musep-occlusion-severity` | `A4`: Amodal masks + harmonic Jacobian hidden 3D geometry completion |
| `configs/experiments/musep/a4_comp_no_occluder_clearance.yaml` | `musep-occlusion-geometry` | Geometry ablation disabling front-occluder depth-clearance constraint |
| `configs/experiments/musep/zs0_vggt_baseline.yaml` .. `zs3_vggt_zeroshape_hybrid.yaml` | `musep-zeroshape-comparison` | `ZS0`–`ZS3`: Controlled VGGT vs. ZeroShape-W vs. uncertainty-gated hybrid comparisons |
| `configs/experiments/musep/a3_uncertainty_estimation.yaml` | `musep-uncertainty-estimation`, `musep-occlusion-severity` | `A3`: Baseline + 6-channel decoupled uncertainty & temperature scaling |
| `configs/experiments/musep/a3_comp_*.yaml` (4 files) | `musep-uncertainty-estimation` | Uncertainty ablations isolating segmentation, depth/geometry bootstrap, temperature scaling, and MC Dropout + ensembles |
| `configs/experiments/musep/a5_full_musep.yaml` | `musep-occlusion-severity` | `A5`: Full proposed MuSeP (Amodal + Occlusion Geometry + 6-Source Uncertainty + Multi-Cue Severity + Integrated v1.1 output) |
| `configs/experiments/musep/sev0_visible_fill_proxy.yaml` .. `sev2_multicue_calibrated.yaml` | `musep-occlusion-severity` | `SEV0`–`SEV2`: Occlusion severity estimator ablations |

---

## 10. Training & Calibration Commands

Run from the respective experimental worktree root after activating the pinned `graphspar3d` Python 3.10 environment:

```powershell
# 1. Train self-contained PyTorch amodal completion network (Worktree: musep-amodal)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-amodal
python tools/experiments/musep/train_amodal_completer.py `
  --config configs/experiments/musep/a1_amodal_segmentation.yaml `
  --dataset clevr `
  --epochs 20 `
  --batch_size 16 `
  --lr 1e-4 `
  --seed 42 `
  --device cuda `
  --output_checkpoint checkpoints/experiments/musep/amodal_completer_best.pth

# 2. Fit post-hoc per-source TemperatureScaler parameters on held-out calibration runs (Worktree: musep-uncertainty-estimation)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-uncertainty-estimation
python tools/experiments/musep/fit_musep_temperature_scaling.py `
  --run_dir outputs/experiments/musep/a3_uncalibrated_val `
  --dataset clevr_spatialocc_10k `
  --split val `
  --max_images 500 `
  --output_json checkpoints/calibration/musep_temperatures.json

# 3. Calibrate dataset-specific severity thresholds & optionally train OrdinalSeverityHead (Worktree: musep-occlusion-severity)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-occlusion-severity
python tools/experiments/musep/calibrate_severity_thresholds.py `
  --dataset clevr `
  --split train `
  --max_images 1000 `
  --seed 42 `
  --output_thresholds_json checkpoints/severity/calibrated_severity_thresholds.json `
  --output_head_ckpt checkpoints/severity/ordinal_severity_head.pt
```

---

## 11. Single-Image Inference Commands

```powershell
# Single-RGB-image full proposed MuSeP (A5) inference (Worktree: musep-occlusion-severity)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-occlusion-severity
python tools/experiments/musep/run_musep_ablation_suite.py `
  --config configs/experiments/musep/a5_full_musep.yaml `
  --image data/CLEVR_v1.0/images/val/CLEVR_val_000000.png `
  --output_root outputs/experiments/musep/single_image_a5 `
  --device cuda `
  --seed 42
```

---

## 12. Complete A0–A5 Ablation Commands

From `C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-occlusion-severity`:

```powershell
# Execute A0, A1, A2, A3, A4, and A5 with identical dataset split and random seed
python tools/experiments/musep/run_musep_ablation_suite.py `
  --suite A0 A1 A2 A3 A4 A5 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --seed 42 `
  --device cuda `
  --output_root outputs/experiments/musep/suite_spatialocc

# Run A0 and A5 on Super-CLEVR-3D official validation split
python tools/experiments/musep/run_musep_ablation_suite.py `
  --suite A0 A5 `
  --dataset super_clevr_3d `
  --split val `
  --seed 42 `
  --device cuda `
  --output_root outputs/experiments/musep/suite_super_clevr_3d

# Run A0 and A5 on Single-Frame ScanQA validation split
python tools/experiments/musep/run_musep_ablation_suite.py `
  --suite A0 A5 `
  --dataset scanqa_single_frame `
  --split val `
  --seed 42 `
  --device cuda `
  --output_root outputs/experiments/musep/suite_scanqa_single_frame
```

---

## 13. Individual Component Ablation Commands

```powershell
# A. Amodal architecture & occlusion-ratio ablations (Worktree: musep-amodal)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-amodal
python tools/experiments/musep/run_amodal_component_ablations.py `
  --dataset clevr_spatialocc_10k `
  --split val `
  --seed 42 `
  --device cuda `
  --skip_unavailable_external `
  --output_root outputs/experiments/musep/amodal_components

# B. Occlusion-aware geometry component ablations (Worktree: musep-occlusion-geometry)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-occlusion-geometry
foreach ($cfg in @("a2_comp_depth_consistency_only.yaml", "a2_comp_observed_only_export.yaml", "a4_comp_no_occluder_clearance.yaml")) {
  $tag = [System.IO.Path]::GetFileNameWithoutExtension($cfg)
  python tools/experiments/musep/run_musep_geometry_experiment.py `
    --config "configs/experiments/musep/$cfg" `
    --dataset clevr_spatialocc_10k `
    --split val `
    --seed 42 `
    --output_dir "outputs/experiments/musep/geom_components/$tag"
}

# C. ZeroShape-W vs. VGGT comparisons ZS0-ZS3 (Worktree: musep-zeroshape-comparison)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-zeroshape-comparison
foreach ($cfg in @("zs0_vggt_baseline.yaml", "zs1_vggt_occlusion_geometry.yaml", "zs2_zeroshape_w_only.yaml", "zs3_vggt_zeroshape_hybrid.yaml")) {
  $tag = [System.IO.Path]::GetFileNameWithoutExtension($cfg)
  python tools/experiments/musep/run_zeroshape_comparison.py `
    --config "configs/experiments/musep/$cfg" `
    --dataset clevr_spatialocc_10k `
    --split val `
    --seed 42 `
    --output_dir "outputs/experiments/musep/zeroshape/$tag"
}

# D. Uncertainty & calibration component ablations (Worktree: musep-uncertainty-estimation)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-uncertainty-estimation
foreach ($cfg in @("a3_comp_segmentation_uncertainty.yaml", "a3_comp_geometry_depth_uncertainty.yaml", "a3_comp_temperature_scaling.yaml", "a3_comp_mc_dropout_ensemble.yaml")) {
  $tag = [System.IO.Path]::GetFileNameWithoutExtension($cfg)
  python tools/experiments/musep/run_musep_uncertainty_experiment.py `
    --config "configs/experiments/musep/$cfg" `
    --dataset clevr_spatialocc_10k `
    --split val `
    --seed 42 `
    --output_dir "outputs/experiments/musep/uncertainty_components/$tag"
}

# E. Occlusion severity estimator ablations SEV0-SEV2 (Worktree: musep-occlusion-severity)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-occlusion-severity
python tools/experiments/musep/run_musep_ablation_suite.py `
  --suite SEV0 SEV1 SEV2 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --seed 42 `
  --output_root outputs/experiments/musep/severity_components
```

---

## 14. Evaluation Commands

```powershell
# 1. Unified A0-A5 evaluation + reliability diagrams & threshold curves (Worktree: musep-occlusion-severity)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-occlusion-severity
python tools/experiments/musep/evaluate_musep_ablation_suite.py `
  --runs `
    A0=outputs/experiments/musep/suite_spatialocc/A0 `
    A1=outputs/experiments/musep/suite_spatialocc/A1 `
    A2=outputs/experiments/musep/suite_spatialocc/A2 `
    A3=outputs/experiments/musep/suite_spatialocc/A3 `
    A4=outputs/experiments/musep/suite_spatialocc/A4 `
    A5=outputs/experiments/musep/suite_spatialocc/A5 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --output_json outputs/experiments/musep/reports/a0_a5_spatialocc_eval.json `
  --plots_dir outputs/experiments/musep/reports/plots_a0_a5

# 2. Dedicated A0 vs. A1 evaluation (Worktree: musep-amodal)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-amodal
python tools/experiments/musep/evaluate_musep_a0_a1.py `
  --a0_dir outputs/experiments/musep/a0_val `
  --a1_dir outputs/experiments/musep/a1_val `
  --dataset clevr_spatialocc_10k `
  --split val `
  --output_json outputs/experiments/musep/reports/a0_vs_a1_eval.json

# 3. Dedicated 3D geometry evaluation (Worktree: musep-occlusion-geometry)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-occlusion-geometry
python tools/experiments/musep/evaluate_musep_geometry.py `
  --runs A0=outputs/a0 A2=outputs/a2 A4=outputs/a4 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --output_json outputs/experiments/musep/reports/geometry_eval.json

# 4. Dedicated ZeroShape-W comparison evaluation (Worktree: musep-zeroshape-comparison)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-zeroshape-comparison
python tools/experiments/musep/evaluate_zeroshape_comparison.py `
  --runs ZS0=outputs/zeroshape/zs0_vggt_baseline ZS1=outputs/zeroshape/zs1_vggt_occlusion_geometry ZS2=outputs/zeroshape/zs2_zeroshape_w_only ZS3=outputs/zeroshape/zs3_vggt_zeroshape_hybrid `
  --dataset clevr_spatialocc_10k `
  --split val `
  --output_json outputs/experiments/musep/reports/zeroshape_eval.json

# 5. Dedicated 6-channel uncertainty calibration evaluation (Worktree: musep-uncertainty-estimation)
cd C:\Users\jyash\.gemini\antigravity\worktrees\GraphSpaR3D\musep-uncertainty-estimation
python tools/experiments/musep/evaluate_musep_uncertainty.py `
  --runs A0=outputs/a0 A3=outputs/a3 `
  --dataset clevr_spatialocc_10k `
  --split val `
  --output_json outputs/experiments/musep/reports/uncertainty_eval.json `
  --plots_dir outputs/experiments/musep/reports/uncertainty_plots
```

---

## 15. Metrics and Output Formats

Evaluators produce structured JSON reports containing:
- **Segmentation & Occlusion:** `visible_miou`, `amodal_miou`, `occluded_region_miou`, `occlusion_ratio_mae`, `occlusion_ratio_rmse`.
- **Occlusion Severity:** `accuracy_4class`, `adjacent_accuracy`, `macro_f1`, `quadratic_weighted_kappa`, per-class precision/recall/F1, $4 \times 4$ `confusion_matrix_rows_gt_cols_pred`, severity `ece` and `brier_score`.
- **Object Detection:** `precision`, `recall`, `f1`, `tp`, `fp`, `fn` via Hungarian mask-IoU / pixel-center assignment.
- **3D Geometry (post-hoc Umeyama similarity alignment to GT 3D coordinates):** `exported_centroid_l2_mean`, `observed_only_centroid_l2_mean`, `exported_depth_mae`, `scaled_lateral_extent_mae`, occluded-subset centroid L2, and `surface_chamfer_l2_mean` (in `evaluate_zeroshape_comparison.py`).
- **Attributes:** Per-attribute accuracy for `shape`, `color`, `material`, and `size`.
- **Decoupled Calibration:** Per-source `ece`, `mce`, `brier_score`, `nll`, `aurc`, 10-bin reliability table, `accuracy_at_thresholds` ($\tau \in \{0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95\}$), plus `reliability_diagram_<source>.png` and `accuracy_at_threshold_<source>.png`.
- **Efficiency:** `mean_runtime_s`, stage profiler breakdown, and `peak_gpu_memory_mb`.

---

## 16. Checkpoint Storage Conventions

```text
checkpoints/
├── sam2/sam2.1_hiera_small.pt                         # Baseline SAM 2.1 visible discovery
├── vggt/.../model.safetensors                         # Baseline VGGT-1B monocular point map
├── dinov2_vitb14/                                     # Baseline DINOv2 ViT-B/14 local weights
├── {shape,color,material}_classifier_best.pth         # Baseline DINOv2 attribute heads
├── experiments/musep/
│   ├── amodal_completer_best.pth                      # Self-contained AmodalCompletionNet
│   └── amodal_completer_seed{42,43,44}.pth            # Optional deep-ensemble checkpoints
├── calibration/
│   └── musep_temperatures.json                        # Per-source TemperatureScaler parameters
├── severity/
│   ├── calibrated_severity_thresholds.json            # Empirical training-split severity thresholds
│   └── ordinal_severity_head.pt                       # Optional CORAL OrdinalSeverityHead weights
├── amodal/
│   ├── cobl/cobl_best.pth                             # External CObL weights (user-supplied)
│   └── eureka_irais/amodal_best.pth                   # External EUREKA/IRAIS weights (user-supplied)
└── geometry/
    └── zeroshape_w/zeroshape_w.pt                     # External ZeroShape-W weights (user-supplied)
```

---

## 17. GPU Memory and Computational Requirements

- **Sequential GPU residency preserved:** Following baseline GraphSpaR3D memory discipline, SAM 2.1, VGGT-1B (`float16`), DINOv2 ViT-B/14, `AmodalCompletionNet`, and external adapters load, run, unload, and invoke `torch.cuda.empty_cache()` sequentially rather than residing on GPU simultaneously.
- **Recommended hardware:** 1 NVIDIA GPU with $\ge 12\text{ GB}$ VRAM ($\ge 16\text{ GB}$ recommended when running VGGT-1B or external ZeroShape-W / CObL backbones) and $\ge 32\text{ GB}$ system RAM.
- **Peak memory & latency logging:** Every single-image run writes `memory_report.json` and `musep_run_manifest.json` recording exact `torch.cuda.max_memory_allocated()` MB and `RuntimeProfiler` stage timings.

---

## 18. Reproducibility Instructions

- Every runner and training script invokes `graphspar3d.core.reproducibility.set_seed(seed)` (default `seed: 42`, configurable via `--seed` or `experiment.seed` in YAML) seeding Python `random`, NumPy, PyTorch CPU/CUDA, and deterministic bootstrap RNGs (`bootstrap_seed: 42`).
- Offline execution is enforced via `configure_offline_mode(True)` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) so runs never silently download unverified weights mid-experiment.
- Dataset split disjointness (`verify_split_disjointness`) is checked automatically before training or evaluation.

---

## 19. Expected Per-Image Experiment Outputs

Each processed image `<output_dir>/<image_id>/` contains both **v1.0 backward-compatible files** and **v1.1-journal additive files**:

```text
<output_dir>/<image_id>/
├── 01_masks/
│   ├── masks.json                                     # v1.0 schema (untouched contract for Stage 05)
│   ├── amodal_masks.json                              # v1.1-journal observed vs. amodal mask metadata
│   ├── masks/<id>_mask.png                            # Observed visible binary masks
│   ├── amodal_masks/<id>_amodal.png                   # Predicted amodal masks (when amodal enabled)
│   └── occluded_masks/<id>_occluded.png               # Inferred hidden regions (amodal & ~visible)
├── 02_attributes/
│   └── attributes.json                                # v1.0 refined semantic attributes
├── 03_geometry/
│   ├── point_map.npz                                  # VGGT-1B monocular 3D point map
│   ├── objects_3d.json                                # v1.0 schema (untouched contract for Stage 05)
│   ├── objects_3d_journal.json                        # v1.1-journal observed vs. inferred 3D records
│   ├── observed_points/<id>_observed.npz              # Desmeared observed VGGT inlier 3D points
│   └── inferred_points/<id>_inferred.npz              # Inferred hidden 3D completion points
├── 04_object_registry/
│   ├── object_registry.json                           # v1.0 canonical object registry
│   ├── identity_lineage.json                          # Stage 01 -> post-filter renumbering lineage
│   ├── musep_uncertainty.json                         # v1.1 6-channel decoupled uncertainty vectors
│   ├── musep_occlusion_severity.json                  # v1.1 4-class calibrated severity predictions
│   └── musep_integrated_v1_1.json                     # v1.1 unified MuSeP integrated output payload
├── memory_report.json
└── musep_run_manifest.json
```

---

## 20. Known Limitations and Unresolved Dependencies

1. **No experiments executed yet:** Per authorization constraints, zero scripts, unit tests, trainings, or evaluations have been executed. Numerical performance and calibration gains remain hypotheses until executed.
2. **External comparison repositories not bundled:** `CObL`, `EUREKA/IRAIS`, and `ZeroShape-W` third-party codebases and checkpoints must be placed under `external/` and `checkpoints/` prior to running `a1_arch_cobl.yaml`, `a1_arch_eureka_irais.yaml`, `zs2_zeroshape_w_only.yaml`, or `zs3_vggt_zeroshape_hybrid.yaml`.
3. **Single-frame ScanQA observability ceiling:** Because standard ScanQA questions are authored over full 360-degree RGB-D room scans, a single answer-free RGB keyframe may not contain all target objects in its camera frustum. `ScanQASingleFrameAdapter.audit_split_single_frame_coverage(...)` explicitly quantifies and reports this partial-observability fraction rather than leaking extra views.
4. **Cross-branch integration deferred:** Each worktree isolates its experimental branch off `feature/journal` (`c64b91b`). Merging approved components into `feature/journal` and connecting downstream Phase 2–4 modules (`3DPSG`, `SymGrap`, `Dual Explainability`) is deferred until explicit review and approval.
