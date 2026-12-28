"""Single-RGB-Frame ScanQA dataset adapter preserving GraphSpaR3D's single-image protocol.

Protocol separation:
- Standard ScanQA uses complete 3D ScanNet RGB-D reconstructions / point clouds.
- GraphSpaR3D accepts ONLY (one RGB frame + one natural-language question) at inference.
- Frame selection uses ONLY reproducible, answer-free 2D RGB criteria (sharpness + visual entropy
  over uniformly sampled scene frames, deterministic midpoint, or seeded scene hash) and never
  reads answers, GT object IDs, 3D bounding boxes, depth maps, or multi-view geometry.
- Results under this adapter carry `benchmark_protocol = "graphspar3d_single_frame_scanqa"` and
  `comparable_to_full_3d_benchmark = False` so they are never conflated with full-scene 3D ScanQA.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from graphspar3d.datasets.base import (
    BenchmarkDatasetAdapter,
    DatasetFamily,
    GroundTruthEvalRecord,
    ImageAmodalGroundTruth,
    ObjectAmodalAnnotation,
    SingleImageVQASample,
    mask_to_xyxy_bbox,
    require_ground_truth_authorization,
    verify_split_disjointness,
)
from graphspar3d.paths import PROJECT_ROOT

SINGLE_FRAME_SCANQA_PROTOCOL = "graphspar3d_single_frame_scanqa"


@dataclass(frozen=True)
class ScanQAFrameSelectionConfig:
    """Deterministic, ground-truth-free RGB frame selection policy for ScanNet scenes."""

    strategy: str = "sharpness_entropy_keyframe"  # sharpness_entropy_keyframe | trajectory_midpoint | seeded_hash
    max_candidate_frames: int = 16
    min_laplacian_var: float = 25.0
    seed: int = 42
    eval_min_visible_pixels: int = 40


def _frame_sort_key(path: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)", path.stem)
    return (int(m.group(1)) if m else 10**9, path.name)


def _score_rgb_frame_gt_free(frame_path: Path) -> Tuple[float, Dict[str, float]]:
    """
    Score an individual RGB frame using ONLY 2D pixel statistics (zero GT or depth access).

    Combines log Laplacian sharpness (rejecting motion blur) and grayscale Shannon entropy
    (rejecting blank wall / floor close-ups).
    """
    img = np.array(Image.open(frame_path).convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel().astype(np.float64)
    probs = hist / max(hist.sum(), 1.0)
    probs = probs[probs > 1e-12]
    entropy = float(-(probs * np.log2(probs)).sum())  # 0..6 bits
    mean_luma = float(gray.mean())
    exposure_penalty = 0.5 if (mean_luma < 25.0 or mean_luma > 235.0) else 1.0
    sharpness_term = float(np.log1p(max(lap_var, 0.0)))
    composite = exposure_penalty * (0.60 * sharpness_term + 0.40 * entropy)
    return composite, {
        "laplacian_var": round(lap_var, 3),
        "entropy_bits": round(entropy, 4),
        "mean_luma": round(mean_luma, 2),
        "composite_score": round(composite, 4),
    }


class ScanQASingleFrameAdapter(BenchmarkDatasetAdapter):
    """
    Single-frame ScanQA adapter over ScanQA QA files and exported ScanNet 2D RGB frames.

    Expected directory layout under ``data_root`` (configurable):
      - ``qa/ScanQA_v1.0_train.json``, ``ScanQA_v1.0_val.json``, ``ScanQA_v1.0_test_w_obj.json``, ...
      - ``scannet_frames/<scene_id>/color/*.jpg`` (or ``*.png``)
      - Optional evaluation-only 2D instance masks: ``scannet_frames/<scene_id>/instance-filt/<frame>.png``
    """

    dataset_family = DatasetFamily.SCANQA_SINGLE_FRAME
    OFFICIAL_SPLITS = ("train", "val", "test_w_obj", "test_wo_obj")

    def __init__(
        self,
        data_root: Optional[Path] = None,
        *,
        qa_dir: Optional[Path] = None,
        scannet_frames_dir: Optional[Path] = None,
        frame_selection: Optional[ScanQAFrameSelectionConfig] = None,
    ):
        self.data_root = Path(data_root) if data_root else (PROJECT_ROOT / "data" / "ScanQA")
        self.qa_dir = Path(qa_dir) if qa_dir else (self.data_root / "qa")
        self.scannet_frames_dir = (
            Path(scannet_frames_dir) if scannet_frames_dir else (self.data_root / "scannet_frames")
        )
        self.frame_cfg = frame_selection or ScanQAFrameSelectionConfig()
        self._selected_frame_cache: Dict[str, Tuple[Optional[Path], Dict[str, Any]]] = {}
        self._qa_cache: Dict[str, Dict[str, dict]] = {}

    def _resolve_qa_file(self, split: str) -> Optional[Path]:
        candidates = [
            self.qa_dir / f"ScanQA_v1.0_{split}.json",
            self.data_root / f"ScanQA_v1.0_{split}.json",
            self.qa_dir / f"scanqa_{split}.json",
        ]
        for c in candidates:
            if c.is_file():
                return c
        return None

    def _load_qa_records(self, split: str) -> List[dict]:
        qpath = self._resolve_qa_file(split)
        if qpath is None:
            return []
        payload = json.loads(qpath.read_text(encoding="utf-8"))
        return list(payload) if isinstance(payload, list) else list(payload.get("questions", []))

    def list_eligible_rgb_frames(self, scene_id: str) -> List[Path]:
        """Return sorted single RGB frames for a ScanNet scene (never depth or 3D meshes)."""
        candidates_dirs = [
            self.scannet_frames_dir / scene_id / "color",
            self.scannet_frames_dir / "scannet_frames_25k" / scene_id / "color",
            self.scannet_frames_dir / scene_id,
        ]
        for cdir in candidates_dirs:
            if not cdir.is_dir():
                continue
            frames = [
                p for p in (*cdir.glob("*.jpg"), *cdir.glob("*.png"))
                if "depth" not in p.name.lower() and "instance" not in p.name.lower() and "label" not in p.name.lower()
            ]
            if frames:
                return sorted(frames, key=_frame_sort_key)
        return []

    def select_single_rgb_frame(self, scene_id: str) -> Tuple[Optional[Path], Dict[str, Any]]:
        """
        Deterministically select ONE RGB frame for ``scene_id`` without using any GT/answer data.
        """
        if scene_id in self._selected_frame_cache:
            return self._selected_frame_cache[scene_id]

        frames = self.list_eligible_rgb_frames(scene_id)
        if not frames:
            meta = {
                "frame_selection_strategy": self.frame_cfg.strategy,
                "frame_selection_status": "no_eligible_rgb_frames",
                "num_eligible_frames": 0,
                "protocol": SINGLE_FRAME_SCANQA_PROTOCOL,
            }
            self._selected_frame_cache[scene_id] = (None, meta)
            return None, meta

        strategy = self.frame_cfg.strategy
        if strategy == "trajectory_midpoint":
            chosen = frames[len(frames) // 2]
            meta = {
                "frame_selection_strategy": strategy,
                "frame_selection_status": "selected",
                "selected_frame": chosen.name,
                "num_eligible_frames": len(frames),
                "protocol": SINGLE_FRAME_SCANQA_PROTOCOL,
            }
        elif strategy == "seeded_hash":
            digest = hashlib.sha256(f"{self.frame_cfg.seed}:{scene_id}".encode("utf-8")).hexdigest()
            idx = int(digest[:12], 16) % len(frames)
            chosen = frames[idx]
            meta = {
                "frame_selection_strategy": strategy,
                "frame_selection_status": "selected",
                "selected_frame": chosen.name,
                "num_eligible_frames": len(frames),
                "seed": self.frame_cfg.seed,
                "protocol": SINGLE_FRAME_SCANQA_PROTOCOL,
            }
        else:
            # Uniformly subsample trajectory candidates, then pick best sharpness + entropy RGB frame.
            k = max(1, min(int(self.frame_cfg.max_candidate_frames), len(frames)))
            indices = np.linspace(0, len(frames) - 1, num=k, dtype=int)
            candidates = [frames[int(i)] for i in sorted(set(indices))]
            best_frame = candidates[0]
            best_score = -1e9
            best_stats: Dict[str, float] = {}
            for fp in candidates:
                score, stats = _score_rgb_frame_gt_free(fp)
                if score > best_score:
                    best_score = score
                    best_frame = fp
                    best_stats = stats
            sharp_ok = best_stats.get("laplacian_var", 0.0) >= self.frame_cfg.min_laplacian_var
            chosen = best_frame
            meta = {
                "frame_selection_strategy": "sharpness_entropy_keyframe",
                "frame_selection_status": "selected" if sharp_ok else "selected_low_sharpness",
                "selected_frame": chosen.name,
                "num_eligible_frames": len(frames),
                "num_candidates_scored": len(candidates),
                "frame_quality": best_stats,
                "protocol": SINGLE_FRAME_SCANQA_PROTOCOL,
            }

        self._selected_frame_cache[scene_id] = (chosen, meta)
        return chosen, meta

    def iter_inference_images(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
    ) -> Iterator[Tuple[str, Path]]:
        records = self._load_qa_records(split)
        scene_ids = sorted({str(r["scene_id"]) for r in records if r.get("scene_id")})
        emitted = 0
        for sid in scene_ids:
            frame_path, _ = self.select_single_rgb_frame(sid)
            if frame_path is None:
                continue
            yield f"{sid}__{frame_path.stem}", frame_path
            emitted += 1
            if max_images is not None and emitted >= max_images:
                break

    def iter_inference_samples(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> Iterator[SingleImageVQASample]:
        records = self._load_qa_records(split)
        allowed_scenes: Optional[set] = None
        if max_images is not None:
            allowed_scenes = set()
            for r in records:
                sid = str(r.get("scene_id", ""))
                if not sid or sid in allowed_scenes:
                    continue
                fp, _ = self.select_single_rgb_frame(sid)
                if fp is not None:
                    allowed_scenes.add(sid)
                    if len(allowed_scenes) >= max_images:
                        break

        q_map: Dict[str, dict] = {}
        emitted = 0
        for idx, rec in enumerate(records):
            sid = str(rec.get("scene_id", ""))
            if not sid:
                continue
            if allowed_scenes is not None and sid not in allowed_scenes:
                continue
            frame_path, frame_meta = self.select_single_rgb_frame(sid)
            if frame_path is None:
                # Unanswerable under single-frame protocol when RGB frames are absent; tracked in coverage audit.
                continue
            qid = str(rec.get("question_id", f"{split}_{idx:06d}"))
            sample_id = f"scanqa_single_frame:{split}:{qid}"
            q_map[sample_id] = rec
            yield SingleImageVQASample(
                sample_id=sample_id,
                dataset_family=self.dataset_family,
                split=split,
                image_path=frame_path,
                image_id=f"{sid}__{frame_path.stem}",
                scene_id=sid,
                question=str(rec["question"]),
                question_id=qid,
                category="scanqa_spatial_3d",
                protocol_metadata=frame_meta,
            )
            emitted += 1
            if max_questions is not None and emitted >= max_questions:
                break
        self._qa_cache[split] = q_map

    def audit_split_single_frame_coverage(
        self,
        split: str,
        *,
        allow_ground_truth: bool = False,
    ) -> Dict[str, Any]:
        """
        Report single-frame eligibility and (when allow_ground_truth=True) target-object 2D observability.

        Explicitly quantifies questions unanswerable from the GT-free selected single RGB frame
        instead of silently adding extra views.
        """
        records = self._load_qa_records(split)
        total_q = len(records)
        with_rgb_frame = 0
        missing_rgb_frame = 0
        observable_gt = 0
        unobservable_gt = 0
        unverified_gt = 0

        for rec in records:
            sid = str(rec.get("scene_id", ""))
            fp, _ = self.select_single_rgb_frame(sid)
            if fp is None:
                missing_rgb_frame += 1
                continue
            with_rgb_frame += 1
            if allow_ground_truth:
                obs = self._check_eval_target_observability(sid, fp, rec.get("object_ids", []))
                if obs is True:
                    observable_gt += 1
                elif obs is False:
                    unobservable_gt += 1
                else:
                    unverified_gt += 1

        report: Dict[str, Any] = {
            "protocol": SINGLE_FRAME_SCANQA_PROTOCOL,
            "comparable_to_standard_full_3d_scanqa": False,
            "split": split,
            "frame_selection_strategy": self.frame_cfg.strategy,
            "total_questions": total_q,
            "eligible_single_frame_questions": with_rgb_frame,
            "missing_rgb_frame_questions": missing_rgb_frame,
            "frame_availability_rate": round(with_rgb_frame / max(total_q, 1), 4),
        }
        if allow_ground_truth:
            verified = observable_gt + unobservable_gt
            report["posthoc_gt_observability"] = {
                "target_observable_in_selected_frame": observable_gt,
                "target_outside_selected_frame_fov": unobservable_gt,
                "instance_projection_unavailable": unverified_gt,
                "observable_fraction_of_verified": round(observable_gt / max(verified, 1), 4) if verified else None,
            }
        return report

    def _check_eval_target_observability(
        self,
        scene_id: str,
        frame_path: Path,
        gt_object_ids: Sequence[int],
    ) -> Optional[bool]:
        """Evaluation-only check whether ScanQA target object_ids appear in 2D instance-filt PNG."""
        if not gt_object_ids:
            return None
        inst_path = frame_path.parent.parent / "instance-filt" / f"{frame_path.stem}.png"
        if not inst_path.is_file():
            return None
        inst_map = np.array(Image.open(inst_path))
        # ScanNet 2D instance-filt stores 1-indexed objectId + 1 or raw objectId depending on export;
        # check 1-indexed (oid + 1) with fallback to raw positive oid.
        for oid in gt_object_ids:
            oid_int = int(oid)
            px_1idx = int((inst_map == (oid_int + 1)).sum())
            px_0idx = int((inst_map == oid_int).sum()) if oid_int > 0 else 0
            if max(px_1idx, px_0idx) >= self.frame_cfg.eval_min_visible_pixels:
                return True
        return False

    def load_eval_ground_truth(
        self,
        sample: SingleImageVQASample,
        *,
        allow_ground_truth: bool = False,
    ) -> GroundTruthEvalRecord:
        require_ground_truth_authorization(allow_ground_truth, "ScanQASingleFrameAdapter.load_eval_ground_truth")
        if sample.split not in self._qa_cache:
            for _ in self.iter_inference_samples(sample.split):
                pass
        rec = self._qa_cache.get(sample.split, {}).get(sample.sample_id, {})
        answers = [str(a) for a in rec.get("answers", [])]
        primary = answers[0] if answers else None
        sid = sample.scene_id or str(rec.get("scene_id", ""))
        obs = self._check_eval_target_observability(sid, sample.image_path, rec.get("object_ids", []))
        if obs is True:
            cov_status = "covered_target_visible_in_frame"
        elif obs is False:
            cov_status = "limitation_target_outside_single_frame"
        else:
            cov_status = "covered_observability_unverified"

        return GroundTruthEvalRecord(
            sample_id=sample.sample_id,
            question_id=sample.question_id,
            dataset_family=self.dataset_family,
            split=sample.split,
            answer=primary,
            answers_all=answers,
            program=None,
            scene_id=sid,
            scene_metadata={
                "object_ids": rec.get("object_ids", []),
                "object_names": rec.get("object_names", []),
            },
            amodal_gt=self.load_image_amodal_gt(sample.image_id, sample.split, allow_ground_truth=True),
            benchmark_protocol=SINGLE_FRAME_SCANQA_PROTOCOL,
            comparable_to_full_3d_benchmark=False,
            coverage_status=cov_status,
            coverage_notes={
                "target_observable_in_selected_frame": obs,
                "selected_frame": sample.image_path.name,
                "frame_selection_strategy": self.frame_cfg.strategy,
                "note": (
                    "Evaluated under GraphSpaR3D single-RGB-frame ScanQA protocol; "
                    "not directly comparable to full-scene 3D RGB-D ScanQA benchmarks."
                ),
            },
        )

    def load_image_amodal_gt(
        self,
        image_id: str,
        split: str,
        *,
        allow_ground_truth: bool = False,
    ) -> Optional[ImageAmodalGroundTruth]:
        require_ground_truth_authorization(allow_ground_truth, "ScanQASingleFrameAdapter.load_image_amodal_gt")
        if "__" not in image_id:
            return None
        scene_id, frame_stem = image_id.split("__", 1)
        frame_path, _ = self.select_single_rgb_frame(scene_id)
        if frame_path is None or frame_path.stem != frame_stem:
            for cand in self.list_eligible_rgb_frames(scene_id):
                if cand.stem == frame_stem:
                    frame_path = cand
                    break
        if frame_path is None or not frame_path.is_file():
            return None

        inst_path = frame_path.parent.parent / "instance-filt" / f"{frame_stem}.png"
        if not inst_path.is_file():
            return None

        with Image.open(frame_path) as im:
            w, h = im.size
        inst_map = np.array(Image.open(inst_path))
        if inst_map.shape[:2] != (h, w):
            inst_map = cv2.resize(inst_map, (w, h), interpolation=cv2.INTER_NEAREST)

        amodal_dir = frame_path.parent.parent / "amodal-instance" / frame_stem
        objects: List[ObjectAmodalAnnotation] = []
        for inst_id in sorted(int(v) for v in np.unique(inst_map) if int(v) > 0):
            vis_mask = inst_map == inst_id
            if int(vis_mask.sum()) < self.frame_cfg.eval_min_visible_pixels:
                continue
            amo_mask = None
            if amodal_dir.is_dir():
                amo_file = amodal_dir / f"{inst_id}.png"
                if amo_file.is_file():
                    amo_arr = np.array(Image.open(amo_file).convert("L"))
                    if amo_arr.shape[:2] != (h, w):
                        amo_arr = cv2.resize(amo_arr, (w, h), interpolation=cv2.INTER_NEAREST)
                    amo_mask = amo_arr > 127
            occ_mask = (amo_mask & ~vis_mask) if amo_mask is not None else None
            ann = ObjectAmodalAnnotation(
                object_id=f"scannet_inst_{inst_id:03d}",
                category_label="scannet_object",
                visible_mask=vis_mask,
                amodal_mask=amo_mask,
                occluded_mask=occ_mask,
                visible_bbox=mask_to_xyxy_bbox(vis_mask),
                amodal_bbox=mask_to_xyxy_bbox(amo_mask) if amo_mask is not None else None,
                annotation_source="scannet_2d_instance_projection",
            )
            _, _, ann.occlusion_ratio_gt = ann.compute_areas_and_ratio()
            objects.append(ann)

        return ImageAmodalGroundTruth(
            image_id=image_id,
            image_path=frame_path,
            dataset_family=self.dataset_family,
            split=split,
            image_size=(h, w),
            objects=objects,
            annotation_quality="exact" if any(o.amodal_mask is not None for o in objects) else "visible_only",
            metadata={"protocol": SINGLE_FRAME_SCANQA_PROTOCOL, "scene_id": scene_id},
        )

    def verify_splits(self, splits: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        target_splits = tuple(splits or ("train", "val"))
        scene_sets: Dict[str, List[str]] = {}
        for sp in target_splits:
            recs = self._load_qa_records(sp)
            scene_sets[sp] = sorted({str(r["scene_id"]) for r in recs if r.get("scene_id")})
        return verify_split_disjointness(scene_sets)
