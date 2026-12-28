"""ScanNet and ScanNet++ single-RGB-frame monocular 3D geometry supervision & evaluation adapter.

Protocol enforcement:
- Inference (`iter_inference_images`) yields ONLY individual 2D RGB color frames (`color/<frame>.jpg`).
- Ground-truth depth maps (`depth/<frame>.png`), camera intrinsics (`intrinsic/intrinsic_depth.txt`),
  and 2D instance masks (`instance-filt/<frame>.png`) are strictly gated behind `allow_ground_truth=True`
  and used exclusively for monocular depth/3D geometry supervision and post-hoc evaluation.
- Does not claim amodal mask annotations or VQA question-answer pairs (`supports_vqa=False`,
  `supports_amodal_masks_gt=False`, `supports_3d_geometry_gt=True`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from graphspar3d.datasets.base import (
    BenchmarkDatasetAdapter,
    DatasetCapabilities,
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


class ScanNetGeometryEvalAdapter(BenchmarkDatasetAdapter):
    """Single-frame RGB perception -> metric 3D geometry supervision/evaluation adapter for ScanNet & ScanNet++."""

    OFFICIAL_SPLITS = ("train", "val")

    def __init__(
        self,
        variant: str = "scannet",
        data_root: Optional[Path] = None,
        *,
        depth_scale_mm: float = 1000.0,
        frame_stride: int = 20,
    ):
        is_pp = "pp" in variant.lower() or "++" in variant.lower()
        self.dataset_family = (
            DatasetFamily.SCANNETPP_GEOMETRY_EVAL if is_pp else DatasetFamily.SCANNET_GEOMETRY_EVAL
        )
        default_dir = "ScanNetPP" if is_pp else "ScanNet"
        self.data_root = Path(data_root) if data_root else (PROJECT_ROOT / "data" / default_dir)
        self.depth_scale_mm = float(depth_scale_mm)
        self.frame_stride = max(1, int(frame_stride))

    def capabilities(self) -> DatasetCapabilities:
        return DatasetCapabilities(
            supports_vqa=False,
            supports_visible_masks_gt=True,
            supports_amodal_masks_gt=False,
            supports_occlusion_order_gt=False,
            supports_3d_geometry_gt=True,
            single_rgb_inference_only=True,
            notes=(
                "Single-RGB-frame inference with back-projected metric depth + 2D instance masks "
                "reserved strictly for monocular 3D geometry supervision and evaluation."
            ),
        )

    def _load_split_scene_ids(self, split: str) -> List[str]:
        split_txt = self.data_root / "splits" / f"scannetv2_{split}.txt"
        if split_txt.is_file():
            return [ln.strip() for ln in split_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        scenes_dir = self.data_root / "scenes"
        if not scenes_dir.is_dir():
            scenes_dir = self.data_root
        all_scenes = sorted(d.name for d in scenes_dir.iterdir() if d.is_dir() and d.name.startswith("scene"))
        # Deterministic 80/20 split fallback if split list file is absent.
        if split.lower().startswith("train"):
            return [s for idx, s in enumerate(all_scenes) if idx % 5 != 0]
        return [s for idx, s in enumerate(all_scenes) if idx % 5 == 0]

    def _scene_dir(self, scene_id: str) -> Path:
        cand = self.data_root / "scenes" / scene_id
        return cand if cand.is_dir() else (self.data_root / scene_id)

    def iter_inference_samples(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> Iterator[SingleImageVQASample]:
        raise NotImplementedError(
            f"{self.dataset_family.value} is a 3D geometry supervision/evaluation adapter without VQA questions. "
            "Use `scanqa_single_frame` for ScanQA VQA or `iter_inference_images` for MuSeP/3DPSG geometry runs."
        )

    def load_eval_ground_truth(
        self,
        sample: SingleImageVQASample,
        *,
        allow_ground_truth: bool = False,
    ) -> GroundTruthEvalRecord:
        require_ground_truth_authorization(allow_ground_truth, "ScanNetGeometryEvalAdapter.load_eval_ground_truth")
        raise NotImplementedError(f"{self.dataset_family.value} does not evaluate VQA answers.")

    def iter_inference_images(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
    ) -> Iterator[Tuple[str, Path]]:
        emitted = 0
        for scene_id in self._load_split_scene_ids(split):
            cdir = self._scene_dir(scene_id) / "color"
            if not cdir.is_dir():
                continue
            frames = sorted(list(cdir.glob("*.jpg")) + list(cdir.glob("*.png")))
            for fp in frames[:: self.frame_stride]:
                yield f"{scene_id}__{fp.stem}", fp
                emitted += 1
                if max_images is not None and emitted >= max_images:
                    return

    @staticmethod
    def _load_intrinsics(scene_dir: Path, hw: Tuple[int, int]) -> np.ndarray:
        cand = scene_dir / "intrinsic" / "intrinsic_depth.txt"
        if cand.is_file():
            rows = [
                [float(x) for x in ln.split()]
                for ln in cand.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            mat = np.asarray(rows, dtype=np.float64)
            if mat.shape[0] >= 3 and mat.shape[1] >= 3:
                return mat[:3, :3]
        h, w = hw
        fx = fy = 0.85 * float(max(h, w))
        return np.array([[fx, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)

    def load_image_amodal_gt(
        self,
        image_id: str,
        split: str,
        *,
        allow_ground_truth: bool = False,
    ) -> Optional[ImageAmodalGroundTruth]:
        require_ground_truth_authorization(allow_ground_truth, "ScanNetGeometryEvalAdapter.load_image_amodal_gt")
        if "__" not in image_id:
            return None
        scene_id, frame_stem = image_id.split("__", 1)
        sdir = self._scene_dir(scene_id)
        color_candidates = [sdir / "color" / f"{frame_stem}.jpg", sdir / "color" / f"{frame_stem}.png"]
        color_path = next((p for p in color_candidates if p.is_file()), None)
        depth_path = sdir / "depth" / f"{frame_stem}.png"
        inst_path = sdir / "instance-filt" / f"{frame_stem}.png"
        if color_path is None or not depth_path.is_file():
            return None

        depth_raw = np.array(Image.open(depth_path), dtype=np.float32)
        depth_m = depth_raw / self.depth_scale_mm
        dh, dw = depth_m.shape[:2]
        k_mat = self._load_intrinsics(sdir, (dh, dw))
        fx, fy, cx, cy = k_mat[0, 0], k_mat[1, 1], k_mat[0, 2], k_mat[1, 2]

        objs: List[ObjectAmodalAnnotation] = []
        if inst_path.is_file():
            inst_arr = np.array(Image.open(inst_path))
            if inst_arr.shape[:2] != (dh, dw):
                inst_arr = cv2.resize(inst_arr, (dw, dh), interpolation=cv2.INTER_NEAREST)
            for inst_id in sorted(int(v) for v in np.unique(inst_arr) if int(v) > 0):
                vmask = inst_arr == inst_id
                valid_z = vmask & (depth_m > 0.10) & (depth_m < 15.0)
                if int(valid_z.sum()) < 25:
                    continue
                ys, xs = np.where(valid_z)
                zs = depth_m[ys, xs].astype(np.float64)
                x3d = (xs.astype(np.float64) - cx) * zs / max(fx, 1e-5)
                y3d = (ys.astype(np.float64) - cy) * zs / max(fy, 1e-5)
                pts3d = np.stack([x3d, y3d, zs], axis=1)
                centroid = np.median(pts3d, axis=0).tolist()
                extent = (np.percentile(pts3d, 95.0, axis=0) - np.percentile(pts3d, 5.0, axis=0)).tolist()
                objs.append(
                    ObjectAmodalAnnotation(
                        object_id=f"inst_{inst_id}",
                        category_label="object",
                        visible_mask=vmask,
                        amodal_mask=None,  # Explicitly None: ScanNet 2D frames do not provide GT amodal masks.
                        visible_bbox=mask_to_xyxy_bbox(vmask),
                        pose_3d={"3d_coords": centroid, "extent_3d": extent, "scale_is_metric": True},
                    )
                )

        return ImageAmodalGroundTruth(
            image_id=image_id,
            image_path=color_path,
            dataset_family=self.dataset_family,
            split=split,
            image_size=(dh, dw),
            objects=objs,
            depth_map_gt=depth_m,
            annotation_quality="rgbd_backprojected",
            metadata={"scene_id": scene_id, "frame_stem": frame_stem, "intrinsics_3x3": k_mat.tolist()},
        )

    def verify_splits(self, splits: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        target = splits or self.OFFICIAL_SPLITS
        return verify_split_disjointness({s: set(self._load_split_scene_ids(s)) for s in target})
