"""CLEVR, CLEVR-CoGenT, and CLEVR-SpatialOcc-10K dataset adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.datasets.base import (
    BenchmarkDatasetAdapter,
    DatasetFamily,
    GroundTruthEvalRecord,
    ImageAmodalGroundTruth,
    ObjectAmodalAnnotation,
    SingleImageVQASample,
    decode_rle_mask,
    mask_to_xyxy_bbox,
    require_ground_truth_authorization,
    verify_split_disjointness,
)
from graphspar3d.paths import PROJECT_ROOT


class ClevrDatasetAdapter(BenchmarkDatasetAdapter):
    """
    Adapter for CLEVR v1.0, CLEVR-CoGenT v1.0, and CLEVR-SpatialOcc-10K.

    Inference methods yield only RGB image paths and natural-language questions.
    Scene JSON and synthetic/pre-rendered amodal masks are isolated behind allow_ground_truth=True.
    """

    OFFICIAL_SPLITS = {
        DatasetFamily.CLEVR: ("train", "val", "test"),
        DatasetFamily.CLEVR_COGENT: ("trainA", "valA", "valB", "testA", "testB"),
        DatasetFamily.CLEVR_SPATIALOCC_10K: ("val", "valB"),
    }

    def __init__(
        self,
        variant: str = "clevr",
        *,
        clevr_config: Optional[Dict[str, Any]] = None,
        data_root: Optional[Path] = None,
        questions_override: Optional[Path] = None,
        amodal_annotations_dir: Optional[Path] = None,
        allow_analytic_amodal_gt: bool = True,
    ):
        v = variant.lower().strip()
        if v in ("clevr", "clevr_v1"):
            self.dataset_family = DatasetFamily.CLEVR
            self._base_dataset = "clevr"
        elif v in ("cogent", "clevr_cogent"):
            self.dataset_family = DatasetFamily.CLEVR_COGENT
            self._base_dataset = "cogent"
        elif v in ("clevr_spatialocc_10k", "spatialocc_10k"):
            self.dataset_family = DatasetFamily.CLEVR_SPATIALOCC_10K
            self._base_dataset = "clevr"
        else:
            raise ValueError(f"Unsupported CLEVR variant: {variant!r}")

        self.cfg = dict(clevr_config or load_clevr_config())
        if data_root is not None:
            ds_cfg = dict(self.cfg.get("dataset", {}))
            if self._base_dataset == "cogent":
                ds_cfg["cogent_root"] = str(Path(data_root))
            else:
                ds_cfg["clevr_root"] = str(Path(data_root))
                ds_cfg["data_root"] = str(Path(data_root))
            self.cfg["dataset"] = ds_cfg

        self.questions_override = Path(questions_override) if questions_override else None
        self.amodal_annotations_dir = Path(amodal_annotations_dir) if amodal_annotations_dir else None
        self.allow_analytic_amodal_gt = allow_analytic_amodal_gt
        self._scenes_cache: Dict[str, Dict[str, dict]] = {}
        self._questions_cache: Dict[str, Dict[str, dict]] = {}

    def _dataset_for_split(self, split: str) -> str:
        if split in ("trainA", "valA", "valB", "testA", "testB"):
            return "cogent"
        return self._base_dataset

    def _resolve_split_paths(self, split: str) -> Tuple[Path, Path, Optional[Path]]:
        ds = self._dataset_for_split(split)
        images_dir, questions_path, scenes_path = resolve_paths(ds, split, self.cfg)
        if self.questions_override is not None:
            questions_path = self.questions_override
        elif self.dataset_family == DatasetFamily.CLEVR_SPATIALOCC_10K:
            default_sq = (
                PROJECT_ROOT / "outputs" / ("cogent_spatialocc_10k" if ds == "cogent" else "clevr_spatialocc_10k") / "spatialquestions.json"
            )
            if default_sq.is_file():
                questions_path = default_sq
        return images_dir, questions_path, scenes_path

    def _load_questions_raw(self, split: str) -> List[dict]:
        _, questions_path, _ = self._resolve_split_paths(split)
        if not questions_path.is_file():
            return []
        payload = json.loads(questions_path.read_text(encoding="utf-8"))
        return list(payload.get("questions", []))

    def iter_inference_images(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
    ) -> Iterator[Tuple[str, Path]]:
        images_dir, questions_path, _ = self._resolve_split_paths(split)
        seen: List[Tuple[str, Path]] = []
        if self.dataset_family == DatasetFamily.CLEVR_SPATIALOCC_10K and questions_path.is_file():
            seen_names = set()
            for q in self._load_questions_raw(split):
                fn = q.get("image_filename")
                if not fn or fn in seen_names:
                    continue
                p = images_dir / fn
                if p.is_file():
                    seen_names.add(fn)
                    seen.append((Path(fn).stem, p))
        elif images_dir.is_dir():
            for p in sorted(images_dir.glob("*.png")):
                seen.append((p.stem, p))

        if max_images is not None:
            seen = seen[:max_images]
        yield from seen

    def iter_inference_samples(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> Iterator[SingleImageVQASample]:
        images_dir, _, _ = self._resolve_split_paths(split)
        questions = self._load_questions_raw(split)
        allowed_images: Optional[set] = None
        if max_images is not None:
            ordered_imgs: List[str] = []
            seen_imgs: set = set()
            for q in questions:
                fn = q.get("image_filename", "")
                if fn and fn not in seen_imgs and (images_dir / fn).is_file():
                    seen_imgs.add(fn)
                    ordered_imgs.append(fn)
                    if len(ordered_imgs) >= max_images:
                        break
            allowed_images = set(ordered_imgs)

        emitted = 0
        q_index_map: Dict[str, dict] = {}
        for idx, q in enumerate(questions):
            fn = q.get("image_filename", "")
            if not fn:
                continue
            if allowed_images is not None and fn not in allowed_images:
                continue
            img_path = images_dir / fn
            if not img_path.is_file():
                continue
            qid = str(q.get("qid") or q.get("question_index") or f"{split}_{idx:06d}")
            sample_id = f"{self.dataset_family.value}:{split}:{qid}"
            q_index_map[sample_id] = q
            yield SingleImageVQASample(
                sample_id=sample_id,
                dataset_family=self.dataset_family,
                split=split,
                image_path=img_path,
                image_id=Path(fn).stem,
                question=str(q["question"]),
                question_id=qid,
                category=q.get("category") or q.get("question_family_index"),
                protocol_metadata={"image_filename": fn},
            )
            emitted += 1
            if max_questions is not None and emitted >= max_questions:
                break
        self._questions_cache[split] = q_index_map

    def _scenes_by_image_id(self, split: str) -> Dict[str, dict]:
        if split in self._scenes_cache:
            return self._scenes_cache[split]
        _, _, scenes_path = self._resolve_split_paths(split)
        by_id: Dict[str, dict] = {}
        if scenes_path is not None and scenes_path.is_file():
            payload = json.loads(scenes_path.read_text(encoding="utf-8"))
            for scene in payload.get("scenes", []):
                fn = scene.get("image_filename", "")
                stem = Path(fn).stem if fn else f"CLEVR_{split}_{int(scene.get('image_index', 0)):06d}"
                by_id[stem] = scene
        self._scenes_cache[split] = by_id
        return by_id

    def load_eval_ground_truth(
        self,
        sample: SingleImageVQASample,
        *,
        allow_ground_truth: bool = False,
    ) -> GroundTruthEvalRecord:
        require_ground_truth_authorization(allow_ground_truth, "ClevrDatasetAdapter.load_eval_ground_truth")
        if sample.split not in self._questions_cache:
            for _ in self.iter_inference_samples(sample.split):
                pass
        q = self._questions_cache.get(sample.split, {}).get(sample.sample_id, {})
        scenes = self._scenes_by_image_id(sample.split)
        scene = scenes.get(sample.image_id, {})
        ans = q.get("answer")
        ans_str = str(ans) if ans is not None else None
        return GroundTruthEvalRecord(
            sample_id=sample.sample_id,
            question_id=sample.question_id,
            dataset_family=self.dataset_family,
            split=sample.split,
            answer=ans_str,
            answers_all=[ans_str] if ans_str is not None else [],
            program=q.get("program"),
            scene_id=sample.image_id,
            scene_metadata=scene,
            amodal_gt=self.load_image_amodal_gt(sample.image_id, sample.split, allow_ground_truth=True),
            benchmark_protocol="clevr_single_rgb",
            comparable_to_full_3d_benchmark=True,
        )

    def load_image_amodal_gt(
        self,
        image_id: str,
        split: str,
        *,
        allow_ground_truth: bool = False,
    ) -> Optional[ImageAmodalGroundTruth]:
        require_ground_truth_authorization(allow_ground_truth, "ClevrDatasetAdapter.load_image_amodal_gt")
        images_dir, _, _ = self._resolve_split_paths(split)
        image_path = images_dir / f"{image_id}.png"
        scenes = self._scenes_by_image_id(split)
        scene = scenes.get(image_id)

        # 1. Check pre-rendered external amodal annotation JSON/PNGs if provided.
        if self.amodal_annotations_dir is not None:
            ann_file = self.amodal_annotations_dir / split / f"{image_id}.json"
            if ann_file.is_file():
                return self._load_prerendered_amodal_json(ann_file, image_id, image_path, split)

        # 2. Check embedded mask/amodal RLE fields inside extended CLEVR scene JSON if present.
        if scene and any("mask" in o or "amodal_mask" in o for o in scene.get("objects", [])):
            return self._load_embedded_rle_scene_gt(scene, image_id, image_path, split)

        # 3. Derive synthetic 3D-primitive projected amodal & z-buffered visible masks from CLEVR scene metadata.
        if scene and self.allow_analytic_amodal_gt and image_path.is_file():
            from graphspar3d.musep.amodal.clevr_amodal_supervision import derive_clevr_amodal_targets

            return derive_clevr_amodal_targets(
                image_path=image_path,
                scene=scene,
                split=split,
                dataset_family=self.dataset_family,
                allow_ground_truth=True,
            )
        return None

    def _load_prerendered_amodal_json(
        self,
        ann_file: Path,
        image_id: str,
        image_path: Path,
        split: str,
    ) -> ImageAmodalGroundTruth:
        payload = json.loads(ann_file.read_text(encoding="utf-8"))
        h, w = payload.get("image_size", [320, 480])
        objects: List[ObjectAmodalAnnotation] = []
        for idx, rec in enumerate(payload.get("objects", [])):
            vis = self._decode_mask_field(rec.get("visible_mask"), ann_file.parent, (h, w))
            amo = self._decode_mask_field(rec.get("amodal_mask"), ann_file.parent, (h, w))
            occ = (amo & ~vis) if (amo is not None and vis is not None) else None
            ann = ObjectAmodalAnnotation(
                object_id=str(rec.get("id", f"gt_{idx:02d}")),
                category_label=str(rec.get("shape", rec.get("category", "object"))),
                attributes={k: rec[k] for k in ("size", "color", "shape", "material") if k in rec},
                visible_mask=vis,
                amodal_mask=amo,
                occluded_mask=occ,
                visible_bbox=mask_to_xyxy_bbox(vis) if vis is not None else None,
                amodal_bbox=mask_to_xyxy_bbox(amo) if amo is not None else None,
                annotation_source="prerendered_amodal_gt",
            )
            _, _, ann.occlusion_ratio_gt = ann.compute_areas_and_ratio()
            objects.append(ann)
        return ImageAmodalGroundTruth(
            image_id=image_id,
            image_path=image_path,
            dataset_family=self.dataset_family,
            split=split,
            image_size=(int(h), int(w)),
            objects=objects,
            annotation_quality="exact",
        )

    def _load_embedded_rle_scene_gt(
        self,
        scene: dict,
        image_id: str,
        image_path: Path,
        split: str,
    ) -> ImageAmodalGroundTruth:
        if image_path.is_file():
            with Image.open(image_path) as im:
                w, h = im.size
        else:
            h, w = 320, 480
        objects: List[ObjectAmodalAnnotation] = []
        for idx, obj in enumerate(scene.get("objects", [])):
            vis_raw = obj.get("visible_mask") or obj.get("mask")
            amo_raw = obj.get("amodal_mask")
            vis = decode_rle_mask(vis_raw, (h, w)) if isinstance(vis_raw, dict) else None
            amo = decode_rle_mask(amo_raw, (h, w)) if isinstance(amo_raw, dict) else None
            occ = (amo & ~vis) if (amo is not None and vis is not None) else None
            px = obj.get("pixel_coords")
            ann = ObjectAmodalAnnotation(
                object_id=f"gt_{idx:02d}",
                category_label=str(obj.get("shape", "object")),
                attributes={k: obj[k] for k in ("size", "color", "shape", "material") if k in obj},
                visible_mask=vis,
                amodal_mask=amo,
                occluded_mask=occ,
                visible_bbox=mask_to_xyxy_bbox(vis) if vis is not None else None,
                amodal_bbox=mask_to_xyxy_bbox(amo) if amo is not None else None,
                pixel_center=(float(px[0]), float(px[1])) if px else None,
                annotation_source="embedded_rle_gt",
            )
            _, _, ann.occlusion_ratio_gt = ann.compute_areas_and_ratio()
            objects.append(ann)
        return ImageAmodalGroundTruth(
            image_id=image_id,
            image_path=image_path,
            dataset_family=self.dataset_family,
            split=split,
            image_size=(h, w),
            objects=objects,
            annotation_quality="exact" if any(o.amodal_mask is not None for o in objects) else "visible_only",
        )

    @staticmethod
    def _decode_mask_field(
        val: Any,
        base_dir: Path,
        shape: Tuple[int, int],
    ) -> Optional[np.ndarray]:
        if val is None:
            return None
        if isinstance(val, dict):
            return decode_rle_mask(val, shape)
        if isinstance(val, str):
            p = base_dir / val
            if p.is_file():
                arr = np.array(Image.open(p).convert("L"))
                if arr.shape != shape:
                    import cv2

                    arr = cv2.resize(arr, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
                return arr > 127
        return None

    def verify_splits(self, splits: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        target_splits = tuple(splits or self.OFFICIAL_SPLITS[self.dataset_family])
        split_ids: Dict[str, List[str]] = {}
        for sp in target_splits:
            images_dir, _, _ = self._resolve_split_paths(sp)
            if images_dir.is_dir():
                split_ids[sp] = [p.name for p in sorted(images_dir.glob("*.png"))]
            else:
                split_ids[sp] = []
        return verify_split_disjointness(split_ids)
