"""Super-CLEVR-3D dataset adapter (parts, 3D poses, and occlusion relationships)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from graphspar3d.datasets.base import (
    BenchmarkDatasetAdapter,
    DatasetFamily,
    GroundTruthEvalRecord,
    ImageAmodalGroundTruth,
    ObjectAmodalAnnotation,
    PartMaskAnnotation,
    SingleImageVQASample,
    decode_rle_mask,
    mask_to_xyxy_bbox,
    require_ground_truth_authorization,
    verify_split_disjointness,
)
from graphspar3d.paths import PROJECT_ROOT


def classify_super_clevr_3d_question(question: str, program: Optional[List[dict]] = None) -> str:
    """Tag Super-CLEVR-3D questions by core reasoning capability (parts, 3D pose, occlusion, spatial)."""
    q = question.lower()
    fn_names = " ".join(str(step.get("function", step.get("type", ""))) for step in (program or [])).lower()
    if "part" in fn_names or any(tok in q for tok in ("wheel", "door", "wing", "handle", "seat", "part of", "headlight", "tail")):
        return "object_parts"
    if "pose" in fn_names or "orient" in fn_names or any(
        tok in q for tok in ("facing", "oriented", "orientation", "direction", "pointed", "turned", "pose")
    ):
        return "pose_3d"
    if "occlud" in fn_names or any(tok in q for tok in ("occlud", "partially hidden", "blocked by", "obscured")):
        return "occlusion"
    return "spatial_3d"


class SuperClevr3DAdapter(BenchmarkDatasetAdapter):
    """
    Dataset loader for Super-CLEVR-3D preserving official splits and evaluation protocol.

    Supports single-RGB inference while isolating object/part visible & amodal masks
    and 3D pose annotations strictly for training or ground-truth evaluation.
    """

    dataset_family = DatasetFamily.SUPER_CLEVR_3D
    OFFICIAL_SPLITS = ("train", "val", "test")

    def __init__(
        self,
        data_root: Optional[Path] = None,
        *,
        questions_subdir: str = "questions",
        scenes_subdir: str = "scenes",
        images_subdir: str = "images",
        amodal_masks_subdir: str = "amodal_masks",
    ):
        self.data_root = Path(data_root) if data_root else (PROJECT_ROOT / "data" / "Super_CLEVR_3D")
        self.questions_subdir = questions_subdir
        self.scenes_subdir = scenes_subdir
        self.images_subdir = images_subdir
        self.amodal_masks_subdir = amodal_masks_subdir
        self._questions_cache: Dict[str, Dict[str, dict]] = {}
        self._scenes_cache: Dict[str, Dict[str, dict]] = {}

    def _resolve_images_dir(self, split: str) -> Path:
        split_dir = self.data_root / self.images_subdir / split
        if split_dir.is_dir():
            return split_dir
        return self.data_root / self.images_subdir

    def _resolve_questions_file(self, split: str) -> Optional[Path]:
        qdir = self.data_root / self.questions_subdir
        candidates = [
            qdir / f"superCLEVR_3D_questions_{split}.json",
            qdir / f"superCLEVR_questions_{split}.json",
            qdir / f"questions_{split}.json",
            qdir / f"{split}_questions.json",
        ]
        for c in candidates:
            if c.is_file():
                return c
        return None

    def _resolve_scenes_file(self, split: str) -> Optional[Path]:
        sdir = self.data_root / self.scenes_subdir
        candidates = [
            sdir / f"superCLEVR_3D_scenes_{split}.json",
            sdir / f"superCLEVR_scenes_{split}.json",
            sdir / f"scenes_{split}.json",
            sdir / f"{split}_scenes.json",
        ]
        for c in candidates:
            if c.is_file():
                return c
        return None

    def _load_questions_list(self, split: str) -> List[dict]:
        qpath = self._resolve_questions_file(split)
        if qpath is None:
            return []
        payload = json.loads(qpath.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return list(payload.get("questions", []))
        if isinstance(payload, list):
            return payload
        return []

    def _load_scenes_by_image_id(self, split: str) -> Dict[str, dict]:
        if split in self._scenes_cache:
            return self._scenes_cache[split]
        spath = self._resolve_scenes_file(split)
        by_id: Dict[str, dict] = {}
        if spath is not None:
            payload = json.loads(spath.read_text(encoding="utf-8"))
            scenes = payload.get("scenes", payload if isinstance(payload, list) else [])
            for sc in scenes:
                fn = sc.get("image_filename", "")
                stem = Path(fn).stem if fn else f"superCLEVR_{split}_{int(sc.get('image_index', 0)):06d}"
                by_id[stem] = sc
        self._scenes_cache[split] = by_id
        return by_id

    def iter_inference_images(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
    ) -> Iterator[Tuple[str, Path]]:
        img_dir = self._resolve_images_dir(split)
        questions = self._load_questions_list(split)
        items: List[Tuple[str, Path]] = []
        if questions:
            seen: set = set()
            for q in questions:
                fn = q.get("image_filename", "")
                if not fn or fn in seen:
                    continue
                p = img_dir / fn
                if p.is_file():
                    seen.add(fn)
                    items.append((Path(fn).stem, p))
        elif img_dir.is_dir():
            for p in sorted(img_dir.glob("*.png")):
                if split in p.name or (self.data_root / self.images_subdir / split).is_dir():
                    items.append((p.stem, p))
        if max_images is not None:
            items = items[:max_images]
        yield from items

    def iter_inference_samples(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> Iterator[SingleImageVQASample]:
        img_dir = self._resolve_images_dir(split)
        questions = self._load_questions_list(split)
        allowed_imgs: Optional[set] = None
        if max_images is not None:
            allowed_imgs = {img_id for img_id, _ in self.iter_inference_images(split, max_images=max_images)}

        q_map: Dict[str, dict] = {}
        emitted = 0
        for idx, q in enumerate(questions):
            fn = q.get("image_filename", "")
            img_id = Path(fn).stem if fn else f"superCLEVR_{split}_{int(q.get('image_index', idx)):06d}"
            if allowed_imgs is not None and img_id not in allowed_imgs:
                continue
            img_path = img_dir / (fn or f"{img_id}.png")
            if not img_path.is_file():
                continue
            qid = str(q.get("question_id", q.get("question_index", f"{split}_{idx:06d}")))
            sample_id = f"super_clevr_3d:{split}:{qid}"
            q_map[sample_id] = q
            category = q.get("question_type") or classify_super_clevr_3d_question(
                str(q["question"]), q.get("program"),
            )
            yield SingleImageVQASample(
                sample_id=sample_id,
                dataset_family=self.dataset_family,
                split=split,
                image_path=img_path,
                image_id=img_id,
                question=str(q["question"]),
                question_id=qid,
                category=str(category),
                protocol_metadata={"image_filename": img_path.name, "official_split": split},
            )
            emitted += 1
            if max_questions is not None and emitted >= max_questions:
                break
        self._questions_cache[split] = q_map

    def load_eval_ground_truth(
        self,
        sample: SingleImageVQASample,
        *,
        allow_ground_truth: bool = False,
    ) -> GroundTruthEvalRecord:
        require_ground_truth_authorization(allow_ground_truth, "SuperClevr3DAdapter.load_eval_ground_truth")
        if sample.split not in self._questions_cache:
            for _ in self.iter_inference_samples(sample.split):
                pass
        q = self._questions_cache.get(sample.split, {}).get(sample.sample_id, {})
        scene = self._load_scenes_by_image_id(sample.split).get(sample.image_id, {})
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
            benchmark_protocol="super_clevr_3d_official_single_rgb",
            comparable_to_full_3d_benchmark=True,
        )

    def load_image_amodal_gt(
        self,
        image_id: str,
        split: str,
        *,
        allow_ground_truth: bool = False,
    ) -> Optional[ImageAmodalGroundTruth]:
        require_ground_truth_authorization(allow_ground_truth, "SuperClevr3DAdapter.load_image_amodal_gt")
        img_dir = self._resolve_images_dir(split)
        image_path = img_dir / f"{image_id}.png"
        scene = self._load_scenes_by_image_id(split).get(image_id)
        if scene is None:
            return None

        if image_path.is_file():
            with Image.open(image_path) as im:
                w, h = im.size
        else:
            h = int(scene.get("height", 480))
            w = int(scene.get("width", 640))

        obj_masks_dict = scene.get("obj_mask_box", scene.get("object_masks", {}))
        amodal_dir = self.data_root / self.amodal_masks_subdir / split / image_id
        objects: List[ObjectAmodalAnnotation] = []

        for idx, obj in enumerate(scene.get("objects", [])):
            vis_mask = self._extract_mask(obj.get("mask") or obj.get("visible_mask"), (h, w))
            if vis_mask is None and isinstance(obj_masks_dict, dict):
                entry = obj_masks_dict.get(str(idx)) or obj_masks_dict.get(idx)
                if isinstance(entry, list) and len(entry) >= 2 and isinstance(entry[1], dict):
                    vis_mask = decode_rle_mask(entry[1], (h, w))
                elif isinstance(entry, dict):
                    vis_mask = self._extract_mask(entry.get("mask", entry), (h, w))

            amo_mask = self._extract_mask(obj.get("amodal_mask"), (h, w))
            if amo_mask is None and amodal_dir.is_dir():
                cand = amodal_dir / f"obj_{idx:02d}_amodal.png"
                if cand.is_file():
                    amo_mask = np.array(Image.open(cand).convert("L")) > 127

            occ_mask = (amo_mask & ~vis_mask) if (amo_mask is not None and vis_mask is not None) else None

            parts: List[PartMaskAnnotation] = []
            raw_parts = obj.get("parts", {})
            if isinstance(raw_parts, dict):
                for pname, pval in raw_parts.items():
                    pm_vis = self._extract_mask(pval.get("mask") if isinstance(pval, dict) else pval, (h, w))
                    pm_amo = self._extract_mask(pval.get("amodal_mask") if isinstance(pval, dict) else None, (h, w))
                    parts.append(PartMaskAnnotation(part_name=str(pname), visible_mask=pm_vis, amodal_mask=pm_amo))

            pose_3d = {
                k: obj[k]
                for k in ("3d_coords", "rotation", "pose_degree", "direction", "azimuth", "elevation")
                if k in obj
            } or None
            px = obj.get("pixel_coords")
            ann = ObjectAmodalAnnotation(
                object_id=f"gt_{idx:02d}",
                category_label=str(obj.get("shape", obj.get("class", "object"))),
                attributes={k: obj[k] for k in ("size", "color", "shape", "material", "super_class") if k in obj},
                visible_mask=vis_mask,
                amodal_mask=amo_mask,
                occluded_mask=occ_mask,
                visible_bbox=mask_to_xyxy_bbox(vis_mask) if vis_mask is not None else None,
                amodal_bbox=mask_to_xyxy_bbox(amo_mask) if amo_mask is not None else None,
                occlusion_ratio_gt=float(obj["occlusion_ratio"]) if "occlusion_ratio" in obj else None,
                pixel_center=(float(px[0]), float(px[1])) if isinstance(px, (list, tuple)) and len(px) >= 2 else None,
                pose_3d=pose_3d,
                parts=parts,
                annotation_source="super_clevr_3d_gt",
            )
            _, _, ann.occlusion_ratio_gt = ann.compute_areas_and_ratio()
            objects.append(ann)

        quality = "exact" if any(o.amodal_mask is not None for o in objects) else "visible_only"
        return ImageAmodalGroundTruth(
            image_id=image_id,
            image_path=image_path,
            dataset_family=self.dataset_family,
            split=split,
            image_size=(h, w),
            objects=objects,
            annotation_quality=quality,
        )

    @staticmethod
    def _extract_mask(raw: Any, shape: Tuple[int, int]) -> Optional[np.ndarray]:
        if raw is None:
            return None
        if isinstance(raw, dict) and "counts" in raw:
            return decode_rle_mask(raw, shape)
        return None

    def verify_splits(self, splits: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        target_splits = tuple(splits or self.OFFICIAL_SPLITS)
        split_ids: Dict[str, List[str]] = {}
        for sp in target_splits:
            qs = self._load_questions_list(sp)
            if qs:
                split_ids[sp] = sorted({str(q.get("image_filename", "")) for q in qs if q.get("image_filename")})
            else:
                split_ids[sp] = [img_id for img_id, _ in self.iter_inference_images(sp)]
        return verify_split_disjointness(split_ids)
