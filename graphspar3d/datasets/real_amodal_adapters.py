"""Real-world single-image amodal segmentation & occlusion dataset adapters: KINS, COCOA, and D2SA.

Task honesty & modality enforcement:
- KINS, COCOA, and D2SA provide real-world RGB images with human-annotated visible and amodal masks
  (plus depth-layer / pairwise occlusion ordering in COCOA).
- None of KINS, COCOA, or D2SA provides VQA question-answer pairs or metric 3D object poses.
  Their `capabilities()` explicitly declare `supports_vqa=False` and `supports_3d_geometry_gt=False`,
  and `iter_inference_samples` raises `NotImplementedError` rather than fabricating questions.
- Single-image inference (`iter_inference_images`) yields ONLY the raw RGB image path; all visible/amodal
  annotations remain strictly gated behind `allow_ground_truth=True`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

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
    decode_polygon_or_rle_mask,
    mask_to_xyxy_bbox,
    require_ground_truth_authorization,
    verify_split_disjointness,
)
from graphspar3d.paths import PROJECT_ROOT


class _BaseCocoAmodalAdapter(BenchmarkDatasetAdapter):
    """Shared COCO-style amodal JSON indexing without leaking annotations into inference."""

    OFFICIAL_SPLITS: Tuple[str, ...] = ("train", "val")

    def __init__(self, data_root: Path):
        self.data_root = Path(data_root)
        self._index_cache: Dict[str, Tuple[Dict[str, dict], Dict[str, List[dict]], Dict[int, str]]] = {}

    def _resolve_split_files(self, split: str) -> Tuple[Path, Path]:
        raise NotImplementedError

    def _load_split_index(self, split: str) -> Tuple[Dict[str, dict], Dict[str, List[dict]], Dict[int, str]]:
        if split in self._index_cache:
            return self._index_cache[split]
        ann_json, img_dir = self._resolve_split_files(split)
        if not ann_json.is_file():
            raise FileNotFoundError(f"{self.dataset_family.value} annotation file not found: {ann_json}")
        raw = json.loads(ann_json.read_text(encoding="utf-8"))
        cats = {int(c["id"]): str(c.get("name", f"cat_{c['id']}")) for c in raw.get("categories", [])}
        imgs_by_key: Dict[str, dict] = {}
        int_to_key: Dict[int, str] = {}
        for im in raw.get("images", []):
            fname = str(im["file_name"])
            stem = Path(fname).stem
            im_entry = {**im, "_resolved_path": img_dir / fname}
            imgs_by_key[stem] = im_entry
            int_to_key[int(im["id"])] = stem

        anns_by_key: Dict[str, List[dict]] = {k: [] for k in imgs_by_key}
        for ann in raw.get("annotations", []):
            ikey = int_to_key.get(int(ann["image_id"]))
            if ikey is not None:
                anns_by_key[ikey].append(ann)

        self._index_cache[split] = (imgs_by_key, anns_by_key, cats)
        return imgs_by_key, anns_by_key, cats

    def iter_inference_samples(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> Iterator[SingleImageVQASample]:
        raise NotImplementedError(
            f"{self.dataset_family.value} is a real-world amodal segmentation & occlusion dataset and does "
            "not provide natural-language VQA pairs. Use `iter_inference_images` for perception/occlusion runs."
        )

    def load_eval_ground_truth(
        self,
        sample: SingleImageVQASample,
        *,
        allow_ground_truth: bool = False,
    ) -> GroundTruthEvalRecord:
        require_ground_truth_authorization(allow_ground_truth, f"{self.__class__.__name__}.load_eval_ground_truth")
        raise NotImplementedError(f"{self.dataset_family.value} does not support VQA question evaluation.")

    def iter_inference_images(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
    ) -> Iterator[Tuple[str, Path]]:
        imgs_by_key, _, _ = self._load_split_index(split)
        emitted = 0
        for img_id in sorted(imgs_by_key.keys()):
            p = Path(imgs_by_key[img_id]["_resolved_path"])
            if not p.is_file():
                continue
            yield img_id, p
            emitted += 1
            if max_images is not None and emitted >= max_images:
                break

    def verify_splits(self, splits: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        target_splits = splits or [s for s in self.OFFICIAL_SPLITS if self._resolve_split_files(s)[0].is_file()]
        mapping = {}
        for s in target_splits:
            imgs_by_key, _, _ = self._load_split_index(s)
            mapping[s] = set(imgs_by_key.keys())
        return verify_split_disjointness(mapping)


class KINSDatasetAdapter(_BaseCocoAmodalAdapter):
    """
    KITTI INStance (KINS) real-world driving amodal instance segmentation adapter.

    Expected directory structure under `data/KINS/`:
      - `annotations/update_train_2020.json` (or `instances_train.json`)
      - `annotations/update_test_2020.json` (or `instances_val.json`)
      - `training/image_2/*.png` and `testing/image_2/*.png`
    """

    dataset_family = DatasetFamily.KINS
    OFFICIAL_SPLITS = ("train", "val")

    def __init__(self, data_root: Optional[Path] = None):
        super().__init__(data_root or (PROJECT_ROOT / "data" / "KINS"))

    def capabilities(self) -> DatasetCapabilities:
        return DatasetCapabilities(
            supports_vqa=False,
            supports_visible_masks_gt=True,
            supports_amodal_masks_gt=True,
            supports_occlusion_order_gt=True,
            supports_3d_geometry_gt=False,
            single_rgb_inference_only=True,
            notes="Real-world driving visible (`inmodal_seg`) and amodal (`segmentation`) instance annotations.",
        )

    def _resolve_split_files(self, split: str) -> Tuple[Path, Path]:
        s = split.lower().strip()
        ann_dir = self.data_root / "annotations"
        if s == "train":
            cand = ann_dir / "update_train_2020.json"
            ann = cand if cand.is_file() else (ann_dir / "instances_train.json")
            img_dir = self.data_root / "training" / "image_2"
            if not img_dir.is_dir():
                img_dir = self.data_root / "images" / "train"
        else:
            cand = ann_dir / "update_test_2020.json"
            ann = cand if cand.is_file() else (ann_dir / "instances_val.json")
            img_dir = self.data_root / "testing" / "image_2"
            if not img_dir.is_dir():
                img_dir = self.data_root / "images" / "val"
        return ann, img_dir

    def load_image_amodal_gt(
        self,
        image_id: str,
        split: str,
        *,
        allow_ground_truth: bool = False,
    ) -> Optional[ImageAmodalGroundTruth]:
        require_ground_truth_authorization(allow_ground_truth, "KINSDatasetAdapter.load_image_amodal_gt")
        imgs_by_key, anns_by_key, cats = self._load_split_index(split)
        im = imgs_by_key.get(image_id)
        if im is None:
            return None
        img_path = Path(im["_resolved_path"])
        if "height" in im and "width" in im:
            hw = (int(im["height"]), int(im["width"]))
        else:
            with Image.open(img_path) as pil_im:
                hw = (pil_im.height, pil_im.width)

        objs: List[ObjectAmodalAnnotation] = []
        for idx, ann in enumerate(anns_by_key.get(image_id, [])):
            amo = decode_polygon_or_rle_mask(ann.get("segmentation") or ann.get("a_segm"), hw)
            vis = decode_polygon_or_rle_mask(ann.get("inmodal_seg") or ann.get("i_segm") or ann.get("visible_mask"), hw)
            if vis is None and amo is not None:
                vis = amo.copy()
            if amo is not None and vis is not None:
                amo = amo | vis
                occ = amo & (~vis)
                amo_area = max(int(amo.sum()), 1)
                ratio = float(np.clip(1.0 - (int(vis.sum()) / float(amo_area)), 0.0, 1.0))
            else:
                occ = None
                ratio = None
            cat_lbl = cats.get(int(ann.get("category_id", 0)), "vehicle")
            objs.append(
                ObjectAmodalAnnotation(
                    object_id=str(ann.get("id", f"kins_{idx}")),
                    category_label=cat_lbl,
                    attributes={"category": cat_lbl},
                    visible_mask=vis,
                    amodal_mask=amo,
                    occluded_mask=occ,
                    visible_bbox=mask_to_xyxy_bbox(vis) if vis is not None else None,
                    amodal_bbox=mask_to_xyxy_bbox(amo) if amo is not None else None,
                    occlusion_ratio_gt=ratio,
                    layer_order_gt=int(ann["ico_id"]) if "ico_id" in ann else None,
                )
            )
        return ImageAmodalGroundTruth(
            image_id=image_id,
            image_path=img_path,
            dataset_family=self.dataset_family,
            split=split,
            image_size=hw,
            objects=objs,
            annotation_quality="exact",
        )


class COCOADatasetAdapter(BenchmarkDatasetAdapter):
    """
    COCO-Amodal (COCOA) layered occlusion & amodal segmentation adapter.

    Expected directory structure under `data/COCOA/`:
      - `annotations/COCO_amodal_train2014.json`
      - `annotations/COCO_amodal_val2014.json`
      - `train2014/*.jpg` and `val2014/*.jpg` (or `images/{train2014,val2014}`)
    """

    dataset_family = DatasetFamily.COCOA
    OFFICIAL_SPLITS = ("train", "val")

    def __init__(self, data_root: Optional[Path] = None):
        self.data_root = Path(data_root) if data_root else (PROJECT_ROOT / "data" / "COCOA")
        self._cache: Dict[str, Tuple[Dict[str, dict], Dict[str, dict]]] = {}

    def capabilities(self) -> DatasetCapabilities:
        return DatasetCapabilities(
            supports_vqa=False,
            supports_visible_masks_gt=True,
            supports_amodal_masks_gt=True,
            supports_occlusion_order_gt=True,
            supports_3d_geometry_gt=False,
            single_rgb_inference_only=True,
            notes="COCO-Amodal layered regions with visible/amodal masks, `occlude_rate`, and pairwise depth-layer order.",
        )

    def _load_split(self, split: str) -> Tuple[Dict[str, dict], Dict[str, dict]]:
        if split in self._cache:
            return self._cache[split]
        s = "train2014" if split.lower().startswith("train") else "val2014"
        ann_path = self.data_root / "annotations" / f"COCO_amodal_{s}.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"COCOA annotation file not found: {ann_path}")
        img_dir = self.data_root / s
        if not img_dir.is_dir():
            img_dir = self.data_root / "images" / s

        raw = json.loads(ann_path.read_text(encoding="utf-8"))
        imgs_by_key: Dict[str, dict] = {}
        int_to_key: Dict[int, str] = {}
        for im in raw.get("images", []):
            fname = str(im["file_name"])
            stem = Path(fname).stem
            imgs_by_key[stem] = {**im, "_resolved_path": img_dir / fname}
            int_to_key[int(im["id"])] = stem

        ann_by_key: Dict[str, dict] = {}
        for ann in raw.get("annotations", []):
            k = int_to_key.get(int(ann["image_id"]))
            if k is not None:
                ann_by_key[k] = ann
        self._cache[split] = (imgs_by_key, ann_by_key)
        return imgs_by_key, ann_by_key

    def iter_inference_samples(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
        max_questions: Optional[int] = None,
    ) -> Iterator[SingleImageVQASample]:
        raise NotImplementedError("COCOA does not contain VQA question-answer pairs; use `iter_inference_images`.")

    def load_eval_ground_truth(
        self,
        sample: SingleImageVQASample,
        *,
        allow_ground_truth: bool = False,
    ) -> GroundTruthEvalRecord:
        require_ground_truth_authorization(allow_ground_truth, "COCOADatasetAdapter.load_eval_ground_truth")
        raise NotImplementedError("COCOA does not contain VQA question-answer pairs.")

    def iter_inference_images(
        self,
        split: str,
        *,
        max_images: Optional[int] = None,
    ) -> Iterator[Tuple[str, Path]]:
        imgs_by_key, _ = self._load_split(split)
        emitted = 0
        for img_id in sorted(imgs_by_key.keys()):
            p = Path(imgs_by_key[img_id]["_resolved_path"])
            if not p.is_file():
                continue
            yield img_id, p
            emitted += 1
            if max_images is not None and emitted >= max_images:
                break

    def load_image_amodal_gt(
        self,
        image_id: str,
        split: str,
        *,
        allow_ground_truth: bool = False,
    ) -> Optional[ImageAmodalGroundTruth]:
        require_ground_truth_authorization(allow_ground_truth, "COCOADatasetAdapter.load_image_amodal_gt")
        imgs_by_key, ann_by_key = self._load_split(split)
        im = imgs_by_key.get(image_id)
        if im is None:
            return None
        hw = (int(im["height"]), int(im["width"]))
        ann = ann_by_key.get(image_id, {})
        regions = ann.get("regions", [])

        objs: List[ObjectAmodalAnnotation] = []
        for idx, reg in enumerate(regions):
            if bool(reg.get("isStuff", False)):
                continue
            amo = decode_polygon_or_rle_mask(reg.get("segmentation"), hw)
            vis = decode_polygon_or_rle_mask(reg.get("visible_mask"), hw)
            if vis is None and amo is not None:
                # Derive visible mask by subtracting foreground layers (`order` smaller = nearer).
                reg_order = int(reg.get("order", idx))
                fg_union = np.zeros(hw, dtype=bool)
                for jdx, other in enumerate(regions):
                    if int(other.get("order", jdx)) < reg_order:
                        o_amo = decode_polygon_or_rle_mask(other.get("segmentation"), hw)
                        if o_amo is not None:
                            fg_union |= o_amo
                vis = amo & (~fg_union)
            if amo is not None and vis is not None:
                amo = amo | vis
                occ = amo & (~vis)
                ratio = float(reg.get("occlude_rate", 1.0 - (int(vis.sum()) / float(max(int(amo.sum()), 1)))))
            else:
                occ = None
                ratio = float(reg["occlude_rate"]) if "occlude_rate" in reg else None
            lbl = str(reg.get("name", "object"))
            objs.append(
                ObjectAmodalAnnotation(
                    object_id=f"cocoa_{idx}",
                    category_label=lbl,
                    attributes={"category": lbl},
                    visible_mask=vis,
                    amodal_mask=amo,
                    occluded_mask=occ,
                    visible_bbox=mask_to_xyxy_bbox(vis) if vis is not None else None,
                    amodal_bbox=mask_to_xyxy_bbox(amo) if amo is not None else None,
                    occlusion_ratio_gt=ratio,
                    layer_order_gt=int(reg.get("order", idx)),
                )
            )

        # Extract ground-truth directed occlusion edges `(occluder_id, occludee_id)` from overlapping amodal masks + layer order.
        occ_edges: List[Tuple[str, str]] = []
        for i, oa in enumerate(objs):
            for j, ob in enumerate(objs):
                if i == j or oa.amodal_mask is None or ob.amodal_mask is None:
                    continue
                if (oa.layer_order_gt or 0) < (ob.layer_order_gt or 0):
                    # oa is in front of ob; check if oa overlaps ob's hidden region
                    if ob.occluded_mask is not None and int((oa.amodal_mask & ob.occluded_mask).sum()) >= 10:
                        occ_edges.append((oa.object_id, ob.object_id))

        return ImageAmodalGroundTruth(
            image_id=image_id,
            image_path=Path(im["_resolved_path"]),
            dataset_family=self.dataset_family,
            split=split,
            image_size=hw,
            objects=objs,
            occlusion_edges_gt=occ_edges,
            annotation_quality="exact",
        )

    def verify_splits(self, splits: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        target_splits = splits or self.OFFICIAL_SPLITS
        mapping = {}
        for s in target_splits:
            imgs, _ = self._load_split(s)
            mapping[s] = set(imgs.keys())
        return verify_split_disjointness(mapping)


class D2SADatasetAdapter(_BaseCocoAmodalAdapter):
    """
    D2S Amodal (D2SA) retail/industrial dense occlusion dataset adapter.

    Expected directory structure under `data/D2SA/`:
      - `annotations/D2S_amodal_training_rot0.json` (or `D2S_amodal_augmented.json`)
      - `annotations/D2S_amodal_validation.json`
      - `images/*.jpg`
    """

    dataset_family = DatasetFamily.D2SA
    OFFICIAL_SPLITS = ("train", "val")

    def __init__(self, data_root: Optional[Path] = None, *, use_augmented_train: bool = False):
        super().__init__(data_root or (PROJECT_ROOT / "data" / "D2SA"))
        self.use_augmented_train = use_augmented_train

    def capabilities(self) -> DatasetCapabilities:
        return DatasetCapabilities(
            supports_vqa=False,
            supports_visible_masks_gt=True,
            supports_amodal_masks_gt=True,
            supports_occlusion_order_gt=False,
            supports_3d_geometry_gt=False,
            single_rgb_inference_only=True,
            notes="D2S Amodal visible (`visible_mask`) and amodal (`segmentation`) RLE/polygon annotations.",
        )

    def _resolve_split_files(self, split: str) -> Tuple[Path, Path]:
        ann_dir = self.data_root / "annotations"
        img_dir = self.data_root / "images"
        if split.lower().startswith("train"):
            fname = "D2S_amodal_augmented.json" if self.use_augmented_train else "D2S_amodal_training_rot0.json"
            return ann_dir / fname, img_dir
        return ann_dir / "D2S_amodal_validation.json", img_dir

    def load_image_amodal_gt(
        self,
        image_id: str,
        split: str,
        *,
        allow_ground_truth: bool = False,
    ) -> Optional[ImageAmodalGroundTruth]:
        require_ground_truth_authorization(allow_ground_truth, "D2SADatasetAdapter.load_image_amodal_gt")
        imgs_by_key, anns_by_key, cats = self._load_split_index(split)
        im = imgs_by_key.get(image_id)
        if im is None:
            return None
        hw = (int(im["height"]), int(im["width"]))
        objs: List[ObjectAmodalAnnotation] = []
        for idx, ann in enumerate(anns_by_key.get(image_id, [])):
            amo = decode_polygon_or_rle_mask(ann.get("segmentation"), hw)
            vis = decode_polygon_or_rle_mask(ann.get("visible_mask") or ann.get("inmodal_seg"), hw)
            if vis is None and amo is not None:
                vis = amo.copy()
            if amo is not None and vis is not None:
                amo = amo | vis
                occ = amo & (~vis)
                ratio = float(
                    ann.get("occlude_rate", np.clip(1.0 - (int(vis.sum()) / float(max(int(amo.sum()), 1))), 0.0, 1.0))
                )
            else:
                occ = None
                ratio = None
            cat_lbl = cats.get(int(ann.get("category_id", 0)), "product")
            objs.append(
                ObjectAmodalAnnotation(
                    object_id=str(ann.get("id", f"d2sa_{idx}")),
                    category_label=cat_lbl,
                    attributes={"category": cat_lbl},
                    visible_mask=vis,
                    amodal_mask=amo,
                    occluded_mask=occ,
                    visible_bbox=mask_to_xyxy_bbox(vis) if vis is not None else None,
                    amodal_bbox=mask_to_xyxy_bbox(amo) if amo is not None else None,
                    occlusion_ratio_gt=ratio,
                )
            )
        return ImageAmodalGroundTruth(
            image_id=image_id,
            image_path=Path(im["_resolved_path"]),
            dataset_family=self.dataset_family,
            split=split,
            image_size=hw,
            objects=objs,
            annotation_quality="exact",
        )
