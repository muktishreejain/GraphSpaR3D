"""Evaluate 3DPSG B0-B5 ablation runs across node precision/recall, duplicates, missing objects,
spatial relations, separate occlusion edges, consistency, relation calibration, and downstream QA.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.psg3d.journal.evaluation import (
    aggregate_3dpsg_scene_metrics,
    evaluate_scene_graph_against_gt,
)

logger = logging.getLogger(__name__)


def _load_mask(path: Path, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


def evaluate_3dpsg_dir(
    run_root: Path,
    dataset_name: str,
    split: str,
    base_cfg: Dict[str, Any],
    *,
    evaluate_qa: bool = True,
    max_questions_per_image: int = 10,
) -> Dict[str, Any]:
    adapter = build_dataset_adapter(dataset_name, base_cfg)
    caps = adapter.capabilities()

    qa_by_img: Dict[str, List[Tuple[str, str, Optional[list]]]] = {}
    if evaluate_qa and caps.supports_vqa:
        for sample in adapter.iter_inference_samples(split):
            img_key = sample.image_id or sample.image_path.stem
            if len(qa_by_img.get(img_key, [])) >= max_questions_per_image:
                continue
            gt_rec = adapter.load_eval_ground_truth(sample, allow_ground_truth=True)
            if gt_rec.answer is not None:
                qa_by_img.setdefault(img_key, []).append((sample.question, str(gt_rec.answer), gt_rec.program))

    scene_reports: List[Dict[str, Any]] = []
    runtimes: List[float] = []
    vram_peaks: List[float] = []

    for img_id, _ in adapter.iter_inference_images(split):
        idir = run_root / img_id
        j_sg = idir / "05_scene_graph" / "scene_graph_journal_v1_1.json"
        v1_sg = idir / "05_scene_graph" / "scene_graph.json"
        mpath = idir / "01_masks" / "masks.json"
        if not mpath.is_file() or (not j_sg.is_file() and not v1_sg.is_file()):
            continue
        gt = adapter.load_image_amodal_gt(img_id, split, allow_ground_truth=True)
        if gt is None:
            continue

        sg_data = json.loads((j_sg if j_sg.is_file() else v1_sg).read_text(encoding="utf-8"))
        mp = json.loads(mpath.read_text(encoding="utf-8"))
        hw = (int(mp["image_size"][0]), int(mp["image_size"][1]))
        pmasks = {
            m["id"]: arr
            for m in mp.get("masks", [])
            if (arr := _load_mask(idir / "01_masks" / m.get("mask_path", ""), hw)) is not None
        }

        mf = idir / "psg3d_run_manifest.json"
        if mf.is_file():
            md = json.loads(mf.read_text(encoding="utf-8"))
            runtimes.append(float(md.get("runtime_s", 0.0)))
            vram_peaks.append(float(md.get("gpu_peak_mb", 0.0)))

        rep = evaluate_scene_graph_against_gt(
            sg_data,
            gt,
            pred_masks=pmasks,
            qa_pairs=qa_by_img.get(img_id),
            allow_ground_truth=True,
        )
        scene_reports.append(rep)

    agg = aggregate_3dpsg_scene_metrics(scene_reports)
    agg["efficiency"] = {
        "mean_runtime_s": round(float(np.mean(runtimes)), 4) if runtimes else None,
        "peak_gpu_memory_mb": round(float(max(vram_peaks)), 2) if vram_peaks else None,
    }
    return agg


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 3DPSG B0-B5 scene graph ablations")
    parser.add_argument("--runs", nargs="+", required=True, help="Pairs LABEL=PATH, e.g. B0=out/B0 B5=out/B5")
    parser.add_argument("--dataset", type=str, default="clevr_spatialocc_10k")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--no_qa", action="store_true")
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    report: Dict[str, Any] = {}
    for spec in args.runs:
        if "=" not in spec:
            raise SystemExit(f"Expected LABEL=PATH, got {spec!r}")
        lbl, pstr = spec.split("=", 1)
        report[lbl] = evaluate_3dpsg_dir(
            Path(pstr).resolve(), args.dataset, args.split, base_cfg, evaluate_qa=not args.no_qa
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved 3DPSG evaluation -> %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
