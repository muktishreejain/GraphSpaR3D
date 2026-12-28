"""Run 3DPSG journal ablations (B0-B5 and component ablations) over MuSeP single-image perception runs."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import psutil
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import set_seed
from graphspar3d.psg3d.journal.stage05_journal_scene_graph import (
    Journal3DPSGConfig,
    Stage05JournalSceneGraph,
)

logger = logging.getLogger(__name__)

SUITE_B_CONFIGS: Dict[str, str] = {
    "B0": "configs/experiments/3dpsg/b0_original_3dpsg.yaml",
    "B1": "configs/experiments/3dpsg/b1_probabilistic_association.yaml",
    "B2": "configs/experiments/3dpsg/b2_explicit_occlusion_edges.yaml",
    "B3": "configs/experiments/3dpsg/b3_adaptive_refinement.yaml",
    "B4": "configs/experiments/3dpsg/b4_missing_object_hypotheses.yaml",
    "B5": "configs/experiments/3dpsg/b5_full_3dpsg.yaml",
    "B1_comp_no_occluder_veto": "configs/experiments/3dpsg/b1_comp_no_occluder_veto.yaml",
    "B3_comp_no_cycle_breaking": "configs/experiments/3dpsg/b3_comp_no_cycle_breaking.yaml",
}


def _prepare_isolated_scene_dir(src_musep_dir: Path, dst_run_dir: Path) -> None:
    """Copy Stage 01-04 MuSeP outputs into an isolated ablation directory without mutating upstream runs."""
    dst_run_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("01_masks", "02_attributes", "03_geometry", "04_object_registry"):
        s = src_musep_dir / sub
        d = dst_run_dir / sub
        if s.is_dir() and not d.is_dir():
            shutil.copytree(s, d)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 3DPSG B0-B5 scene graph ablations")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--suite", nargs="+", default=None, choices=sorted(SUITE_B_CONFIGS.keys()))
    parser.add_argument("--musep_runs_dir", type=Path, required=True, help="Directory of per-image MuSeP outputs")
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.config is None and not args.suite:
        raise SystemExit("Provide either --config <yaml> or --suite B0 B1 B2 B3 B4 B5")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg_paths: List[Path] = []
    if args.config is not None:
        cfg_paths.append(args.config.resolve())
    if args.suite:
        for bid in args.suite:
            cfg_paths.append((PROJECT_ROOT / SUITE_B_CONFIGS[bid]).resolve())

    src_dirs = sorted(
        d for d in args.musep_runs_dir.resolve().iterdir()
        if d.is_dir() and (d / "01_masks" / "masks.json").is_file() and (d / "03_geometry" / "objects_3d.json").is_file()
    )
    if args.max_images is not None:
        src_dirs = src_dirs[: args.max_images]

    proc = psutil.Process()
    for cfg_path in cfg_paths:
        exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        psg_cfg = Journal3DPSGConfig.from_dict(exp_cfg)
        set_seed(args.seed)
        builder = Stage05JournalSceneGraph(psg_cfg)

        ab_root = (args.output_root.resolve() / psg_cfg.ablation_id) if args.suite else args.output_root.resolve()
        ab_root.mkdir(parents=True, exist_ok=True)

        for idx, sdir in enumerate(src_dirs, start=1):
            rdir = ab_root / sdir.name
            manifest_p = rdir / "psg3d_run_manifest.json"
            if manifest_p.is_file() and not args.force:
                continue
            _prepare_isolated_scene_dir(sdir, rdir)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            j_sg = builder.run_on_directory(rdir, skip_visualization=True)
            dt = round(time.perf_counter() - t0, 4)
            vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
            ram_mb = round(proc.memory_info().rss / (1024**2), 2)
            manifest_p.write_text(
                json.dumps(
                    {
                        "ablation_id": psg_cfg.ablation_id,
                        "image_id": sdir.name,
                        "num_verified_nodes": j_sg.get("num_nodes", 0),
                        "num_spatial_edges": len(j_sg.get("spatial_edges", [])),
                        "num_occlusion_edges": len(j_sg.get("occlusion_edges", [])),
                        "num_unconfirmed_hypotheses": len(j_sg.get("unconfirmed_hypotheses", [])),
                        "runtime_s": dt,
                        "gpu_peak_mb": vram_mb,
                        "ram_rss_mb": ram_mb,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            logger.info("[%s %d/%d] Built 3DPSG for %s (%.3fs)", psg_cfg.ablation_id, idx, len(src_dirs), sdir.name, dt)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
