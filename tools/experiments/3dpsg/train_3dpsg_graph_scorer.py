"""Train ProbabilisticSceneGraphScorer using the four-term objective L_graph on training MuSeP runs."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import set_seed
from graphspar3d.datasets.registry import build_dataset_adapter
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.psg3d.journal.losses import (
    ProbabilisticSceneGraphLoss,
    ProbabilisticSceneGraphScorer,
    SceneGraphLossWeights,
)
from graphspar3d.utils.umeyama_alignment import apply_alignment, umeyama_alignment

logger = logging.getLogger(__name__)


def _load_bool_mask(path: Path, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


def _extract_scene_training_tensors(
    idir: Path,
    gt: object,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]]:
    mpath = idir / "01_masks" / "masks.json"
    gpath = idir / "03_geometry" / "objects_3d.json"
    if not mpath.is_file() or not gpath.is_file():
        return None
    mp = json.loads(mpath.read_text(encoding="utf-8"))
    hw = (int(mp["image_size"][0]), int(mp["image_size"][1]))
    m_by_id = {m["id"]: m for m in mp.get("masks", [])}
    objs3d = json.loads(gpath.read_text(encoding="utf-8")).get("objects", {})
    pids = sorted(objs3d.keys())
    if len(pids) < 3 or len(gt.objects) < 3:
        return None

    vis_masks = {
        oid: arr
        for oid in pids
        if (arr := _load_bool_mask(idir / "01_masks" / m_by_id.get(oid, {}).get("mask_path", f"masks/{oid}_mask.png"), hw))
        is not None
    }
    am_by_id: Dict[str, dict] = {}
    am_path = idir / "01_masks" / "amodal_masks.json"
    if am_path.is_file():
        am_by_id = {o["id"]: o for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", [])}

    n = len(pids)
    cost = np.full((n, len(gt.objects)), 1e6, dtype=np.float64)
    for i, pid in enumerate(pids):
        pm = vis_masks.get(pid)
        for j, gobj in enumerate(gt.objects):
            if pm is not None and gobj.visible_mask is not None:
                u = int((pm | gobj.visible_mask).sum())
                iou = int((pm & gobj.visible_mask).sum()) / float(max(u, 1))
                if iou > 0.10:
                    cost[i, j] = 1.0 - iou
    ri, ci = linear_sum_assignment(cost)
    pidx_to_gidx = {int(r): int(c) for r, c in zip(ri, ci) if cost[r, c] < 1e5}
    if len(pidx_to_gidx) < 3:
        return None

    matched_p = sorted(pidx_to_gidx.keys())
    if not all((gt.objects[pidx_to_gidx[i]].pose_3d or {}).get("3d_coords") is not None for i in matched_p):
        return None

    p_pts = np.stack([np.asarray(objs3d[pids[i]]["centroid"], dtype=np.float64) for i in matched_p], axis=0)
    g_pts = np.stack([np.asarray(gt.objects[pidx_to_gidx[i]].pose_3d["3d_coords"], dtype=np.float64) for i in matched_p], axis=0)
    sc, rot, tr = umeyama_alignment(g_pts, p_pts, estimate_scale=True)
    g_aligned = {i: pt for i, pt in zip(matched_p, apply_alignment(g_pts, sc, rot, tr))}

    node_feats = np.zeros((n, 10), dtype=np.float32)
    y_exist = np.zeros((n,), dtype=np.float32)
    c_delta = np.zeros((n, 3), dtype=np.float32)
    z_vec = np.zeros((n,), dtype=np.float32)

    for i, pid in enumerate(pids):
        o = objs3d[pid]
        c = o.get("centroid", [0.0, 0.0, 0.0])
        e = o.get("extent", [0.1, 0.1, 0.1])
        occ_r = float((am_by_id.get(pid) or {}).get("amodal", {}).get("occlusion_ratio") or 0.0)
        node_feats[i] = [
            c[0], c[1], c[2], e[0], e[1], e[2],
            float(o.get("visibility_estimate", 1.0)),
            float(m_by_id.get(pid, {}).get("sam_score", 0.9)),
            float(o.get("geometry_reliability", 0.7)),
            occ_r,
        ]
        z_vec[i] = float(c[2])
        if i in pidx_to_gidx:
            y_exist[i] = 1.0
            c_delta[i] = np.clip(g_aligned[i] - np.asarray(c, dtype=np.float64), -0.15, 0.15)

    pair_feats = np.zeros((n, n, 10), dtype=np.float32)
    y_rel = np.zeros((n, n, 4), dtype=np.float32)
    y_occ = np.zeros((n, n), dtype=np.float32)

    k3 = np.ones((5, 5), np.uint8)
    dil = {oid: cv2.dilate(m.astype(np.uint8), k3) > 0 for oid, m in vis_masks.items()}

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ci_p = node_feats[i, :3]
            cj_p = node_feats[j, :3]
            dvec = cj_p - ci_p
            dist = float(np.linalg.norm(dvec))
            vmi, vmj = vis_masks.get(pids[i]), vis_masks.get(pids[j])
            contact = float(int((dil[pids[i]] & vmj).sum()) / float(max(int(vmj.sum()), 1))) if (pids[i] in dil and vmj is not None) else 0.0
            pair_feats[i, j] = [dvec[0], dvec[1], dvec[2], dist, 0.04, 0.05, contact, 0.0, 0.5, float(node_feats[i, 7] * node_feats[j, 7])]

            if i in g_aligned and j in g_aligned:
                gi, gj = g_aligned[i], g_aligned[j]
                y_rel[i, j, 0] = float(gi[0] < gj[0])
                y_rel[i, j, 1] = float(gi[0] > gj[0])
                y_rel[i, j, 2] = float(gi[2] < gj[2])
                y_rel[i, j, 3] = float(gi[2] > gj[2])
                gobj_i = gt.objects[pidx_to_gidx[i]]
                gobj_j = gt.objects[pidx_to_gidx[j]]
                if gobj_i.visible_mask is not None and gobj_j.occluded_mask is not None:
                    y_occ[i, j] = float(int((gobj_i.visible_mask & gobj_j.occluded_mask).sum()) >= 10)

    targets = {
        "node_exist": torch.from_numpy(y_exist),
        "centroid_target_delta": torch.from_numpy(c_delta),
        "spatial_relations": torch.from_numpy(y_rel),
        "occlusion_edges": torch.from_numpy(y_occ),
    }
    return torch.from_numpy(node_feats), torch.from_numpy(pair_feats), targets, torch.from_numpy(z_vec)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train 3DPSG ProbabilisticSceneGraphScorer with L_graph")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "experiments" / "3dpsg" / "b5_full_3dpsg.yaml")
    parser.add_argument("--musep_train_dir", type=Path, required=True)
    parser.add_argument("--dataset", type=str, default="clevr")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--val_split", type=str, default="val")
    parser.add_argument("--max_images", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_checkpoint", type=Path, default=Path("checkpoints/experiments/3dpsg/graph_scorer_best.pt"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    set_seed(args.seed)
    exp_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    base_cfg = load_merged_config(PROJECT_ROOT / "configs")
    adapter = build_dataset_adapter(args.dataset, {**base_cfg, **exp_cfg})
    adapter.verify_splits((args.train_split, args.val_split))

    scenes = []
    for img_id, _ in adapter.iter_inference_images(args.train_split, max_images=args.max_images):
        idir = args.musep_train_dir / img_id
        if not idir.is_dir():
            continue
        gt = adapter.load_image_amodal_gt(img_id, args.train_split, allow_ground_truth=True)
        if gt is None:
            continue
        item = _extract_scene_training_tensors(idir, gt)
        if item is not None:
            scenes.append(item)

    if not scenes:
        raise RuntimeError(f"No matched training scenes found under {args.musep_train_dir}")

    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    model = ProbabilisticSceneGraphScorer().to(device)
    criterion = ProbabilisticSceneGraphLoss(SceneGraphLossWeights.from_dict(exp_cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_loss = 1e9
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_losses = []
        for nf, pf, tgts, zv in scenes:
            nf_d, pf_d, zv_d = nf.to(device), pf.to(device), zv.to(device)
            tgts_d = {k: v.to(device) for k, v in tgts.items()}
            opt.zero_grad()
            preds = model(nf_d, pf_d)
            loss, brk = criterion(preds, tgts_d, refined_z=zv_d + preds["centroid_delta"][:, 2])
            loss.backward()
            opt.step()
            ep_losses.append(brk)
        mean_tot = float(np.mean([b["loss_total"] for b in ep_losses]))
        history.append({"epoch": ep, "loss_total": round(mean_tot, 5)})
        logger.info("Epoch %d/%d L_graph=%.5f", ep, args.epochs, mean_tot)
        if mean_tot < best_loss:
            best_loss = mean_tot
            args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_state_dict": model.state_dict(), "loss_weights": criterion.w.__dict__, "seed": args.seed},
                args.output_checkpoint,
            )

    args.output_checkpoint.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("Saved 3DPSG scorer checkpoint -> %s", args.output_checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
