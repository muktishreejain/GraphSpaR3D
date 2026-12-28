"""Comprehensive 3DPSG evaluator covering nodes, duplicates, missing objects, spatial relations,
separate occlusion edges, structural consistency, calibration, and downstream QA (`B0`–`B5`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from graphspar3d.datasets.base import ImageAmodalGroundTruth, require_ground_truth_authorization
from graphspar3d.musep.uncertainty.evaluation_plots import compute_binary_calibration_metrics
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.utils.umeyama_alignment import apply_alignment, umeyama_alignment


def check_graph_structural_consistency(scene_graph: Dict[str, Any]) -> Dict[str, Any]:
    """Audit antisymmetry and 3-cycle transitivity across directional spatial edges."""
    spatial_rels = ("left_of", "right_of", "front_of", "behind")
    edges = [
        e for e in scene_graph.get("spatial_edges", scene_graph.get("edges", []))
        if e.get("relation") in spatial_rels
    ]
    antisym_violations = 0
    cycle3_violations = 0
    total_checks = 0

    for rel in spatial_rels:
        pairs = {(e["source"], e["target"]) for e in edges if e.get("relation") == rel}
        adj: Dict[str, List[str]] = {}
        for u, v in pairs:
            adj.setdefault(u, []).append(v)
        for u, v in pairs:
            total_checks += 1
            if (v, u) in pairs:
                antisym_violations += 1
            for w in adj.get(v, []):
                if (w, u) in pairs:
                    cycle3_violations += 1

    denom = max(total_checks, 1)
    viol = antisym_violations + cycle3_violations
    return {
        "total_directional_edges": len(edges),
        "antisymmetry_violations": antisym_violations,
        "cycle3_violations": cycle3_violations,
        "consistency_rate": round(float(max(0.0, 1.0 - viol / float(denom))), 5),
    }


def evaluate_scene_graph_against_gt(
    scene_graph: Dict[str, Any],
    gt: ImageAmodalGroundTruth,
    *,
    pred_masks: Optional[Dict[str, np.ndarray]] = None,
    qa_pairs: Optional[Sequence[Tuple[str, str, Optional[list]]]] = None,
    allow_ground_truth: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate one predicted 3DPSG scene graph against ground-truth scene annotations.

    Computes node precision/recall, duplicate detection rate, missing-object rate,
    spatial relation accuracy, explicit occlusion-edge accuracy/F1, structural consistency,
    relation confidence calibration pairs, and optional downstream QA accuracy.
    """
    require_ground_truth_authorization(allow_ground_truth, "evaluate_scene_graph_against_gt")
    pred_nodes = scene_graph.get("nodes", [])
    gt_objs = gt.objects
    pred_masks = pred_masks or {}

    n_pred = len(pred_nodes)
    n_gt = len(gt_objs)
    cost = np.full((n_pred, n_gt), 1e6, dtype=np.float64)
    best_iou_per_pred = np.zeros(n_pred, dtype=np.float64)

    for i, pnode in enumerate(pred_nodes):
        pid = pnode["id"]
        pm = pred_masks.get(pid)
        bb = pnode.get("bbox", [0, 0, 1, 1])
        cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        for j, gobj in enumerate(gt_objs):
            if pm is not None and gobj.visible_mask is not None:
                u = int((pm | gobj.visible_mask).sum())
                iou = int((pm & gobj.visible_mask).sum()) / float(max(u, 1))
                best_iou_per_pred[i] = max(best_iou_per_pred[i], iou)
                if iou > 0.05:
                    cost[i, j] = 1.0 - iou
            elif gobj.pixel_center is not None:
                d = float(np.hypot(cx - gobj.pixel_center[0], cy - gobj.pixel_center[1]))
                if d <= 30.0:
                    cost[i, j] = d / 30.0

    ri, ci = linear_sum_assignment(cost) if (n_pred and n_gt) else (np.array([], int), np.array([], int))
    pred_to_gt: Dict[str, int] = {}
    for r, c in zip(ri, ci):
        if cost[r, c] < 1e5:
            pred_to_gt[pred_nodes[r]["id"]] = int(c)

    tp = len(pred_to_gt)
    fp = n_pred - tp
    fn = max(0, n_gt - tp)

    # Duplicate nodes: unmatched predicted nodes that still overlap some GT object (IoU >= 0.25).
    duplicates = sum(
        1 for i, pnode in enumerate(pred_nodes)
        if pnode["id"] not in pred_to_gt and best_iou_per_pred[i] >= 0.25
    )

    # Spatial relation evaluation using Umeyama-aligned GT 3D coordinates when >= 3 matched objects have 3D GT.
    spatial_hits = spatial_total = 0
    rel_cal_pairs: List[Tuple[float, int]] = []
    matched_pids = sorted(pred_to_gt.keys())

    gt_3d_available = all((gt_objs[pred_to_gt[pid]].pose_3d or {}).get("3d_coords") is not None for pid in matched_pids)
    if len(matched_pids) >= 3 and gt_3d_available:
        p_by_id = {n["id"]: n for n in pred_nodes}
        p_pts = np.stack([np.asarray(p_by_id[pid]["centroid"], dtype=np.float64) for pid in matched_pids], axis=0)
        g_pts = np.stack(
            [np.asarray(gt_objs[pred_to_gt[pid]].pose_3d["3d_coords"], dtype=np.float64) for pid in matched_pids],
            axis=0,
        )
        # Align GT camera axes to predicted camera frame so left/right & front/behind signs match camera coordinates.
        sc, rot, tr = umeyama_alignment(g_pts, p_pts, estimate_scale=True)
        g_cam = {pid: pt for pid, pt in zip(matched_pids, apply_alignment(g_pts, sc, rot, tr))}

        spatial_edges = [
            e for e in scene_graph.get("spatial_edges", scene_graph.get("edges", []))
            if e.get("relation") in ("left_of", "right_of", "front_of", "behind")
            and e.get("source") in g_cam
            and e.get("target") in g_cam
        ]
        for e in spatial_edges:
            u, v, rel = e["source"], e["target"], e["relation"]
            gu, gv = g_cam[u], g_cam[v]
            if rel == "left_of":
                ok = int(gu[0] < gv[0])
            elif rel == "right_of":
                ok = int(gu[0] > gv[0])
            elif rel == "front_of":
                ok = int(gu[2] < gv[2])
            else:
                ok = int(gu[2] > gv[2])
            spatial_total += 1
            spatial_hits += ok
            rel_cal_pairs.append((float(e.get("relation_confidence", e.get("confidence", 0.5))), ok))

    # Explicit directed occlusion-edge evaluation against GT occlusion ordering.
    gt_occ_pairs: set[Tuple[int, int]] = set()
    id_to_gidx = {g.object_id: idx for idx, g in enumerate(gt_objs)}
    for u_gid, v_gid in gt.occlusion_edges_gt:
        if u_gid in id_to_gidx and v_gid in id_to_gidx:
            gt_occ_pairs.add((id_to_gidx[u_gid], id_to_gidx[v_gid]))
    if not gt_occ_pairs:
        # Derive GT occluder -> occludee pairs from GT visible_mask(u) overlapping GT occluded_mask(v).
        for ui, gu_obj in enumerate(gt_objs):
            if gu_obj.visible_mask is None:
                continue
            for vi, gv_obj in enumerate(gt_objs):
                if ui == vi or gv_obj.occluded_mask is None:
                    continue
                if int((gu_obj.visible_mask & gv_obj.occluded_mask).sum()) >= 10:
                    gt_occ_pairs.add((ui, vi))

    pred_occ_pairs: set[Tuple[int, int]] = set()
    if "occlusion_edges" in scene_graph:
        for oe in scene_graph["occlusion_edges"]:
            u = oe.get("occluder") or oe.get("source")
            v = oe.get("occludee") or oe.get("target")
            if oe.get("relation") == "occluded_by":
                u, v = v, u
            if u in pred_to_gt and v in pred_to_gt:
                pred_occ_pairs.add((pred_to_gt[u], pred_to_gt[v]))
    else:
        for e in scene_graph.get("edges", []):
            if e.get("relation") == "occludes" and e["source"] in pred_to_gt and e["target"] in pred_to_gt:
                pred_occ_pairs.add((pred_to_gt[e["source"]], pred_to_gt[e["target"]]))
            elif e.get("relation") == "occluded_by" and e["source"] in pred_to_gt and e["target"] in pred_to_gt:
                pred_occ_pairs.add((pred_to_gt[e["target"]], pred_to_gt[e["source"]]))

    occ_tp = len(pred_occ_pairs & gt_occ_pairs)
    occ_fp = len(pred_occ_pairs - gt_occ_pairs)
    occ_fn = len(gt_occ_pairs - pred_occ_pairs)

    qa_hits = qa_total = 0
    if qa_pairs:
        reasoner = GraphReasoner(scene_graph)
        for q_text, gt_ans, gold_prog in qa_pairs:
            ans_dict, _ = reasoner.reason(q_text, gold_program=gold_prog)
            pred_ans = str(ans_dict.get("answer", "")).strip().lower()
            if pred_ans == str(gt_ans).strip().lower():
                qa_hits += 1
            qa_total += 1

    consistency = check_graph_structural_consistency(scene_graph)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "num_pred": n_pred,
        "num_gt": n_gt,
        "duplicates": duplicates,
        "spatial_hits": spatial_hits,
        "spatial_total": spatial_total,
        "occ_tp": occ_tp,
        "occ_fp": occ_fp,
        "occ_fn": occ_fn,
        "consistency_rate": consistency["consistency_rate"],
        "rel_cal_pairs": rel_cal_pairs,
        "qa_hits": qa_hits,
        "qa_total": qa_total,
        "num_unconfirmed_hypotheses": len(scene_graph.get("unconfirmed_hypotheses", [])),
    }


def aggregate_3dpsg_scene_metrics(scene_reports: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    tp = sum(r["tp"] for r in scene_reports)
    fp = sum(r["fp"] for r in scene_reports)
    fn = sum(r["fn"] for r in scene_reports)
    n_pred = sum(r["num_pred"] for r in scene_reports)
    n_gt = sum(r["num_gt"] for r in scene_reports)
    dups = sum(r["duplicates"] for r in scene_reports)

    sp_hits = sum(r["spatial_hits"] for r in scene_reports)
    sp_tot = sum(r["spatial_total"] for r in scene_reports)

    occ_tp = sum(r["occ_tp"] for r in scene_reports)
    occ_fp = sum(r["occ_fp"] for r in scene_reports)
    occ_fn = sum(r["occ_fn"] for r in scene_reports)

    qa_hits = sum(r["qa_hits"] for r in scene_reports)
    qa_tot = sum(r["qa_total"] for r in scene_reports)

    cal_pairs: List[Tuple[float, int]] = []
    for r in scene_reports:
        cal_pairs.extend(r["rel_cal_pairs"])
    cal = compute_binary_calibration_metrics([c[0] for c in cal_pairs], [c[1] for c in cal_pairs])

    node_prec = tp / float(max(tp + fp, 1))
    node_rec = tp / float(max(tp + fn, 1))
    node_f1 = (2.0 * node_prec * node_rec / (node_prec + node_rec)) if (node_prec + node_rec) else 0.0

    occ_prec = occ_tp / float(max(occ_tp + occ_fp, 1))
    occ_rec = occ_tp / float(max(occ_tp + occ_fn, 1))
    occ_f1 = (2.0 * occ_prec * occ_rec / (occ_prec + occ_rec)) if (occ_prec + occ_rec) else 0.0

    return {
        "evaluated_scenes": len(scene_reports),
        "nodes": {
            "precision": round(node_prec, 4),
            "recall": round(node_rec, 4),
            "f1": round(node_f1, 4),
            "duplicate_rate": round(dups / float(max(n_pred, 1)), 4),
            "missing_object_rate": round(fn / float(max(n_gt, 1)), 4),
        },
        "spatial_relations": {
            "accuracy": round(sp_hits / float(sp_tot), 4) if sp_tot else None,
            "evaluated_edges": sp_tot,
        },
        "occlusion_edges": {
            "precision": round(occ_prec, 4),
            "recall": round(occ_rec, 4),
            "f1": round(occ_f1, 4),
            "tp": occ_tp,
            "fp": occ_fp,
            "fn": occ_fn,
        },
        "graph_consistency": {
            "mean_consistency_rate": round(float(np.mean([r["consistency_rate"] for r in scene_reports])), 5)
            if scene_reports
            else None,
        },
        "relation_calibration": {
            "ece": cal["ece"],
            "brier_score": cal["brier_score"],
            "num_edges": cal["num_samples"],
        },
        "downstream_qa": {
            "accuracy": round(qa_hits / float(qa_tot), 4) if qa_tot else None,
            "evaluated_questions": qa_tot,
        },
    }
