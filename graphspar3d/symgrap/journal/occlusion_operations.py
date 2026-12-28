"""Occlusion-aware symbolic operations distinguishing observed evidence from inferred regions
and unconfirmed missing-object hypotheses (`experiment/symgrap/occlusion-reasoning`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

import numpy as np


def extract_occlusion_edge_map(
    scene_graph: Mapping[str, Any],
    *,
    direction: str = "occludes",
) -> Dict[str, List[Tuple[str, float, str]]]:
    """
    Build adjacency `src -> [(tgt, probability, provenance), ...]` strictly from explicit
    `occlusion_edges` when present (falling back to legacy `occludes`/`occluded_by` edges in B0).

    Never conflates general `front_of` / `behind` spatial relations with occlusion edges.
    """
    adj: Dict[str, List[Tuple[str, float, str]]] = {}
    if "occlusion_edges" in scene_graph and scene_graph["occlusion_edges"]:
        for oe in scene_graph["occlusion_edges"]:
            u = oe.get("occluder") or oe.get("source")
            v = oe.get("occludee") or oe.get("target")
            if oe.get("relation") == "occluded_by":
                u, v = v, u
            if not u or not v:
                continue
            prob = float(oe.get("occlusion_probability", oe.get("confidence", 0.5)))
            amo_active = bool((oe.get("supporting_amodal_evidence") or {}).get("active", False))
            prov = "observed_plus_inferred_amodal" if amo_active else "observed_boundary_and_depth"
            if direction == "occludes":
                adj.setdefault(str(u), []).append((str(v), prob, prov))
            else:
                adj.setdefault(str(v), []).append((str(u), prob, prov))
        return adj

    for e in scene_graph.get("edges", []):
        rel = e.get("relation")
        u, v = str(e.get("source", "")), str(e.get("target", ""))
        prob = float(e.get("relation_confidence", e.get("confidence", 0.5)))
        if direction == "occludes" and rel == "occludes":
            adj.setdefault(u, []).append((v, prob, "legacy_occlusion_edge"))
        elif direction == "occludes" and rel == "occluded_by":
            adj.setdefault(v, []).append((u, prob, "legacy_occlusion_edge"))
        elif direction == "occluded_by" and rel == "occluded_by":
            adj.setdefault(u, []).append((v, prob, "legacy_occlusion_edge"))
        elif direction == "occluded_by" and rel == "occludes":
            adj.setdefault(v, []).append((u, prob, "legacy_occlusion_edge"))
    return adj


def node_occlusion_degree_belief(node: Mapping[str, Any]) -> Tuple[float, str]:
    """
    Estimate `P(node is occluded)` and evidence source (`observed_visibility` vs `inferred_amodal_ratio`).
    """
    unc = node.get("decoupled_uncertainties") or {}
    vis = float(node.get("visibility", 1.0))
    tier = str(node.get("observation_tier", ""))

    if tier == "plausible_unconfirmed":
        return float(node.get("existence_probability", 0.35)), "plausible_unconfirmed_hypothesis"

    occ_score = float(np.clip(1.0 - vis, 0.0, 1.0))
    amo_u = (unc.get("amodal_completion_uncertainty") or {})
    if amo_u.get("active"):
        # Smooth soft threshold around 0.08 occlusion ratio using amodal confidence.
        amo_conf = float(amo_u.get("calibrated_amodal_confidence", 0.75))
        prob_occluded = float(1.0 / (1.0 + np.exp(-(occ_score - 0.08) / 0.05)))
        return float(np.clip(prob_occluded * (0.5 + 0.5 * amo_conf), 0.0, 0.995)), "inferred_amodal_ratio"

    prob_occluded = float(1.0 / (1.0 + np.exp(-(occ_score - 0.12) / 0.06)))
    return prob_occluded, "observed_visibility_score"


def query_most_occluded_distribution(nodes_by_id: Mapping[str, dict], pool_beliefs: Mapping[str, float]) -> Dict[str, float]:
    """Compute soft argmax probability distribution over which object in `pool_beliefs` is most occluded."""
    scores: Dict[str, float] = {}
    for nid, w in pool_beliefs.items():
        if w <= 1e-4 or nid not in nodes_by_id:
            continue
        nd = nodes_by_id[nid]
        occ_deg = max(0.0, 1.0 - float(nd.get("visibility", 1.0)))
        scores[nid] = float(w) * occ_deg

    if not scores:
        return {}
    keys = sorted(scores.keys())
    vals = np.array([scores[k] for k in keys], dtype=np.float64)
    shifted = (vals - vals.max()) / 0.08
    exps = np.exp(np.clip(shifted, -30.0, 0.0))
    probs = exps / max(float(exps.sum()), 1e-12)
    return {k: float(p) for k, p in zip(keys, probs)}


def query_hidden_hypotheses_behind(
    scene_graph: Mapping[str, Any],
    occluder_beliefs: Mapping[str, float],
) -> List[Dict[str, Any]]:
    """
    Retrieve conservative `unconfirmed_hypotheses` associated with queried front occluders.

    Explicitly tags results as `verified_node=False` and `observation_tier="plausible_unconfirmed"`.
    """
    out: List[Dict[str, Any]] = []
    for hyp in scene_graph.get("unconfirmed_hypotheses", []):
        occ_id = str(hyp.get("occluder_node_id", ""))
        w_occ = float(occluder_beliefs.get(occ_id, 0.0))
        if w_occ <= 0.05:
            continue
        joint_p = float(w_occ * float(hyp.get("existence_probability", 0.0)))
        out.append({
            **hyp,
            "conditioned_probability": round(joint_p, 5),
            "verified_node": False,
            "observation_tier": "plausible_unconfirmed",
        })
    return out
