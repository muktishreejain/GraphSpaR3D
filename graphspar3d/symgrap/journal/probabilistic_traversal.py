"""Probabilistic spatial & occlusion relation traversal preserving relational ambiguity (`C2`/`C4`)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

from graphspar3d.symgrap.journal.occlusion_operations import extract_occlusion_edge_map


def traverse_relation_probabilistic(
    scene_graph: Mapping[str, Any],
    anchor_beliefs: Mapping[str, float],
    relation: str,
    *,
    min_edge_prob: float = 0.15,
    use_soft_distribution: bool = True,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], float]:
    """
    Traverse `relation` from uncertain `anchor_beliefs` without collapsing multi-target ambiguity.

    Uses noisy-OR aggregation across anchor candidates `u`:
        mu_out(v) = 1 - prod_{u != v} (1 - mu_anchor_norm(u) * P(r(u, v)))

    Returns `(target_beliefs, matched_edge_records, step_epistemic_uncertainty)`.
    """
    rel = relation.replace("in_front_of", "front_of")
    active_anchors = {u: float(p) for u, p in anchor_beliefs.items() if float(p) > 1e-4}
    if not active_anchors:
        return {}, [], 1.0

    # Normalize anchor weights when acting as a singular/compound referent distribution,
    # scaled by max anchor existence mass so weak anchors propagate lower belief.
    max_anchor = min(1.0, max(active_anchors.values()))
    sum_anchor = sum(active_anchors.values())
    norm_anchors = {u: (w / sum_anchor) * max_anchor for u, w in active_anchors.items()}

    edge_Lookup: Dict[Tuple[str, str], Tuple[float, float, str]] = {}

    if rel in ("occludes", "occluded_by"):
        occ_map = extract_occlusion_edge_map(scene_graph, direction=rel)
        for u, entries in occ_map.items():
            for v, prob, prov in entries:
                if prob >= min_edge_prob:
                    unc = float(1.0 - abs(2.0 * prob - 1.0))
                    edge_Lookup[(u, v)] = (prob, unc, prov)
    else:
        source_edges = scene_graph.get("spatial_edges", scene_graph.get("edges", []))
        for e in source_edges:
            u, v = str(e.get("source", "")), str(e.get("target", ""))
            if not u or not v or u == v:
                continue
            rprobs = e.get("relation_probs")
            if use_soft_distribution and isinstance(rprobs, Mapping) and rel in rprobs:
                prob = float(rprobs[rel])
            elif e.get("relation") == rel:
                prob = float(e.get("relation_confidence", e.get("confidence", 0.75)))
            else:
                continue
            if prob < min_edge_prob:
                continue
            unc = float(e.get("uncertainty", 1.0 - abs(2.0 * prob - 1.0)))
            prev = edge_Lookup.get((u, v))
            if prev is None or prob > prev[0]:
                edge_Lookup[(u, v)] = (prob, unc, "probabilistic_spatial_edge")

    comp_prod: Dict[str, float] = {}
    matched_records: List[Dict[str, Any]] = []
    uncertainties: List[float] = []

    for (u, v), (e_prob, e_unc, prov) in edge_Lookup.items():
        if u not in norm_anchors or v in active_anchors and len(active_anchors) == 1 and u == v:
            continue
        contrib = float(np.clip(norm_anchors[u] * e_prob, 0.0, 0.999))
        if contrib < 1e-4:
            continue
        comp_prod[v] = comp_prod.get(v, 1.0) * (1.0 - contrib)
        uncertainties.append(e_unc)
        matched_records.append({
            "source": u,
            "target": v,
            "relation": rel,
            "edge_probability": round(e_prob, 5),
            "anchor_weight": round(norm_anchors[u], 5),
            "contribution": round(contrib, 5),
            "edge_uncertainty": round(e_unc, 5),
            "provenance": prov,
        })

    target_beliefs = {v: round(float(1.0 - prod_val), 6) for v, prod_val in comp_prod.items() if (1.0 - prod_val) >= min_edge_prob}
    step_unc = float(np.mean(uncertainties)) if uncertainties else (0.35 if target_beliefs else 0.85)
    return target_beliefs, matched_records, round(step_unc, 5)
