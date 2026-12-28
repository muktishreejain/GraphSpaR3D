"""Uncertainty-Aware Graph Chain-of-Thought generator (`experiment/explainability/uncertainty-explanations`).

Remains 100% grounded in the symbolic execution trace and explicitly communicates:
1. Directly observed objects (`evidence_source = observed_rgb`)
2. Partially visible / occluded objects (with occlusion severity/ratio)
3. Inferred properties (amodal completion & hidden 3D geometry completion)
4. Uncertain relations traversed
5. Supporting evidence nodes and directed edges
6. Alternative interpretations across graph hypotheses

Never alters or overrides the symbolic answer.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from graphspar3d.symgrap.graph_cot import build_graph_cot


def _node_desc(node: Mapping[str, Any]) -> str:
    sz = node.get("size", "")
    col = node.get("color", "unknown")
    mat = node.get("material", "")
    shp = node.get("shape", node.get("label", "object"))
    parts = [str(x) for x in (sz, col, mat, shp) if x and str(x) != "unknown"]
    return f"{node.get('id')} ({' '.join(parts)})"


def build_uncertainty_aware_graph_cot(
    scene_graph: Mapping[str, Any],
    trace_dict: Mapping[str, Any],
    answer_dict: Mapping[str, Any],
    *,
    enabled: bool = True,
) -> Dict[str, Any]:
    """Build structured + natural-language Uncertainty-Aware Graph-CoT from trace and graph."""
    base_cot = build_graph_cot(dict(trace_dict), dict(answer_dict))
    symbolic_answer = str(answer_dict.get("answer", "unknown"))

    if not enabled:
        return {
            **base_cot,
            "schema_version": "1.1-journal",
            "uncertainty_aware": False,
            "locked_symbolic_answer": symbolic_answer,
        }

    nodes_by_id = {str(n["id"]): n for n in scene_graph.get("nodes", [])}
    prov = trace_dict.get("evidence_provenance") or answer_dict.get("evidence_provenance") or {}
    used_ids = list(trace_dict.get("used_node_ids") or [])
    if not used_ids:
        for st in trace_dict.get("steps", []):
            for nid in list(st.get("input_nodes", [])) + list(st.get("output_nodes", [])):
                if nid in nodes_by_id and nid not in used_ids:
                    used_ids.append(nid)

    direct_objs: List[Dict[str, Any]] = []
    partial_objs: List[Dict[str, Any]] = []
    inferred_props: List[Dict[str, Any]] = []

    for nid in used_ids:
        nd = nodes_by_id.get(nid, {"id": nid})
        vis = float(nd.get("visibility", 1.0))
        tier = nd.get("observation_tier") or ("directly_observed" if vis >= 0.85 else "partially_observed")
        desc = _node_desc(nd)
        if tier == "directly_observed":
            direct_objs.append({"id": nid, "description": desc, "visibility": round(vis, 3)})
        else:
            partial_objs.append({"id": nid, "description": desc, "visibility": round(vis, 3), "tier": tier})
            inferred_props.append({
                "object_id": nid,
                "property": "amodal_mask_and_hidden_3d_centroid",
                "evidence_type": "inferred_with_uncertainty",
                "note": f"{desc} is partially occluded (visibility={vis:.2f}); hidden extent/centroid were inferred rather than directly observed.",
            })

    used_edges = list(trace_dict.get("used_edges", []))
    uncertain_rels = [
        e for e in used_edges if float(e.get("edge_uncertainty", 0.0)) >= 0.35
    ]

    ans_dist = answer_dict.get("answer_distribution") or {}
    alternatives = [
        {"candidate_answer": k, "posterior_probability": round(float(v), 4)}
        for k, v in ans_dist.items()
        if str(k) != str(answer_dict.get("best_candidate_answer", symbolic_answer)) and float(v) >= 0.08
    ]
    world_hyps = [
        h for h in trace_dict.get("graph_hypotheses", [])
        if str(h.get("top_answer")) != str(answer_dict.get("best_candidate_answer", symbolic_answer))
    ]

    # Build grounded step-by-step rationale lines citing exact node IDs and edge probabilities.
    enriched_steps: List[Dict[str, Any]] = []
    rationale_lines: List[str] = []
    for idx, st in enumerate(trace_dict.get("steps", []), start=1):
        op = str(st.get("operation", "step"))
        in_ids = list(st.get("input_nodes", []))
        out_ids = list(st.get("output_nodes", []))
        m_edges = list(st.get("matched_edges", []))

        if m_edges:
            edge_clauses = [
                f"{e['source']} --[{e['relation']} (p={e['edge_probability']:.2f}, unc={e['edge_uncertainty']:.2f})]--> {e['target']}"
                for e in m_edges[:4]
            ]
            thought = f"Execute `{op}` from {in_ids} -> {out_ids} via edges: {'; '.join(edge_clauses)}."
        elif "answer_distribution" in st:
            top_items = ", ".join(f"{k}:{v:.2f}" for k, v in list(st["answer_distribution"].items())[:3])
            thought = f"Aggregate `{op}` posterior distribution: {{{top_items}}}."
        else:
            thought = st.get("description") or f"Execute `{op}` yielding objects {out_ids}."

        enriched_steps.append({
            "step": idx,
            "operation": op,
            "thought": thought,
            "input_nodes": in_ids,
            "output_nodes": out_ids,
            "matched_edges": m_edges,
        })
        rationale_lines.append(f"Step {idx}: {thought}")

    if direct_objs:
        rationale_lines.append(
            "Observed evidence: " + ", ".join(o["description"] for o in direct_objs) + " directly visible in the RGB image."
        )
    if partial_objs:
        rationale_lines.append(
            "Partially visible / inferred evidence: "
            + ", ".join(f"{o['description']} (vis={o['visibility']:.2f})" for o in partial_objs)
            + " involved inferred hidden regions tracked separately from observed pixels."
        )
    if uncertain_rels:
        rationale_lines.append(
            "Uncertain relations: "
            + ", ".join(f"{e['source']} {e['relation']} {e['target']} (unc={e['edge_uncertainty']:.2f})" for e in uncertain_rels)
            + "."
        )
    if alternatives:
        rationale_lines.append(
            "Alternative interpretations: "
            + ", ".join(f"'{a['candidate_answer']}' (p={a['posterior_probability']:.2f})" for a in alternatives)
            + "."
        )
    if answer_dict.get("abstained"):
        rationale_lines.append(
            f"Decision: ABSTAIN (`{symbolic_answer}`) because {answer_dict.get('abstention_reason')}; "
            f"highest-scoring unverified candidate was '{answer_dict.get('best_candidate_answer')}'."
        )
    else:
        rationale_lines.append(
            f"Final symbolic answer: {symbolic_answer} (calibrated confidence={float(answer_dict.get('confidence', 0.5)):.3f})."
        )

    return {
        "schema_version": "1.1-journal",
        "uncertainty_aware": True,
        "question": trace_dict.get("question", ""),
        "locked_symbolic_answer": symbolic_answer,
        "final_answer": symbolic_answer,
        "abstained": bool(answer_dict.get("abstained", False)),
        "confidence": answer_dict.get("confidence"),
        "epistemic_uncertainty": answer_dict.get("epistemic_uncertainty"),
        "num_steps": len(enriched_steps),
        "steps": enriched_steps,
        "provenance_breakdown": {
            "directly_observed_objects": direct_objs,
            "partially_visible_objects": partial_objs,
            "inferred_properties": inferred_props,
            "uncertain_relations": uncertain_rels,
            "supporting_node_ids": used_ids,
            "supporting_edges": used_edges,
            "alternative_answers": alternatives,
            "alternative_graph_worlds": world_hyps,
            "raw_provenance": prov,
        },
        "summary": "\n".join(rationale_lines),
    }
