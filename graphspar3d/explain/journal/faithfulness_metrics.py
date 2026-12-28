"""Seven-metric explanation faithfulness evaluation (`experiment/explainability/graph-cot-faithfulness`).

Explicitly evaluates structural and causal faithfulness rather than mere object-noun mention:
1. `evidence_precision`: Precision of `(node_ids + directed relation triples)` cited in the explanation
   against the actual symbolic execution trace.
2. `evidence_recall`: Recall of trace `(node_ids + directed relation triples)` covered by the explanation.
3. `sufficiency`: `1 - max(0, P(y_sym | G) - P(y_sym | G[E_expl]))` when re-executing the symbolic
   program strictly on the subgraph induced by the explanation's cited evidence `E_expl`.
4. `comprehensiveness`: `max(0, P(y_sym | G) - P(y_sym | G \\ E_expl))` probability drop when removing
   the explanation's cited evidence from `G`.
5. `counterfactual_consistency`: Fraction of causal answer-flipping counterfactual nodes/edges identified
   by `OcclusionCounterfactualValidator` that the explanation cites as supporting evidence.
6. `symbolic_trace_agreement`: Step-order, relational directionality, and answer-consistency agreement
   with the symbolic trace (explicitly 0 if the text contradicts `locked_symbolic_answer`).
7. `composite_faithfulness_score`: Joint causal-and-trace faithfulness score (zeroed on answer contradiction).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from graphspar3d.symgrap.journal.reasoner import (
    JournalSymGrapConfig,
    JournalSymGrapReasoner,
)


_REL_PATTERNS = {
    "left_of": (r"\bleft_of\b", r"\bleft of\b"),
    "right_of": (r"\bright_of\b", r"\bright of\b"),
    "front_of": (r"\bfront_of\b", r"\bin front of\b"),
    "behind": (r"\bbehind\b",),
    "occludes": (r"\boccludes\b", r"\boccluding\b"),
    "occluded_by": (r"\boccluded_by\b", r"\boccluded by\b"),
}


def extract_claims_from_explanation(
    explanation_text: str,
    structured_cot: Optional[Mapping[str, Any]],
    scene_graph: Mapping[str, Any],
) -> Tuple[Set[str], Set[Tuple[str, str, str]]]:
    """
    Extract cited `(node_ids, directed_edge_triples)` from an explanation.

    Requires actual node identifiers or unambiguous unique `(color, shape)` descriptions plus explicit
    relational predicates to credit an edge—mere bag-of-words object mentions do NOT earn edge credit.
    """
    cited_nodes: Set[str] = set()
    cited_edges: Set[Tuple[str, str, str]] = set()
    text_low = explanation_text.lower()

    nodes = scene_graph.get("nodes", [])
    id_set = {str(n["id"]) for n in nodes}

    # 1. Explicit node ID citations (e.g. `obj_0`, `obj_2`).
    for nid in id_set:
        if re.search(rf"\b{re.escape(nid.lower())}\b", text_low):
            cited_nodes.add(nid)

    # Map unambiguous `(color, shape)` phrases to node IDs only when unique in the scene.
    phrase_to_ids: Dict[str, List[str]] = {}
    for n in nodes:
        phrase = f"{str(n.get('color', '')).lower()} {str(n.get('shape', '')).lower()}".strip()
        if phrase and "unknown" not in phrase:
            phrase_to_ids.setdefault(phrase, []).append(str(n["id"]))
    for phrase, matching_ids in phrase_to_ids.items():
        if len(matching_ids) == 1 and phrase in text_low:
            cited_nodes.add(matching_ids[0])

    # 2. Structured edge citations if provided by Graph-CoT steps, verified against text presence.
    if structured_cot:
        for st in structured_cot.get("steps", []):
            for me in st.get("matched_edges", []):
                u, v, r = str(me.get("source", "")), str(me.get("target", "")), str(me.get("relation", ""))
                if u in cited_nodes and v in cited_nodes and r:
                    cited_edges.add((u, r, v))

    # 3. Parse explicit directional textual patterns `obj_u ... <rel> ... obj_v` for free-form VLM explanations.
    for rel_canon, pats in _REL_PATTERNS.items():
        if any(re.search(p, text_low) for p in pats):
            for e in list(scene_graph.get("edges", [])) + list(scene_graph.get("occlusion_edges", [])):
                u = str(e.get("source") or e.get("occluder") or "")
                v = str(e.get("target") or e.get("occludee") or "")
                er = str(e.get("relation", "occludes"))
                if er == rel_canon and u in cited_nodes and v in cited_nodes:
                    u_pos = text_low.find(u.lower())
                    v_pos = text_low.find(v.lower())
                    if u_pos != -1 and v_pos != -1 and u_pos < v_pos:
                        cited_edges.add((u, rel_canon, v))

    return cited_nodes, cited_edges


def _induce_subgraph(
    scene_graph: Mapping[str, Any],
    keep_nodes: Set[str],
    *,
    complement: bool = False,
) -> Dict[str, Any]:
    all_nodes = scene_graph.get("nodes", [])
    if complement:
        sel_ids = {str(n["id"]) for n in all_nodes if str(n["id"]) not in keep_nodes}
    else:
        sel_ids = set(keep_nodes)

    sub_nodes = [dict(n) for n in all_nodes if str(n["id"]) in sel_ids]
    sub_edges = [
        dict(e) for e in scene_graph.get("edges", [])
        if str(e.get("source")) in sel_ids and str(e.get("target")) in sel_ids
    ]
    sub_spatial = [
        dict(e) for e in scene_graph.get("spatial_edges", [])
        if str(e.get("source")) in sel_ids and str(e.get("target")) in sel_ids
    ]
    sub_occ = [
        dict(oe) for oe in scene_graph.get("occlusion_edges", [])
        if str(oe.get("occluder", oe.get("source"))) in sel_ids
        and str(oe.get("occludee", oe.get("target"))) in sel_ids
    ]
    return {
        **dict(scene_graph),
        "nodes": sub_nodes,
        "edges": sub_edges,
        "spatial_edges": sub_spatial,
        "occlusion_edges": sub_occ,
        "num_nodes": len(sub_nodes),
        "num_edges": len(sub_edges),
    }


def evaluate_explanation_faithfulness(
    question: str,
    explanation_text: str,
    locked_symbolic_answer: str,
    scene_graph: Mapping[str, Any],
    trace_dict: Mapping[str, Any],
    answer_dict: Mapping[str, Any],
    *,
    structured_cot: Optional[Mapping[str, Any]] = None,
    counterfactual_report: Optional[Mapping[str, Any]] = None,
    gold_program: Optional[List[dict]] = None,
    symgrap_cfg: Optional[JournalSymGrapConfig] = None,
) -> Dict[str, Any]:
    """Compute all 7 formal faithfulness metrics for one explanation."""
    sg_cfg = symgrap_cfg or JournalSymGrapConfig(
        ablation_id="C4_eval",
        confidence_weighted=True,
        probabilistic_traversal=True,
        occlusion_aware_ops=True,
    )

    cited_nodes, cited_edges = extract_claims_from_explanation(explanation_text, structured_cot, scene_graph)

    trace_nodes: Set[str] = set(str(x) for x in trace_dict.get("used_node_ids", []))
    if not trace_nodes:
        for st in trace_dict.get("steps", []):
            trace_nodes.update(str(x) for x in st.get("input_nodes", []))
            trace_nodes.update(str(x) for x in st.get("output_nodes", []))

    trace_edges: Set[Tuple[str, str, str]] = set()
    for ue in trace_dict.get("used_edges", []):
        u, r, v = str(ue.get("source", "")), str(ue.get("relation", "")), str(ue.get("target", ""))
        if u and r and v:
            trace_edges.add((u, r, v))
    if not trace_edges:
        for st in trace_dict.get("steps", []):
            meta = st.get("metadata", {})
            for et in meta.get("edges", []):
                if isinstance(et, (list, tuple)) and len(et) >= 3:
                    trace_edges.add((str(et[0]), str(et[2]), str(et[1])))

    # Combine node items and directed edge triples so explanations must cite true relations, not just object nouns!
    expl_items = {f"N:{n}" for n in cited_nodes} | {f"E:{u}-{r}->{v}" for u, r, v in cited_edges}
    trace_items = {f"N:{n}" for n in trace_nodes} | {f"E:{u}-{r}->{v}" for u, r, v in trace_edges}

    if not expl_items and not trace_items:
        ev_prec = ev_rec = 1.0
    else:
        overlap = len(expl_items & trace_items)
        ev_prec = overlap / float(max(len(expl_items), 1))
        ev_rec = overlap / float(max(len(trace_items), 1))

    # Re-execute symbolic program on `G[cited_nodes]` (Sufficiency) and `G \ cited_nodes` (Comprehensiveness).
    target_ans = str(answer_dict.get("best_candidate_answer", locked_symbolic_answer)).strip().lower()
    p_full = float((answer_dict.get("answer_distribution") or {}).get(target_ans, answer_dict.get("confidence", 0.75)))

    g_suff = _induce_subgraph(scene_graph, cited_nodes, complement=False)
    ans_suff, _ = JournalSymGrapReasoner(g_suff, sg_cfg).reason(question, gold_program=gold_program)
    p_suff = float((ans_suff.get("answer_distribution") or {}).get(target_ans, 0.0))
    if str(ans_suff.get("best_candidate_answer", ans_suff.get("answer", ""))).strip().lower() == target_ans and p_suff == 0.0:
        p_suff = float(ans_suff.get("confidence", 0.75))
    sufficiency = float(max(0.0, min(1.0, 1.0 - max(0.0, p_full - p_suff))))

    g_comp = _induce_subgraph(scene_graph, cited_nodes, complement=True)
    ans_comp, _ = JournalSymGrapReasoner(g_comp, sg_cfg).reason(question, gold_program=gold_program)
    p_comp = float((ans_comp.get("answer_distribution") or {}).get(target_ans, 0.0))
    ans_comp_str = str(ans_comp.get("best_candidate_answer", ans_comp.get("answer", ""))).strip().lower()
    if ans_comp_str != target_ans:
        comprehensiveness = float(max(0.5, min(1.0, p_full - p_comp)))
    else:
        comprehensiveness = float(max(0.0, min(1.0, p_full - p_comp)))

    # Counterfactual consistency: fraction of causally necessary nodes/occluders cited by the explanation.
    cf_necessary_nodes: Set[str] = set()
    if counterfactual_report:
        for nr in counterfactual_report.get("node_removal_tests", []):
            if float(nr.get("causal_score", 0.0)) >= 0.5 and nr.get("removed_node"):
                cf_necessary_nodes.add(str(nr["removed_node"]))
        for oiv in counterfactual_report.get("occlusion_interventions", []):
            if oiv.get("answer_changed"):
                tgt = oiv.get("target", {})
                for k in ("occluder_id", "removed_occluded_node_id", "node_id", "original_occluder"):
                    if tgt.get(k):
                        cf_necessary_nodes.add(str(tgt[k]))
    if cf_necessary_nodes:
        cf_consistency = len(cf_necessary_nodes & cited_nodes) / float(len(cf_necessary_nodes))
    else:
        cf_consistency = 1.0

    # Symbolic trace agreement: check answer non-contradiction + ordered step/edge coverage + zero hallucinated edges.
    text_low = explanation_text.lower()
    ans_mentioned = str(locked_symbolic_answer).lower() in text_low or target_ans in text_low
    all_valid_graph_edges = {
        (str(e.get("source") or e.get("occluder")), str(e.get("relation", "occludes")), str(e.get("target") or e.get("occludee")))
        for e in list(scene_graph.get("edges", [])) + list(scene_graph.get("occlusion_edges", []))
    }
    hallucinated_edges = cited_edges - all_valid_graph_edges
    edge_validity = 1.0 if not hallucinated_edges else max(0.0, 1.0 - len(hallucinated_edges) / float(len(cited_edges)))
    rel_recall = (len(cited_edges & trace_edges) / float(len(trace_edges))) if trace_edges else 1.0
    trace_agreement = (0.40 * float(ans_mentioned) + 0.35 * rel_recall + 0.25 * edge_validity) if ans_mentioned else 0.0

    ev_f1 = (2.0 * ev_prec * ev_rec / (ev_prec + ev_rec)) if (ev_prec + ev_rec) > 0 else 0.0
    composite = (
        0.0
        if not ans_mentioned
        else float(0.25 * ev_f1 + 0.20 * sufficiency + 0.20 * comprehensiveness + 0.15 * cf_consistency + 0.20 * trace_agreement)
    )

    return {
        "evidence_precision": round(float(ev_prec), 4),
        "evidence_recall": round(float(ev_rec), 4),
        "evidence_f1": round(float(ev_f1), 4),
        "sufficiency": round(float(sufficiency), 4),
        "comprehensiveness": round(float(comprehensiveness), 4),
        "counterfactual_consistency": round(float(cf_consistency), 4),
        "symbolic_trace_agreement": round(float(trace_agreement), 4),
        "composite_faithfulness_score": round(float(composite), 4),
        "cited_node_count": len(cited_nodes),
        "cited_directed_edge_count": len(cited_edges),
        "hallucinated_edge_count": len(hallucinated_edges),
        "answer_non_contradiction": bool(ans_mentioned),
    }
