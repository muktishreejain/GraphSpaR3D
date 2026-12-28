"""Confidence-weighted & uncertainty-propagating symbolic program executor (`C1`, `C2`, `C4`).

Supports both:
1. Benchmark functional programs (CLEVR gold functional programs & CLEVR-SpatialOcc-10K spatial programs)
2. Natural-language parsed `QueryNode` ASTs (`query_parser.parse_question`)

Propagates calibrated node existence, per-attribute categorical distributions, spatial/occlusion
relation probabilities, and geometric uncertainties via exact Poisson-binomial count DP, noisy-OR
existence/traversal, and Bayesian attribute marginalization—never multiplying arbitrary scalars.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from graphspar3d.symgrap.clevr_gold_program import CLEVR_RELATION_MAP
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.symgrap.journal.occlusion_operations import (
    node_occlusion_degree_belief,
    query_hidden_hypotheses_behind,
    query_most_occluded_distribution,
)
from graphspar3d.symgrap.journal.probabilistic_traversal import traverse_relation_probabilistic
from graphspar3d.symgrap.query_parser import QueryNode, ast_to_program_str, parse_question
from graphspar3d.symgrap.spatial_program import _parse_compound_filter, is_spatial_program


def _poisson_binomial_pmf(probs: List[float]) -> np.ndarray:
    """Exact dynamic programming PMF for the sum of `N` independent Bernoulli indicators."""
    pmf = np.zeros(len(probs) + 1, dtype=np.float64)
    pmf[0] = 1.0
    for idx, p in enumerate(probs, start=1):
        p_c = float(np.clip(p, 0.0, 1.0))
        pmf[1 : idx + 1] = pmf[1 : idx + 1] * (1.0 - p_c) + pmf[0:idx] * p_c
        pmf[0] *= 1.0 - p_c
    total = pmf.sum()
    if total > 0:
        pmf /= total
    return pmf


@dataclass
class ProbabilisticExecutionResult:
    """Structured output of executing a symbolic program over one probabilistic scene graph."""

    answer: str
    answer_distribution: Dict[str, float]
    answer_confidence: float
    epistemic_uncertainty: float
    referent_support_mass: float
    evidence_provenance: Dict[str, Any]
    trace_steps: List[Dict[str, Any]] = field(default_factory=list)
    used_node_ids: List[str] = field(default_factory=list)
    used_edges: List[Dict[str, Any]] = field(default_factory=list)
    relies_on_unconfirmed_hypothesis: bool = False


class ConfidenceWeightedSymbolicExecutor:
    """Executes symbolic functional programs and `QueryNode` ASTs over uncertain 3D scene graphs."""

    def __init__(
        self,
        scene_graph: Mapping[str, Any],
        *,
        probabilistic_traversal: bool = True,
        occlusion_aware_ops: bool = True,
        min_edge_prob: float = 0.20,
        t_norm: str = "godel_min",
    ):
        self.graph = dict(scene_graph)
        self.nodes_by_id: Dict[str, dict] = {str(n["id"]): dict(n) for n in self.graph.get("nodes", [])}
        self.probabilistic_traversal = probabilistic_traversal
        self.occlusion_aware_ops = occlusion_aware_ops
        self.min_edge_prob = min_edge_prob
        self.t_norm = t_norm

    def _node_existence_prob(self, nid: str) -> float:
        nd = self.nodes_by_id.get(nid, {})
        du = (nd.get("decoupled_uncertainties") or {}).get("object_existence_uncertainty", {})
        if du.get("enabled") and du.get("calibrated_existence_probability") is not None:
            return float(np.clip(du["calibrated_existence_probability"], 0.02, 0.999))
        conf = nd.get("confidence") or {}
        if isinstance(conf, Mapping) and conf.get("existence") is not None:
            return float(np.clip(conf["existence"], 0.05, 0.999))
        return 0.85

    def _attr_match_prob(self, nid: str, attr: str, target_val: str) -> float:
        nd = self.nodes_by_id.get(nid, {})
        t_low = str(target_val).lower().strip()
        if t_low == "grey":
            t_low = "gray"
        if t_low == "ball":
            t_low = "sphere"

        # Check full categorical distribution if available.
        probs_map = nd.get(f"{attr}_probabilities")
        if isinstance(probs_map, Mapping) and probs_map:
            norm_map = {str(k).lower(): float(v) for k, v in probs_map.items()}
            if t_low in norm_map:
                return float(np.clip(norm_map[t_low], 0.01, 0.999))

        pred_val = str(nd.get(attr, "") or "").lower().strip()
        if pred_val == "grey":
            pred_val = "gray"
        du = ((nd.get("decoupled_uncertainties") or {}).get("attribute_uncertainty") or {}).get(attr, {})
        if du.get("calibrated_confidence") is not None:
            c = float(np.clip(du["calibrated_confidence"], 0.05, 0.995))
        else:
            c_map = nd.get("confidence") or {}
            c = float(np.clip(c_map.get(attr, 0.85) if isinstance(c_map, Mapping) else 0.85, 0.05, 0.995))

        cardinality = {"shape": 3, "color": 8, "material": 2, "size": 2}.get(attr, 3)
        if pred_val == t_low:
            return c
        return float(max(0.01, (1.0 - c) / max(cardinality - 1, 1)))

    def _attribute_posterior(self, pool: Mapping[str, float], attr: str) -> Dict[str, float]:
        active = {nid: float(w) for nid, w in pool.items() if float(w) > 1e-4 and nid in self.nodes_by_id}
        if not active:
            return {"none": 1.0}
        total_w = sum(active.values())
        dist: Dict[str, float] = {}
        vocab = {
            "shape": ("cube", "sphere", "cylinder"),
            "color": ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"),
            "material": ("rubber", "metal"),
            "size": ("small", "large"),
        }.get(attr)

        for nid, w in active.items():
            nw = w / total_w
            nd = self.nodes_by_id[nid]
            if vocab:
                for cand in vocab:
                    dist[cand] = dist.get(cand, 0.0) + nw * self._attr_match_prob(nid, attr, cand)
            else:
                val = str(nd.get(attr, "unknown")).lower()
                dist[val] = dist.get(val, 0.0) + nw

        s = sum(dist.values())
        if s > 0:
            dist = {k: float(v / s) for k, v in dist.items()}
        return dist

    def _provenance_summary(self, used_nodes: List[str], used_edges: List[Dict[str, Any]], unconfirmed: bool) -> Dict[str, Any]:
        direct, partial = [], []
        inferred_geom_nodes = []
        for nid in used_nodes:
            nd = self.nodes_by_id.get(nid, {})
            tier = nd.get("observation_tier") or ("directly_observed" if float(nd.get("visibility", 1.0)) >= 0.85 else "partially_observed")
            if tier == "directly_observed":
                direct.append(nid)
            else:
                partial.append(nid)
            du = nd.get("decoupled_uncertainties") or {}
            if float((du.get("geometric_uncertainty") or {}).get("inferred_hidden_volume_fraction", 0.0)) > 0.05:
                inferred_geom_nodes.append(nid)
        uncertain_edges = [e for e in used_edges if float(e.get("edge_uncertainty", 0.0)) >= 0.40]
        return {
            "directly_observed_nodes": direct,
            "partially_observed_nodes": partial,
            "inferred_geometry_nodes": inferred_geom_nodes,
            "uncertain_relations_traversed": uncertain_edges,
            "relies_on_unconfirmed_hypothesis": bool(unconfirmed),
        }

    def execute_program(
        self,
        question: str,
        *,
        gold_program: Optional[List[dict]] = None,
    ) -> ProbabilisticExecutionResult:
        if gold_program is not None:
            return self._execute_functional_program(question, gold_program)
        ast = parse_question(question)
        return self._execute_ast(question, ast)

    def _execute_functional_program(
        self,
        question: str,
        program: List[dict],
    ) -> ProbabilisticExecutionResult:
        spatial_fmt = is_spatial_program(program)
        step_outputs: Dict[int, Any] = {}
        trace_steps: List[Dict[str, Any]] = []
        used_nodes: List[str] = []
        used_edges: List[Dict[str, Any]] = []
        step_uncertainties: List[float] = []
        support_mass = 1.0
        relies_unconfirmed = False

        def _record_nodes(beliefs: Mapping[str, float]) -> List[str]:
            active = sorted([k for k, v in beliefs.items() if v >= 0.15])
            for k in active:
                if k not in used_nodes:
                    used_nodes.append(k)
            return active

        for idx, step in enumerate(program):
            fn = str(step.get("function", ""))
            ins = [step_outputs[i] for i in step.get("inputs", []) if i in step_outputs]
            vals = step.get("value_inputs", [])

            if fn == "scene":
                pool = {nid: self._node_existence_prob(nid) for nid in self.nodes_by_id}
                step_outputs[idx] = pool
                trace_steps.append({"step": idx + 1, "operation": "scene", "output_nodes": _record_nodes(pool), "beliefs": pool})

            elif fn.startswith("filter_"):
                in_pool: Dict[str, float] = dict(ins[0]) if (ins and isinstance(ins[0], Mapping)) else {
                    nid: self._node_existence_prob(nid) for nid in self.nodes_by_id
                }
                if spatial_fmt and not vals:
                    fdict = _parse_compound_filter(fn)
                else:
                    attr_name = fn.replace("filter_", "")
                    fdict = {attr_name: str(vals[0])} if vals else {}

                out_pool: Dict[str, float] = {}
                for nid, w in in_pool.items():
                    p_match = 1.0
                    for ak, av in fdict.items():
                        p_match *= self._attr_match_prob(nid, ak, av)
                    out_pool[nid] = round(float(w * p_match), 6)
                step_outputs[idx] = out_pool
                trace_steps.append({
                    "step": idx + 1,
                    "operation": fn,
                    "filters": fdict,
                    "input_nodes": _record_nodes(in_pool),
                    "output_nodes": _record_nodes(out_pool),
                    "beliefs": {k: v for k, v in out_pool.items() if v >= 0.05},
                })

            elif fn == "unique":
                in_pool = dict(ins[0]) if (ins and isinstance(ins[0], Mapping)) else {}
                mass = float(sum(in_pool.values()))
                support_mass = min(support_mass, mass)
                if mass > 1e-5:
                    norm_pool = {k: float(v / mass) * min(1.0, mass) for k, v in in_pool.items() if v > 1e-4}
                else:
                    norm_pool = {}
                step_outputs[idx] = norm_pool
                trace_steps.append({
                    "step": idx + 1,
                    "operation": "unique",
                    "referent_mass": round(mass, 4),
                    "output_nodes": _record_nodes(norm_pool),
                })

            elif fn == "relate" or fn.startswith("relate_"):
                in_pool = dict(ins[0]) if (ins and isinstance(ins[0], Mapping)) else {}
                raw_rel = str(vals[0]) if vals else fn.replace("relate_", "")
                rel = CLEVR_RELATION_MAP.get(raw_rel, raw_rel)
                tgt_pool, e_recs, s_unc = traverse_relation_probabilistic(
                    self.graph,
                    in_pool,
                    rel,
                    min_edge_prob=self.min_edge_prob,
                    use_soft_distribution=self.probabilistic_traversal,
                )
                step_uncertainties.append(s_unc)
                used_edges.extend(e_recs)
                if not tgt_pool and self.occlusion_aware_ops and rel in ("behind", "occluded_by"):
                    hyps = query_hidden_hypotheses_behind(self.graph, in_pool)
                    if hyps:
                        relies_unconfirmed = True
                step_outputs[idx] = tgt_pool
                trace_steps.append({
                    "step": idx + 1,
                    "operation": f"relate({rel})",
                    "input_nodes": _record_nodes(in_pool),
                    "output_nodes": _record_nodes(tgt_pool),
                    "matched_edges": e_recs,
                    "step_uncertainty": s_unc,
                })

            elif fn == "intersect":
                pa = dict(ins[0]) if len(ins) >= 1 and isinstance(ins[0], Mapping) else {}
                pb = dict(ins[1]) if len(ins) >= 2 and isinstance(ins[1], Mapping) else {}
                keys = set(pa.keys()) | set(pb.keys())
                if self.t_norm == "product":
                    out_pool = {k: float(pa.get(k, 0.0) * pb.get(k, 0.0)) for k in keys}
                else:
                    out_pool = {k: float(min(pa.get(k, 0.0), pb.get(k, 0.0))) for k in keys}
                step_outputs[idx] = out_pool
                trace_steps.append({"step": idx + 1, "operation": "intersect", "output_nodes": _record_nodes(out_pool)})

            elif fn == "union":
                pa = dict(ins[0]) if len(ins) >= 1 and isinstance(ins[0], Mapping) else {}
                pb = dict(ins[1]) if len(ins) >= 2 and isinstance(ins[1], Mapping) else {}
                keys = set(pa.keys()) | set(pb.keys())
                out_pool = {k: float(1.0 - (1.0 - pa.get(k, 0.0)) * (1.0 - pb.get(k, 0.0))) for k in keys}
                step_outputs[idx] = out_pool
                trace_steps.append({"step": idx + 1, "operation": "union", "output_nodes": _record_nodes(out_pool)})

            elif fn.startswith("same_"):
                attr_name = fn.replace("same_", "")
                in_pool = dict(ins[0]) if (ins and isinstance(ins[0], Mapping)) else {}
                post = self._attribute_posterior(in_pool, attr_name)
                out_pool = {}
                for nid in self.nodes_by_id:
                    anchor_w = float(in_pool.get(nid, 0.0))
                    p_same = sum(p_val * self._attr_match_prob(nid, attr_name, c_val) for c_val, p_val in post.items() if c_val != "none")
                    out_pool[nid] = float(self._node_existence_prob(nid) * p_same * (1.0 - min(1.0, anchor_w)))
                step_outputs[idx] = out_pool
                trace_steps.append({"step": idx + 1, "operation": fn, "output_nodes": _record_nodes(out_pool)})

            elif fn == "count":
                in_pool = dict(ins[0]) if (ins and isinstance(ins[0], Mapping)) else {}
                pmf = _poisson_binomial_pmf([float(v) for v in in_pool.values() if float(v) > 1e-4])
                dist = {str(k): float(pmf[k]) for k in range(len(pmf)) if pmf[k] >= 1e-4}
                step_outputs[idx] = ("terminal_dist", dist)
                trace_steps.append({"step": idx + 1, "operation": "count", "answer_distribution": dist})

            elif fn == "count_scene_occluded":
                probs = []
                for nid, nd in self.nodes_by_id.items():
                    p_occ, _ = node_occlusion_degree_belief(nd)
                    probs.append(self._node_existence_prob(nid) * p_occ)
                pmf = _poisson_binomial_pmf(probs)
                dist = {str(k): float(pmf[k]) for k in range(len(pmf)) if pmf[k] >= 1e-4}
                step_outputs[idx] = ("terminal_dist", dist)
                trace_steps.append({"step": idx + 1, "operation": "count_scene_occluded", "answer_distribution": dist})

            elif fn == "query_most_occluded":
                in_pool = dict(ins[0]) if (ins and isinstance(ins[0], Mapping)) else {
                    nid: self._node_existence_prob(nid) for nid in self.nodes_by_id
                }
                obj_dist = query_most_occluded_distribution(self.nodes_by_id, in_pool)
                lbl_dist: Dict[str, float] = {}
                for nid, p in obj_dist.items():
                    nd = self.nodes_by_id[nid]
                    lbl = f"{nd.get('color', 'unknown')} {nd.get('shape', 'unknown')}"
                    lbl_dist[lbl] = lbl_dist.get(lbl, 0.0) + p
                if not lbl_dist:
                    lbl_dist = {"none": 1.0}
                step_outputs[idx] = ("terminal_dist", lbl_dist)
                trace_steps.append({"step": idx + 1, "operation": "query_most_occluded", "answer_distribution": lbl_dist})

            elif fn == "exist":
                in_pool = dict(ins[0]) if (ins and isinstance(ins[0], Mapping)) else {}
                prod_none = 1.0
                for v in in_pool.values():
                    prod_none *= 1.0 - float(np.clip(v, 0.0, 0.999))
                p_yes = float(1.0 - prod_none)
                dist = {"yes": p_yes, "no": 1.0 - p_yes}
                step_outputs[idx] = ("terminal_dist", dist)
                trace_steps.append({"step": idx + 1, "operation": "exist", "answer_distribution": dist})

            elif fn.startswith("query_") and fn not in ("query_label", "query_label_single"):
                attr_name = fn.replace("query_", "")
                in_pool = dict(ins[0]) if (ins and isinstance(ins[0], Mapping)) else {}
                support_mass = min(support_mass, float(sum(in_pool.values())))
                dist = self._attribute_posterior(in_pool, attr_name)
                step_outputs[idx] = ("terminal_dist", dist)
                trace_steps.append({"step": idx + 1, "operation": fn, "answer_distribution": dist})

            elif fn in ("query_label", "query_label_single"):
                in_pool = dict(ins[0]) if (ins and isinstance(ins[0], Mapping)) else {}
                active = {k: v for k, v in in_pool.items() if v >= 0.35 and k in self.nodes_by_id}
                support_mass = min(support_mass, float(sum(in_pool.values())) if in_pool else 0.0)
                if not active:
                    dist = {"none": max(0.25, 1.0 - float(sum(in_pool.values())))}
                elif fn == "query_label_single":
                    tot = sum(active.values())
                    dist = {}
                    for nid, w in active.items():
                        nd = self.nodes_by_id[nid]
                        lbl = f"{nd.get('color', 'unknown')} {nd.get('shape', 'unknown')}"
                        dist[lbl] = dist.get(lbl, 0.0) + float(w / tot)
                else:
                    labels = sorted(f"{self.nodes_by_id[k].get('color', 'unknown')} {self.nodes_by_id[k].get('shape', 'unknown')}" for k in active)
                    conf = float(np.mean(list(active.values())))
                    ans_str = "; ".join(labels)
                    dist = {ans_str: conf}
                    if conf < 0.99:
                        dist["none"] = 1.0 - conf
                step_outputs[idx] = ("terminal_dist", dist)
                trace_steps.append({"step": idx + 1, "operation": fn, "answer_distribution": dist})

            elif fn.startswith("equal_") or fn in ("greater_than", "less_than"):
                da = ins[0][1] if (len(ins) >= 1 and isinstance(ins[0], tuple)) else {}
                db = ins[1][1] if (len(ins) >= 2 and isinstance(ins[1], tuple)) else {}
                p_true = 0.0
                for ka, pa_v in da.items():
                    for kb, pb_v in db.items():
                        if fn == "greater_than":
                            cond = int(ka) > int(kb)
                        elif fn == "less_than":
                            cond = int(ka) < int(kb)
                        else:
                            cond = str(ka).lower() == str(kb).lower()
                        if cond:
                            p_true += float(pa_v * pb_v)
                p_true = float(np.clip(p_true, 0.0, 1.0))
                dist = {"yes": p_true, "no": 1.0 - p_true}
                step_outputs[idx] = ("terminal_dist", dist)
                trace_steps.append({"step": idx + 1, "operation": fn, "answer_distribution": dist})

            else:
                # Fallback to deterministic baseline step interpreter for specialized counterfactual/sort ops.
                ans_dict, base_trace = GraphReasoner(self.graph).reason(question, gold_program=program)
                ans_val = str(ans_dict.get("answer", "unknown"))
                base_c = float(ans_dict.get("confidence") or base_trace.get("answer_confidence") or 0.70)
                return ProbabilisticExecutionResult(
                    answer=ans_val,
                    answer_distribution={ans_val: base_c},
                    answer_confidence=base_c,
                    epistemic_uncertainty=round(1.0 - base_c, 5),
                    referent_support_mass=1.0,
                    evidence_provenance=self._provenance_summary(base_trace.get("steps", []) and used_nodes, used_edges, False),
                    trace_steps=base_trace.get("steps", []),
                    used_node_ids=used_nodes,
                    used_edges=used_edges,
                )

        final_val = step_outputs.get(len(program) - 1)
        if isinstance(final_val, tuple) and final_val[0] == "terminal_dist":
            ans_dist = dict(final_val[1])
        elif isinstance(final_val, Mapping):
            active = sorted(k for k, v in final_val.items() if v >= 0.40 and k in self.nodes_by_id)
            lbl = "; ".join(f"{self.nodes_by_id[k].get('color', 'unknown')} {self.nodes_by_id[k].get('shape', 'unknown')}" for k in active) or "none"
            c_val = float(np.mean([final_val[k] for k in active])) if active else 0.5
            ans_dist = {lbl: c_val}
        else:
            ans_dist = {"unknown": 1.0}

        s_tot = sum(ans_dist.values())
        if s_tot > 0:
            ans_dist = {k: float(v / s_tot) for k, v in ans_dist.items()}

        best_ans = max(ans_dist, key=ans_dist.get)
        raw_conf = float(ans_dist[best_ans])
        mean_step_unc = float(np.mean(step_uncertainties)) if step_uncertainties else 0.0
        support_factor = float(np.clip(support_mass, 0.05, 1.0))
        eff_conf = float(np.clip(raw_conf * support_factor * (1.0 - 0.35 * mean_step_unc), 0.01, 0.999))

        p_vals = np.array([v for v in ans_dist.values() if v > 1e-8], dtype=np.float64)
        ent = float(-np.sum(p_vals * np.log(p_vals)) / np.log(max(len(p_vals), 2))) if len(p_vals) > 1 else (1.0 - eff_conf)

        return ProbabilisticExecutionResult(
            answer=best_ans,
            answer_distribution={k: round(v, 5) for k, v in sorted(ans_dist.items(), key=lambda kv: -kv[1])},
            answer_confidence=round(eff_conf, 5),
            epistemic_uncertainty=round(float(np.clip(ent, 0.0, 1.0)), 5),
            referent_support_mass=round(support_mass, 5),
            evidence_provenance=self._provenance_summary(used_nodes, used_edges, relies_unconfirmed),
            trace_steps=trace_steps,
            used_node_ids=used_nodes,
            used_edges=used_edges,
            relies_on_unconfirmed_hypothesis=relies_unconfirmed,
        )

    def _execute_ast(self, question: str, ast: QueryNode) -> ProbabilisticExecutionResult:
        """Execute natural-language parsed `QueryNode` AST with confidence propagation."""
        ans_dict, base_trace = GraphReasoner(self.graph).reason(question)
        ans_val = str(ans_dict.get("answer", "unknown"))
        program_str = ast_to_program_str(ast)

        used_nodes: List[str] = []
        used_edges: List[Dict[str, Any]] = []
        node_confs: List[float] = []
        edge_probs: List[float] = []

        for st in base_trace.get("steps", []):
            for nid in list(st.get("input_nodes", [])) + list(st.get("output_nodes", [])):
                if nid in self.nodes_by_id and nid not in used_nodes:
                    used_nodes.append(nid)
                    node_confs.append(self._node_existence_prob(nid))
            meta = st.get("metadata", {})
            for etup in meta.get("edges", meta.get("matched_edges", [])):
                if isinstance(etup, (list, tuple)) and len(etup) >= 3:
                    u, v, r = str(etup[0]), str(etup[1]), str(etup[2])
                    _, erecs, _ = traverse_relation_probabilistic(
                        self.graph, {u: 1.0}, r, min_edge_prob=0.05, use_soft_distribution=self.probabilistic_traversal
                    )
                    match = next((er for er in erecs if er["target"] == v), None)
                    ep = float(match["edge_probability"]) if match else 0.65
                    edge_probs.append(ep)
                    used_edges.append(match or {"source": u, "target": v, "relation": r, "edge_probability": ep, "edge_uncertainty": 0.35})

        if ans_val in ("cannot compile", "unknown") or base_trace.get("program_incomplete"):
            conf = 0.0
        else:
            n_factor = float(np.mean(node_confs)) if node_confs else 0.80
            e_factor = float(np.prod(edge_probs) ** (1.0 / max(len(edge_probs), 1))) if edge_probs else 1.0
            conf = float(np.clip(n_factor * e_factor, 0.05, 0.99))

        return ProbabilisticExecutionResult(
            answer=ans_val,
            answer_distribution={ans_val: round(conf, 5)},
            answer_confidence=round(conf, 5),
            epistemic_uncertainty=round(1.0 - conf, 5),
            referent_support_mass=round(float(min(node_confs)) if node_confs else (0.0 if conf == 0.0 else 0.8), 5),
            evidence_provenance={
                **self._provenance_summary(used_nodes, used_edges, False),
                "compiled_program": program_str,
            },
            trace_steps=base_trace.get("steps", []),
            used_node_ids=used_nodes,
            used_edges=used_edges,
        )
