"""Pruned multi-hypothesis scene graph generator and Bayesian answer marginalizer (`C3`/`C4`).

Implements:
    P(y | I, Q) = sum_{G_m in G(I)} P(y | G_m, Q) * P(G_m | I)

Avoids combinatorial blow-up via configurable top-B uncertain-element branching (`max_hypotheses <= 8`
by default) and `min_hypothesis_weight` pruning.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from graphspar3d.symgrap.journal.confidence_weighted_executor import (
    ConfidenceWeightedSymbolicExecutor,
    ProbabilisticExecutionResult,
)


@dataclass
class MultiHypothesisConfig:
    """Configurable pruning and hypothesis-budget controls for `P(y | I, Q)`."""

    enabled: bool = False
    max_hypotheses: int = 6
    min_hypothesis_weight: float = 0.04
    uncertain_edge_threshold: float = 0.35
    include_unconfirmed_node_branches: bool = True

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "MultiHypothesisConfig":
        cfg = cfg or {}
        has_sec = "multi_hypothesis" in cfg
        mc = cfg.get("multi_hypothesis", cfg)
        default_en = True if has_sec else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(mc.get("enabled", default_en)),
            max_hypotheses=max(1, int(mc.get("max_hypotheses", 6))),
            min_hypothesis_weight=float(mc.get("min_hypothesis_weight", 0.04)),
            uncertain_edge_threshold=float(mc.get("uncertain_edge_threshold", 0.35)),
            include_unconfirmed_node_branches=bool(mc.get("include_unconfirmed_node_branches", True)),
        )


@dataclass
class GraphWorldHypothesis:
    """One discrete/weighted plausible scene graph world `(G_m, P(G_m | I))`."""

    hypothesis_id: str
    prior_weight: float
    description: str
    graph: Dict[str, Any]
    contains_unconfirmed_node: bool = False


class GraphHypothesisSampler:
    """Generates a pruned, normalized ensemble of plausible scene graphs `{G_1, ..., G_M}`."""

    def __init__(self, config: Optional[MultiHypothesisConfig] = None):
        self.cfg = config or MultiHypothesisConfig(enabled=True)

    def sample_hypotheses(self, base_graph: Mapping[str, Any]) -> List[GraphWorldHypothesis]:
        if not self.cfg.enabled or self.cfg.max_hypotheses <= 1:
            return [
                GraphWorldHypothesis(
                    hypothesis_id="G0_map",
                    prior_weight=1.0,
                    description="Primary MAP 3D probabilistic scene graph",
                    graph=copy.deepcopy(dict(base_graph)),
                )
            ]

        # Collect top-K highest-uncertainty binary bifurcation points (max 3 => at most 2^3 = 8 worlds, then pruned to max_hypotheses).
        branch_specs: List[Tuple[float, str, Any]] = []

        # 1. Ambiguous directed occlusion groups (`is_ambiguous=True`).
        seen_ambig = set()
        for oe in base_graph.get("occlusion_edges", []):
            gid = oe.get("ambiguity_group_id")
            if gid and gid not in seen_ambig and oe.get("alternative_occluders"):
                seen_ambig.add(gid)
                p_main = float(oe.get("occlusion_probability", 0.55))
                branch_specs.append((1.0 - abs(2.0 * p_main - 1.0), "ambig_occlusion", oe))

        # 2. High-uncertainty directional spatial edges (`uncertainty >= threshold`).
        spatial_list = base_graph.get("spatial_edges", base_graph.get("edges", []))
        unc_edges = [
            (idx, e)
            for idx, e in enumerate(spatial_list)
            if float(e.get("uncertainty", 0.0)) >= self.cfg.uncertain_edge_threshold
            and e.get("relation") in ("left_of", "right_of", "front_of", "behind")
        ]
        unc_edges.sort(key=lambda item: float(item[1].get("uncertainty", 0.0)), reverse=True)
        for idx, e in unc_edges[:2]:
            branch_specs.append((float(e.get("uncertainty", 0.5)), "uncertain_spatial_edge", (idx, e)))

        # 3. Conservative unconfirmed missing-object hypotheses (branched as absent vs. tentatively present).
        if self.cfg.include_unconfirmed_node_branches:
            for hyp in base_graph.get("unconfirmed_hypotheses", [])[:1]:
                p_h = float(hyp.get("existence_probability", 0.25))
                if p_h >= 0.20:
                    branch_specs.append((2.0 * min(p_h, 1.0 - p_h), "unconfirmed_hypothesis_node", hyp))

        branch_specs.sort(key=lambda item: item[0], reverse=True)
        max_bits = 1
        while (1 << (max_bits + 1)) <= max(2, self.cfg.max_hypotheses) and max_bits < 3:
            max_bits += 1
        selected_branches = branch_specs[:max_bits]

        if not selected_branches:
            return [
                GraphWorldHypothesis(
                    hypothesis_id="G0_map",
                    prior_weight=1.0,
                    description="Primary MAP 3D probabilistic scene graph (no high-entropy bifurcations)",
                    graph=copy.deepcopy(dict(base_graph)),
                )
            ]

        worlds: List[GraphWorldHypothesis] = []
        n_b = len(selected_branches)
        for mask_int in range(1 << n_b):
            g_copy = copy.deepcopy(dict(base_graph))
            w_prob = 1.0
            descs: List[str] = []
            has_unconf = False

            for bit_idx, (_, btype, payload) in enumerate(selected_branches):
                alt_active = bool((mask_int >> bit_idx) & 1)
                if btype == "ambig_occlusion":
                    p_main = float(np.clip(payload.get("occlusion_probability", 0.6), 0.1, 0.9))
                    if not alt_active:
                        w_prob *= p_main
                    else:
                        w_prob *= 1.0 - p_main
                        alt_u = payload["alternative_occluders"][0]["occluder_id"]
                        occludee = payload.get("occludee")
                        for oe in g_copy.get("occlusion_edges", []):
                            if oe.get("occludee") == occludee and oe.get("occluder") == payload.get("occluder"):
                                oe["occlusion_probability"] = 0.15
                            elif oe.get("occludee") == occludee and oe.get("occluder") == alt_u:
                                oe["occlusion_probability"] = max(0.70, float(oe.get("occlusion_probability", 0.5)))
                        descs.append(f"alt_occluder({alt_u}->{occludee})")

                elif btype == "uncertain_spatial_edge":
                    _, edge_ref = payload
                    p_keep = float(np.clip(edge_ref.get("relation_confidence", 0.58), 0.15, 0.85))
                    if not alt_active:
                        w_prob *= p_keep
                    else:
                        w_prob *= 1.0 - p_keep
                        inv = {"left_of": "right_of", "right_of": "left_of", "front_of": "behind", "behind": "front_of"}
                        u, v, r = edge_ref["source"], edge_ref["target"], edge_ref["relation"]
                        for tgt_list_key in ("spatial_edges", "edges"):
                            for ge in g_copy.get(tgt_list_key, []):
                                if ge.get("source") == u and ge.get("target") == v and ge.get("relation") == r:
                                    ge["relation"] = inv[r]
                                    ge["relation_confidence"] = round(1.0 - p_keep, 4)
                                    if isinstance(ge.get("relation_probs"), dict):
                                        ge["relation_probs"][r] = round(1.0 - p_keep, 4)
                                        ge["relation_probs"][inv[r]] = round(p_keep, 4)
                        descs.append(f"flip_uncertain_edge({u},{v}:{r}->{inv[r]})")

                elif btype == "unconfirmed_hypothesis_node":
                    p_h = float(np.clip(payload.get("existence_probability", 0.30), 0.05, 0.65))
                    if not alt_active:
                        w_prob *= 1.0 - p_h
                    else:
                        w_prob *= p_h
                        has_unconf = True
                        hid = str(payload["hypothesis_id"])
                        g_copy.setdefault("nodes", []).append({
                            "id": hid,
                            "label": payload.get("candidate_attributes", {}).get("label", "unknown"),
                            "color": "unknown",
                            "shape": "unknown",
                            "material": "unknown",
                            "size": "small",
                            "centroid": payload.get("estimated_centroid") or [0.0, 0.0, 1.0],
                            "extent": [0.12, 0.12, 0.12],
                            "visibility": 0.05,
                            "observation_tier": "plausible_unconfirmed",
                            "verified_node": False,
                            "confidence": {"existence": p_h},
                        })
                        descs.append(f"include_hypothesis({hid},p={p_h:.2f})")

            worlds.append(
                GraphWorldHypothesis(
                    hypothesis_id=f"G{mask_int}",
                    prior_weight=w_prob,
                    description=", ".join(descs) if descs else "MAP primary configuration",
                    graph=g_copy,
                    contains_unconfirmed_node=has_unconf,
                )
            )

        worlds.sort(key=lambda w: w.prior_weight, reverse=True)
        kept = [w for w in worlds[: self.cfg.max_hypotheses] if w.prior_weight >= self.cfg.min_hypothesis_weight]
        if not kept:
            kept = [worlds[0]]
        w_sum = sum(w.prior_weight for w in kept)
        for w in kept:
            w.prior_weight = round(float(w.prior_weight / max(w_sum, 1e-12)), 6)
        return kept


def marginalize_over_graph_hypotheses(
    hypotheses: List[GraphWorldHypothesis],
    question: str,
    *,
    gold_program: Optional[List[dict]] = None,
    probabilistic_traversal: bool = True,
    occlusion_aware_ops: bool = True,
) -> Tuple[ProbabilisticExecutionResult, List[Dict[str, Any]]]:
    """
    Execute symbolic reasoning over `{G_1, ..., G_M}` and compute `P(y | I, Q) = sum_m P(y | G_m, Q) P(G_m | I)`.
    """
    marginal_dist: Dict[str, float] = {}
    per_world_reports: List[Dict[str, Any]] = []
    primary_res: Optional[ProbabilisticExecutionResult] = None
    unconfirmed_mass_for_winner: Dict[str, float] = {}

    for idx, hyp in enumerate(hypotheses):
        exec_m = ConfidenceWeightedSymbolicExecutor(
            hyp.graph,
            probabilistic_traversal=probabilistic_traversal,
            occlusion_aware_ops=occlusion_aware_ops,
        )
        res_m = exec_m.execute_program(question, gold_program=gold_program)
        if idx == 0:
            primary_res = res_m

        for ans_k, p_ans in res_m.answer_distribution.items():
            contrib = hyp.prior_weight * float(p_ans)
            marginal_dist[ans_k] = marginal_dist.get(ans_k, 0.0) + contrib
            if hyp.contains_unconfirmed_node or res_m.relies_on_unconfirmed_hypothesis:
                unconfirmed_mass_for_winner[ans_k] = unconfirmed_mass_for_winner.get(ans_k, 0.0) + contrib

        per_world_reports.append({
            "hypothesis_id": hyp.hypothesis_id,
            "prior_weight": hyp.prior_weight,
            "description": hyp.description,
            "top_answer": res_m.answer,
            "world_answer_confidence": res_m.answer_confidence,
            "contains_unconfirmed_node": hyp.contains_unconfirmed_node,
        })

    assert primary_res is not None
    tot = sum(marginal_dist.values())
    if tot > 0:
        marginal_dist = {k: float(v / tot) for k, v in marginal_dist.items()}

    best_ans = max(marginal_dist, key=marginal_dist.get)
    best_prob = float(marginal_dist[best_ans])
    p_arr = np.array([v for v in marginal_dist.values() if v > 1e-8], dtype=np.float64)
    ent = float(-np.sum(p_arr * np.log(p_arr)) / np.log(max(len(p_arr), 2))) if len(p_arr) > 1 else (1.0 - best_prob)

    support_scaled_conf = float(np.clip(best_prob * min(1.0, max(primary_res.referent_support_mass, 0.05)), 0.01, 0.999))
    relies_solely_unconfirmed = bool(
        unconfirmed_mass_for_winner.get(best_ans, 0.0) > 0.75 * max(best_prob, 1e-6)
    )

    merged_res = ProbabilisticExecutionResult(
        answer=best_ans,
        answer_distribution={k: round(v, 5) for k, v in sorted(marginal_dist.items(), key=lambda kv: -kv[1])},
        answer_confidence=round(support_scaled_conf, 5),
        epistemic_uncertainty=round(float(np.clip(ent, 0.0, 1.0)), 5),
        referent_support_mass=primary_res.referent_support_mass,
        evidence_provenance=primary_res.evidence_provenance,
        trace_steps=primary_res.trace_steps,
        used_node_ids=primary_res.used_node_ids,
        used_edges=primary_res.used_edges,
        relies_on_unconfirmed_hypothesis=relies_solely_unconfirmed,
    )
    return merged_res, per_world_reports
