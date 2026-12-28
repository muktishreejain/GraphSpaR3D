"""Occlusion-specific counterfactual interventions (`experiment/explainability/counterfactual-occlusion`).

Implements five targeted counterfactual graph interventions while strictly separating actual
observed single-image evidence from simulated counterfactual states (`is_actual_observation = False`):
1. `remove_occluding_object`
2. `remove_occluded_object_hypothesis`
3. `flip_occlusion_ordering`
4. `remove_uncertain_relation`
5. `alter_inferred_geometry_hypothesis`
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from graphspar3d.explain.counterfactual.causal_validation import CausalValidator
from graphspar3d.psg3d.graph.relation_recompute import recompute_spatial_edges
from graphspar3d.symgrap.journal.reasoner import (
    JournalSymGrapConfig,
    JournalSymGrapReasoner,
)


@dataclass
class OcclusionCounterfactualConfig:
    """Configuration for occlusion-specific counterfactual validation (`D1` / `D4`)."""

    enabled: bool = False
    uncertain_edge_threshold: float = 0.35
    max_interventions_per_type: int = 4

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "OcclusionCounterfactualConfig":
        cfg = cfg or {}
        has_sec = "occlusion_counterfactual" in cfg
        oc = cfg.get("occlusion_counterfactual", cfg)
        default_en = True if has_sec else bool(cfg.get("enabled", False))
        return cls(
            enabled=bool(oc.get("enabled", default_en)),
            uncertain_edge_threshold=float(oc.get("uncertain_edge_threshold", 0.35)),
            max_interventions_per_type=int(oc.get("max_interventions_per_type", 4)),
        )


class OcclusionCounterfactualValidator:
    """
    Executes baseline + occlusion-specific counterfactual interventions and compares symbolic
    answers, posterior confidences, and reasoning traces before vs. after each intervention.
    """

    def __init__(
        self,
        scene_graph: Mapping[str, Any],
        config: Optional[OcclusionCounterfactualConfig] = None,
        symgrap_cfg: Optional[JournalSymGrapConfig] = None,
    ):
        self.scene_graph = copy.deepcopy(dict(scene_graph))
        self.cfg = config or OcclusionCounterfactualConfig(enabled=True)
        self.symgrap_cfg = symgrap_cfg or JournalSymGrapConfig(
            ablation_id="C4",
            confidence_weighted=True,
            probabilistic_traversal=True,
            occlusion_aware_ops=True,
        )
        self._baseline_validator = CausalValidator(self.scene_graph)

    def _evaluate_mutated_graph(
        self,
        mutated_graph: Dict[str, Any],
        question: str,
        before_answer: str,
        before_conf: float,
        before_trace: Mapping[str, Any],
        intervention_type: str,
        target_descriptor: Dict[str, Any],
        *,
        gold_program: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        mutated_tagged = {
            **mutated_graph,
            "evidence_modality": "simulated_counterfactual_state",
            "is_actual_observation": False,
        }
        reasoner = JournalSymGrapReasoner(mutated_tagged, self.symgrap_cfg)
        after_ans_dict, after_trace = reasoner.reason(question, gold_program=gold_program)
        after_ans = str(after_ans_dict.get("best_candidate_answer", after_ans_dict.get("answer", "unknown")))
        after_conf = float(after_ans_dict.get("confidence", 0.5))

        answer_changed = after_ans.strip().lower() != before_answer.strip().lower()
        conf_shift = round(after_conf - before_conf, 5)
        before_nodes = sorted(before_trace.get("used_node_ids", []))
        after_nodes = sorted(after_trace.get("used_node_ids", []))

        return {
            "intervention_type": intervention_type,
            "evidence_status": "simulated_counterfactual_not_observed",
            "is_actual_observation": False,
            "target": target_descriptor,
            "before_answer": before_answer,
            "after_answer": after_ans,
            "answer_changed": bool(answer_changed),
            "before_confidence": round(before_conf, 5),
            "after_confidence": round(after_conf, 5),
            "confidence_delta": conf_shift,
            "causal_sensitivity_score": round(float(1.0 if answer_changed else min(1.0, abs(conf_shift) * 2.0)), 4),
            "trace_comparison": {
                "before_used_nodes": before_nodes,
                "after_used_nodes": after_nodes,
                "trace_nodes_changed": before_nodes != after_nodes,
                "before_num_steps": int(before_trace.get("num_steps", 0)),
                "after_num_steps": int(after_trace.get("num_steps", 0)),
            },
        }

    def validate(
        self,
        question: str,
        answer_dict: Mapping[str, Any],
        trace_dict: Mapping[str, Any],
        evidence_dict: Mapping[str, Any],
        *,
        gold_program: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        orig_ans = str(answer_dict.get("best_candidate_answer", answer_dict.get("answer", "unknown")))
        orig_conf = float(answer_dict.get("confidence", 0.5))

        base_report = self._baseline_validator.validate(question, orig_ans, dict(evidence_dict))
        if not self.cfg.enabled:
            return {
                **base_report,
                "schema_version": "1.1-journal",
                "occlusion_interventions_enabled": False,
                "occlusion_interventions": [],
            }

        interventions: List[Dict[str, Any]] = []
        occ_edges = list(self.scene_graph.get("occlusion_edges", []))
        if not occ_edges:
            occ_edges = [
                {"occluder": e["source"], "occludee": e["target"], "occlusion_probability": e.get("confidence", 0.5)}
                for e in self.scene_graph.get("edges", [])
                if e.get("relation") == "occludes"
            ]

        # 1. Remove an occluding object (`remove_occluding_object`).
        occluder_ids = []
        for oe in occ_edges:
            uid = str(oe.get("occluder") or oe.get("source", ""))
            if uid and uid not in occluder_ids:
                occluder_ids.append(uid)
        for uid in occluder_ids[: self.cfg.max_interventions_per_type]:
            g_mut = copy.deepcopy(self.scene_graph)
            affected_occludees = {
                str(oe.get("occludee") or oe.get("target"))
                for oe in occ_edges
                if str(oe.get("occluder") or oe.get("source")) == uid
            }
            g_mut["nodes"] = [n for n in g_mut.get("nodes", []) if n["id"] != uid]
            for n in g_mut["nodes"]:
                if n["id"] in affected_occludees:
                    n["simulated_visibility_restored"] = True
                    n["visibility"] = min(1.0, float(n.get("visibility", 0.5)) + 0.35)
            for ekey in ("edges", "spatial_edges"):
                if ekey in g_mut:
                    g_mut[ekey] = [e for e in g_mut[ekey] if e.get("source") != uid and e.get("target") != uid]
            if "occlusion_edges" in g_mut:
                g_mut["occlusion_edges"] = [
                    oe for oe in g_mut["occlusion_edges"]
                    if oe.get("occluder") != uid and oe.get("occludee") != uid
                ]
            interventions.append(
                self._evaluate_mutated_graph(
                    g_mut, question, orig_ans, orig_conf, trace_dict,
                    "remove_occluding_object",
                    {"occluder_id": uid, "released_occludees": sorted(affected_occludees)},
                    gold_program=gold_program,
                )
            )

        # 2. Remove an occluded object or unconfirmed hypothesis (`remove_occluded_object_hypothesis`).
        occluded_targets = [
            n["id"] for n in self.scene_graph.get("nodes", [])
            if float(n.get("visibility", 1.0)) < 0.85 or n.get("observation_tier") == "partially_observed"
        ]
        for vid in occluded_targets[: self.cfg.max_interventions_per_type]:
            g_mut = copy.deepcopy(self.scene_graph)
            g_mut["nodes"] = [n for n in g_mut.get("nodes", []) if n["id"] != vid]
            for ekey in ("edges", "spatial_edges"):
                if ekey in g_mut:
                    g_mut[ekey] = [e for e in g_mut[ekey] if e.get("source") != vid and e.get("target") != vid]
            if "occlusion_edges" in g_mut:
                g_mut["occlusion_edges"] = [
                    oe for oe in g_mut["occlusion_edges"]
                    if oe.get("occluder") != vid and oe.get("occludee") != vid
                ]
            g_mut["unconfirmed_hypotheses"] = []
            interventions.append(
                self._evaluate_mutated_graph(
                    g_mut, question, orig_ans, orig_conf, trace_dict,
                    "remove_occluded_object_hypothesis",
                    {"removed_occluded_node_id": vid},
                    gold_program=gold_program,
                )
            )

        # 3. Change an occlusion ordering (`flip_occlusion_ordering`).
        for oe in occ_edges[: self.cfg.max_interventions_per_type]:
            uid = str(oe.get("occluder") or oe.get("source", ""))
            vid = str(oe.get("occludee") or oe.get("target", ""))
            if not uid or not vid:
                continue
            g_mut = copy.deepcopy(self.scene_graph)
            n_map = {n["id"]: n for n in g_mut.get("nodes", [])}
            if uid in n_map and vid in n_map:
                cu, cv = list(n_map[uid]["centroid"]), list(n_map[vid]["centroid"])
                cu[2], cv[2] = cv[2], cu[2]
                n_map[uid]["centroid"], n_map[vid]["centroid"] = cu, cv
            g_mut = recompute_spatial_edges(g_mut)
            g_mut["occlusion_edges"] = [
                (
                    {**x, "occluder": vid, "occludee": uid}
                    if (x.get("occluder") == uid and x.get("occludee") == vid)
                    else x
                )
                for x in g_mut.get("occlusion_edges", [])
            ]
            interventions.append(
                self._evaluate_mutated_graph(
                    g_mut, question, orig_ans, orig_conf, trace_dict,
                    "flip_occlusion_ordering",
                    {"original_occluder": uid, "original_occludee": vid},
                    gold_program=gold_program,
                )
            )

        # 4. Remove an uncertain graph relation (`remove_uncertain_relation`).
        used_unc_edges = [
            e for e in trace_dict.get("used_edges", [])
            if float(e.get("edge_uncertainty", 0.0)) >= self.cfg.uncertain_edge_threshold
        ]
        if not used_unc_edges:
            used_unc_edges = [
                e for e in self.scene_graph.get("spatial_edges", self.scene_graph.get("edges", []))
                if float(e.get("uncertainty", 0.0)) >= self.cfg.uncertain_edge_threshold
            ]
        for ue in used_unc_edges[: self.cfg.max_interventions_per_type]:
            u, v, r = ue.get("source"), ue.get("target"), ue.get("relation")
            g_mut = copy.deepcopy(self.scene_graph)
            for ekey in ("edges", "spatial_edges"):
                if ekey in g_mut:
                    g_mut[ekey] = [
                        e for e in g_mut[ekey]
                        if not (e.get("source") == u and e.get("target") == v and e.get("relation") == r)
                    ]
            interventions.append(
                self._evaluate_mutated_graph(
                    g_mut, question, orig_ans, orig_conf, trace_dict,
                    "remove_uncertain_relation",
                    {"source": u, "target": v, "relation": r},
                    gold_program=gold_program,
                )
            )

        # 5. Alter an inferred geometric hypothesis (`alter_inferred_geometry_hypothesis`: revert inferred centroid to observed visible centroid).
        inferred_nodes = [
            n for n in self.scene_graph.get("nodes", [])
            if isinstance(n.get("observed_geometry"), Mapping)
            or float(((n.get("decoupled_uncertainties") or {}).get("geometric_uncertainty") or {}).get("inferred_hidden_volume_fraction", 0.0)) > 0.02
        ]
        for nd in inferred_nodes[: self.cfg.max_interventions_per_type]:
            nid = nd["id"]
            g_mut = copy.deepcopy(self.scene_graph)
            for mnode in g_mut.get("nodes", []):
                if mnode["id"] == nid:
                    obs_c = (mnode.get("observed_geometry") or {}).get("visible_centroid")
                    if obs_c:
                        mnode["centroid"] = list(obs_c)
                    else:
                        c_cur = list(mnode.get("centroid", [0.0, 0.0, 0.0]))
                        c_cur[2] = round(float(c_cur[2] - 0.06), 5)
                        mnode["centroid"] = c_cur
            g_mut = recompute_spatial_edges(g_mut)
            interventions.append(
                self._evaluate_mutated_graph(
                    g_mut, question, orig_ans, orig_conf, trace_dict,
                    "alter_inferred_geometry_hypothesis",
                    {"node_id": nid, "action": "revert_to_observed_visible_geometry"},
                    gold_program=gold_program,
                )
            )

        n_changed = sum(1 for iv in interventions if iv["answer_changed"])
        return {
            **base_report,
            "schema_version": "1.1-journal",
            "actual_observation_preserved": True,
            "occlusion_interventions_enabled": True,
            "num_occlusion_interventions": len(interventions),
            "num_answer_flipping_interventions": n_changed,
            "occlusion_causal_sensitivity_mean": round(
                sum(iv["causal_sensitivity_score"] for iv in interventions) / float(max(len(interventions), 1)),
                4,
            ),
            "occlusion_interventions": interventions,
        }
