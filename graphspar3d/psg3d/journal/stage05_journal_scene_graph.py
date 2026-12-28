"""Parallel Stage 05 Journal 3D Probabilistic Scene Graph builder (`B0`–`B5`).

Preserves baseline `Stage05SceneGraph` untouched (`B0`) and writes backward-compatible
`05_scene_graph/scene_graph.json` alongside `05_scene_graph/scene_graph_journal_v1_1.json`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from graphspar3d.psg3d.journal.adaptive_refinement import (
    AdaptiveGraphRefinementConfig,
    AdaptiveSceneGraphRefiner,
)
from graphspar3d.psg3d.journal.missing_object_hypotheses import (
    ConservativeMissingObjectHandler,
    MissingObjectHypothesisConfig,
)
from graphspar3d.psg3d.journal.occlusion_edges import (
    ExplicitOcclusionEdgeBuilder,
    ExplicitOcclusionEdgeConfig,
)
from graphspar3d.psg3d.journal.probabilistic_association import (
    ProbabilisticAssociationConfig,
    ProbabilisticObjectAssociator,
)
from graphspar3d.psg3d.journal.schema import PSG3D_JOURNAL_SCHEMA_VERSION
from graphspar3d.psg3d.uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph


@dataclass
class Journal3DPSGConfig:
    """Top-level 3DPSG journal-extension configuration (`B0`–`B5`)."""

    ablation_id: str = "B0"
    probabilistic_association: ProbabilisticAssociationConfig = field(default_factory=ProbabilisticAssociationConfig)
    explicit_occlusion_edges: ExplicitOcclusionEdgeConfig = field(default_factory=ExplicitOcclusionEdgeConfig)
    adaptive_refinement: AdaptiveGraphRefinementConfig = field(default_factory=AdaptiveGraphRefinementConfig)
    missing_object_hypotheses: MissingObjectHypothesisConfig = field(default_factory=MissingObjectHypothesisConfig)
    scorer_checkpoint: Optional[str] = None

    def any_extension_enabled(self) -> bool:
        return bool(
            self.probabilistic_association.enabled
            or self.explicit_occlusion_edges.enabled
            or self.adaptive_refinement.enabled
            or self.missing_object_hypotheses.enabled
        )

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "Journal3DPSGConfig":
        cfg = cfg or {}
        psg = cfg.get("psg3d_journal", cfg)
        return cls(
            ablation_id=str(psg.get("ablation_id", cfg.get("experiment", {}).get("ablation_id", "B0"))),
            probabilistic_association=ProbabilisticAssociationConfig.from_dict(psg),
            explicit_occlusion_edges=ExplicitOcclusionEdgeConfig.from_dict(psg),
            adaptive_refinement=AdaptiveGraphRefinementConfig.from_dict(psg),
            missing_object_hypotheses=MissingObjectHypothesisConfig.from_dict(psg),
            scorer_checkpoint=psg.get("scorer_checkpoint"),
        )


def _load_bool_png(path: Path, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != hw:
        arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
    return arr > 127


class Stage05JournalSceneGraph:
    """Modular Stage 05 builder running `B0` baseline or `B1`–`B5` journal extensions."""

    def __init__(self, config: Optional[Journal3DPSGConfig] = None, baseline_kwargs: Optional[Dict[str, Any]] = None):
        self.cfg = config or Journal3DPSGConfig()
        self._baseline = Stage05SceneGraph(**(baseline_kwargs or {}))
        self._associator = ProbabilisticObjectAssociator(self.cfg.probabilistic_association)
        self._occ_builder = ExplicitOcclusionEdgeBuilder(self.cfg.explicit_occlusion_edges)
        self._refiner = AdaptiveSceneGraphRefiner(self.cfg.adaptive_refinement)
        self._missing_handler = ConservativeMissingObjectHandler(self.cfg.missing_object_hypotheses)

    def run_on_directory(self, run_dir: Path, *, skip_visualization: bool = True) -> Dict[str, Any]:
        run_dir = Path(run_dir)
        masks_dir = run_dir / "01_masks"
        attr_dir = run_dir / "02_attributes"
        geom_dir = run_dir / "03_geometry"
        reg_dir = run_dir / "04_object_registry"
        sg_dir = run_dir / "05_scene_graph"
        sg_dir.mkdir(parents=True, exist_ok=True)

        mp = json.loads((masks_dir / "masks.json").read_text(encoding="utf-8"))
        image_path = Path(str(mp.get("image_path", "")))
        hw = (int(mp.get("image_size", [320, 480])[0]), int(mp.get("image_size", [320, 480])[1]))

        # Step 1: Run untouched baseline Stage05SceneGraph first to establish B0 graph & visibility scores.
        self._baseline.run(
            objects_3d_json_path=geom_dir / "objects_3d.json",
            masks_dir=masks_dir,
            output_dir=sg_dir,
            image_path=image_path,
            attributes_json_path=attr_dir / "attributes.json",
            skip_visualization=skip_visualization,
        )
        base_sg = json.loads((sg_dir / "scene_graph.json").read_text(encoding="utf-8"))

        if not self.cfg.any_extension_enabled():
            journal_stub = {
                **base_sg,
                "schema_version": PSG3D_JOURNAL_SCHEMA_VERSION,
                "ablation_id": self.cfg.ablation_id,
                "spatial_edges": [e for e in base_sg.get("edges", []) if e.get("relation") not in ("occludes", "occluded_by")],
                "occlusion_edges": [e for e in base_sg.get("edges", []) if e.get("relation") in ("occludes", "occluded_by")],
                "unconfirmed_hypotheses": [],
                "association_report": {"enabled": False},
                "refinement_report": {"enabled": False},
            }
            (sg_dir / "scene_graph_journal_v1_1.json").write_text(json.dumps(journal_stub, indent=2), encoding="utf-8")
            return journal_stub

        # Load optional MuSeP v1.1-journal artifacts when available.
        amodal_by_id: Dict[str, dict] = {}
        am_path = masks_dir / "amodal_masks.json"
        if am_path.is_file():
            amodal_by_id = {o["id"]: o for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", [])}

        unc_by_id: Dict[str, dict] = {}
        upath = reg_dir / "musep_uncertainty.json"
        if upath.is_file():
            unc_by_id = json.loads(upath.read_text(encoding="utf-8")).get("objects", {})

        j_geom_path = geom_dir / "objects_3d_journal.json"
        j_geom_objs = (
            json.loads(j_geom_path.read_text(encoding="utf-8")).get("objects", {})
            if j_geom_path.is_file()
            else json.loads((geom_dir / "objects_3d.json").read_text(encoding="utf-8")).get("objects", {})
        )

        vis_masks: Dict[str, np.ndarray] = {}
        amo_masks: Dict[str, np.ndarray] = {}
        occ_masks: Dict[str, np.ndarray] = {}
        for m in mp.get("masks", []):
            oid = m["id"]
            vm = _load_bool_png(masks_dir / m.get("mask_path", f"masks/{oid}_mask.png"), hw)
            if vm is not None:
                vis_masks[oid] = vm
            amb = (amodal_by_id.get(oid) or {}).get("amodal", {})
            if amb.get("amodal_mask_path"):
                am_arr = _load_bool_png(masks_dir / amb["amodal_mask_path"], hw)
                if am_arr is not None:
                    amo_masks[oid] = am_arr
            if amb.get("inferred_occluded_mask_path"):
                oc_arr = _load_bool_png(masks_dir / amb["inferred_occluded_mask_path"], hw)
                if oc_arr is not None:
                    occ_masks[oid] = oc_arr

        nodes_by_id: Dict[str, dict] = {n["id"]: dict(n) for n in base_sg.get("nodes", [])}
        attrs_by_id: Dict[str, dict] = {
            oid: {
                "id": oid,
                "color": n.get("color"),
                "shape": n.get("shape"),
                "material": n.get("material"),
                "size": n.get("size"),
            }
            for oid, n in nodes_by_id.items()
        }
        ex_probs = {
            oid: float(
                (unc_by_id.get(oid) or {})
                .get("object_existence_uncertainty", {})
                .get("calibrated_existence_probability")
                or nodes_by_id[oid].get("confidence", {}).get("existence", 0.85)
            )
            for oid in nodes_by_id
        }

        # Step 2 (B1): Probabilistic object association.
        if self.cfg.probabilistic_association.enabled:
            assoc_objs, _, vis_masks, assoc_report = self._associator.associate(
                {oid: dict(j_geom_objs.get(oid, nodes_by_id[oid])) for oid in nodes_by_id},
                attrs_by_id,
                vis_masks,
                amodal_masks=amo_masks,
                occluded_masks=occ_masks,
                existence_probs=ex_probs,
            )
            merged_map = assoc_report.get("merged_into_map", {})
            surviving_nodes: Dict[str, dict] = {}
            for oid, nd in nodes_by_id.items():
                if oid in merged_map:
                    continue
                upd_nd = dict(nd)
                if oid in assoc_objs:
                    upd_nd["centroid"] = assoc_objs[oid].get("centroid", upd_nd.get("centroid"))
                    if "merged_member_ids" in assoc_objs[oid]:
                        upd_nd["merged_member_ids"] = assoc_objs[oid]["merged_member_ids"]
                surviving_nodes[oid] = upd_nd
            nodes_by_id = surviving_nodes
        else:
            assoc_report = {"enabled": False, "num_merged": 0}

        surviving_set = set(nodes_by_id.keys())
        current_edges = [
            dict(e)
            for e in base_sg.get("edges", [])
            if e.get("source") in surviving_set and e.get("target") in surviving_set
        ]

        # Step 3 (B2): Explicit directed occlusion edges (kept distinct from spatial edges!).
        if self.cfg.explicit_occlusion_edges.enabled:
            occ_records = self._occ_builder.build_occlusion_edges(
                nodes_by_id,
                vis_masks,
                inferred_occluded_masks=occ_masks,
                amodal_records=amodal_by_id,
                uncertainty_records=unc_by_id,
            )
            explicit_occ_dicts = [r.to_dict() for r in occ_records]
        else:
            occ_records = []
            explicit_occ_dicts = [
                {**e, "edge_family": "occlusion"}
                for e in current_edges
                if e.get("relation") in ("occludes", "occluded_by")
            ]

        # Step 4 (B3): Evidence-driven adaptive graph refinement.
        if self.cfg.adaptive_refinement.enabled:
            nodes_by_id, spatial_edges, refine_report = self._refiner.refine(
                nodes_by_id,
                current_edges,
                occ_records,
                uncertainty_records=unc_by_id,
            )
        else:
            spatial_edges = [
                {**e, "edge_family": "spatial"}
                for e in current_edges
                if e.get("relation") not in ("occludes", "occluded_by")
            ]
            refine_report = {"enabled": False}

        # Step 5 (B4): Observation tier classification & conservative missing-object hypotheses.
        node_tiers = self._missing_handler.classify_verified_node_tiers(nodes_by_id, amodal_by_id)
        occ_count_by_u: Dict[str, int] = {}
        for r in occ_records:
            occ_count_by_u[r.occluder_id] = occ_count_by_u.get(r.occluder_id, 0) + 1

        hypotheses = self._missing_handler.generate_hypotheses(
            nodes_by_id,
            vis_masks,
            occlusion_edges_count_by_occluder=occ_count_by_u,
            geometry_journal_objects=j_geom_objs,
        )

        # Attach decoupled node uncertainty metadata cleanly.
        for oid, nd in nodes_by_id.items():
            if oid in unc_by_id:
                nd["decoupled_uncertainties"] = unc_by_id[oid]
            nd.setdefault("confidence", {})["existence"] = round(float(ex_probs.get(oid, 0.85)), 4)

        # Build backward-compatible v1.0 `edges` list (spatial edges + optional legacy occlusion mirror)
        # while keeping `spatial_edges` and `occlusion_edges` strictly separated in v1.1 payload!
        compat_edges = list(spatial_edges)
        if self.cfg.explicit_occlusion_edges.enabled and self.cfg.explicit_occlusion_edges.mirror_to_legacy_graph_edges:
            for r in occ_records:
                compat_edges.append({
                    "source": r.occluder_id,
                    "target": r.occludee_id,
                    "relation": "occludes",
                    "edge_family": "occlusion",
                    "confidence": round(r.occlusion_confidence, 4),
                    "relation_confidence": round(r.occlusion_probability, 4),
                    "uncertainty": round(r.occlusion_uncertainty, 4),
                    "is_ambiguous": r.is_ambiguous,
                    "features": {"occlusion_score": round(r.occlusion_probability, 4)},
                })
                compat_edges.append({
                    "source": r.occludee_id,
                    "target": r.occluder_id,
                    "relation": "occluded_by",
                    "edge_family": "occlusion",
                    "confidence": round(r.occlusion_confidence, 4),
                    "relation_confidence": round(r.occlusion_probability, 4),
                    "uncertainty": round(r.occlusion_uncertainty, 4),
                    "is_ambiguous": r.is_ambiguous,
                    "features": {"occlusion_score": round(r.occlusion_probability, 4)},
                })
        elif not self.cfg.explicit_occlusion_edges.enabled:
            compat_edges.extend([e for e in current_edges if e.get("relation") in ("occludes", "occluded_by")])

        nodes_list = [nodes_by_id[k] for k in sorted(nodes_by_id.keys())]
        v1_updated = {
            **base_sg,
            "nodes": nodes_list,
            "edges": compat_edges,
            "num_nodes": len(nodes_list),
            "num_edges": len(compat_edges),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (sg_dir / "scene_graph.json").write_text(json.dumps(v1_updated, indent=2), encoding="utf-8")

        journal_payload = {
            **v1_updated,
            "schema_version": PSG3D_JOURNAL_SCHEMA_VERSION,
            "ablation_id": self.cfg.ablation_id,
            "active_components": {
                "probabilistic_association": self.cfg.probabilistic_association.enabled,
                "explicit_occlusion_edges": self.cfg.explicit_occlusion_edges.enabled,
                "adaptive_refinement": self.cfg.adaptive_refinement.enabled,
                "missing_object_hypotheses": self.cfg.missing_object_hypotheses.enabled,
            },
            "node_observation_tiers": node_tiers,
            "spatial_edges": spatial_edges,
            "occlusion_edges": explicit_occ_dicts,
            "unconfirmed_hypotheses": [h.to_dict() for h in hypotheses],
            "association_report": assoc_report,
            "refinement_report": refine_report,
        }
        (sg_dir / "scene_graph_journal_v1_1.json").write_text(
            json.dumps(journal_payload, indent=2),
            encoding="utf-8",
        )
        return journal_payload
