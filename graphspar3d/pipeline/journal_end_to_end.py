"""End-to-End Journal GraphSpaR3D Pipeline (`E0`–`E5`) preserving untouched `end_to_end.py`.

Strictly enforces the central GraphSpaR3D single-image VQA contract:
- Input:  `(one RGB image, one natural-language question)`
- Output: `(answer, structured reasoning trace, calibrated confidence, explainable evidence)`

Connects all four modular journal phases:
1. Phase 1 — MuSeP (`A0`..`A5`)
2. Phase 2 — 3DPSG (`B0`..`B5`)
3. Phase 3 — SymGrap (`C0`..`C4`)
4. Phase 4 — Dual Explainability (`D0`..`D4`)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import torch

from graphspar3d.explain.journal.dual_explainability_engine import (
    DualExplainabilityJournalEngine,
    JournalExplainabilityConfig,
)
from graphspar3d.musep.amodal.identity_tracker import (
    ObjectIdentityLineage,
    remap_amodal_artifacts_on_renumber,
)
from graphspar3d.musep.amodal.stage01_amodal import AmodalStageConfig, Stage01AmodalMasks
from graphspar3d.musep.geometry.stage04_occlusion_geometry import (
    OcclusionGeometryStageConfig,
    Stage04OcclusionAwareGeometry,
    remap_geometry_artifacts_on_renumber,
)
from graphspar3d.musep.integrated.integrator import MuSePOutputIntegrator
from graphspar3d.musep.perception.apply import apply_perception_refinement
from graphspar3d.musep.perception.background_filter import (
    BackgroundFilterConfig,
    reject_background_fragments,
)
from graphspar3d.musep.perception.dedup import deduplicate_objects
from graphspar3d.musep.perception.phantom_filter import (
    PhantomFilterConfig,
    reject_harmful_phantoms,
)
from graphspar3d.musep.severity.estimators import (
    MuSePSeverityEngine,
    OcclusionSeverityConfig,
)
from graphspar3d.musep.uncertainty.estimators import (
    MuSePUncertaintyConfig,
    MuSePUncertaintyEngine,
)
from graphspar3d.paths import PROJECT_ROOT
from graphspar3d.pipeline_io.config import load_merged_config, load_perception_config
from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.psg3d.graph.node_identity import renumber_pipeline_objects
from graphspar3d.psg3d.journal.stage05_journal_scene_graph import (
    Journal3DPSGConfig,
    Stage05JournalSceneGraph,
)
from graphspar3d.psg3d.uncertainty.pipeline.stage01_masks import Stage01Masks
from graphspar3d.psg3d.uncertainty.pipeline.stage02_attributes import Stage02Attributes
from graphspar3d.psg3d.uncertainty.pipeline.stage03_vggt import Stage03VGGT
from graphspar3d.psg3d.uncertainty.pipeline.stage04_mask_projection import Stage04MaskProjection
from graphspar3d.symgrap.journal.reasoner import (
    JournalSymGrapConfig,
    JournalSymGrapReasoner,
)
from graphspar3d.utils.checkpoint_paths import (
    resolve_color_classifier,
    resolve_dinov2_dir,
    resolve_material_classifier,
    resolve_sam2_checkpoint,
    resolve_shape_classifier,
    resolve_vggt_cache,
)
from graphspar3d.utils.memory_report import MemoryTracker
from graphspar3d.utils.object_registry import build_object_registry
from graphspar3d.utils.runtime_profile import RuntimeProfiler
from graphspar3d.utils.spatial_relations import load_masks_for_objects


@dataclass
class EndToEndJournalConfig:
    """Complete 4-module configuration for `E0`–`E5` system ablations."""

    ablation_id: str = "E4"
    amodal: AmodalStageConfig = field(default_factory=AmodalStageConfig)
    occlusion_geometry: OcclusionGeometryStageConfig = field(default_factory=OcclusionGeometryStageConfig)
    uncertainty: MuSePUncertaintyConfig = field(default_factory=MuSePUncertaintyConfig)
    severity: OcclusionSeverityConfig = field(default_factory=OcclusionSeverityConfig)
    psg3d: Journal3DPSGConfig = field(default_factory=Journal3DPSGConfig)
    symgrap: JournalSymGrapConfig = field(default_factory=JournalSymGrapConfig)
    explainability: JournalExplainabilityConfig = field(default_factory=JournalExplainabilityConfig)
    skip_visualizations: bool = True

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]], project_root: Optional[Path] = None) -> "EndToEndJournalConfig":
        cfg = cfg or {}
        root = project_root or PROJECT_ROOT
        return cls(
            ablation_id=str(cfg.get("experiment", {}).get("ablation_id", "E4")),
            amodal=AmodalStageConfig.from_dict(cfg),
            occlusion_geometry=OcclusionGeometryStageConfig.from_dict(cfg),
            uncertainty=MuSePUncertaintyConfig.from_dict(cfg),
            severity=OcclusionSeverityConfig.from_dict(cfg, project_root=root),
            psg3d=Journal3DPSGConfig.from_dict(cfg),
            symgrap=JournalSymGrapConfig.from_dict(cfg),
            explainability=JournalExplainabilityConfig.from_dict(cfg),
            skip_visualizations=bool(cfg.get("musep_runner", {}).get("skip_visualizations", True)),
        )


def _build_stage01_visible(base_cfg: Dict[str, Any], device: str) -> Stage01Masks:
    sam_cfg = base_cfg.get("sam2", {})
    s01_cfg = base_cfg.get("stage01_masks", {})
    reserved = {
        "points_per_side",
        "vggt_before_attributes",
        "multiscale_enabled",
        "multiscale_scale",
        "multiscale_grid",
        "multiscale_sparse_ratio",
        "cc_proposals_enabled",
        "cc_min_saturation",
        "cc_min_area_frac",
        "coverage_recovery_enabled",
        "coverage_min_ratio",
        "coverage_recovery_iou_max",
    }
    kwargs = {k: v for k, v in s01_cfg.items() if k not in reserved}
    return Stage01Masks(
        checkpoint=str(resolve_sam2_checkpoint(base_cfg)),
        model_cfg=sam_cfg.get("model_cfg", "configs/sam2.1/sam2.1_hiera_s.yaml"),
        points_per_side=int(s01_cfg.get("points_per_side", 32)),
        device=device,
        **kwargs,
    )


class JournalGraphSpaR3DPipeline:
    """
    Modular end-to-end single-image inference pipeline executing MuSeP -> 3DPSG -> SymGrap -> Dual Explainability.
    """

    def __init__(
        self,
        config: Optional[EndToEndJournalConfig] = None,
        *,
        base_cfg: Optional[Dict[str, Any]] = None,
        device: str = "cuda",
        project_root: Optional[Path] = None,
    ):
        self.project_root = Path(project_root) if project_root is not None else PROJECT_ROOT
        self.cfg = config or EndToEndJournalConfig()
        self.base_cfg = base_cfg or load_merged_config(self.project_root / "configs")
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    def build_scene_representation(self, image_path: Path, scene_run_dir: Path) -> Dict[str, Any]:
        """Run Phase 1 (MuSeP) and Phase 2 (3DPSG) from ONE RGB image (cached per image when answering multiple questions)."""
        image_path = Path(image_path).resolve()
        scene_run_dir = Path(scene_run_dir).resolve()
        j_sg_path = scene_run_dir / "05_scene_graph" / "scene_graph_journal_v1_1.json"
        if j_sg_path.is_file():
            return json.loads(j_sg_path.read_text(encoding="utf-8"))

        out = OutputManager(scene_run_dir)
        mem = MemoryTracker()
        prof = RuntimeProfiler()
        skip_viz = self.cfg.skip_visualizations

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        prof.start("e2e_scene_total")
        s01_vis = _build_stage01_visible(self.base_cfg, self.device)
        s01_amo = Stage01AmodalMasks(s01_vis, self.cfg.amodal, device=self.device)

        visible_masks = s01_amo.run_visible_discovery(
            image_path, out, enable_depth_split=False, memory_tracker=mem,
            skip_visualization=skip_viz, runtime_profiler=prof,
        )

        vggt_cfg = self.base_cfg.get("vggt", {})
        point_map = Stage03VGGT(
            hf_model_id=vggt_cfg.get("hf_model_id", "facebook/VGGT-1B"),
            local_cache=str(resolve_vggt_cache(self.base_cfg)),
            dtype=vggt_cfg.get("dtype", "float16"),
            device=self.device,
        ).run(
            image_path, out.geometry_dir, memory_tracker=mem,
            skip_visualization=skip_viz, runtime_profiler=prof,
        )

        if bool(self.base_cfg.get("stage01_masks", {}).get("split_enable_depth", True)):
            visible_masks = s01_vis.refine_with_pointmap(
                visible_masks, image_path, point_map, out,
                skip_visualization=skip_viz, runtime_profiler=prof,
            )

        s01_amo.complete_amodal_from_visible(
            image_path, visible_masks, out, memory_tracker=mem,
            skip_visualization=skip_viz, runtime_profiler=prof,
        )

        attr_cfg = self.base_cfg.get("attributes", {})
        Stage02Attributes(
            dinov2_path=str(resolve_dinov2_dir(self.base_cfg)),
            shape_checkpoint=resolve_shape_classifier(self.base_cfg),
            color_checkpoint=resolve_color_classifier(self.base_cfg),
            material_checkpoint=resolve_material_classifier(self.base_cfg),
            device=self.device,
            small_bbox_ratio=float(attr_cfg.get("small_bbox_ratio", 0.65)),
            debug_dir=out.attributes_dir,
            use_crop_hygiene=bool(attr_cfg.get("use_crop_hygiene", True)),
            crop_mode=str(attr_cfg.get("crop_mode", "scene_bbox")),
        ).run(
            out=out, image_path=image_path, memory_tracker=mem,
            skip_visualization=skip_viz, runtime_profiler=prof,
        )

        if self.cfg.occlusion_geometry.enabled:
            Stage04OcclusionAwareGeometry(self.cfg.occlusion_geometry).run(
                masks_json_path=out.masks_json,
                npz_path=out.point_map_npz,
                output_dir=out.geometry_dir,
                image_path=image_path,
                amodal_masks_json_path=out.masks_dir / "amodal_masks.json",
                attributes_json_path=out.attributes_json,
            )
        else:
            Stage04MaskProjection(
                min_points_threshold=self.base_cfg.get("stage04_mask_projection", {}).get("min_points_threshold", 50),
                fallback_to_2d=self.base_cfg.get("stage04_mask_projection", {}).get("fallback_to_2d", True),
            ).run(
                masks_json_path=out.masks_json,
                npz_path=out.point_map_npz,
                output_dir=out.geometry_dir,
                image_path=image_path,
                attributes_json_path=out.attributes_json,
            )

        lift_data = out.read_json(out.objects_3d_json)
        attr_payload = out.read_json(out.attributes_json)
        masks_payload = out.read_json(out.masks_json)
        masks_list = masks_payload["masks"]
        masks_by_id = {m["id"]: m for m in masks_list}
        img_h, img_w = masks_payload["image_size"]

        perc_cfg = load_perception_config(self.base_cfg)
        if perc_cfg.any_enabled():
            refined, _ = apply_perception_refinement(
                attr_payload["objects"],
                lift_data["objects"],
                masks_by_id,
                point_map,
                (img_h, img_w),
                out.masks_dir,
                {**perc_cfg.__dict__, "size_estimation": self.base_cfg.get("size_estimation", {})},
            )
            attr_payload["objects"] = refined
            out.write_json(attr_payload, out.attributes_json)
        else:
            refined = attr_payload["objects"]

        for oid, od in lift_data["objects"].items():
            match = next((a for a in refined if a["id"] == oid), None)
            if match:
                od["label"] = match["object_name"]
        out.write_json(lift_data, out.objects_3d_json)

        lineage = ObjectIdentityLineage.from_stage01_ids([m["id"] for m in masks_list])
        object_masks = load_masks_for_objects(masks_list, out.masks_dir, (img_h, img_w))
        objects_3d_dict, refined, bg_rep = reject_background_fragments(
            lift_data["objects"], refined, masks_by_id, object_masks,
            image_size=(img_h, img_w), cfg=BackgroundFilterConfig(enabled=True),
        )
        bg_rem = set(bg_rep.get("removed_ids", []))
        masks_list = [m for m in masks_list if m["id"] not in bg_rem]
        object_masks = {k: v for k, v in object_masks.items() if k in objects_3d_dict}
        masks_by_id = {m["id"]: m for m in masks_list}

        objects_3d_dict, refined, pf_rep = reject_harmful_phantoms(
            objects_3d_dict, refined, masks_by_id, object_masks,
            image_size=(img_h, img_w), cfg=PhantomFilterConfig(enabled=True),
        )
        pf_rem = set(pf_rep.get("removed_ids", []))
        masks_list = [m for m in masks_list if m["id"] not in pf_rem]
        object_masks = {k: v for k, v in object_masks.items() if k in objects_3d_dict}
        masks_by_id = {m["id"]: m for m in masks_list}

        objects_3d_dict, refined, dedup_rep = deduplicate_objects(
            objects_3d_dict, refined, masks_by_id, object_masks, strategy="graph_aware",
        )
        surviving = set(objects_3d_dict.keys())
        masks_list = [m for m in masks_list if m["id"] in surviving]

        objects_3d_dict, refined, masks_list, id_map = renumber_pipeline_objects(
            objects_3d_dict, refined, masks_list,
        )
        lineage.record_filter_removals(
            bg_removed=bg_rem, phantom_removed=pf_rem,
            dedup_removed=set(dedup_rep.get("removed_duplicates", [])), id_map=id_map,
        )
        lift_data["objects"] = objects_3d_dict
        out.write_json(lift_data, out.objects_3d_json)
        attr_payload["objects"] = refined
        out.write_json(attr_payload, out.attributes_json)
        out.write_json({**masks_payload, "masks": masks_list, "num_masks": len(masks_list)}, out.masks_json)
        remap_amodal_artifacts_on_renumber(out.masks_dir, id_map, surviving)
        remap_geometry_artifacts_on_renumber(out.geometry_dir, id_map, surviving)
        out.write_json(lineage.to_dict(), out.object_registry_dir / "identity_lineage.json")

        registry = build_object_registry(lift_data["objects"], refined, {m["id"]: m for m in masks_list})
        out.write_json(registry, out.object_registry_json)

        if self.cfg.uncertainty.enabled:
            MuSePUncertaintyEngine(self.cfg.uncertainty, project_root=self.project_root).run_on_directory(scene_run_dir)
        if self.cfg.severity.enabled:
            MuSePSeverityEngine(self.cfg.severity, project_root=self.project_root).run_on_directory(scene_run_dir)

        MuSePOutputIntegrator().integrate_run_directory(scene_run_dir, ablation_id=self.cfg.ablation_id)

        # Phase 2: 3DPSG Scene Graph Construction
        scene_graph = Stage05JournalSceneGraph(self.cfg.psg3d).run_on_directory(
            scene_run_dir, skip_visualization=skip_viz
        )
        prof.end("e2e_scene_total", num_nodes=scene_graph.get("num_nodes", 0))
        gpu_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
        mem.record("scene_complete", extra={"gpu_peak_mb": gpu_peak_mb})
        mem.write(out.memory_report_json)
        return scene_graph

    def answer_question(
        self,
        image_path: Path,
        question: str,
        run_dir: Path,
        *,
        scene_cache_dir: Optional[Path] = None,
        gold_program: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        """
        Execute single-image VQA (`one RGB image + one natural-language question`) end-to-end.
        """
        t0 = time.perf_counter()
        sdir = Path(scene_cache_dir or run_dir).resolve()
        scene_graph = self.build_scene_representation(image_path, sdir)

        # Phase 3: SymGrap Symbolic Graph Reasoning
        reasoner = JournalSymGrapReasoner(scene_graph, self.cfg.symgrap)
        answer_dict, trace_dict = reasoner.reason(question, gold_program=gold_program)

        q_out = Path(run_dir).resolve()
        (q_out / "06_reasoning").mkdir(parents=True, exist_ok=True)
        (q_out / "06_reasoning" / "answer.json").write_text(json.dumps(answer_dict, indent=2), encoding="utf-8")
        (q_out / "06_reasoning" / "reasoning_trace.json").write_text(json.dumps(trace_dict, indent=2), encoding="utf-8")

        # Phase 4: Dual Explainability & Faithfulness Validation (symbolic answer locked!)
        expl_engine = DualExplainabilityJournalEngine(self.cfg.explainability)
        expl_bundle = expl_engine.explain(
            question,
            scene_graph,
            answer_dict,
            trace_dict,
            image_path=image_path,
            gold_program=gold_program,
            output_dir=q_out,
        )

        total_s = round(time.perf_counter() - t0, 4)
        final_output = {
            "schema_version": "1.1-journal",
            "single_image_inference_protocol": True,
            "ablation_id": self.cfg.ablation_id,
            "image_path": str(image_path),
            "question": question,
            "answer": answer_dict["answer"],
            "best_candidate_answer": answer_dict.get("best_candidate_answer", answer_dict["answer"]),
            "abstained": answer_dict.get("abstained", False),
            "confidence": answer_dict.get("confidence"),
            "epistemic_uncertainty": answer_dict.get("epistemic_uncertainty"),
            "symbolic_answer_overridden": False,
            "reasoning_trace": trace_dict,
            "explainable_evidence": {
                "evidence_subgraph": expl_bundle["evidence_subgraph"],
                "graph_cot_summary": expl_bundle["graph_cot"].get("summary"),
                "faithfulness_metrics": expl_bundle["faithfulness_metrics"],
            },
            "runtime_s": total_s,
        }
        (q_out / "end_to_end_result.json").write_text(json.dumps(final_output, indent=2), encoding="utf-8")
        return final_output
