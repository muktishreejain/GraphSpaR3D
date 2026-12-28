"""Assembler combining Components A, B, C, and D into `musep_integrated_v1_1.json`."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

from graphspar3d.musep.amodal.schema import EvidenceSource
from graphspar3d.musep.geometry.schema import GeometryEvidenceSource
from graphspar3d.musep.integrated.schema import (
    MuSePIntegratedObject,
    MuSePIntegratedPayload,
)


class MuSePOutputIntegrator:
    """
    Combines visible/amodal masks, observed/inferred 3D geometry, refined attributes,
    6-source decoupled uncertainties, and 4-tier occlusion severity into a unified
    `04_object_registry/musep_integrated_v1_1.json` representation without altering v1.0 files.
    """

    def integrate_run_directory(
        self,
        run_dir: Path,
        *,
        ablation_id: str = "A5",
        active_components: Dict[str, bool] | None = None,
    ) -> MuSePIntegratedPayload:
        run_dir = Path(run_dir)
        masks_dir = run_dir / "01_masks"
        attr_dir = run_dir / "02_attributes"
        geom_dir = run_dir / "03_geometry"
        reg_dir = run_dir / "04_object_registry"

        mp = json.loads((masks_dir / "masks.json").read_text(encoding="utf-8"))
        image_path = str(mp.get("image_path", ""))
        image_size = [int(v) for v in mp.get("image_size", [320, 480])]
        masks_by_id = {m["id"]: m for m in mp.get("masks", [])}

        amodal_by_id: Dict[str, dict] = {}
        am_path = masks_dir / "amodal_masks.json"
        if am_path.is_file():
            amodal_by_id = {o["id"]: o for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", [])}

        attrs_by_id: Dict[str, dict] = {}
        ap = attr_dir / "attributes.json"
        if ap.is_file():
            attrs_by_id = {o["id"]: o for o in json.loads(ap.read_text(encoding="utf-8")).get("objects", [])}

        v1_geom = json.loads((geom_dir / "objects_3d.json").read_text(encoding="utf-8")).get("objects", {})
        j_geom_path = geom_dir / "objects_3d_journal.json"
        j_geom = json.loads(j_geom_path.read_text(encoding="utf-8")).get("objects", {}) if j_geom_path.is_file() else {}

        reg_v1 = json.loads((reg_dir / "object_registry.json").read_text(encoding="utf-8")).get("objects", {})

        unc_by_id: Dict[str, dict] = {}
        upath = reg_dir / "musep_uncertainty.json"
        if upath.is_file():
            unc_by_id = json.loads(upath.read_text(encoding="utf-8")).get("objects", {})

        sev_by_id: Dict[str, dict] = {}
        spath = reg_dir / "musep_occlusion_severity.json"
        if spath.is_file():
            sev_by_id = json.loads(spath.read_text(encoding="utf-8")).get("objects", {})

        lineage_map: Dict[str, str] = {}
        lpath = reg_dir / "identity_lineage.json"
        if lpath.is_file():
            ldata = json.loads(lpath.read_text(encoding="utf-8"))
            inv_map = {new_id: old_id for old_id, new_id in ldata.get("final_id_map", {}).items()}
            lineage_map = inv_map

        id_sets_match = set(reg_v1.keys()) == set(v1_geom.keys()) == set(masks_by_id.keys())
        integrated_objs: Dict[str, MuSePIntegratedObject] = {}

        for oid in sorted(reg_v1.keys()):
            r_ent = reg_v1[oid]
            m_ent = masks_by_id.get(oid, {})
            am_ent = amodal_by_id.get(oid, {})
            a_ent = attrs_by_id.get(oid, {})
            g_v1 = v1_geom.get(oid, {})
            g_j = j_geom.get(oid, {})

            obs_region = am_ent.get("observed_region") or {
                "evidence_source": EvidenceSource.OBSERVED_RGB.value,
                "visible_mask_path": m_ent.get("mask_path", f"masks/{oid}_mask.png"),
                "visible_crop_path": m_ent.get("crop_path", f"masks/crops/{oid}_crop.png"),
                "visible_bbox": m_ent.get("bbox", r_ent.get("bbox")),
                "visible_area": int(m_ent.get("area", 0)),
            }
            am_region = am_ent.get("amodal") or {
                "status": "visible_only_baseline",
                "backend": "sam2_visible_only",
                "amodal_mask_path": None,
                "inferred_occluded_mask_path": None,
                "inferred_evidence_source": None,
                "visible_area": int(m_ent.get("area", 0)),
                "amodal_area": None,
                "inferred_occluded_area": None,
                "occlusion_ratio": None,
                "amodal_confidence": None,
            }
            sev_block = sev_by_id.get(oid) or am_ent.get("occlusion_severity") or {
                "level": "unknown",
                "reliable": False,
                "estimator": "disabled",
            }
            obs_geom = g_j.get("observed_geometry") or {
                "evidence_source": GeometryEvidenceSource.OBSERVED_VGGT.value,
                "visible_centroid": g_v1.get("centroid"),
                "visible_extent": g_v1.get("extent"),
                "num_consistent_inlier_points": g_v1.get("num_points", 0),
                "depth_std": g_v1.get("depth_std", 0.0),
                "geometry_reliability": g_v1.get("geometry_reliability", 0.0),
                "fallback_used": g_v1.get("fallback_used", False),
            }
            inf_geom = g_j.get("inferred_geometry") or {
                "active": False,
                "evidence_source": None,
                "completion_method": "disabled",
                "inferred_amodal_centroid": None,
                "inferred_amodal_extent": None,
            }
            unc_block = unc_by_id.get(oid) or {
                "segmentation_uncertainty": {"enabled": False},
                "amodal_completion_uncertainty": {"enabled": False, "active": False},
                "depth_uncertainty": {"enabled": False},
                "geometric_uncertainty": {"enabled": False},
                "object_existence_uncertainty": {"enabled": False},
                "attribute_uncertainty": {"enabled": False},
            }

            integrated_objs[oid] = MuSePIntegratedObject(
                id=oid,
                object_name=str(r_ent.get("object_name", oid)),
                identity_lineage={
                    "final_id": oid,
                    "stage01_origin_id": lineage_map.get(oid, oid),
                },
                observed_visible_region=obs_region,
                inferred_amodal_region=am_region,
                occlusion_severity=sev_block,
                observed_geometry=obs_geom,
                inferred_geometry=inf_geom,
                exported_geometry_v1={
                    "centroid": g_v1.get("centroid"),
                    "extent": g_v1.get("extent"),
                    "visibility": r_ent.get("visibility", 1.0),
                    "num_points": g_v1.get("num_points", 0),
                    "geometry_reliability": g_v1.get("geometry_reliability", 0.0),
                },
                attributes={
                    "color": r_ent.get("color"),
                    "shape": r_ent.get("shape"),
                    "material": r_ent.get("material"),
                    "size": r_ent.get("size"),
                    "shape_source": r_ent.get("shape_source", a_ent.get("shape_source", "unknown")),
                    "shape_reliable": r_ent.get("shape_reliable", True),
                    "shape_confidence": r_ent.get("shape_confidence", 0.0),
                    "shape_probabilities": r_ent.get("shape_probabilities"),
                },
                decoupled_uncertainties=unc_block,
                v1_confidence_compat=dict(r_ent.get("confidence", {})),
            )

        payload = MuSePIntegratedPayload(
            ablation_id=ablation_id,
            image_path=image_path,
            image_size=image_size,
            active_components=active_components
            or {
                "amodal_segmentation": am_path.is_file(),
                "occlusion_geometry": j_geom_path.is_file(),
                "uncertainty_estimation": upath.is_file(),
                "occlusion_severity": spath.is_file(),
            },
            objects=integrated_objs,
            identity_verified=id_sets_match,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        (reg_dir / "musep_integrated_v1_1.json").write_text(
            json.dumps(payload.to_dict(), indent=2),
            encoding="utf-8",
        )
        return payload
