"""Object identity preservation across SAM 2.1 discovery, depth split, amodal completion, and renumbering."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set


@dataclass
class IdentityLineageEntry:
    """Tracks one object's identifier from Stage 01 discovery through post-filter renumbering."""

    initial_sam_id: str
    post_depth_split_id: str
    amodal_id: str
    final_pipeline_id: Optional[str] = None
    survived_background_filter: bool = True
    survived_phantom_filter: bool = True
    survived_dedup: bool = True
    merged_into_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_sam_id": self.initial_sam_id,
            "post_depth_split_id": self.post_depth_split_id,
            "amodal_id": self.amodal_id,
            "final_pipeline_id": self.final_pipeline_id,
            "survived_background_filter": self.survived_background_filter,
            "survived_phantom_filter": self.survived_phantom_filter,
            "survived_dedup": self.survived_dedup,
            "merged_into_id": self.merged_into_id,
        }


@dataclass
class ObjectIdentityLineage:
    """Full per-image object identity ledger ensuring observed & amodal artifacts never desynchronize."""

    entries: Dict[str, IdentityLineageEntry] = field(default_factory=dict)

    @classmethod
    def from_stage01_ids(cls, ids: Sequence[str]) -> "ObjectIdentityLineage":
        return cls(
            entries={
                oid: IdentityLineageEntry(
                    initial_sam_id=oid,
                    post_depth_split_id=oid,
                    amodal_id=oid,
                    final_pipeline_id=oid,
                )
                for oid in ids
            }
        )

    def record_filter_removals(
        self,
        *,
        bg_removed: Set[str],
        phantom_removed: Set[str],
        dedup_removed: Set[str],
        id_map: Mapping[str, str],
    ) -> None:
        for oid, entry in self.entries.items():
            if oid in bg_removed:
                entry.survived_background_filter = False
                entry.final_pipeline_id = None
            elif oid in phantom_removed:
                entry.survived_phantom_filter = False
                entry.final_pipeline_id = None
            elif oid in dedup_removed:
                entry.survived_dedup = False
                entry.final_pipeline_id = None
            else:
                entry.final_pipeline_id = id_map.get(oid, oid)

    def to_dict(self) -> Dict[str, Any]:
        all_rows = [e.to_dict() for e in self.entries.values()]
        surviving = [r for r in all_rows if r["final_pipeline_id"] is not None]
        return {
            "total_initial_objects": len(all_rows),
            "total_final_objects": len(surviving),
            "entries": all_rows,
        }


def remap_amodal_artifacts_on_renumber(
    masks_dir: Path,
    id_map: Mapping[str, str],
    surviving_old_ids: Set[str],
) -> Dict[str, Any]:
    """
    Synchronize `amodal_masks.json` and rename `amodal/<id>_amodal.png` / `occluded/<id>_occluded.png`
    via a two-phase temporary-file rename so post-renumber IDs (`obj_00..obj_{n-1}`) match `masks.json`
    and `objects_3d.json` without collision.
    """
    masks_dir = Path(masks_dir)
    amodal_json_path = masks_dir / "amodal_masks.json"
    if not amodal_json_path.is_file():
        return {"updated": False, "reason": "amodal_masks_json_missing"}

    payload = json.loads(amodal_json_path.read_text(encoding="utf-8"))
    amodal_subdir = masks_dir / "amodal"
    occluded_subdir = masks_dir / "occluded"

    # Two-phase rename for PNGs/NPZs when IDs shift (e.g., obj_01 -> obj_00).
    staged_moves: List[tuple[Path, Path]] = []
    for old_id in sorted(surviving_old_ids):
        new_id = id_map.get(old_id, old_id)
        if old_id == new_id:
            continue
        for subdir, suffix in (
            (amodal_subdir, "_amodal.png"),
            (amodal_subdir, "_amodal_prob.npz"),
            (occluded_subdir, "_occluded.png"),
        ):
            src = subdir / f"{old_id}{suffix}"
            if src.is_file():
                tmp = subdir / f"__tmp_{old_id}_to_{new_id}{suffix}"
                shutil.move(str(src), str(tmp))
                staged_moves.append((tmp, subdir / f"{new_id}{suffix}"))

    for tmp_path, dst_path in staged_moves:
        shutil.move(str(tmp_path), str(dst_path))

    # Remove stale files belonging to filtered-out objects so directory stays consistent.
    for old_id in set(obj.get("id", "") for obj in payload.get("objects", [])) - surviving_old_ids:
        new_occupant = old_id in set(id_map.get(s, s) for s in surviving_old_ids)
        if new_occupant:
            continue
        for subdir, suffix in (
            (amodal_subdir, "_amodal.png"),
            (amodal_subdir, "_amodal_prob.npz"),
            (occluded_subdir, "_occluded.png"),
        ):
            stale = subdir / f"{old_id}{suffix}"
            if stale.is_file():
                stale.unlink()

    new_objects: List[dict] = []
    for obj in payload.get("objects", []):
        old_id = obj.get("id", "")
        if old_id not in surviving_old_ids:
            continue
        new_id = id_map.get(old_id, old_id)
        rec = dict(obj)
        rec["id"] = new_id
        rec["mask_path"] = str(Path("masks") / f"{new_id}_mask.png")
        rec["crop_path"] = str(Path("masks") / "crops" / f"{new_id}_crop.png")
        if isinstance(rec.get("observed_region"), dict):
            obs = dict(rec["observed_region"])
            obs["visible_mask_path"] = rec["mask_path"]
            obs["visible_crop_path"] = rec["crop_path"]
            rec["observed_region"] = obs
        if isinstance(rec.get("amodal"), dict):
            am = dict(rec["amodal"])
            if am.get("amodal_mask_path"):
                am["amodal_mask_path"] = str(Path("amodal") / f"{new_id}_amodal.png")
            if am.get("inferred_occluded_mask_path"):
                am["inferred_occluded_mask_path"] = str(Path("occluded") / f"{new_id}_occluded.png")
            rec["amodal"] = am
        new_objects.append(rec)

    new_objects.sort(key=lambda x: x["id"])
    payload["objects"] = new_objects
    payload["num_masks"] = len(new_objects)
    amodal_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"updated": True, "num_objects": len(new_objects)}


def validate_amodal_identity_consistency(run_dir: Path) -> Dict[str, Any]:
    """Verify 1-to-1 ID alignment across `masks.json`, `amodal_masks.json`, `attributes.json`, and `objects_3d.json`."""
    run_dir = Path(run_dir)
    masks_json = run_dir / "01_masks" / "masks.json"
    amodal_json = run_dir / "01_masks" / "amodal_masks.json"
    attrs_json = run_dir / "02_attributes" / "attributes.json"
    obj3d_json = run_dir / "03_geometry" / "objects_3d.json"

    mask_ids = (
        [m["id"] for m in json.loads(masks_json.read_text(encoding="utf-8")).get("masks", [])]
        if masks_json.is_file()
        else []
    )
    amodal_ids = (
        [m["id"] for m in json.loads(amodal_json.read_text(encoding="utf-8")).get("objects", [])]
        if amodal_json.is_file()
        else []
    )
    attr_ids = (
        [a["id"] for a in json.loads(attrs_json.read_text(encoding="utf-8")).get("objects", [])]
        if attrs_json.is_file()
        else []
    )
    obj3d_ids = (
        sorted(json.loads(obj3d_json.read_text(encoding="utf-8")).get("objects", {}).keys())
        if obj3d_json.is_file()
        else []
    )

    consistent = True
    if amodal_ids and sorted(mask_ids) != sorted(amodal_ids):
        consistent = False
    if attr_ids and sorted(mask_ids) != sorted(attr_ids):
        consistent = False
    if obj3d_ids and sorted(mask_ids) != obj3d_ids:
        consistent = False

    return {
        "consistent": consistent,
        "mask_ids": mask_ids,
        "amodal_ids": amodal_ids,
        "attribute_ids": attr_ids,
        "objects_3d_ids": obj3d_ids,
    }
