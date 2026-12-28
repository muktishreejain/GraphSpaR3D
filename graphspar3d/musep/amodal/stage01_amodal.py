"""Stage 01 Amodal Extension wrapping untouched Stage01Masks (A0 vs A1 MuSeP experiments).

Preserves 100% backward compatibility with the original pipeline:
- Calls untouched `Stage01Masks` for SAM 2.1 visible discovery (+ optional VGGT depth split).
- Leaves `01_masks/masks.json`, `01_masks/masks/<id>_mask.png`, and `01_masks/masks/crops/<id>_crop.png`
  strictly as observed visible image evidence (`MasksPayload.from_dict` compatible).
- Writes versioned `1.1-journal` amodal outputs to `01_masks/amodal_masks.json`,
  `01_masks/amodal/<id>_amodal.png`, and `01_masks/occluded/<id>_occluded.png`.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from graphspar3d.musep.amodal.base import (
    AmodalCompletionBackend,
    VisibleObjectInput,
    VisibleOnlyBaselineBackend,
)
from graphspar3d.musep.amodal.cobl_adapter import CObLAmodalAdapter, CObLAdapterConfig
from graphspar3d.musep.amodal.eureka_irais_adapter import (
    EurekaIraisAdapterConfig,
    EurekaIraisAmodalAdapter,
)
from graphspar3d.musep.amodal.schema import (
    AmodalMasksPayload,
    AmodalObjectRecord,
    AmodalPredictionStatus,
    EvidenceSource,
    _mask_to_bbox,
    compute_occlusion_from_masks,
)
from graphspar3d.musep.amodal.self_contained import (
    Dinov2Sam2AmodalBackend,
    SelfContainedAmodalConfig,
)
from graphspar3d.musep.amodal.severity_interface import (
    OcclusionSeverityEstimator,
    build_severity_estimator,
)
from graphspar3d.musep.models.sam2_amg import AmgMask
from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.psg3d.uncertainty.pipeline.stage01_masks import Stage01Masks

logger = logging.getLogger(__name__)


@dataclass
class AmodalStageConfig:
    """Configuration block for A0 (disabled) and A1 (enabled) amodal segmentation."""

    ablation_id: str = "A0"
    enabled: bool = False
    backend: str = "sam2_visible_only"  # sam2_visible_only | self_contained | cobl | eureka_irais
    enforce_visible_superset: bool = True
    ratio_estimator: str = "binary_area"  # binary_area | probabilistic_expected
    min_valid_pixels: int = 10
    save_prob_maps: bool = False
    self_contained: Dict[str, Any] = field(default_factory=dict)
    cobl: Dict[str, Any] = field(default_factory=dict)
    eureka_irais: Dict[str, Any] = field(default_factory=dict)
    occlusion_severity: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "AmodalStageConfig":
        cfg = cfg or {}
        am = cfg.get("amodal", cfg)
        enabled = bool(am.get("enabled", False))
        default_backend = "self_contained" if enabled else "sam2_visible_only"
        return cls(
            ablation_id=str(am.get("ablation_id", cfg.get("experiment", {}).get("ablation_id", "A1" if enabled else "A0"))),
            enabled=enabled,
            backend=str(am.get("backend", default_backend)).lower(),
            enforce_visible_superset=bool(am.get("enforce_visible_superset", True)),
            ratio_estimator=str(am.get("ratio_estimator", "binary_area")).lower(),
            min_valid_pixels=int(am.get("min_valid_pixels", 10)),
            save_prob_maps=bool(am.get("save_prob_maps", False)),
            self_contained=dict(am.get("self_contained", {})),
            cobl=dict(am.get("cobl", {})),
            eureka_irais=dict(am.get("eureka_irais", {})),
            occlusion_severity=dict(am.get("occlusion_severity", cfg.get("occlusion_severity", {}))),
        )


def build_amodal_backend(cfg: AmodalStageConfig, *, device: str = "cuda") -> AmodalCompletionBackend:
    """Instantiate the configured amodal completion backend."""
    if not cfg.enabled or cfg.backend in ("none", "disabled", "sam2_visible_only", "visible_only"):
        return VisibleOnlyBaselineBackend()
    if cfg.backend == "self_contained":
        return Dinov2Sam2AmodalBackend(SelfContainedAmodalConfig.from_dict(cfg.self_contained, device=device))
    if cfg.backend == "cobl":
        return CObLAmodalAdapter(CObLAdapterConfig.from_dict(cfg.cobl, device=device))
    if cfg.backend in ("eureka_irais", "eureka", "irais"):
        sub = dict(cfg.eureka_irais)
        if cfg.backend in ("eureka", "irais"):
            sub.setdefault("variant", cfg.backend)
        return EurekaIraisAmodalAdapter(EurekaIraisAdapterConfig.from_dict(sub, device=device))
    raise ValueError(
        f"Unsupported amodal backend {cfg.backend!r}. "
        "Choose from: sam2_visible_only, self_contained, cobl, eureka_irais."
    )


class Stage01AmodalMasks:
    """
    Parallel Stage 01 runner extending untouched `Stage01Masks` with optional amodal completion.
    """

    def __init__(
        self,
        stage01_visible: Stage01Masks,
        amodal_cfg: AmodalStageConfig,
        *,
        device: str = "cuda",
        backend_override: Optional[AmodalCompletionBackend] = None,
        severity_estimator: Optional[OcclusionSeverityEstimator] = None,
    ):
        self.stage01_visible = stage01_visible
        self.amodal_cfg = amodal_cfg
        self.device = device
        self.backend = backend_override or build_amodal_backend(amodal_cfg, device=device)
        self.severity_estimator = severity_estimator or build_severity_estimator(amodal_cfg.occlusion_severity)

    def run_visible_discovery(
        self,
        image_path: Path,
        out: OutputManager,
        *,
        point_map: Optional[np.ndarray] = None,
        enable_depth_split: bool = True,
        memory_tracker: Any = None,
        skip_visualization: bool = False,
        runtime_profiler: Any = None,
    ) -> List[AmgMask]:
        """Run baseline SAM 2.1 discovery and optional VGGT depth split identically for A0 and A1."""
        masks = self.stage01_visible.run(
            image_path=image_path,
            out=out,
            memory_tracker=memory_tracker,
            skip_visualization=skip_visualization,
            runtime_profiler=runtime_profiler,
        )
        if point_map is not None and enable_depth_split:
            masks = self.stage01_visible.refine_with_pointmap(
                masks,
                image_path,
                point_map,
                out,
                skip_visualization=skip_visualization,
                runtime_profiler=runtime_profiler,
            )
        return masks

    def complete_amodal_from_visible(
        self,
        image_path: Path,
        visible_masks: Sequence[AmgMask],
        out: OutputManager,
        *,
        memory_tracker: Any = None,
        skip_visualization: bool = False,
        runtime_profiler: Any = None,
    ) -> AmodalMasksPayload:
        """
        Execute amodal completion (or A0 visible-only recording) on Stage 01 visible masks.

        Observed crops/masks written by `Stage01Masks` are never overwritten with inferred pixels.
        """
        image_path = Path(image_path)
        image_rgb = np.array(Image.open(image_path).convert("RGB"))
        h, w = image_rgb.shape[:2]

        visible_inputs = [
            VisibleObjectInput(
                id=m.id,
                visible_mask=m.mask.astype(bool),
                visible_bbox=list(m.bbox),
                segmentation_confidence=float(m.sam_score),
            )
            for m in visible_masks
        ]

        if runtime_profiler is not None:
            runtime_profiler.start("amodal_completion")
        if memory_tracker is not None and self.amodal_cfg.enabled:
            memory_tracker.before_load(f"Amodal:{self.backend.backend_name}")

        self.backend.load_model()
        if memory_tracker is not None and self.amodal_cfg.enabled:
            memory_tracker.after_load(f"Amodal:{self.backend.backend_name}")

        try:
            raw_preds = self.backend.predict_image(image_rgb, visible_inputs)
        finally:
            self.backend.unload_model()
            if memory_tracker is not None and self.amodal_cfg.enabled:
                memory_tracker.after_unload(f"Amodal:{self.backend.backend_name}")

        if runtime_profiler is not None:
            runtime_profiler.end("amodal_completion", backend=self.backend.backend_name, num_objects=len(visible_masks))

        amodal_dir = out.masks_dir / "amodal"
        occluded_dir = out.masks_dir / "occluded"
        if self.amodal_cfg.enabled:
            amodal_dir.mkdir(parents=True, exist_ok=True)
            occluded_dir.mkdir(parents=True, exist_ok=True)

        records: List[AmodalObjectRecord] = []
        is_baseline = not self.amodal_cfg.enabled or self.backend.backend_name == "sam2_visible_only"

        for m in visible_masks:
            raw = raw_preds.get(m.id)
            occ_res = compute_occlusion_from_masks(
                m.mask,
                raw.amodal_mask if raw is not None else None,
                enforce_visible_superset=self.amodal_cfg.enforce_visible_superset,
                min_valid_pixels=self.amodal_cfg.min_valid_pixels,
                is_visible_only_baseline=is_baseline,
            )
            if raw is not None and raw.status_hint in (
                AmodalPredictionStatus.INVALID_VISIBLE_MASK,
                AmodalPredictionStatus.MISSING_PREDICTION,
            ) and occ_res.status != AmodalPredictionStatus.VALID:
                status = raw.status_hint
            else:
                status = occ_res.status

            amodal_rel_path: Optional[str] = None
            occluded_rel_path: Optional[str] = None
            inferred_source: Optional[str] = None

            if self.amodal_cfg.enabled and occ_res.amodal_mask is not None:
                amo_fname = f"{m.id}_amodal.png"
                Image.fromarray((occ_res.amodal_mask.astype(np.uint8) * 255), mode="L").save(amodal_dir / amo_fname)
                amodal_rel_path = str(Path("amodal") / amo_fname)

            if self.amodal_cfg.enabled and occ_res.inferred_occluded_mask is not None:
                occ_fname = f"{m.id}_occluded.png"
                Image.fromarray((occ_res.inferred_occluded_mask.astype(np.uint8) * 255), mode="L").save(
                    occluded_dir / occ_fname
                )
                occluded_rel_path = str(Path("occluded") / occ_fname)
                inferred_source = EvidenceSource.INFERRED_AMODAL.value

            if self.amodal_cfg.enabled and self.amodal_cfg.save_prob_maps and raw is not None and raw.amodal_prob_map is not None:
                np.savez_compressed(
                    amodal_dir / f"{m.id}_amodal_prob.npz",
                    amodal_prob=raw.amodal_prob_map.astype(np.float16),
                )

            amodal_conf = raw.amodal_confidence if (raw is not None and status == AmodalPredictionStatus.VALID) else None
            effective_ratio = occ_res.occlusion_ratio
            if (
                self.amodal_cfg.ratio_estimator == "probabilistic_expected"
                and status == AmodalPredictionStatus.VALID
                and raw is not None
                and raw.amodal_prob_map is not None
            ):
                prob_sup = np.maximum(raw.amodal_prob_map.astype(np.float64), m.mask.astype(np.float64))
                exp_amodal = float(prob_sup.sum())
                if exp_amodal > 0.0:
                    effective_ratio = round(float(np.clip(1.0 - (occ_res.visible_area / exp_amodal), 0.0, 1.0)), 6)

            sev_est = self.severity_estimator.estimate(
                effective_ratio,
                amodal_confidence=amodal_conf,
                context={"object_id": m.id, "backend": self.backend.backend_name},
            )

            note_parts = [p for p in (occ_res.diagnostic_note, raw.diagnostic_note if raw else "") if p]
            rec = AmodalObjectRecord(
                id=m.id,
                visible_bbox=list(m.bbox),
                visible_area=occ_res.visible_area,
                segmentation_confidence=float(m.sam_score),
                visible_mask_path=m.mask_path or str(Path("masks") / f"{m.id}_mask.png"),
                visible_crop_path=m.crop_path or str(Path("masks") / "crops" / f"{m.id}_crop.png"),
                status=status,
                amodal_backend=self.backend.backend_name,
                amodal_bbox=_mask_to_bbox(occ_res.amodal_mask),
                amodal_area=occ_res.amodal_area,
                inferred_occluded_area=occ_res.inferred_occluded_area,
                occlusion_ratio=effective_ratio,
                amodal_confidence=amodal_conf,
                amodal_mask_path=amodal_rel_path,
                inferred_occluded_mask_path=occluded_rel_path,
                inferred_evidence_source=inferred_source,
                was_clamped_to_visible_superset=occ_res.was_clamped_to_visible_superset,
                layer_order=raw.layer_order if raw else None,
                diagnostic_note="; ".join(dict.fromkeys(note_parts)),
                occlusion_severity=sev_est.to_dict(),
                visible_mask=occ_res.visible_mask,
                amodal_mask=occ_res.amodal_mask,
                inferred_occluded_mask=occ_res.inferred_occluded_mask,
                amodal_prob_map=raw.amodal_prob_map if raw else None,
            )
            records.append(rec)

        valid_ratios = [r.occlusion_ratio for r in records if r.occlusion_ratio is not None]
        sev_counts: Dict[str, int] = {}
        for r in records:
            lvl = (r.occlusion_severity or {}).get("level", "unknown")
            sev_counts[lvl] = sev_counts.get(lvl, 0) + 1

        payload = AmodalMasksPayload(
            image_path=str(image_path),
            image_size=(h, w),
            ablation_id=self.amodal_cfg.ablation_id,
            amodal_enabled=self.amodal_cfg.enabled,
            amodal_backend=self.backend.backend_name,
            objects=records,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            summary_stats={
                "num_objects": len(records),
                "num_valid_amodal": sum(1 for r in records if r.status == AmodalPredictionStatus.VALID),
                "mean_occlusion_ratio": round(float(np.mean(valid_ratios)), 4) if valid_ratios else None,
                "max_occlusion_ratio": round(float(np.max(valid_ratios)), 4) if valid_ratios else None,
                "severity_distribution": sev_counts,
            },
        )
        out.write_json(payload.to_dict(), out.masks_dir / "amodal_masks.json")

        if self.amodal_cfg.enabled and not skip_visualization:
            self._visualize_amodal(image_rgb, records, out.masks_dir / "amodal_overlay.png")

        return payload

    @staticmethod
    def _visualize_amodal(
        image_rgb: np.ndarray,
        records: Sequence[AmodalObjectRecord],
        output_path: Path,
    ) -> Path:
        """Render side-by-side observed visible vs. inferred occluded regions."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        vis_canvas = image_rgb.astype(np.float32).copy()
        occ_canvas = image_rgb.astype(np.float32).copy()
        cmap = plt.get_cmap("tab10")

        for idx, rec in enumerate(records):
            col = np.array(cmap(idx % 10)[:3], dtype=np.float32) * 255.0
            if rec.visible_mask is not None:
                m = rec.visible_mask
                vis_canvas[m] = 0.45 * vis_canvas[m] + 0.55 * col
            if rec.inferred_occluded_mask is not None and rec.inferred_occluded_mask.any():
                om = rec.inferred_occluded_mask
                occ_canvas[om] = 0.30 * occ_canvas[om] + 0.70 * col

        axes[0].imshow(vis_canvas.astype(np.uint8))
        axes[0].set_title("Observed Visible Masks (SAM 2.1)")
        axes[0].axis("off")

        axes[1].imshow(occ_canvas.astype(np.uint8))
        axes[1].set_title("Inferred Occluded Regions (Amodal \\ Visible)")
        axes[1].axis("off")

        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path


def load_musep_masks_unified(masks_dir: Path) -> Dict[str, Any]:
    """
    Read `amodal_masks.json` (v1.1-journal) if present, else gracefully wrap `masks.json` (v1.0).
    """
    masks_dir = Path(masks_dir)
    amodal_json = masks_dir / "amodal_masks.json"
    if amodal_json.is_file():
        return json.loads(amodal_json.read_text(encoding="utf-8"))

    v1_json = masks_dir / "masks.json"
    if not v1_json.is_file():
        raise FileNotFoundError(f"Neither amodal_masks.json nor masks.json found under {masks_dir}")
    v1 = json.loads(v1_json.read_text(encoding="utf-8"))
    return {
        "schema_version": "1.0-compat",
        "ablation_id": "A0",
        "image_path": v1.get("image_path", ""),
        "image_size": v1.get("image_size", [320, 480]),
        "discovery": v1.get("discovery", "sam2_amg"),
        "amodal_enabled": False,
        "amodal_backend": "sam2_visible_only",
        "num_masks": len(v1.get("masks", [])),
        "objects": [
            {
                **m,
                "segmentation_confidence": m.get("sam_score", 0.0),
                "observed_region": {
                    "evidence_source": EvidenceSource.OBSERVED_RGB.value,
                    "visible_mask_path": m.get("mask_path", ""),
                    "visible_crop_path": m.get("crop_path", ""),
                    "visible_bbox": m.get("bbox", [0, 0, 0, 0]),
                    "visible_area": int(m.get("mask_area", m.get("area", 0))),
                },
                "amodal": {
                    "status": AmodalPredictionStatus.VISIBLE_ONLY_BASELINE.value,
                    "backend": "sam2_visible_only",
                    "occlusion_ratio": None,
                    "amodal_confidence": None,
                },
                "occlusion_severity": None,
            }
            for m in v1.get("masks", [])
        ],
    }
