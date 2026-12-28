"""Occlusion severity estimation models & directory runner (`experiment/musep/occlusion-severity`).

Classifies per-object occlusion into:
- `no_occlusion`
- `mild_occlusion`
- `moderate_occlusion`
- `severe_occlusion`

Decision thresholds are strictly configurable experiment parameters (or empirically calibrated on
training annotations) and are never hardcoded as universal standards.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from graphspar3d.musep.amodal.severity_interface import (
    ConfigurableThresholdSeverityEstimator,
    OcclusionSeverityEstimate,
    OcclusionSeverityEstimator,
    OcclusionSeverityLevel,
    OcclusionSeverityThresholds,
)

SEVERITY_ORDERED_LEVELS: Tuple[OcclusionSeverityLevel, ...] = (
    OcclusionSeverityLevel.NO_OCCLUSION,
    OcclusionSeverityLevel.MILD_OCCLUSION,
    OcclusionSeverityLevel.MODERATE_OCCLUSION,
    OcclusionSeverityLevel.SEVERE_OCCLUSION,
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compute_mask_concavity_deficit(vis_mask: Optional[np.ndarray]) -> float:
    """Compute `1 - (area / convex_hull_area)` from an observed visible mask (0 for convex shapes)."""
    if vis_mask is None or not vis_mask.any():
        return 0.0
    u8 = vis_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    pts = np.vstack(contours)
    if len(pts) < 4:
        return 0.0
    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    mask_area = float(vis_mask.sum())
    if hull_area <= 1.0:
        return 0.0
    return float(np.clip(1.0 - (mask_area / hull_area), 0.0, 0.95))


@dataclass
class OcclusionSeverityConfig:
    """Configurable parameters for MuSeP occlusion severity prediction."""

    enabled: bool = True
    estimator: str = "multicue_calibrated"  # visible_fill_proxy | configurable_ratio_thresholds | multicue_calibrated | learned_ordinal_head
    thresholds: OcclusionSeverityThresholds = field(default_factory=OcclusionSeverityThresholds)
    thresholds_json: Optional[str] = None
    ordinal_head_checkpoint: Optional[str] = None
    base_ratio_sigma: float = 0.055
    cliff_cue_weight: float = 0.14
    concavity_cue_weight: float = 0.10

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]], project_root: Optional[Path] = None) -> "OcclusionSeverityConfig":
        cfg = cfg or {}
        has_section = "occlusion_severity" in cfg
        sc = cfg.get("occlusion_severity", cfg)
        default_enabled = True if has_section else bool(cfg.get("enabled", False))
        th_json = sc.get("thresholds_json")
        if th_json:
            tp = Path(str(th_json))
            if not tp.is_absolute() and project_root is not None:
                tp = (Path(project_root) / tp).resolve()
            if tp.is_file():
                tdata = json.loads(tp.read_text(encoding="utf-8"))
                thresholds = OcclusionSeverityThresholds.from_dict(tdata.get("thresholds", tdata))
            else:
                thresholds = OcclusionSeverityThresholds.from_dict(sc.get("thresholds", sc))
        else:
            thresholds = OcclusionSeverityThresholds.from_dict(sc.get("thresholds", sc))

        return cls(
            enabled=bool(sc.get("enabled", default_enabled)),
            estimator=str(sc.get("estimator", "multicue_calibrated")),
            thresholds=thresholds,
            thresholds_json=str(th_json) if th_json else None,
            ordinal_head_checkpoint=sc.get("ordinal_head_checkpoint"),
            base_ratio_sigma=float(sc.get("base_ratio_sigma", 0.055)),
            cliff_cue_weight=float(sc.get("cliff_cue_weight", 0.14)),
            concavity_cue_weight=float(sc.get("concavity_cue_weight", 0.10)),
        )


@dataclass
class DetailedSeverityPrediction:
    """Rich 4-tier severity prediction with calibrated class probabilities and cue provenance."""

    object_id: str
    level: OcclusionSeverityLevel
    class_probabilities: Dict[str, float]
    expected_ordinal_index: float
    severity_confidence: float
    occlusion_ratio_input: Optional[float]
    effective_occlusion_score: Optional[float]
    reliable: bool
    estimator: str
    thresholds: Dict[str, float]
    cues_used: Dict[str, float] = field(default_factory=dict)

    def to_legacy_estimate(self) -> OcclusionSeverityEstimate:
        return OcclusionSeverityEstimate(
            level=self.level,
            occlusion_ratio=self.occlusion_ratio_input,
            amodal_confidence=self.severity_confidence,
            reliable=self.reliable,
            estimator=self.estimator,
            thresholds=dict(self.thresholds),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "level": self.level.value,
            "class_probabilities": {k: round(float(v), 5) for k, v in self.class_probabilities.items()},
            "expected_ordinal_index": round(float(self.expected_ordinal_index), 4),
            "severity_confidence": round(float(self.severity_confidence), 4),
            "occlusion_ratio": (
                round(float(self.occlusion_ratio_input), 4) if self.occlusion_ratio_input is not None else None
            ),
            "effective_occlusion_score": (
                round(float(self.effective_occlusion_score), 4) if self.effective_occlusion_score is not None else None
            ),
            "reliable": bool(self.reliable),
            "estimator": self.estimator,
            "thresholds": dict(self.thresholds),
            "cues_used": {k: round(float(v), 4) for k, v in self.cues_used.items()},
        }


class OrdinalSeverityHead(nn.Module):
    """
    Trainable CORAL-style ordinal logistic neural head mapping 6 single-image perception cues
    to consistent cumulative probabilities `P(severity > k)` for `k in {0, 1, 2}`.
    """

    def __init__(self, in_features: int = 6, hidden_dim: int = 32, dropout: float = 0.10):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Positive increments ensure ordered cutpoints b_0 < b_1 < b_2.
        self.cutpoint_0 = nn.Parameter(torch.tensor(-1.2))
        self.cutpoint_deltas = nn.Parameter(torch.tensor([1.1, 1.2]))

    def ordered_cutpoints(self) -> torch.Tensor:
        inc = torch.nn.functional.softplus(self.cutpoint_deltas) + 1e-3
        b1 = self.cutpoint_0 + inc[0]
        b2 = b1 + inc[1]
        return torch.stack([self.cutpoint_0, b1, b2], dim=0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(cumulative_probs[B, 3], class_probs[B, 4])`."""
        score = self.backbone(x)  # (B, 1)
        cuts = self.ordered_cutpoints().unsqueeze(0)  # (1, 3)
        cum_probs = torch.sigmoid(score - cuts)  # P(y > k), monotonically decreasing in k
        p0 = 1.0 - cum_probs[:, 0]
        p1 = cum_probs[:, 0] - cum_probs[:, 1]
        p2 = cum_probs[:, 1] - cum_probs[:, 2]
        p3 = cum_probs[:, 2]
        class_probs = torch.clamp(torch.stack([p0, p1, p2, p3], dim=-1), min=1e-6)
        class_probs = class_probs / class_probs.sum(dim=-1, keepdim=True)
        return cum_probs, class_probs


class VisibleFillProxySeverityEstimator(OcclusionSeverityEstimator):
    """Visible-only baseline proxy (`SEV0`) using convex-hull concavity and depth-cliff fraction."""

    estimator_name = "visible_fill_proxy"

    def __init__(self, thresholds: Optional[OcclusionSeverityThresholds] = None):
        self.thresholds = thresholds or OcclusionSeverityThresholds()

    def estimate_detailed(self, object_id: str, context: Mapping[str, Any]) -> DetailedSeverityPrediction:
        concavity = float(context.get("concavity_deficit", 0.0))
        cliff = float(context.get("boundary_cliff_fraction", 0.0))
        proxy_ratio = float(np.clip(0.60 * concavity + 0.40 * cliff, 0.0, 0.95))
        sigma = 0.14
        t0, t1, t2 = (
            self.thresholds.no_occlusion_max,
            self.thresholds.mild_occlusion_max,
            self.thresholds.moderate_occlusion_max,
        )
        c0 = _norm_cdf((t0 - proxy_ratio) / sigma)
        c1 = _norm_cdf((t1 - proxy_ratio) / sigma)
        c2 = _norm_cdf((t2 - proxy_ratio) / sigma)
        probs = np.clip(np.array([c0, c1 - c0, c2 - c1, 1.0 - c2], dtype=np.float64), 1e-5, 1.0)
        probs /= probs.sum()
        idx = int(np.argmax(probs))
        level = SEVERITY_ORDERED_LEVELS[idx]
        p_dict = {lvl.value: float(probs[i]) for i, lvl in enumerate(SEVERITY_ORDERED_LEVELS)}
        exp_ord = float(np.sum(probs * np.arange(4)))
        return DetailedSeverityPrediction(
            object_id=object_id,
            level=level,
            class_probabilities=p_dict,
            expected_ordinal_index=exp_ord,
            severity_confidence=float(probs[idx]),
            occlusion_ratio_input=None,
            effective_occlusion_score=proxy_ratio,
            reliable=False,
            estimator=self.estimator_name,
            thresholds=self.thresholds.to_dict(),
            cues_used={"concavity_deficit": concavity, "boundary_cliff_fraction": cliff},
        )

    def estimate(
        self,
        occlusion_ratio: Optional[float],
        *,
        amodal_confidence: Optional[float] = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> OcclusionSeverityEstimate:
        return self.estimate_detailed("obj", context or {}).to_legacy_estimate()


class MultiCueCalibratedSeverityEstimator(OcclusionSeverityEstimator):
    """
    Proposed occlusion severity estimator (`SEV2` / `A5`) integrating amodal occlusion ratio,
    front-occluder depth-cliff fraction, visible contour concavity, and amodal completion uncertainty.
    """

    estimator_name = "multicue_calibrated"

    def __init__(self, config: Optional[OcclusionSeverityConfig] = None, project_root: Optional[Path] = None):
        self.cfg = config or OcclusionSeverityConfig()
        self.thresholds = self.cfg.thresholds
        self.project_root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
        self._ordinal_net: Optional[OrdinalSeverityHead] = None

        if self.cfg.ordinal_head_checkpoint:
            cp = Path(self.cfg.ordinal_head_checkpoint)
            if not cp.is_absolute():
                cp = (self.project_root / cp).resolve()
            if cp.is_file():
                net = OrdinalSeverityHead()
                state = torch.load(cp, map_location="cpu", weights_only=True)
                net.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
                net.eval()
                self._ordinal_net = net

    def estimate_detailed(
        self,
        object_id: str,
        occlusion_ratio: Optional[float],
        *,
        amodal_confidence: Optional[float] = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> DetailedSeverityPrediction:
        ctx = dict(context or {})
        cliff = float(ctx.get("boundary_cliff_fraction", 0.0))
        concavity = float(ctx.get("concavity_deficit", 0.0))
        depth_cons = float(ctx.get("depth_consistency_score", 0.80))
        seg_conf = float(ctx.get("segmentation_confidence", 0.90))
        amodal_unc = float(ctx.get("amodal_completion_uncertainty", 1.0 - float(amodal_confidence or 0.5)))

        if occlusion_ratio is None:
            if self.cfg.estimator == "configurable_ratio_thresholds":
                return DetailedSeverityPrediction(
                    object_id=object_id,
                    level=OcclusionSeverityLevel.UNKNOWN,
                    class_probabilities={lvl.value: 0.25 for lvl in SEVERITY_ORDERED_LEVELS},
                    expected_ordinal_index=1.5,
                    severity_confidence=0.0,
                    occlusion_ratio_input=None,
                    effective_occlusion_score=None,
                    reliable=False,
                    estimator=self.cfg.estimator,
                    thresholds=self.thresholds.to_dict(),
                )
            return VisibleFillProxySeverityEstimator(self.thresholds).estimate_detailed(object_id, ctx)

        r = float(np.clip(occlusion_ratio, 0.0, 1.0))
        amo_c = float(np.clip(amodal_confidence if amodal_confidence is not None else 0.75, 0.02, 0.995))

        if self._ordinal_net is not None and self.cfg.estimator in ("learned_ordinal_head", "multicue_calibrated"):
            feat = torch.tensor([[r, amo_c, cliff, concavity, depth_cons, seg_conf]], dtype=torch.float32)
            with torch.no_grad():
                _, c_probs = self._ordinal_net(feat)
            probs = c_probs[0].cpu().numpy().astype(np.float64)
            eff_score = r
            est_tag = "learned_ordinal_head"
        elif self.cfg.estimator == "configurable_ratio_thresholds":
            base_est = ConfigurableThresholdSeverityEstimator(self.thresholds).estimate(
                r, amodal_confidence=amo_c, context=ctx
            )
            probs = np.full(4, (1.0 - amo_c) / 3.0, dtype=np.float64)
            win_idx = SEVERITY_ORDERED_LEVELS.index(base_est.level)
            probs[win_idx] = amo_c
            probs = np.clip(probs, 1e-5, 1.0)
            probs /= probs.sum()
            eff_score = r
            est_tag = "configurable_ratio_thresholds"
        else:
            # Multi-cue uncertainty-propagated Gaussian CDF integration over configurable thresholds.
            geom_prior = 0.60 * cliff + 0.40 * concavity
            w_amo = float(np.clip(amo_c, 0.25, 0.95))
            eff_score = float(np.clip(w_amo * r + (1.0 - w_amo) * geom_prior, 0.0, 1.0))
            sigma = float(np.clip(self.cfg.base_ratio_sigma + 0.16 * amodal_unc + 0.05 * (1.0 - depth_cons), 0.025, 0.30))
            t0, t1, t2 = (
                self.thresholds.no_occlusion_max,
                self.thresholds.mild_occlusion_max,
                self.thresholds.moderate_occlusion_max,
            )
            c0 = _norm_cdf((t0 - eff_score) / sigma)
            c1 = _norm_cdf((t1 - eff_score) / sigma)
            c2 = _norm_cdf((t2 - eff_score) / sigma)
            probs = np.clip(np.array([c0, c1 - c0, c2 - c1, 1.0 - c2], dtype=np.float64), 1e-5, 1.0)
            probs /= probs.sum()
            est_tag = "multicue_calibrated"

        idx = int(np.argmax(probs))
        level = SEVERITY_ORDERED_LEVELS[idx]
        p_dict = {lvl.value: float(probs[i]) for i, lvl in enumerate(SEVERITY_ORDERED_LEVELS)}
        exp_ord = float(np.sum(probs * np.arange(4)))
        reliable = bool(amo_c >= self.thresholds.min_amodal_confidence)

        return DetailedSeverityPrediction(
            object_id=object_id,
            level=level,
            class_probabilities=p_dict,
            expected_ordinal_index=exp_ord,
            severity_confidence=float(probs[idx]),
            occlusion_ratio_input=r,
            effective_occlusion_score=eff_score,
            reliable=reliable,
            estimator=est_tag,
            thresholds=self.thresholds.to_dict(),
            cues_used={
                "occlusion_ratio": r,
                "amodal_confidence": amo_c,
                "boundary_cliff_fraction": cliff,
                "concavity_deficit": concavity,
                "depth_consistency_score": depth_cons,
            },
        )

    def estimate(
        self,
        occlusion_ratio: Optional[float],
        *,
        amodal_confidence: Optional[float] = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> OcclusionSeverityEstimate:
        return self.estimate_detailed(
            "obj",
            occlusion_ratio,
            amodal_confidence=amodal_confidence,
            context=context,
        ).to_legacy_estimate()


def calibrate_empirical_quantile_thresholds(
    gt_occlusion_ratios: Sequence[float],
    *,
    zero_tolerance: float = 0.03,
    occluded_quantiles: Tuple[float, float] = (33.3, 66.7),
    min_amodal_confidence: float = 0.30,
) -> OcclusionSeverityThresholds:
    """
    Derive dataset-specific severity thresholds from training-split GT occlusion ratios
    rather than assuming arbitrary universal constants.
    """
    arr = np.clip(np.asarray(gt_occlusion_ratios, dtype=np.float64), 0.0, 1.0)
    occ_only = arr[arr > zero_tolerance]
    if len(occ_only) < 10:
        return OcclusionSeverityThresholds(min_amodal_confidence=min_amodal_confidence)
    q1, q2 = np.percentile(occ_only, list(occluded_quantiles))
    t0 = round(float(np.clip(zero_tolerance, 0.01, 0.15)), 4)
    t1 = round(float(np.clip(max(q1, t0 + 0.05), t0 + 0.05, 0.70)), 4)
    t2 = round(float(np.clip(max(q2, t1 + 0.08), t1 + 0.08, 0.92)), 4)
    return OcclusionSeverityThresholds(
        no_occlusion_max=t0,
        mild_occlusion_max=t1,
        moderate_occlusion_max=t2,
        min_amodal_confidence=min_amodal_confidence,
    )


class MuSePSeverityEngine:
    """Evaluates occlusion severity across all surviving objects in a single-image MuSeP run directory."""

    def __init__(self, config: Optional[OcclusionSeverityConfig] = None, project_root: Optional[Path] = None):
        self.cfg = config or OcclusionSeverityConfig()
        self.project_root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
        if self.cfg.estimator == "visible_fill_proxy":
            self._proxy = VisibleFillProxySeverityEstimator(self.cfg.thresholds)
            self._multicue = None
        else:
            self._proxy = None
            self._multicue = MultiCueCalibratedSeverityEstimator(self.cfg, project_root=self.project_root)

    def run_on_directory(self, run_dir: Path) -> Dict[str, DetailedSeverityPrediction]:
        run_dir = Path(run_dir)
        masks_dir = run_dir / "01_masks"
        geom_dir = run_dir / "03_geometry"
        reg_dir = run_dir / "04_object_registry"
        reg_dir.mkdir(parents=True, exist_ok=True)

        mp = json.loads((masks_dir / "masks.json").read_text(encoding="utf-8"))
        hw = (int(mp["image_size"][0]), int(mp["image_size"][1]))
        masks_meta = {m["id"]: m for m in mp.get("masks", [])}

        am_by_id: Dict[str, dict] = {}
        am_path = masks_dir / "amodal_masks.json"
        if am_path.is_file():
            am_by_id = {o["id"]: o for o in json.loads(am_path.read_text(encoding="utf-8")).get("objects", [])}

        j_obj3d = geom_dir / "objects_3d_journal.json"
        v1_obj3d = geom_dir / "objects_3d.json"
        objs3d = json.loads((j_obj3d if j_obj3d.is_file() else v1_obj3d).read_text(encoding="utf-8")).get("objects", {})

        unc_by_id: Dict[str, dict] = {}
        upath = reg_dir / "musep_uncertainty.json"
        if upath.is_file():
            unc_by_id = json.loads(upath.read_text(encoding="utf-8")).get("objects", {})

        preds: Dict[str, DetailedSeverityPrediction] = {}
        counts = {lvl.value: 0 for lvl in OcclusionSeverityLevel}

        for oid in sorted(objs3d.keys()):
            m_meta = masks_meta.get(oid, {})
            mpath = masks_dir / m_meta.get("mask_path", f"masks/{oid}_mask.png")
            vis_mask: Optional[np.ndarray] = None
            if mpath.is_file():
                arr = np.array(Image.open(mpath).convert("L"))
                if arr.shape != hw:
                    arr = cv2.resize(arr, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
                vis_mask = arr > 127

            concavity = compute_mask_concavity_deficit(vis_mask)
            obs_geo = objs3d[oid].get("observed_geometry", {})
            cliff = float(obs_geo.get("boundary_cliff_fraction", 0.0))
            d_cons = float(obs_geo.get("depth_consistency_score", objs3d[oid].get("geometry_reliability", 0.75)))
            seg_c = float(m_meta.get("sam_score", 0.90))

            am_block = am_by_id.get(oid, {}).get("amodal", {})
            occ_ratio = am_block.get("occlusion_ratio")
            amo_conf = am_block.get("amodal_confidence")
            amo_unc = (
                unc_by_id.get(oid, {})
                .get("amodal_completion_uncertainty", {})
                .get("amodal_completion_uncertainty")
            )
            ctx = {
                "concavity_deficit": concavity,
                "boundary_cliff_fraction": cliff,
                "depth_consistency_score": d_cons,
                "segmentation_confidence": seg_c,
                "amodal_completion_uncertainty": float(amo_unc) if amo_unc is not None else (1.0 - float(amo_conf or 0.5)),
            }

            if self._proxy is not None:
                pred = self._proxy.estimate_detailed(oid, ctx)
            else:
                assert self._multicue is not None
                pred = self._multicue.estimate_detailed(oid, occ_ratio, amodal_confidence=amo_conf, context=ctx)

            preds[oid] = pred
            counts[pred.level.value] = counts.get(pred.level.value, 0) + 1

        payload = {
            "schema_version": "1.1-journal",
            "estimator": self.cfg.estimator,
            "thresholds": self.cfg.thresholds.to_dict(),
            "thresholds_note": "Configurable experiment parameters; not hardcoded universal standards.",
            "severity_distribution": counts,
            "num_objects": len(preds),
            "objects": {oid: p.to_dict() for oid, p in preds.items()},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (reg_dir / "musep_occlusion_severity.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return preds
