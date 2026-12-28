"""Probabilistic 3DPSG multi-term objective and trainable edge/node calibration scorer.

Implements the modular scene-graph loss:

    L_graph = lambda_1 * L_node
            + lambda_2 * L_relation
            + lambda_3 * L_occlusion
            + lambda_4 * L_consistency

Precise mathematical definition of each term:
- `L_node`: Binary cross-entropy on predicted node existence probabilities `p_exist` against
  matched GT object indicators `y_exist in {0, 1}` plus smooth-L1 loss on bounded 3D centroid
  refinement residuals for positive nodes.
- `L_relation`: Uncertainty-weighted multi-label binary cross-entropy over directional spatial
  relations `r in {left_of, right_of, front_of, behind}` for ordered node pairs `(u, v)`.
- `L_occlusion`: Positively-weighted binary cross-entropy over directed `occludes(u, v)` edges
  (strictly supervised by directed occlusion ground truth, distinct from `front_of`/`behind`).
- `L_consistency`: Differentiable structural regularizer summing:
    1. Antisymmetry penalty: `mean(relu(P(r(u,v)) + P(r(v,u)) - 1))`
    2. Transitivity penalty: `mean(relu(P(r(u,v)) + P(r(v,w)) - 1 - P(r(u,w))))`
    3. Occlusion-depth ordering penalty: `mean(P(occludes(u,v)) * sigmoid((z_u - z_v) / tau_z))`

Paired with `ProbabilisticSceneGraphScorer(nn.Module)` so `L_graph` optimizes a concrete
neural calibration module via `tools/experiments/3dpsg/train_3dpsg_graph_scorer.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SceneGraphLossWeights:
    """Configurable weights `(lambda_1, lambda_2, lambda_3, lambda_4)` for `L_graph`."""

    lambda_node: float = 1.0
    lambda_relation: float = 1.0
    lambda_occlusion: float = 1.25
    lambda_consistency: float = 0.50
    occlusion_pos_weight: float = 3.0
    depth_order_tau: float = 0.05

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "SceneGraphLossWeights":
        cfg = cfg or {}
        lc = cfg.get("graph_loss", cfg)
        return cls(
            lambda_node=float(lc.get("lambda_node", lc.get("lambda_1", 1.0))),
            lambda_relation=float(lc.get("lambda_relation", lc.get("lambda_2", 1.0))),
            lambda_occlusion=float(lc.get("lambda_occlusion", lc.get("lambda_3", 1.25))),
            lambda_consistency=float(lc.get("lambda_consistency", lc.get("lambda_4", 0.50))),
            occlusion_pos_weight=float(lc.get("occlusion_pos_weight", 3.0)),
            depth_order_tau=float(lc.get("depth_order_tau", 0.05)),
        )


class ProbabilisticSceneGraphScorer(nn.Module):
    """
    Lightweight trainable neural calibration scorer over single-image node and pairwise features.

    Inputs (strictly single-image MuSeP outputs, zero GT leakage):
    - `node_feats`: `(N, 10)` -> `[x, y, z, ex, ey, ez, vis, sam_conf, geom_rel, occ_ratio]`
    - `pair_feats`: `(N, N, 10)` -> `[dx, dy, dz, dist, sig_x, sig_z, contact_frac, amo_cover_frac, los_overlap, pair_ex]`

    Outputs:
    - `node_exist_logits`: `(N,)`
    - `centroid_delta`: `(N, 3)` bounded refinement offset
    - `spatial_rel_logits`: `(N, N, 4)` for `[left_of, right_of, front_of, behind]`
    - `occlusion_logits`: `(N, N)` for directed `occludes(u, v)`
    """

    def __init__(self, node_dim: int = 10, pair_dim: int = 10, hidden_dim: int = 48):
        super().__init__()
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.exist_head = nn.Linear(hidden_dim, 1)
        self.delta_head = nn.Linear(hidden_dim, 3)

        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim + 2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.spatial_head = nn.Linear(hidden_dim, 4)
        self.occlusion_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        node_feats: torch.Tensor,
        pair_feats: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        n_obj = node_feats.shape[0]
        h_node = self.node_mlp(node_feats)  # (N, H)
        exist_logits = self.exist_head(h_node).squeeze(-1)
        centroid_delta = 0.15 * torch.tanh(self.delta_head(h_node))

        hu = h_node.unsqueeze(1).expand(n_obj, n_obj, -1)
        hv = h_node.unsqueeze(0).expand(n_obj, n_obj, -1)
        joint_pair = torch.cat([pair_feats, hu, hv], dim=-1)
        h_pair = self.pair_mlp(joint_pair)

        spatial_logits = self.spatial_head(h_pair)  # (N, N, 4)
        occ_logits = self.occlusion_head(h_pair).squeeze(-1)  # (N, N)
        return {
            "node_exist_logits": exist_logits,
            "centroid_delta": centroid_delta,
            "spatial_rel_logits": spatial_logits,
            "occlusion_logits": occ_logits,
        }


class ProbabilisticSceneGraphLoss(nn.Module):
    """Modular PyTorch implementation of `L_graph = sum_k lambda_k L_k`."""

    def __init__(self, weights: Optional[SceneGraphLossWeights] = None):
        super().__init__()
        self.w = weights or SceneGraphLossWeights()

    def forward(
        self,
        predictions: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor],
        *,
        refined_z: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        exist_logits = predictions["node_exist_logits"]
        spatial_logits = predictions["spatial_rel_logits"]
        occ_logits = predictions["occlusion_logits"]
        centroid_delta = predictions.get("centroid_delta")

        n_obj = exist_logits.shape[0]
        off_diag = ~torch.eye(n_obj, dtype=torch.bool, device=exist_logits.device)

        # 1. L_node
        y_exist = targets["node_exist"].float()
        l_node = F.binary_cross_entropy_with_logits(exist_logits, y_exist)
        if centroid_delta is not None and "centroid_target_delta" in targets:
            pos_mask = y_exist > 0.5
            if pos_mask.any():
                l_node = l_node + F.smooth_l1_loss(
                    centroid_delta[pos_mask], targets["centroid_target_delta"][pos_mask]
                )

        # 2. L_relation (4 directional channels on off-diagonal pairs)
        y_rel = targets["spatial_relations"].float()  # (N, N, 4)
        rel_weights = targets.get("relation_confidence_weights")
        if off_diag.any():
            raw_rel_bce = F.binary_cross_entropy_with_logits(
                spatial_logits[off_diag], y_rel[off_diag], reduction="none"
            )
            if rel_weights is not None:
                raw_rel_bce = raw_rel_bce * rel_weights[off_diag].unsqueeze(-1)
            l_relation = raw_rel_bce.mean()
        else:
            l_relation = exist_logits.sum() * 0.0

        # 3. L_occlusion (separate directed occluder -> occludee supervision)
        y_occ = targets["occlusion_edges"].float()  # (N, N)
        if off_diag.any():
            pos_w = torch.tensor(self.w.occlusion_pos_weight, device=occ_logits.device)
            l_occlusion = F.binary_cross_entropy_with_logits(
                occ_logits[off_diag], y_occ[off_diag], pos_weight=pos_w
            )
        else:
            l_occlusion = exist_logits.sum() * 0.0

        # 4. L_consistency (antisymmetry + transitivity + occlusion-depth ordering)
        p_rel = torch.sigmoid(spatial_logits)  # (N, N, 4)
        p_occ = torch.sigmoid(occ_logits)      # (N, N)
        if n_obj >= 2:
            # Antisymmetry: P(r(u,v)) + P(r(v,u)) <= 1
            antisym_violation = F.relu(p_rel + p_rel.transpose(0, 1) - 1.0)
            l_antisym = antisym_violation[off_diag].mean()

            # Transitivity on left_of (idx 0) and front_of (idx 2): P(u->v) + P(v->w) - 1 <= P(u->w)
            l_trans = exist_logits.sum() * 0.0
            if n_obj >= 3:
                for ch in (0, 2):
                    mat = p_rel[:, :, ch]
                    lhs = mat.unsqueeze(2) + mat.unsqueeze(0) - 1.0  # (u, v, w)
                    rhs = mat.unsqueeze(1)                            # (u, 1, w)
                    l_trans = l_trans + F.relu(lhs - rhs).mean()
                l_trans = 0.5 * l_trans

            # Occlusion-depth consistency: if P(occludes(u,v)) is high, z_u should be < z_v
            if refined_z is not None:
                z_diff = refined_z.unsqueeze(1) - refined_z.unsqueeze(0)  # z_u - z_v (>0 violates u nearer than v)
                depth_viol = p_occ * torch.sigmoid(z_diff / max(self.w.depth_order_tau, 1e-3))
                l_occ_depth = depth_viol[off_diag].mean()
            else:
                l_occ_depth = exist_logits.sum() * 0.0

            l_consistency = l_antisym + l_trans + l_occ_depth
        else:
            l_consistency = exist_logits.sum() * 0.0

        total = (
            self.w.lambda_node * l_node
            + self.w.lambda_relation * l_relation
            + self.w.lambda_occlusion * l_occlusion
            + self.w.lambda_consistency * l_consistency
        )
        breakdown = {
            "loss_total": float(total.detach().item()),
            "loss_node": float(l_node.detach().item()),
            "loss_relation": float(l_relation.detach().item()),
            "loss_occlusion": float(l_occlusion.detach().item()),
            "loss_consistency": float(l_consistency.detach().item()),
        }
        return total, breakdown
