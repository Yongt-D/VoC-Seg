"""Module 2 (Method v2): Unified Task-Conditioned Multi-Expert Risk-Value Network (TMoE-RVNet)
with Differentiable H-Calibration Error-Bounded Objective.

Unifies and extends key mechanisms from 2025-2026 IEEE TPAMI literature directly into our
Convex-Dual Certifiable Action Valuation (CD-CAV) framework:
  1. Differentiable 1D-Convolution H-Calibration Loss (Huang et al., IEEE TPAMI 47(10), 2025,
     Theorems 3.2-3.11 & Algorithm 1): directly enforces uniform probability calibration error
     |P(Y=1|f) - p_hat| <= eps over sliding sorted probability windows, closing the theoretical
     loop with Theorem 4 (Excess Value Regret <= 3*eps_p + 2*eps_W).
  2. Residual-Gated Multi-Scale Spatial-Topological Uncertainty Encoder (inspired by GASE,
     TPAMI 48(9), 2026): compact depthwise-friendly CNN over (C_sp, 64, 64) multi-channel
     uncertainty fields [prob, entropy, signed_residual, img_grad, topo_instab_map] with
     dihedral training augmentation and zero-initialized residual gate to prevent small-sample
     overfitting while extracting multi-scale Avg+Max spatial context.
  3. Structured Tri-Expert MoE Head (inspired by RingMoE, TPAMI 48(4), 2026):
     - Shared Risk Expert (task-invariant reliability backbone),
     - Bottleneck Collaborative + Task-Specialized Gated Experts for (T-mask, T-area, joint)
       with load-balance loss and exact structural Fréchet monotonicity
       P(joint) = min(P(T-mask), P(T-area)) * sigma(z_cond) <= min(P(T-mask), P(T-area)),
     - Action-Conditional Distributional Value Experts predicting Gaussian posterior parameters
       (mu_a(x), sigma_a(x)) for every candidate action a in {1..K}, directly feeding closed-form
       Gaussian Gap-Option Expected Improvement (Theorem 1 & Theorem 2).
  4. Built-In Radial & Latent-Manifold OOD Head (inspired by Evidential TGD, TPAMI 48(10), 2026):
     combines simplex radial certainty projection with a regularized in-domain latent Mahalanobis
     radius computed strictly on the training split in a single forward pass.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def h_calibration_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    window_m: int = 24,
    eps_margin: float = 0.015,
    tail_focus_weight: float = 1.5,
) -> torch.Tensor:
    """Differentiable 1D-Conv H-Calibration Error-Bounded Loss (Huang et al., TPAMI 2025, Eqs. 21-27).

    Given predicted probabilities p in (0, 1)^N and binary labels y in {0, 1}^N:
      - Sorts p in ascending order p_(1) <= ... <= p_(N).
      - Computes T1_i = (1 - p_(i)) * y_(i) and T2_i = p_(i) * (1 - y_(i)).
      - Applies a 1D convolution with constant kernel [1,...,1]/M to evaluate
        |sum_{R} T1 - sum_{R} T2| / M = |mean_R(p) - mean_R(y)| across ALL sliding windows R!
      - Applies Hinge penalty max(|T1 - T2|/M - eps_margin, 0) weighted by tail emphasis
        (up-weighting high-confidence intervals around tau* that control Theorem 4 regret).
    """
    p = torch.clamp(probs.reshape(-1), 1e-5, 1.0 - 1e-5)
    y = targets.reshape(-1).float()
    n = p.numel()
    m = min(int(window_m), n)
    if m < 4:
        return torch.zeros((), device=p.device, dtype=p.dtype)

    order = torch.argsort(p)
    p_s = p[order]
    y_s = y[order]

    t1 = (1.0 - p_s) * y_s
    t2 = p_s * (1.0 - y_s)

    kernel = torch.ones((1, 1, m), device=p.device, dtype=p.dtype) / float(m)
    s1 = F.conv1d(t1.view(1, 1, -1), kernel).view(-1)
    s2 = F.conv1d(t2.view(1, 1, -1), kernel).view(-1)
    p_win_mean = F.conv1d(p_s.detach().view(1, 1, -1), kernel).view(-1)

    gap = torch.abs(s1 - s2)
    viol = F.relu(gap - float(eps_margin))

    # Up-weight upper decision tail (p >= 0.65) where Theorem 4 & LTT operate
    weights = 1.0 + float(tail_focus_weight) * torch.sigmoid((p_win_mean - 0.65) * 8.0)
    weights = weights / torch.clamp(weights.mean(), min=1e-6)
    return torch.mean(weights * viol)


class _CompactSpatialBlock(nn.Module):
    """Lightweight depthwise-separable spatial block (~10x fewer params than full ResBlock)."""

    def __init__(self, cin: int, cout: int, stride: int = 2, drop2d: float = 0.20) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cin, kernel_size=3, stride=stride, padding=1, groups=cin, bias=False),
            nn.BatchNorm2d(cin),
            nn.GELU(),
            nn.Conv2d(cin, cout, kernel_size=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
            nn.Dropout2d(drop2d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _BottleneckExpert(nn.Module):
    """Compact bottleneck MLP expert resistant to small-sample overfitting."""

    def __init__(self, dim: int, bottleneck: int = 32, dropout: float = 0.30) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_frechet_violations(probs: np.ndarray, tol: float = 1e-6) -> Dict[str, float]:
    """Measure both upper and lower Fréchet coherence violations for (P_mask, P_area, P_joint).

    For coherent probabilities of A (T-mask), B (T-area), and A cap B (joint):
      - Upper Fréchet bound: P(A cap B) <= min(P(A), P(B))
      - Lower Fréchet bound: P(A cap B) >= max(0, P(A) + P(B) - 1)
    """
    p = np.asarray(probs, dtype=np.float64)
    p0, p1, p2 = p[:, 0], p[:, 1], p[:, 2]
    upper_gap = p2 - np.minimum(p0, p1)
    lower_gap = np.maximum(0.0, p0 + p1 - 1.0) - p2
    up_v = upper_gap > tol
    lo_v = lower_gap > tol
    return {
        "upper_viol_rate": float(np.mean(up_v)),
        "lower_viol_rate": float(np.mean(lo_v)),
        "any_viol_rate": float(np.mean(up_v | lo_v)),
        "max_upper_viol": float(np.max(np.maximum(0.0, upper_gap))) if len(p) > 0 else 0.0,
        "max_lower_viol": float(np.max(np.maximum(0.0, lower_gap))) if len(p) > 0 else 0.0,
    }


class TMoE_RVNet(nn.Module):
    """Unified Task-Conditioned Multi-Expert Evidential & H-Calibrated Risk-Value Network.

    Outputs for each sample x (single <1 ms GPU forward pass):
      - `logits`: (B, 3) calibrated Stage-1 pass logits for (T-mask, T-area, joint)
      - `probs`:  (B, 3) coherent calibrated pass probabilities
      - `joint_logits`: (B, 4) optional 4-state log-linear potentials for (00, 10, 01, 11)
      - `joint_probs`: (B, 4) optional 4-state simplex probabilities (exact upper & lower Fréchet!)
      - `act_mu`: (B, K_actions, 3) predicted Stage-2 post-action pass probability mean
      - `act_sig`: (B, K_actions, 3) predicted Stage-2 post-action uncertainty std
      - `aux`: (B, 2) continuous auxiliary regression (IoU_fg, normalized log-area-err)
      - `radial_score`: (B,) in-domain certainty score (higher = in-domain / certain; lower = OOD)
      - `balance_loss`: scalar MoE load-balancing regularization
    """

    def __init__(
        self,
        geom_dim: int,
        spatial_channels: int = 5,
        n_actions: int = 1,
        n_collab_experts: int = 3,
        hidden_dim: int = 64,
        dropout: float = 0.30,
        use_spatial: bool = True,
        use_moe: bool = True,
        use_radial_head: bool = True,
        enforce_monotone: bool = True,
        joint_head_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.use_spatial = bool(use_spatial)
        self.use_moe = bool(use_moe)
        self.use_radial_head = bool(use_radial_head)
        if joint_head_mode is None:
            self.joint_head_mode = "frechet_upper" if bool(enforce_monotone) else "independent"
        else:
            mode_clean = str(joint_head_mode).strip().lower()
            if mode_clean not in {"independent", "frechet_upper", "softmax4"}:
                raise ValueError(f"Unsupported joint_head_mode: {joint_head_mode}")
            self.joint_head_mode = mode_clean
        self.enforce_monotone = self.joint_head_mode in {"frechet_upper", "softmax4"}
        self.n_actions = max(int(n_actions), 1)
        self.n_collab = max(int(n_collab_experts), 1)
        self.hidden_dim = int(hidden_dim)
        bneck = max(hidden_dim // 2, 24)

        # Stream A: Compact Residual-Gated Multi-Scale Spatial-Topological Encoder
        if self.use_spatial:
            self.sp_stem = nn.Sequential(
                nn.Conv2d(spatial_channels, 16, kernel_size=3, stride=2, padding=1, bias=False),  # 32x32
                nn.BatchNorm2d(16),
                nn.GELU(),
            )
            self.sp_b2 = _CompactSpatialBlock(16, 24, stride=2, drop2d=0.20)  # 16x16
            self.sp_b3 = _CompactSpatialBlock(24, 32, stride=2, drop2d=0.25)  # 8x8
            self.sp_b4 = _CompactSpatialBlock(32, 32, stride=2, drop2d=0.25)  # 4x4
            # Multi-scale Dual Avg+Max aggregation: (24 + 32 + 32) * 2 = 176
            self.sp_proj = nn.Sequential(
                nn.LayerNorm((24 + 32 + 32) * 2),
                nn.Dropout(dropout),
                nn.Linear((24 + 32 + 32) * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            # Learnable zero-initialized residual gate so spatial branch adds clean context
            # without overwhelming the dual-geometry tabular backbone on small N
            self.sp_gate = nn.Parameter(torch.tensor(0.0))

        # Stream B: Dual-Geometry Encoder (Signed-Area Moments + Cubical Persistent Homology)
        self.geom_in = nn.Sequential(
            nn.Linear(geom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.geom_res = _BottleneckExpert(hidden_dim, bottleneck=bneck, dropout=dropout)

        # Structured Tri-Expert MoE (RingMoE-inspired: Shared + Collaborative + Task-Specialized)
        self.shared_expert = _BottleneckExpert(hidden_dim, bottleneck=bneck, dropout=dropout)
        if self.use_moe:
            self.collab_experts = nn.ModuleList(
                [_BottleneckExpert(hidden_dim, bottleneck=bneck, dropout=dropout) for _ in range(self.n_collab)]
            )
            self.task_spec_experts = nn.ModuleList(
                [_BottleneckExpert(hidden_dim, bottleneck=bneck, dropout=dropout) for _ in range(3)]
            )
            self.task_embed = nn.Parameter(torch.randn(3, 12) * 0.05)
            self.collab_gate = nn.Linear(hidden_dim + 12, self.n_collab)
        else:
            self.collab_experts = nn.ModuleList()
            self.task_spec_experts = nn.ModuleList()

        # Per-task Stage-1 calibrated logit heads (3 tasks: T-mask, T-area, joint)
        self.task_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(3)])
        # Differentiable H-Calibration affine temperature/bias buffers (tuned strictly on inner-val!)
        self.hcal_scale = nn.Parameter(torch.ones(3))
        self.hcal_bias = nn.Parameter(torch.zeros(3))

        # Auxiliary continuous quality regression (IoU_fg, log1p(area_err)/6)
        self.aux_head = nn.Linear(hidden_dim, 2)

        # Action-Conditional Distributional Value Experts
        self.action_experts = nn.ModuleList(
            [_BottleneckExpert(hidden_dim, bottleneck=bneck, dropout=dropout) for _ in range(self.n_actions)]
        )
        self.action_mu_heads = nn.ModuleList([nn.Linear(hidden_dim, 3) for _ in range(self.n_actions)])
        self.action_sig_heads = nn.ModuleList([nn.Linear(hidden_dim, 3) for _ in range(self.n_actions)])

        # Radial + In-Domain Latent Manifold OOD Head (Evidential TGD-inspired)
        self.register_buffer("id_geom_mean", torch.zeros(geom_dim))
        self.register_buffer("id_geom_inv_cov", torch.eye(geom_dim))
        self.register_buffer("id_lat_mean", torch.zeros(hidden_dim))
        self.register_buffer("id_lat_inv_cov", torch.eye(hidden_dim))
        self.register_buffer("has_id_manifold", torch.tensor(0, dtype=torch.int64))
        if self.use_radial_head:
            self.radial_proj = nn.Linear(hidden_dim, 24, bias=False)
            proto = torch.zeros(2, 24)
            proto[0, 0] = 1.0
            proto[1, 0] = -1.0
            self.register_buffer("etf_proto", proto)
            self.radial_scale = nn.Parameter(torch.tensor(1.0))

    def _pool_avg_max(self, fm: torch.Tensor) -> torch.Tensor:
        return torch.cat([fm.mean(dim=(2, 3)), fm.amax(dim=(2, 3))], dim=1)

    def _augment_spatial(self, x_sp: torch.Tensor) -> torch.Tensor:
        """Dihedral symmetry augmentation (D4 flips) for spatial uncertainty maps during training."""
        if torch.rand(1).item() < 0.5:
            x_sp = torch.flip(x_sp, dims=[3])
        if torch.rand(1).item() < 0.5:
            x_sp = torch.flip(x_sp, dims=[2])
        return x_sp

    def _decode_task_heads(
        self, raw_logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Apply differentiable H-Calibration affine head and decode coherent task probabilities."""
        scales = F.softplus(self.hcal_scale + 0.54132485)
        if self.joint_head_mode == "softmax4":
            # Exact minimal exponential-family 4-state simplex over (Y_mask, Y_area) in {0,1}^2:
            # First form raw 4-state log-potentials u_raw = [0, l0, l1, l0 + l1 + l2],
            # then apply decoupled per-state affine H-Calibration (scales, biases) on the 3
            # non-reference states (10, 01, 11) so calibrating T-mask does NOT distort T-area
            # while STILL guaranteeing 0.0% upper AND lower Fréchet violation by identity:
            #   max(0, p_mask + p_area - 1) = max(0, q_11 - q_00) <= q_11 = p_joint <= min(p_mask, p_area).
            u10 = raw_logits[:, 0] * scales[0] + self.hcal_bias[0]
            u01 = raw_logits[:, 1] * scales[1] + self.hcal_bias[1]
            u11 = (raw_logits[:, 0] + raw_logits[:, 1] + raw_logits[:, 2]) * scales[2] + self.hcal_bias[2]
            zeros = torch.zeros_like(u10)
            joint_logits = torch.stack([zeros, u10, u01, u11], dim=1)
            joint_probs = F.softmax(joint_logits, dim=-1)
            p0 = torch.clamp(joint_probs[:, 1] + joint_probs[:, 3], 1e-5, 1.0 - 1e-5)
            p1 = torch.clamp(joint_probs[:, 2] + joint_probs[:, 3], 1e-5, 1.0 - 1e-5)
            p2 = torch.clamp(joint_probs[:, 3], 1e-5, 1.0 - 1e-5)
            probs = torch.stack([p0, p1, p2], dim=1)
            logits = torch.log(probs / (1.0 - probs))
            return logits, probs, joint_logits, joint_probs
        cal_logits = raw_logits * scales + self.hcal_bias
        if self.joint_head_mode == "frechet_upper":
            # Exact Fréchet upper-bound structural monotonicity: P(joint) <= min(P(T-mask), P(T-area))
            p0 = torch.sigmoid(cal_logits[:, 0])
            p1 = torch.sigmoid(cal_logits[:, 1])
            p2 = torch.minimum(p0, p1) * torch.sigmoid(cal_logits[:, 2])
            p2_c = torch.clamp(p2, 1e-5, 1.0 - 1e-5)
            l2 = torch.log(p2_c / (1.0 - p2_c))
            logits = torch.stack([cal_logits[:, 0], cal_logits[:, 1], l2], dim=1)
            probs = torch.stack([p0, p1, p2], dim=1)
            return logits, probs, None, None
        logits = cal_logits
        probs = torch.sigmoid(logits)
        return logits, probs, None, None

    def forward(self, x_geom: torch.Tensor, x_sp: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        g_h = self.geom_in(x_geom)
        g_h = g_h + 0.35 * self.geom_res(g_h)

        if self.use_spatial and x_sp is not None:
            sp_in = self._augment_spatial(x_sp) if self.training else x_sp
            f1 = self.sp_stem(sp_in)
            f2 = self.sp_b2(f1)
            f3 = self.sp_b3(f2)
            f4 = self.sp_b4(f3)
            ms = torch.cat([self._pool_avg_max(f2), self._pool_avg_max(f3), self._pool_avg_max(f4)], dim=1)
            s_h = self.sp_proj(ms)
            z = g_h + 0.5 * torch.tanh(self.sp_gate) * s_h
        else:
            z = g_h

        z_shared = z + 0.35 * self.shared_expert(z)

        raw_task_logits: List[torch.Tensor] = []
        bal_loss = torch.zeros((), device=z.device, dtype=z.dtype)

        if self.use_moe:
            collab_outs = torch.stack([exp(z) for exp in self.collab_experts], dim=1)  # (B, E, D)
            for t in range(3):
                te = self.task_embed[t].unsqueeze(0).expand(z.size(0), -1)
                gate_w = F.softmax(self.collab_gate(torch.cat([z, te], dim=1)), dim=-1)  # (B, E)
                mean_w = gate_w.mean(dim=0)
                bal_loss = bal_loss + float(self.n_collab) * torch.sum(mean_w * mean_w) - 1.0
                z_collab = torch.sum(collab_outs * gate_w.unsqueeze(-1), dim=1)
                z_spec = self.task_spec_experts[t](z)
                h_t = z_shared + 0.25 * z_collab + 0.25 * z_spec
                raw_task_logits.append(self.task_heads[t](h_t))
            bal_loss = bal_loss / 3.0
        else:
            for t in range(3):
                raw_task_logits.append(self.task_heads[t](z_shared))

        raw_logits = torch.cat(raw_task_logits, dim=1)  # (B, 3)
        logits, probs, joint_logits, joint_probs = self._decode_task_heads(raw_logits)

        aux = self.aux_head(z_shared)

        # Action-conditional distributional posterior heads
        act_mus, act_sigs = [], []
        for a in range(self.n_actions):
            h_a = z_shared + 0.30 * self.action_experts[a](z_shared)
            act_mus.append(torch.sigmoid(self.action_mu_heads[a](h_a)))
            act_sigs.append(0.015 + 0.335 * torch.sigmoid(self.action_sig_heads[a](h_a)))
        act_mu = torch.stack(act_mus, dim=1)  # (B, K_actions, 3)
        act_sig = torch.stack(act_sigs, dim=1)  # (B, K_actions, 3)

        # Built-in Radial & Latent-Manifold OOD Certainty Score (single forward pass!)
        if self.use_radial_head:
            r_feat = self.radial_proj(z_shared)
            r_norm = torch.norm(r_feat, p=2, dim=-1)
            r_dir = r_feat / torch.clamp(r_norm.unsqueeze(-1), min=1e-6)
            cos_pos = torch.matmul(r_dir, self.etf_proto[0])
            cos_neg = torch.matmul(r_dir, self.etf_proto[1])
            radial_proj_mag = r_norm * torch.maximum(cos_pos, cos_neg)
            radial_logit = r_norm * cos_pos
            evid_cert = F.softplus(self.radial_scale * radial_proj_mag)
            if int(self.has_id_manifold.item()) == 1:
                # Negative normalized Mahalanobis radius in learned latent + dual-geometry manifold
                dz = z_shared - self.id_lat_mean
                m_lat = torch.sqrt(torch.clamp(torch.sum((dz @ self.id_lat_inv_cov) * dz, dim=-1), min=1e-6)) / math.sqrt(self.hidden_dim)
                dg = x_geom - self.id_geom_mean
                m_geo = torch.sqrt(torch.clamp(torch.sum((dg @ self.id_geom_inv_cov) * dg, dim=-1), min=1e-6)) / math.sqrt(max(x_geom.shape[1], 1))
                # Higher radial_score = closer to in-domain manifold + higher simplex certainty
                radial_score = 0.25 * torch.tanh(evid_cert) - 0.50 * m_lat - 0.50 * m_geo
            else:
                radial_score = evid_cert
        else:
            radial_score = torch.norm(z_shared, p=2, dim=-1)
            radial_logit = logits[:, 0]

        out_dict: Dict[str, torch.Tensor] = {
            "logits": logits,
            "raw_logits": raw_logits,
            "probs": probs,
            "act_mu": act_mu,
            "act_sig": act_sig,
            "aux": aux,
            "radial_score": radial_score,
            "radial_logit": radial_logit,
            "balance_loss": bal_loss,
            "latent": z_shared,
        }
        if joint_logits is not None and joint_probs is not None:
            out_dict["joint_logits"] = joint_logits
            out_dict["joint_probs"] = joint_probs
        return out_dict


def compute_tmoe_composite_loss(
    out: Dict[str, torch.Tensor],
    y_tasks: torch.Tensor,
    aux_targets: Optional[torch.Tensor] = None,
    aux_valid_mask: Optional[torch.Tensor] = None,
    act_post_targets: Optional[torch.Tensor] = None,
    lam_hcal: float = 0.60,
    lam_val: float = 0.35,
    lam_mono: float = 0.50,
    lam_aux: float = 0.20,
    lam_radial: float = 0.10,
    lam_bal: float = 0.05,
    hcal_window_m: int = 24,
    hcal_eps: float = 0.015,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """End-to-end composite loss closing H-Calibration (TPAMI 2025) with Theorem 4 Regret Bound."""
    logits = out["logits"]
    probs = out["probs"]
    y_f = y_tasks.float()

    # 1. Strictly proper task loss: 4-state joint cross-entropy + marginal BCE (when softmax4) or BCE
    l_marg_bce = F.binary_cross_entropy_with_logits(logits, y_f)
    if "joint_logits" in out:
        y_state = (y_f[:, 0] > 0.5).long() + 2 * (y_f[:, 1] > 0.5).long()
        l_ce4 = F.cross_entropy(out["joint_logits"], y_state)
        l_bce = 0.5 * l_ce4 + 0.5 * l_marg_bce
    else:
        l_bce = l_marg_bce

    # 2. Differentiable 1D-Conv H-Calibration loss across all 3 tasks
    l_hcal = torch.zeros((), device=logits.device, dtype=logits.dtype)
    if lam_hcal > 0.0:
        for t in range(3):
            l_hcal = l_hcal + h_calibration_loss(probs[:, t], y_f[:, t], window_m=hcal_window_m, eps_margin=hcal_eps)
        l_hcal = l_hcal / 3.0

    # 3. Structural Joint Monotonicity penalty (upper & lower; 0 automatically when softmax4)
    l_mono_up = F.relu(probs[:, 2] - torch.minimum(probs[:, 0], probs[:, 1]))
    l_mono_lo = F.relu(F.relu(probs[:, 0] + probs[:, 1] - 1.0) - probs[:, 2])
    l_mono = torch.mean(l_mono_up + l_mono_lo)

    # 4. Action-Conditional Distributional Gaussian NLL
    l_val = torch.zeros((), device=logits.device, dtype=logits.dtype)
    if act_post_targets is not None and lam_val > 0.0:
        mu = out["act_mu"]
        sig = out["act_sig"]
        nll = 0.5 * torch.log(2.0 * math.pi * sig * sig) + 0.5 * ((act_post_targets - mu) / sig) ** 2
        l_val = torch.mean(nll)

    # 5. Auxiliary continuous quality regression
    l_aux = torch.zeros((), device=logits.device, dtype=logits.dtype)
    if aux_targets is not None and lam_aux > 0.0:
        pred_iou = torch.sigmoid(out["aux"][:, 0])
        pred_aerr = F.softplus(out["aux"][:, 1])
        if aux_valid_mask is not None and torch.any(aux_valid_mask > 0.5):
            vm = aux_valid_mask > 0.5
            l_iou = F.smooth_l1_loss(pred_iou[vm], aux_targets[vm, 0])
        else:
            l_iou = torch.zeros((), device=logits.device, dtype=logits.dtype)
        l_aerr = F.smooth_l1_loss(pred_aerr, aux_targets[:, 1])
        l_aux = l_iou + l_aerr

    # 6. Radial Certainty Separation Loss
    l_rad = torch.zeros((), device=logits.device, dtype=logits.dtype)
    if lam_radial > 0.0:
        l_rad = F.binary_cross_entropy_with_logits(out["radial_logit"], y_f[:, 2])

    l_bal = out["balance_loss"]

    total = (
        l_bce
        + float(lam_hcal) * l_hcal
        + float(lam_val) * l_val
        + float(lam_mono) * l_mono
        + float(lam_aux) * l_aux
        + float(lam_radial) * l_rad
        + float(lam_bal) * l_bal
    )
    info = {
        "loss_total": float(total.item()),
        "loss_bce": float(l_bce.item()),
        "loss_hcal": float(l_hcal.item()),
        "loss_val": float(l_val.item()),
        "loss_mono": float(l_mono.item()),
        "loss_rad": float(l_rad.item()),
    }
    return total, info


def _split_inner_val(n: int, groups_tr: Optional[np.ndarray], val_frac: float = 0.22) -> Tuple[np.ndarray, np.ndarray]:
    """Spatially disjoint inner train/val split strictly inside the training set (zero cal/test leakage)."""
    if n < 60:
        idx = np.arange(n, dtype=np.int64)
        return idx, np.array([], dtype=np.int64)
    if groups_tr is not None:
        uniq = sorted(set(groups_tr.tolist()))
        if len(uniq) >= 4:
            n_val_g = max(1, int(round(len(uniq) * val_frac)))
            # Deterministic spread across sorted orthophotos (e.g., every 4th group)
            step = max(len(uniq) // n_val_g, 1)
            val_g = set(uniq[::step][:n_val_g])
            va = np.where(np.isin(groups_tr, list(val_g)))[0]
            tr = np.where(~np.isin(groups_tr, list(val_g)))[0]
            if len(tr) >= 32 and len(va) >= 24:
                return tr, va
    # Deterministic strided fallback
    all_idx = np.arange(n, dtype=np.int64)
    va = all_idx[::5]
    tr = np.setdiff1d(all_idx, va)
    return tr, va


@torch.no_grad()
def _fit_id_manifold(
    model: TMoE_RVNet,
    t_geom: torch.Tensor,
    t_sp: Optional[torch.Tensor],
    dev: torch.device,
) -> None:
    """Compute regularized shrinkage precision matrices purely in PyTorch for built-in OOD detection."""
    model.eval()
    lat_chunks: List[torch.Tensor] = []
    n = len(t_geom)
    for i in range(0, n, 256):
        bg = t_geom[i : i + 256].to(dev)
        bsp = t_sp[i : i + 256].to(dev) if (model.use_spatial and t_sp is not None) else None
        lat_chunks.append(model(bg, bsp)["latent"].detach().double())
    lat = torch.cat(lat_chunks, dim=0)
    geo = t_geom.to(dev).double()

    def _shrink_inv(arr: torch.Tensor, shrink: float = 0.25) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = arr.mean(dim=0)
        xc = arr - mu
        cov = (xc.T @ xc) / float(max(arr.shape[0] - 1, 1))
        d = cov.shape[0]
        eye = torch.eye(d, device=arr.device, dtype=torch.float64)
        tr_avg = max(float(torch.trace(cov).item()) / max(d, 1), 1e-3)
        cov_reg = (1.0 - shrink) * cov + (shrink * tr_avg + 1e-3) * eye
        inv_cov = torch.linalg.inv(cov_reg)
        return mu.float(), inv_cov.float()

    g_mu, g_inv = _shrink_inv(geo, shrink=0.25)
    l_mu, l_inv = _shrink_inv(lat, shrink=0.25)
    model.id_geom_mean.copy_(g_mu)
    model.id_geom_inv_cov.copy_(g_inv)
    model.id_lat_mean.copy_(l_mu)
    model.id_lat_inv_cov.copy_(l_inv)
    model.has_id_manifold.fill_(1)


def train_tmoe_rvnet(
    x_geom_tr: np.ndarray,
    y_tasks_tr: np.ndarray,
    x_sp_tr: Optional[np.ndarray] = None,
    aux_tr: Optional[np.ndarray] = None,
    aux_mask_tr: Optional[np.ndarray] = None,
    act_post_tr: Optional[np.ndarray] = None,
    *,
    groups_tr: Optional[np.ndarray] = None,
    device: str = "cpu",
    use_spatial: bool = True,
    use_moe: bool = True,
    use_radial_head: bool = True,
    enforce_monotone: Optional[bool] = None,
    joint_head_mode: Optional[str] = None,
    lam_hcal: float = 0.65,
    lam_val: float = 0.35,
    lam_mono: float = 0.50,
    lam_aux: float = 0.20,
    lam_radial: float = 0.10,
    hcal_window_m: int = 24,
    hcal_eps: float = 0.015,
    epochs: int = 45,
    batch_size: int = 96,
    lr: float = 1.0e-3,
    weight_decay: float = 3.0e-2,
    seed: int = 42,
) -> Tuple[TMoE_RVNet, Dict[str, Any]]:
    """Train TMoE-RVNet end-to-end strictly on training split with spatial inner-val early stopping
    and inner-val Differentiable H-Calibration refinement (zero calibration/test leakage!).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    n = len(x_geom_tr)
    geom_dim = x_geom_tr.shape[1]
    has_sp = bool(use_spatial and x_sp_tr is not None)
    sp_ch = int(x_sp_tr.shape[1]) if has_sp else 5
    n_actions = int(act_post_tr.shape[1]) if act_post_tr is not None else 1
    do_mono = bool(lam_mono > 0.0) if enforce_monotone is None else bool(enforce_monotone)

    model = TMoE_RVNet(
        geom_dim=geom_dim,
        spatial_channels=sp_ch,
        n_actions=n_actions,
        use_spatial=has_sp,
        use_moe=use_moe,
        use_radial_head=use_radial_head,
        enforce_monotone=do_mono,
        joint_head_mode=joint_head_mode,
    ).to(dev)

    t_geom_all = torch.from_numpy(np.asarray(x_geom_tr, dtype=np.float32))
    t_y_all = torch.from_numpy(np.asarray(y_tasks_tr, dtype=np.float32))
    t_sp_all = torch.from_numpy(np.asarray(x_sp_tr, dtype=np.float32)) if has_sp else None
    t_aux_all = (
        torch.from_numpy(np.asarray(aux_tr, dtype=np.float32))
        if aux_tr is not None
        else torch.zeros((n, 2), dtype=torch.float32)
    )
    t_am_all = (
        torch.from_numpy(np.asarray(aux_mask_tr, dtype=np.float32))
        if aux_mask_tr is not None
        else torch.zeros((n,), dtype=torch.float32)
    )
    t_act_all = (
        torch.from_numpy(np.asarray(act_post_tr, dtype=np.float32))
        if act_post_tr is not None
        else torch.zeros((n, n_actions, 3), dtype=torch.float32)
    )

    tr_idx, va_idx = _split_inner_val(n, groups_tr, val_frac=0.22)
    has_va = len(va_idx) >= 24

    t_sp_tr = t_sp_all[tr_idx] if has_sp else torch.zeros((len(tr_idx), 1), dtype=torch.float32)
    ds_tr = TensorDataset(
        t_geom_all[tr_idx], t_y_all[tr_idx], t_sp_tr, t_aux_all[tr_idx], t_am_all[tr_idx], t_act_all[tr_idx]
    )
    bs = min(int(batch_size), max(len(tr_idx), 1))
    dl = DataLoader(ds_tr, batch_size=bs, shuffle=True, drop_last=(len(tr_idx) > bs))

    # Freeze H-Cal affine head during backbone optimization so backbone stays well-conditioned
    model.hcal_scale.requires_grad_(False)
    model.hcal_bias.requires_grad_(False)
    base_params = [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(base_params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    has_aux = aux_tr is not None
    has_act = act_post_tr is not None
    best_state = copy.deepcopy(model.state_dict())
    best_val_metric = float("inf")
    best_epoch = epochs
    last_info: Dict[str, float] = {}

    if has_va:
        vg = t_geom_all[va_idx].to(dev)
        vy = t_y_all[va_idx].to(dev)
        vsp = t_sp_all[va_idx].to(dev) if has_sp else None

    for ep in range(1, epochs + 1):
        model.train()
        for bg, by, bsp, baux, bam, bact in dl:
            bg = bg.to(dev)
            by = by.to(dev)
            bsp_in = bsp.to(dev) if has_sp else None
            baux_in = baux.to(dev) if has_aux else None
            bam_in = bam.to(dev) if has_aux else None
            bact_in = bact.to(dev) if has_act else None

            opt.zero_grad(set_to_none=True)
            out = model(bg, bsp_in)
            loss, last_info = compute_tmoe_composite_loss(
                out,
                by,
                aux_targets=baux_in,
                aux_valid_mask=bam_in,
                act_post_targets=bact_in,
                lam_hcal=lam_hcal,
                lam_val=lam_val if has_act else 0.0,
                lam_mono=lam_mono,
                lam_aux=lam_aux if has_aux else 0.0,
                lam_radial=lam_radial if use_radial_head else 0.0,
                hcal_window_m=hcal_window_m,
                hcal_eps=hcal_eps,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_params, 1.5)
            opt.step()
        sched.step()

        if has_va and ep >= 5:
            model.eval()
            with torch.no_grad():
                vout = model(vg, vsp)
                v_bce = float(F.binary_cross_entropy_with_logits(vout["logits"], vy).item())
                v_hc = 0.0
                if lam_hcal > 0.0:
                    for t in range(3):
                        v_hc += float(
                            h_calibration_loss(
                                vout["probs"][:, t], vy[:, t], window_m=min(hcal_window_m, len(va_idx) // 3), eps_margin=hcal_eps
                            ).item()
                        )
                    v_hc /= 3.0
                v_metric = v_bce + 0.5 * lam_hcal * v_hc
                if v_metric < best_val_metric:
                    best_val_metric = v_metric
                    best_epoch = ep
                    best_state = copy.deepcopy(model.state_dict())

    if has_va:
        model.load_state_dict(best_state)

    # Stage-2 (Inner-Val Only, Zero Cal/Test Leakage): Differentiable H-Calibration Post-Refinement!
    # Directly minimizes sliding-window upper-tail H-Calibration error eps_p (Huang et al. TPAMI 2025,
    # Corollary 4.1) on out-of-sample inner-val logits while preserving monotone task ranking!
    if has_va and lam_hcal > 0.0:
        model.eval()
        with torch.no_grad():
            raw_va = model(vg, vsp)["raw_logits"].detach()
        model.hcal_scale.requires_grad_(True)
        model.hcal_bias.requires_grad_(True)
        opt_hc = torch.optim.Adam([model.hcal_scale, model.hcal_bias], lr=0.04)
        win_va = max(8, min(hcal_window_m, len(va_idx) // 4))
        for _ in range(90):
            opt_hc.zero_grad(set_to_none=True)
            logits_c, probs_c, jlogits_c, _ = model._decode_task_heads(raw_va)
            loss_c = F.binary_cross_entropy_with_logits(logits_c, vy)
            if jlogits_c is not None:
                vy_state = (vy[:, 0] > 0.5).long() + 2 * (vy[:, 1] > 0.5).long()
                loss_c = 0.5 * F.cross_entropy(jlogits_c, vy_state) + 0.5 * loss_c
            l_hc_va = sum(
                h_calibration_loss(probs_c[:, t], vy[:, t], window_m=win_va, eps_margin=hcal_eps, tail_focus_weight=2.0)
                for t in range(3)
            ) / 3.0
            reg = 0.01 * (torch.sum((model.hcal_scale - 1.0) ** 2) + torch.sum(model.hcal_bias ** 2))
            tot_hc = loss_c + float(lam_hcal) * 2.5 * l_hc_va + reg
            tot_hc.backward()
            opt_hc.step()
        model.hcal_scale.requires_grad_(False)
        model.hcal_bias.requires_grad_(False)

    # Fit built-in in-domain latent + dual-geometry manifold statistics strictly on training data
    if use_radial_head and n >= 20:
        _fit_id_manifold(model, t_geom_all, t_sp_all, dev)

    model.eval()
    return model, {
        "n_train": n,
        "geom_dim": geom_dim,
        "use_spatial": has_sp,
        "best_epoch": int(best_epoch),
        "best_inner_val_metric": float(best_val_metric) if math.isfinite(best_val_metric) else None,
        **last_info,
    }


@torch.no_grad()
def predict_tmoe_rvnet(
    model: TMoE_RVNet,
    x_geom: np.ndarray,
    x_sp: Optional[np.ndarray] = None,
    device: str = "cpu",
    batch_size: int = 256,
) -> Dict[str, np.ndarray]:
    """Batched inference returning numpy arrays for probs, act_mu, act_sig, radial_score."""
    dev = torch.device(device)
    model.eval()
    n = len(x_geom)
    probs_l, mu_l, sig_l, rad_l = [], [], [], []
    for i in range(0, n, batch_size):
        bg = torch.from_numpy(np.asarray(x_geom[i : i + batch_size], dtype=np.float32)).to(dev)
        bsp = (
            torch.from_numpy(np.asarray(x_sp[i : i + batch_size], dtype=np.float32)).to(dev)
            if (model.use_spatial and x_sp is not None)
            else None
        )
        out = model(bg, bsp)
        probs_l.append(out["probs"].cpu().numpy())
        mu_l.append(out["act_mu"].cpu().numpy())
        sig_l.append(out["act_sig"].cpu().numpy())
        rad_l.append(out["radial_score"].cpu().numpy())
    return {
        "probs": np.concatenate(probs_l, axis=0).astype(np.float64),
        "act_mu": np.concatenate(mu_l, axis=0).astype(np.float64),
        "act_sig": np.concatenate(sig_l, axis=0).astype(np.float64),
        "radial_score": np.concatenate(rad_l, axis=0).astype(np.float64),
    }


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Standard Expected Calibration Error (ECE) on [0, 1] for calibration verification."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(targets, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(p), 1)
    for b in range(n_bins):
        if b < n_bins - 1:
            m = (p >= edges[b]) & (p < edges[b + 1])
        else:
            m = (p >= edges[b]) & (p <= edges[b + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece)
