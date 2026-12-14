"""Fréchet-coherent 4-state risk-value controllers (Section IV-A).

Provides:
  - S4MLP: Lean moments-only residual MLP with an exact 4-state softmax simplex
    head (0.0% Fréchet violations by construction), Gaussian action-value heads
    (mu_a, sigma_a), and windowed H-Calibration training loss.
  - FourStateExtraTrees: Nonparametric 4-state ExtraTrees controller defaulting
    to unweighted `class_weight=None` on larger fits (N_fit >= 10^3) to preserve
    cross-branch posterior calibration (Theorem 1(1), Table S19-B/D).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from rs_risk_agent.tmoe_rvnet import (
    compute_frechet_violations as _compute_frechet_violations_raw,
    h_calibration_loss,
)

__all__ = [
    "S4MLP",
    "FourStateExtraTrees",
    "compute_frechet_violations",
    "h_calibration_loss",
]


def compute_frechet_violations(
    p_mask_or_matrix: np.ndarray,
    p_area: Optional[np.ndarray] = None,
    p_joint: Optional[np.ndarray] = None,
    tol: float = 1e-6,
) -> Dict[str, float]:
    """Measure upper and lower Fréchet coherence violations.

    Accepts either an (N, 3) array [p_mask, p_area, p_joint] or three 1D arrays.
    """
    if p_area is not None and p_joint is not None:
        mat = np.stack(
            [
                np.asarray(p_mask_or_matrix, dtype=np.float64),
                np.asarray(p_area, dtype=np.float64),
                np.asarray(p_joint, dtype=np.float64),
            ],
            axis=1,
        )
        return _compute_frechet_violations_raw(mat, tol=tol)
    return _compute_frechet_violations_raw(p_mask_or_matrix, tol=tol)


class S4MLP(nn.Module):
    """Lean Moments-Only Fréchet-Coherent 4-State Controller (Section IV-A).

    Maps signed-measure moments x_mom to:
      - 4-state simplex q = (q_00, q_10, q_01, q_11) in Delta^3, yielding exact
        Fréchet-coherent marginals:
            p_mask  = q_10 + q_11
            p_area  = q_01 + q_11
            p_joint = q_11
      - Optional heteroscedastic Gaussian action-value heads (mu_a, sigma_a)
        for each escalation action a in {1, ..., num_actions}.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 96,
        num_actions: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        # 3 free logits for 4-state simplex (q_00 pinned to logit 0) with affine calibration
        self.state_head = nn.Linear(hidden_dim, 3)
        self.affine_scale = nn.Parameter(torch.ones(3))
        self.affine_bias = nn.Parameter(torch.zeros(3))

        # Action-value heads: (mu_a in (0,1), sigma_a > 0) for each escalation action
        self.num_actions = int(num_actions)
        self.value_head = nn.Linear(hidden_dim, 2 * self.num_actions)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h0 = self.in_proj(x)
        h = F.gelu(h0 + self.res_block(h0))

        raw_l = self.state_head(h)
        cal_l = raw_l * self.affine_scale + self.affine_bias
        zero = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
        logits_4 = torch.cat([zero, cal_l], dim=-1)  # (00, 10, 01, 11)
        q = F.softmax(logits_4, dim=-1)

        p_mask = (q[:, 1] + q[:, 3]).clamp(1e-6, 1.0 - 1e-6)
        p_area = (q[:, 2] + q[:, 3]).clamp(1e-6, 1.0 - 1e-6)
        p_joint = q[:, 3].clamp(1e-6, 1.0 - 1e-6)

        val_raw = self.value_head(h).view(-1, self.num_actions, 2)
        mu_a = torch.sigmoid(val_raw[..., 0])
        sigma_a = F.softplus(val_raw[..., 1]) + 1e-3

        return {
            "q": q,
            "logits_4": logits_4,
            "p_mask": p_mask,
            "p_area": p_area,
            "p_joint": p_joint,
            "mu_a": mu_a,
            "sigma_a": sigma_a,
        }


class FourStateExtraTrees:
    """Nonparametric Fréchet-coherent 4-state ExtraTrees controller.

    Defaults to `class_weight=None` (unweighted) on standard/large fits
    (N_fit >= 10^3) to eliminate cross-branch probability scale distortion
    (Theorem 1(1), Supplementary Table S19-B/D), while supporting
    `class_weight="balanced_subsample"` when selected via D_fit group-CV on
    scarce imbalanced folds.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        min_samples_leaf: int = 3,
        class_weight: Optional[str] = None,
        random_state: int = 42,
    ) -> None:
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1,
        )
        self.reg_mu = ExtraTreesRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=max(min_samples_leaf + 1, 4),
            random_state=random_state,
            n_jobs=-1,
        )
        self._has_value_reg = False

    @staticmethod
    def encode_4state(y_mask: np.ndarray, y_area: np.ndarray) -> np.ndarray:
        ym = np.asarray(y_mask, dtype=np.int64)
        ya = np.asarray(y_area, dtype=np.int64)
        # 0: (0,0), 1: (1,0), 2: (0,1), 3: (1,1)
        return ym + 2 * ya

    def fit(
        self,
        x: np.ndarray,
        y_mask: np.ndarray,
        y_area: np.ndarray,
        p_action_oof: Optional[np.ndarray] = None,
    ) -> "FourStateExtraTrees":
        states = self.encode_4state(y_mask, y_area)
        self.clf.fit(x, states)
        if p_action_oof is not None:
            self.reg_mu.fit(x, np.asarray(p_action_oof, dtype=np.float64))
            self._has_value_reg = True
        return self

    def predict_marginals(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        probs_raw = self.clf.predict_proba(x)
        q = np.zeros((x.shape[0], 4), dtype=np.float64)
        for idx, cls in enumerate(self.clf.classes_):
            q[:, int(cls)] = probs_raw[:, idx]
        p_mask = np.clip(q[:, 1] + q[:, 3], 0.0, 1.0)
        p_area = np.clip(q[:, 2] + q[:, 3], 0.0, 1.0)
        p_joint = np.clip(q[:, 3], 0.0, 1.0)
        out: Dict[str, np.ndarray] = {
            "q": q,
            "p_mask": p_mask,
            "p_area": p_area,
            "p_joint": p_joint,
        }
        if self._has_value_reg:
            tree_preds = np.stack([est.predict(x) for est in self.reg_mu.estimators_], axis=0)
            out["mu_a"] = np.clip(np.mean(tree_preds, axis=0), 0.0, 1.0)
            out["sigma_a"] = np.maximum(np.std(tree_preds, axis=0), 1e-3)
        return out
