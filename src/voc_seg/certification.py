"""Cluster-valid pooled-risk LTT betting and Algorithm 1 online cascade pipeline.

Implements:
  - Proposition 4: Fit-locked Tile/Patient Clopper-Pearson LTT (fixed-sequence &
    Compact Holm).
  - Proposition 5: Linearized pooled-risk Waudby-Smith-Ramdas (WSR) 2-point
    mixture betting LTT (order-invariant, zero per-dataset tuning) for both binary
    quality contracts and continuous bounded losses l in [0, 1].
  - Algorithm 1: End-to-end online inference including metadata-missing abstention
    state `perp_meta`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from rs_risk_agent.convex_dual_policy import clopper_pearson_ucb
from voc_seg.routing import cd_cav_expected_hinge

META_MISSING_ABSTENTION = "⊥_meta"

__all__ = [
    "META_MISSING_ABSTENTION",
    "TileLTTResult",
    "BlockBettingResult",
    "VocCascadeDecision",
    "tile_ltt",
    "block_betting_ltt",
    "continuous_loss_block_betting_ltt",
    "VocCascadePipeline",
]


@dataclass(frozen=True)
class TileLTTResult:
    tau_hat: float
    method: str
    tested_grid: np.ndarray


@dataclass(frozen=True)
class BlockBettingResult:
    tau_hat: float
    e_pool_at_tau: float
    m_max: int
    n_clusters: int


@dataclass(frozen=True)
class VocCascadeDecision:
    status: str  # "deliver", "abstain", or META_MISSING_ABSTENTION
    action_idx: Optional[int]
    terminal_score: Optional[float]


def tile_ltt(
    scores_cal: np.ndarray,
    labels_cal: np.ndarray,
    alpha: float = 0.10,
    delta: float = 0.10,
    candidate_grid: Optional[Sequence[float]] = None,
    compact_holm: bool = False,
) -> TileLTTResult:
    """Proposition 4: Fit-locked Clopper-Pearson Fixed-Sequence or Compact Holm LTT."""
    scores = np.asarray(scores_cal, dtype=np.float64)
    labels = np.asarray(labels_cal, dtype=np.float64)
    if candidate_grid is None:
        m = 12 if compact_holm else 25
        # Respect Proposition 4 starting-index support (avoid empty top quantiles)
        hi_q = float(np.quantile(scores, 0.90)) if len(scores) >= 20 else float(np.max(scores))
        lo_q = min(0.50, hi_q)
        grid = np.unique(np.linspace(lo_q, hi_q, m))
    else:
        grid = np.sort(np.unique(np.asarray(candidate_grid, dtype=np.float64)))
    # Test from strictest (largest tau) downward
    grid_desc = grid[::-1]

    if not compact_holm:
        tau_hat = float("inf")
        for tau in grid_desc:
            acc = scores >= tau
            n_acc = int(np.sum(acc))
            if n_acc == 0:
                break
            n_err = int(np.sum(1.0 - labels[acc]))
            if clopper_pearson_ucb(n_err, n_acc, delta) <= alpha:
                tau_hat = float(tau)
            else:
                break
        return TileLTTResult(tau_hat=tau_hat, method="fixed_sequence", tested_grid=grid_desc)

    # Compact Holm step-down across M <= 12 fit-locked candidates
    from scipy.stats import binomtest

    m_grid = len(grid_desc)
    pvals = np.ones(m_grid, dtype=np.float64)
    for idx, tau in enumerate(grid_desc):
        acc = scores >= tau
        n_acc = int(np.sum(acc))
        if n_acc == 0:
            pvals[idx] = 1.0
        else:
            n_err = int(np.sum(1.0 - labels[acc]))
            pvals[idx] = float(binomtest(n_err, n_acc, p=alpha, alternative="less").pvalue)

    order = np.argsort(pvals)
    rejected = np.zeros(m_grid, dtype=bool)
    for rank, idx in enumerate(order):
        if pvals[idx] <= delta / float(m_grid - rank):
            rejected[idx] = True
        else:
            break
    if not np.any(rejected):
        return TileLTTResult(tau_hat=float("inf"), method="compact_holm", tested_grid=grid_desc)
    tau_hat = float(np.min(grid_desc[rejected]))
    return TileLTTResult(tau_hat=tau_hat, method="compact_holm", tested_grid=grid_desc)


def _pooled_betting_evalue(
    scores: np.ndarray,
    losses: np.ndarray,
    cluster_indices: Sequence[np.ndarray],
    m_max: int,
    tau: float,
    alpha: float,
    weights: Tuple[float, float] = (0.25, 0.75),
    fracs: Tuple[float, float] = (0.85, 0.995),
) -> float:
    """Eq. (17)-(18): Locked order-invariant 2-point WSR mixture betting e-value."""
    if m_max <= 0:
        return 0.0
    u_vals = np.empty(len(cluster_indices), dtype=np.float64)
    for b, idx in enumerate(cluster_indices):
        acc = scores[idx] >= tau
        n_b = float(np.sum(acc))
        e_b = float(np.sum(losses[idx][acc]))
        w_b = e_b - alpha * n_b
        u_vals[b] = np.clip((w_b + alpha * m_max) / float(m_max), 0.0, 1.0)

    e_mix = 0.0
    for w_l, f_l in zip(weights, fracs):
        lam = f_l / max(1.0 - alpha, 1e-6)
        factors = 1.0 + lam * (alpha - u_vals)
        if np.any(factors <= 0.0):
            continue
        log_prod = float(np.sum(np.log(factors)))
        e_mix += w_l * float(np.exp(min(log_prod, 700.0)))
    return e_mix


def continuous_loss_block_betting_ltt(
    scores_cal: np.ndarray,
    losses_cal: np.ndarray,
    cluster_ids_cal: np.ndarray,
    alpha: float = 0.10,
    delta: float = 0.05,
    candidate_grid: Optional[Sequence[float]] = None,
    m_max: Optional[int] = None,
) -> BlockBettingResult:
    """Proposition 5 generalized to bounded continuous losses l_i in [0, 1].

    Certifies E[l_pi | Acc] <= alpha via linearized cluster excess loss
    W_b(tau) = sum_{i in G_b} 1[s_i >= tau] (l_i - alpha) and order-invariant
    2-point WSR mixture betting.
    """
    scores = np.asarray(scores_cal, dtype=np.float64)
    losses = np.clip(np.asarray(losses_cal, dtype=np.float64), 0.0, 1.0)
    cids = np.asarray(cluster_ids_cal)
    uniq = np.unique(cids)
    cluster_indices = [np.where(cids == c)[0] for c in uniq]
    m_cap = int(m_max) if m_max is not None else max(len(idx) for idx in cluster_indices)

    if candidate_grid is None:
        hi_q = float(np.quantile(scores, 0.90)) if len(scores) >= 20 else float(np.max(scores))
        lo_q = min(0.50, hi_q)
        grid = np.unique(np.linspace(lo_q, hi_q, 25))
    else:
        grid = np.sort(np.unique(np.asarray(candidate_grid, dtype=np.float64)))
    grid_desc = grid[::-1]

    thresh = 1.0 / float(delta)
    tau_hat = float("inf")
    e_best = 0.0
    for tau in grid_desc:
        e_val = _pooled_betting_evalue(scores, losses, cluster_indices, m_cap, float(tau), alpha)
        if e_val >= thresh:
            tau_hat = float(tau)
            e_best = e_val
        else:
            break

    return BlockBettingResult(
        tau_hat=tau_hat,
        e_pool_at_tau=e_best,
        m_max=m_cap,
        n_clusters=len(cluster_indices),
    )


def block_betting_ltt(
    scores_cal: np.ndarray,
    labels_cal: np.ndarray,
    cluster_ids_cal: np.ndarray,
    alpha: float = 0.10,
    delta: float = 0.05,
    candidate_grid: Optional[Sequence[float]] = None,
    m_max: Optional[int] = None,
) -> BlockBettingResult:
    """Proposition 5: Cluster-Valid Pooled-Risk Block Betting LTT for binary contracts."""
    losses = 1.0 - np.asarray(labels_cal, dtype=np.float64)
    return continuous_loss_block_betting_ltt(
        scores_cal=scores_cal,
        losses_cal=losses,
        cluster_ids_cal=cluster_ids_cal,
        alpha=alpha,
        delta=delta,
        candidate_grid=candidate_grid,
        m_max=m_max,
    )


class VocCascadePipeline:
    """Online inference engine implementing Algorithm 1 (Section V-B)."""

    def __init__(
        self,
        tau_route: float,
        shadow_price: float,
        tau_ltt: float,
        action_costs: Sequence[float],
    ) -> None:
        self.tau_route = float(tau_route)
        self.shadow_price = float(shadow_price)
        self.tau_ltt = float(tau_ltt)
        self.action_costs = np.asarray(action_costs, dtype=np.float64)

    def step(
        self,
        query: str,
        has_metric_spacing: bool,
        p0: float,
        mu_actions: Sequence[float],
        sigma_actions: Sequence[float],
        post_action_scorer: Optional[Callable[[int], float]] = None,
    ) -> VocCascadeDecision:
        """Execute Algorithm 1 on a single scene.

        Lines 1-3: If physical units are required for T-area/joint without valid
        metric spacing metadata, halts with metadata-missing abstention `perp_meta`.
        """
        if query in ("T-area", "joint") and not has_metric_spacing:
            return VocCascadeDecision(status=META_MISSING_ABSTENTION, action_idx=None, terminal_score=None)

        mu_arr = np.asarray(mu_actions, dtype=np.float64)[None, :]
        sig_arr = np.asarray(sigma_actions, dtype=np.float64)[None, :]
        gains = cd_cav_expected_hinge(np.array([p0]), mu_arr, sig_arr, self.tau_route)[0]
        gains[0] = 0.0
        a_star = int(np.argmax(gains - self.shadow_price * self.action_costs))

        if a_star == 0 or post_action_scorer is None:
            s_deliv = float(p0) if a_star == 0 else float(mu_arr[0, a_star])
        else:
            s_deliv = float(post_action_scorer(a_star))

        status = "deliver" if s_deliv >= self.tau_ltt else "abstain"
        return VocCascadeDecision(status=status, action_idx=a_star, terminal_score=s_deliv)
