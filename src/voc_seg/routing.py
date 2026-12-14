"""Convex-dual expected-hinge routing (CD-CAV), FP-LTT, and multi-action bisection.

Implements:
  - Theorem 1 & Eq. (12): Closed-form Gaussian call-option expected-hinge gain
    Delta V_a^hinge(mu_a, sigma_a; tau_r) = (mu_a - tau_r) Phi(z_a) + sigma_a phi(z_a)
                                            - (p_0 - tau_r)_+.
  - Section V-A: Zero-parameter Self-Consistent Fixed-Point LTT (FP-LTT) dual
    routing threshold estimator computed strictly on D_fit OOF predictions.
  - Algorithm 1 (|A| > 2): Zero-peeking D_fit shadow-price bisection for
    expected latency budget B.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

from rs_risk_agent.convex_dual_policy import (
    certifiable_hinge,
    expected_hinge_gaussian,
)

__all__ = [
    "cd_cav_expected_hinge",
    "fit_locked_fp_ltt_threshold",
    "solve_multi_action_dual_bisection",
]


def cd_cav_expected_hinge(
    p0: np.ndarray,
    mu_a: np.ndarray,
    sigma_a: np.ndarray,
    tau_route: float,
) -> np.ndarray:
    """Closed-form Gaussian expected-hinge gain Delta V_a^hinge (Eq. (12)).

    Parameters
    ----------
    p0 : np.ndarray of shape (N,) or (N, 1)
        Stage-1 calibrated pass probability for staying with fast backbone m_0.
    mu_a : np.ndarray of shape (N,) or (N, K)
        Predicted post-action pass probability mean(s) for escalation action(s) a.
    sigma_a : np.ndarray of shape (N,) or (N, K)
        Predicted post-action uncertainty std(s) for escalation action(s) a.
    tau_route : float
        Fit-locked routing threshold tau_r (e.g., (1 - alpha)^2 or FP-LTT estimate).

    Returns
    -------
    np.ndarray
        Threshold-truncated expected-hinge gain Delta V_a^hinge.
    """
    p0_arr = np.asarray(p0, dtype=np.float64)
    mu_arr = np.asarray(mu_a, dtype=np.float64)
    sig_arr = np.maximum(np.asarray(sigma_a, dtype=np.float64), 1e-6)
    if mu_arr.ndim == 2 and p0_arr.ndim == 1:
        p0_arr = p0_arr[:, None]
    stay_val = certifiable_hinge(p0_arr, tau_route)
    esc_val = expected_hinge_gaussian(mu_arr, sig_arr, tau_route)
    return esc_val - stay_val


def fit_locked_fp_ltt_threshold(
    p0_oof: np.ndarray,
    y0_fit: np.ndarray,
    p1_oof: np.ndarray,
    y1_fit: np.ndarray,
    mu1_oof: np.ndarray,
    sigma1_oof: np.ndarray,
    cluster_ids_fit: np.ndarray,
    b_cal: int,
    q_esc: float,
    alpha: float = 0.10,
    delta: float = 0.05,
    n_boot: int = 200,
    n_iters: int = 2,
    seed: int = 42,
    min_self_cert_rate: float = 0.95,
) -> Tuple[float, float]:
    """Zero-parameter Self-Consistent Fixed-Point LTT (FP-LTT) threshold estimator.

    Strictly D_fit-only: iterates tau^(t+1) = median_r tau_hat_LTT^(r)(pi(tau^(t)))
    over `n_boot` B_cal-cluster bootstrap resamples of D_fit OOF predictions.
    Falls back to tau_0 = (1 - alpha)^2 if D_fit self-certification rate falls
    below `min_self_cert_rate`.

    Returns
    -------
    tau_fp : float
        Fit-locked routing threshold tau_r.
    self_cert_rate : float
        Fraction of D_fit cluster bootstrap resamples certifying non-trivial acceptance.
    """
    from voc_seg.certification import block_betting_ltt

    tau_0 = float((1.0 - alpha) ** 2)
    tau_cur = tau_0
    rng = np.random.default_rng(seed)

    uniq_clusters = np.unique(cluster_ids_fit)
    cluster_to_idx = [np.where(cluster_ids_fit == c)[0] for c in uniq_clusters]
    n_fit_clusters = len(cluster_to_idx)
    if n_fit_clusters == 0 or b_cal <= 0:
        return tau_0, 0.0

    last_cert_rate = 0.0
    for _ in range(max(1, n_iters)):
        scores = cd_cav_expected_hinge(p0_oof, mu1_oof, sigma1_oof, tau_cur)
        cutoff = float(np.quantile(scores, 1.0 - np.clip(q_esc, 0.0, 1.0)))
        escalate = scores >= cutoff
        s_deliv = np.where(escalate, p1_oof, p0_oof)
        y_deliv = np.where(escalate, y1_fit, y0_fit)

        # Fit-locked candidate grid bounded above by 0.65 quantile so initial m_0 has >= 35% support
        grid = np.unique(np.quantile(s_deliv, np.linspace(0.05, 0.65, 25)))
        taus_ok = []
        for _b in range(n_boot):
            sampled = rng.integers(0, n_fit_clusters, size=b_cal)
            s_boot, y_boot, g_boot = [], [], []
            for new_cid, old_cid in enumerate(sampled):
                idx = cluster_to_idx[old_cid]
                s_boot.append(s_deliv[idx])
                y_boot.append(y_deliv[idx])
                g_boot.append(np.full(idx.shape[0], new_cid, dtype=np.int64))
            res = block_betting_ltt(
                scores_cal=np.concatenate(s_boot),
                labels_cal=np.concatenate(y_boot),
                cluster_ids_cal=np.concatenate(g_boot),
                alpha=alpha,
                delta=delta,
                candidate_grid=grid,
            )
            if res.tau_hat <= 1.0:
                taus_ok.append(res.tau_hat)
        last_cert_rate = len(taus_ok) / float(n_boot)
        if last_cert_rate < min_self_cert_rate:
            return tau_0, last_cert_rate
        tau_cur = float(np.median(taus_ok))

    return tau_cur, last_cert_rate


def solve_multi_action_dual_bisection(
    p0_fit: np.ndarray,
    mu_actions_fit: np.ndarray,
    sigma_actions_fit: np.ndarray,
    action_costs: np.ndarray,
    tau_route: float,
    budget_esc: float,
    tol: float = 1e-5,
    max_iter: int = 50,
) -> Tuple[float, np.ndarray]:
    """Algorithm 1 multi-action (|A| > 2) zero-peeking D_fit shadow-price bisection.

    Given fixed tau_route, exploits the non-increasing monotonicity of empirical
    escalation latency E_fit[c_esc(a*(.; tau_route, lam))] in shadow price lam >= 0
    to find the smallest lam achieving expected incremental cost <= budget_esc.

    Parameters
    ----------
    p0_fit : np.ndarray of shape (N,)
        Stage-1 pass probabilities on D_fit.
    mu_actions_fit : np.ndarray of shape (N, K)
        Post-action mean probabilities for all K actions (index 0 = stay, cost 0).
    sigma_actions_fit : np.ndarray of shape (N, K)
        Post-action uncertainty stds for all K actions.
    action_costs : np.ndarray of shape (K,)
        Incremental latency costs c_esc(a) >= 0 (with action_costs[0] == 0.0).
    tau_route : float
        Fit-locked routing threshold tau_r.
    budget_esc : float
        Target mean incremental escalation latency budget (B - c_base - c_ctrl).

    Returns
    -------
    lam_star : float
        Fit-locked shadow price tilde{lambda} >= 0.
    actions_fit : np.ndarray of shape (N,)
        Selected action indices on D_fit under lam_star.
    """
    costs = np.asarray(action_costs, dtype=np.float64)
    gains = cd_cav_expected_hinge(p0_fit, mu_actions_fit, sigma_actions_fit, tau_route)
    gains[:, 0] = 0.0  # Stay has zero incremental gain and zero incremental cost

    def _select(lam: float) -> Tuple[np.ndarray, float]:
        obj = gains - lam * costs[None, :]
        act = np.argmax(obj, axis=1)
        return act, float(np.mean(costs[act]))

    act0, cost0 = _select(0.0)
    if cost0 <= budget_esc:
        return 0.0, act0

    lo, hi = 0.0, 1.0
    while _select(hi)[1] > budget_esc and hi < 1e6:
        hi *= 2.0

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if _select(mid)[1] > budget_esc:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break

    act_star, _ = _select(hi)
    return float(hi), act_star
