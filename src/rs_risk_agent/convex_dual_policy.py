"""Exact Convex-Dual Certifiable Decision Theory, Jensen VOI, and LTT Calibration.

Core theoretical results (IEEE TPAMI framework):

1. Constrained Risk-Coverage-Budget (CRCB) Problem:
       max_pi  E[ 1[Acc(pi)] * Y_pi ]
       s.t.    E[ 1[Acc(pi)] * ((1 - alpha)(1 - Y_pi) - alpha * Y_pi) ] <= 0
               E[ C(pi) ] <= B.

2. Theorem 1 (Exact Bayes-Optimal Hinge Value & Suboptimality of Accuracy-Gain Cascades):
   Introducing Lagrangian dual multipliers (mu >= 0, lambda >= 0), the optimal terminal
   acceptance rule at any state s_t with calibrated task-pass posterior p_t(s_t) is:
       Accept iff  p_t(s_t) >= tau*(mu) := mu * (1 - alpha) / (1 + mu),
   yielding optimal terminal state value:
       V*(s_t; mu) = (1 + mu) * [p_t(s_t) - tau*(mu)]_+.
   Consequently, the exact Bayes-optimal action from state s_0 across a heterogeneous
   multi-action pool A = {accept, defer, verify_j, route(m_k)} maximizes:
       Delta_V*(s_0, a; mu) - lambda_tilde * c(a),
   where
       Delta_V*(s_0, a; mu) = E[ (p_1(s_1) - tau*(mu))_+ | s_0, a ] - (p_0(s_0) - tau*(mu))_+.
   Standard accuracy-gain cascades (FrugalML, Jitkrittum et al. 2023) correspond to
   tau* = 0 (linear expectation E[p_1 - p_0]) and therefore waste budget on high-gain
   samples whose post-escalation posterior still falls below tau*(mu).

3. Theorem 2 (Jensen-Gap Pure Information Value & Exact Orthogonal VOI Decomposition):
   For any pure-information verification action v (mask unchanged, so E[p_post | s_0] = p_0),
   convexity of h(p) = (p - tau*)_+ implies:
       VOI_pure(s_0, v; tau*) = E[ (p_post - tau*)_+ | s_0, v ] - (p_0 - tau*)_+ >= 0,
   with strict positivity iff posterior dispersion crosses tau*. Under Gaussian posterior
   approximation p_post | s_0 ~ N(mu_1, sigma_1^2), the expected hinge has the exact
   closed-form Expected-Improvement / Black-Scholes call-option identity:
       E[(P - tau*)_+] = (mu_1 - tau*) * Phi(z) + sigma_1 * phi(z),  z = (mu_1 - tau*) / sigma_1.
   When verification also refines the mask (e.g., TTA ensemble), total VOI splits
   orthogonally into Pure Epistemic Value (Jensen Gap) + Product Refinement Value.

4. Theorem 3 (Learn-Then-Test Fixed-Sequence Joint Risk Control):
   Testing candidate acceptance thresholds in strictly decreasing (conservative -> permissive)
   order via finite-sample Clopper-Pearson upper bounds controls Family-Wise Error Rate
   (FWER <= delta) without Bonferroni degradation along the monotonic sequence, and with
   explicit Bonferroni correction across K_seq parallel policy branches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf
from scipy.stats import beta as scipy_beta
from scipy.stats import binom as scipy_binom


_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def normal_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z * _INV_SQRT_2))


def normal_pdf(z: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * z * z)


def certifiable_hinge(p: np.ndarray, tau_star: float) -> np.ndarray:
    """Exact asymptotic certifiable terminal utility (p - tau*)_+."""
    return np.maximum(0.0, np.asarray(p, dtype=np.float64) - float(tau_star))


def certifiable_payoff(
    p: np.ndarray,
    tau_accept: float,
    tau_dual: Optional[float] = None,
) -> np.ndarray:
    """Exact finite-sample certifiable payoff 1[p >= tau_accept] * (p - tau_dual).

    When `tau_dual` is None or equals `tau_accept`, this reduces identically to
    `certifiable_hinge(p, tau_accept) = (p - tau_accept)_+`. Under finite-sample
    calibration (e.g. LTT/Clopper-Pearson), `tau_accept > tau_dual = mu*(1-alpha)/(1+mu)`
    creates a positive jump `(tau_accept - tau_dual)` at the certification boundary so
    deferred recoverable samples properly outrank already-accepted samples.
    """
    p_a = np.asarray(p, dtype=np.float64)
    td = float(tau_accept) if tau_dual is None else float(tau_dual)
    return np.where(p_a >= float(tau_accept), p_a - td, 0.0)


def expected_hinge_gaussian(
    mu: np.ndarray,
    sigma: np.ndarray,
    tau_star: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact closed-form E[(P - tau*)_+] for P ~ Normal(mu, sigma^2)."""
    return expected_payoff_gaussian(mu, sigma, tau_accept=tau_star, tau_dual=tau_star, eps=eps)


def expected_payoff_gaussian(
    mu: np.ndarray,
    sigma: np.ndarray,
    tau_accept: float,
    tau_dual: Optional[float] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact closed-form gap-option expectation E[1[P >= tau_acc] * (P - tau_dual)].

    For P ~ Normal(mu, sigma^2):
        E[1[P >= tau_acc] * (P - tau_dual)]
            = (mu - tau_dual) * Phi((mu - tau_acc) / sigma)
              + sigma * phi((mu - tau_acc) / sigma).
    Reduces identically to the call-option expected hinge when tau_acc == tau_dual.
    """
    mu_a = np.asarray(mu, dtype=np.float64)
    sig_a = np.maximum(np.asarray(sigma, dtype=np.float64), 0.0)
    ta = float(tau_accept)
    td = ta if tau_dual is None else float(tau_dual)
    det = np.where(mu_a >= ta, mu_a - td, 0.0)
    mask = sig_a > eps
    out = det.copy()
    if np.any(mask):
        z = (mu_a[mask] - ta) / sig_a[mask]
        out[mask] = (mu_a[mask] - td) * normal_cdf(z) + sig_a[mask] * normal_pdf(z)
    return out


def exact_voi_orthogonal_decomposition(
    p0: np.ndarray,
    p_post_info_samples: np.ndarray,
    p_post_ens_samples: np.ndarray,
    tau_star: float,
) -> Dict[str, np.ndarray]:
    """Compute exact per-sample or empirical orthogonal VOI decomposition (Theorem 2).

    Args:
        p0: Stage-1 posterior before verification, shape (N,).
        p_post_info_samples: Posterior on ORIGINAL mask after observing verification
            signals, shape (N,) or (N, M).
        p_post_ens_samples: Posterior on REFINED/ENSEMBLE mask after verification,
            shape (N,) or (N, M).
        tau_star: Certification threshold tau*(mu).

    Returns:
        Dict with `v0`, `v_info`, `v_ens`, `voi_pure_info` (Jensen gap),
        `voi_refinement` (mask shift), and `voi_total` = `voi_pure_info + voi_refinement`.
    """
    v0 = certifiable_hinge(p0, tau_star)
    h_info = certifiable_hinge(p_post_info_samples, tau_star)
    h_ens = certifiable_hinge(p_post_ens_samples, tau_star)
    if h_info.ndim > 1:
        v_info = np.mean(h_info, axis=-1)
        v_ens = np.mean(h_ens, axis=-1)
    else:
        v_info = h_info
        v_ens = h_ens
    voi_pure = v_info - v0
    voi_refine = v_ens - v_info
    voi_total = v_ens - v0
    return {
        "v0": v0,
        "v_info": v_info,
        "v_ens": v_ens,
        "voi_pure_info": voi_pure,
        "voi_refinement": voi_refine,
        "voi_total": voi_total,
    }


@lru_cache(maxsize=131072)
def _clopper_pearson_ucb_cached(k_errors: int, n_accepted: int, delta_key: int) -> float:
    return float(scipy_beta.ppf(1.0 - (delta_key * 1e-6), k_errors + 1, n_accepted - k_errors))


def clopper_pearson_ucb(k_errors: int, n_accepted: int, delta: float) -> float:
    """Exact one-sided (1 - delta) Clopper-Pearson upper confidence bound on error rate."""
    if n_accepted <= 0:
        return 1.0
    if k_errors >= n_accepted:
        return 1.0
    return _clopper_pearson_ucb_cached(int(k_errors), int(n_accepted), int(round(float(delta) * 1e6)))


def clopper_pearson_min_n(alpha: float, delta: float) -> int:
    """Label-free minimum sample size n_min where CP_UCB(0, n, delta) <= alpha is mathematically feasible.

    For any n < n_min, CP_UCB(0, n, delta) = 1 - delta^(1/n) > alpha deterministically for ALL
    possible label realizations. Conditioning on unlabeled covariates/scores to skip thresholds
    with n_acc < n_min introduces ZERO label peeking and preserves exact FWER <= delta.
    """
    if alpha <= 0.0 or alpha >= 1.0 or delta <= 0.0 or delta >= 1.0:
        return 1
    return max(1, int(math.ceil(math.log(float(delta)) / math.log(1.0 - float(alpha)))))


def select_fit_locked_ltt_grid(
    fit_scores: np.ndarray,
    n_cal_expected: int,
    alpha: float,
    delta_eff: float,
    base_grid: Optional[Sequence[float]] = None,
    ltt_mode: str = "fixed_sequence",
    cov_buffer: float = 1.25,
) -> np.ndarray:
    """Lock candidate threshold grid & starting entry strictly on the disjoint fitting fold.

    Because the returned descending grid depends ONLY on out-of-fold fitting scores `fit_scores`
    and the pre-known calibration size `n_cal_expected` (ZERO access to calibration covariates
    or labels!), testing from index 0 with zero calibration-dependent skipping preserves exact
    unconditional FWER <= delta_eff under arbitrary non-monotonic risk R(tau).
    """
    fs = np.asarray(fit_scores, dtype=np.float64)
    n_min = clopper_pearson_min_n(alpha, delta_eff)
    n_cal = max(int(n_cal_expected), 1)
    if ltt_mode == "holm_compact":
        cov_targets = np.array([0.12, 0.18, 0.25, 0.32, 0.40, 0.48, 0.56, 0.64, 0.72, 0.80, 0.88, 0.96], dtype=np.float64)
        valid_cov = cov_targets[cov_targets * n_cal >= float(n_min)]
        if len(valid_cov) == 0:
            valid_cov = np.array([0.95], dtype=np.float64)
        if len(fs) == 0:
            return np.array([0.50], dtype=np.float64)
        cand = np.quantile(fs, 1.0 - valid_cov)
        return np.unique(np.round(cand, 6))[::-1]

    grid = np.linspace(0.99, 0.35, 65) if base_grid is None else np.sort(np.asarray(base_grid, dtype=np.float64))[::-1]
    if len(fs) == 0 or len(grid) == 0:
        return grid
    req_cov = min(0.98, (float(cov_buffer) * float(n_min)) / float(n_cal))
    cov_fit = np.array([float(np.mean(fs >= t)) for t in grid], dtype=np.float64)
    feas = np.where(cov_fit >= req_cov)[0]
    start_idx = int(feas[0]) if len(feas) > 0 else len(grid) - 1
    return grid[start_idx:]


def select_fit_locked_wb_grid(
    fit_scores: np.ndarray,
    n_cal_blocks: int,
    alpha: float,
    delta: float,
    base_grid: Optional[Sequence[float]] = None,
    ltt_mode: str = "fixed_sequence",
    min_cov_headroom: float = 2.5,
) -> np.ndarray:
    """Lock pooled W_b block-betting threshold sequence strictly on the disjoint fitting fold.

    Uses only fitting-fold score coverage c_fit(tau) and the known number of calibration blocks
    B_cal to pick a deterministic entry threshold tau^(m0) (or compact Holm grid) independent of
    all calibration orthophotos, ensuring U_1(tau), ..., U_B(tau) are strictly i.i.d. in [0, 1].
    """
    fs = np.asarray(fit_scores, dtype=np.float64)
    lams = _BLK_BET_FRACS / max(1.0 - float(alpha), 1e-9)
    ws = _BLK_BET_WEIGHTS / np.sum(_BLK_BET_WEIGHTS)
    e_thr = 1.0 / max(float(delta), 1e-12)
    req_e = max(float(min_cov_headroom), 1.0) * e_thr
    b_cal = max(int(n_cal_blocks), 1)

    def _pred_zero_err_e(cov: float) -> float:
        terms = [float(np.log(w) + b_cal * np.log(max(1.0 + lam * float(alpha) * cov, 1e-12))) for lam, w in zip(lams, ws)]
        mx = max(terms)
        return float(np.exp(mx) * sum(np.exp(t - mx) for t in terms))

    if ltt_mode == "holm_compact":
        cov_q = np.array([0.45, 0.55, 0.65, 0.75, 0.85, 0.95], dtype=np.float64)
        valid_q = [q for q in cov_q if _pred_zero_err_e(float(q)) >= e_thr]
        if not valid_q:
            valid_q = [0.90]
        if len(fs) == 0:
            return np.array([0.50], dtype=np.float64)
        cand = np.quantile(fs, 1.0 - np.asarray(valid_q, dtype=np.float64))
        return np.unique(np.round(cand, 6))[::-1]

    grid = np.linspace(0.98, 0.10, 89) if base_grid is None else np.sort(np.asarray(base_grid, dtype=np.float64))[::-1]
    if len(fs) == 0 or len(grid) == 0:
        return grid
    e_preds = np.array([_pred_zero_err_e(float(np.mean(fs >= t))) for t in grid], dtype=np.float64)
    feas = np.where(e_preds >= req_e)[0]
    if len(feas) == 0:
        feas = np.where(e_preds >= e_thr)[0]
    start_idx = int(feas[0]) if len(feas) > 0 else len(grid) - 1
    return grid[start_idx:]


def exact_binomial_pvalue(k_errors: int, n_accepted: int, alpha: float) -> float:
    """Exact one-sided Binomial p-value for H_0: R > alpha (super-uniform under H_0)."""
    if n_accepted <= 0:
        return 1.0
    return float(scipy_binom.cdf(int(k_errors), int(n_accepted), float(alpha)))


def weighted_risk_ucb(
    errors: np.ndarray,
    weights: np.ndarray,
    delta: float = 0.20,
    gamma_shift: float = 1.0,
) -> float:
    """Effective-sample-size + bounded-sensitivity weighted risk upper bound.

    For covariate-shift weights w_i >= 0 (Kish effective sample size n_eff = (sum w)^2 / sum w^2)
    and optional Rosenbaum/sensitivity odds-ratio factor gamma_shift >= 1:
        p_hat_w = sum(w_i * e_i) / sum(w_i),
        worst-case odds shift: p_shift = (gamma * p_hat_w) / (1 - p_hat_w + gamma * p_hat_w).
    Then applies the finite-sample Beta/Clopper-Pearson upper bound at n_eff.
    """
    e = np.asarray(errors, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or e.size == 0:
        return 1.0
    w_sq_sum = float(np.sum(w * w))
    n_eff = max(1.0, (w_sum * w_sum) / max(w_sq_sum, 1e-12))
    p_w = float(np.sum(w * e) / w_sum)
    if gamma_shift > 1.0 and 0.0 < p_w < 1.0:
        p_w = float((gamma_shift * p_w) / (1.0 - p_w + gamma_shift * p_w))
    k_eff = min(n_eff, p_w * n_eff)
    if k_eff >= n_eff - 1e-9:
        return 1.0
    # Continuous Beta upper bound matching Clopper-Pearson at integer (k, n)
    return float(scipy_beta.ppf(1.0 - float(delta), k_eff + 1.0, max(n_eff - k_eff, 1e-6)))


def ltt_fixed_sequence_threshold(
    scores: np.ndarray,
    y_pass: np.ndarray,
    alpha: float,
    delta: float = 0.20,
    candidate_taus: Optional[Sequence[float]] = None,
    min_accepted: int = 1,
    weights: Optional[np.ndarray] = None,
    gamma_shift: float = 1.0,
    fit_scores: Optional[np.ndarray] = None,
    strict_no_cal_skip: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """Learn-Then-Test (Angelopoulos et al. 2025) fixed-sequence testing for 1D acceptance threshold.

    When `fit_scores` is provided (or `strict_no_cal_skip=True` with a pre-specified
    `candidate_taus`), the descending test sequence and starting threshold are locked strictly
    independent of calibration data, and testing halts immediately at the very first failure
    with ZERO calibration-dependent skipping. This yields exact unconditional FWER <= delta
    under arbitrary non-monotonic risk by conditioning solely on the accepted count N(tau^(m*)).
    """
    sc = np.asarray(scores, dtype=np.float64)
    yp = np.asarray(y_pass, dtype=np.int64)
    no_skip = bool(strict_no_cal_skip)
    if fit_scores is not None and weights is None and gamma_shift <= 1.0:
        grid = select_fit_locked_ltt_grid(
            fit_scores=fit_scores,
            n_cal_expected=len(sc),
            alpha=alpha,
            delta_eff=delta,
            base_grid=candidate_taus,
            ltt_mode="fixed_sequence",
        )
        no_skip = True
    elif candidate_taus is None:
        grid = np.linspace(0.99, 0.30, 70)
    else:
        grid = np.sort(np.asarray(candidate_taus, dtype=np.float64))[::-1]

    best_tau = 1.01
    best_cov = 0.0
    best_ucb = 1.0
    best_n_acc = 0
    ltt_valid_found = False

    req_n = max(int(min_accepted), clopper_pearson_min_n(alpha, delta)) if (weights is None and gamma_shift <= 1.0) else int(min_accepted)

    for tau in grid:
        acc = sc >= tau
        n_acc = int(np.sum(acc))
        if (not no_skip) and n_acc < req_n:
            continue
        if n_acc <= 0:
            break
        errs = (1 - yp[acc]).astype(np.float64)
        if weights is None and gamma_shift <= 1.0:
            ucb = clopper_pearson_ucb(int(np.sum(errs)), n_acc, delta)
        else:
            w_sub = np.ones(n_acc, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)[acc]
            ucb = weighted_risk_ucb(errs, w_sub, delta=delta, gamma_shift=gamma_shift)

        if ucb <= alpha:
            ltt_valid_found = True
            best_tau = float(tau)
            best_cov = float(n_acc / max(len(sc), 1))
            best_ucb = float(ucb)
            best_n_acc = n_acc
        else:
            # Strict fixed-sequence stopping rule: halt at the VERY FIRST failure
            break

    return best_tau, {
        "tau": best_tau,
        "cal_n_accepted": best_n_acc,
        "cal_coverage": best_cov,
        "cal_risk_ucb": best_ucb,
        "ltt_valid_found": ltt_valid_found,
        "fit_locked": no_skip,
    }


def calibrate_joint_pipeline_ltt(
    s1_scores: np.ndarray,
    s1_pass: np.ndarray,
    action_ids: np.ndarray,
    post_scores: np.ndarray,
    post_pass: np.ndarray,
    alpha: float,
    delta: float = 0.20,
    tau_grid: Optional[Sequence[float]] = None,
    use_ltt_fwer: bool = True,
    n_branches_for_bonferroni: int = 1,
    weights: Optional[np.ndarray] = None,
    gamma_shift: float = 1.0,
    ltt_mode: str = "fixed_sequence",
    min_accepted_start: Optional[int] = None,
    fit_scores: Optional[np.ndarray] = None,
    strict_no_cal_skip: bool = False,
) -> Tuple[float, float, Dict[str, Any]]:
    """Whole-pipeline arrival-aware joint calibration over (tau_1, tau_2).

    When `fit_scores` is provided (from the disjoint fitting fold D_fit) or
    `strict_no_cal_skip=True` with a pre-specified `tau_grid`, candidate thresholds and the
    fixed-sequence starting point are locked completely independent of D_cal (ZERO calibration
    quantile or count peeking!), guaranteeing exact unconditional FWER <= delta under arbitrary
    non-monotonic selective risk R(tau).
    """
    s1 = np.asarray(s1_scores, dtype=np.float64)
    y1 = np.asarray(s1_pass, dtype=np.int64)
    act = np.asarray(action_ids, dtype=np.int64)
    s2 = np.asarray(post_scores, dtype=np.float64)
    y2 = np.asarray(post_pass, dtype=np.int64)
    n = len(s1)

    stay_mask = act == 0
    move_mask = act > 0
    y_deliv = np.where(stay_mask, y1, y2)
    s_deliv = np.where(stay_mask, s1, s2)

    # --- Compact Holm Step-Down LTT (strict FWER <= delta, immune to upper-tail early-stop traps) ---
    if use_ltt_fwer and ltt_mode == "holm_compact" and weights is None and gamma_shift <= 1.0:
        delta_eff = float(delta) / max(int(n_branches_for_bonferroni), 1)
        no_skip = bool(strict_no_cal_skip)
        if fit_scores is not None:
            cand_taus = select_fit_locked_ltt_grid(
                fit_scores=fit_scores,
                n_cal_expected=n,
                alpha=alpha,
                delta_eff=delta_eff,
                base_grid=tau_grid,
                ltt_mode="holm_compact",
            )
            no_skip = True
        elif tau_grid is None:
            cov_targets = np.array([0.12, 0.18, 0.25, 0.32, 0.40, 0.48, 0.56, 0.64, 0.72, 0.80, 0.88, 0.96], dtype=np.float64)
            cand_raw = np.quantile(s_deliv, 1.0 - cov_targets) if n > 0 else np.array([], dtype=np.float64)
            cand_taus = np.unique(np.round(cand_raw, 6))[::-1]
        else:
            cand_taus = np.sort(np.asarray(tau_grid, dtype=np.float64))[::-1]

        if no_skip:
            testable_taus = [float(t) for t in cand_taus]
        else:
            n_min_base = clopper_pearson_min_n(alpha, delta_eff)
            req_n = max(n_min_base, int(min_accepted_start)) if min_accepted_start is not None else n_min_base
            testable_taus = [float(t) for t in cand_taus if int(np.sum(s_deliv >= t)) >= req_n]
        m_test = len(testable_taus)
        if m_test == 0:
            return 1.01, 1.01, {
                "cal_accepted": 0,
                "cal_risk_ucb": 1.0,
                "cal_emp_S": 0.0,
                "delta_eff": delta_eff,
                "ltt_mode": "holm_compact",
                "m_tested": 0,
                "fit_locked": no_skip,
            }

        pvals = np.empty(m_test, dtype=np.float64)
        n_accs = np.empty(m_test, dtype=np.int64)
        k_errs = np.empty(m_test, dtype=np.int64)
        emp_s = np.empty(m_test, dtype=np.float64)
        for idx_t, t_val in enumerate(testable_taus):
            acc = s_deliv >= t_val
            na = int(np.sum(acc))
            ke = int(np.sum(1 - y_deliv[acc]))
            n_accs[idx_t] = na
            k_errs[idx_t] = ke
            emp_s[idx_t] = float(np.sum(y_deliv[acc])) / max(n, 1)
            pvals[idx_t] = exact_binomial_pvalue(ke, na, alpha)

        order = np.argsort(pvals, kind="mergesort")
        rejected_indices: List[int] = []
        for rank, idx_t in enumerate(order):
            thr_p = delta_eff / float(m_test - rank)
            if pvals[idx_t] <= thr_p:
                rejected_indices.append(int(idx_t))
            else:
                break

        if not rejected_indices:
            return 1.01, 1.01, {
                "cal_accepted": 0,
                "cal_risk_ucb": 1.0,
                "cal_emp_S": 0.0,
                "delta_eff": delta_eff,
                "ltt_mode": "holm_compact",
                "m_tested": m_test,
                "n_rejected": 0,
                "fit_locked": no_skip,
            }

        best_idx = max(rejected_indices, key=lambda i: (emp_s[i], n_accs[i]))
        best_tau = float(testable_taus[best_idx])
        best_ucb = clopper_pearson_ucb(int(k_errs[best_idx]), int(n_accs[best_idx]), delta_eff / float(m_test))
        return best_tau, best_tau, {
            "cal_accepted": int(n_accs[best_idx]),
            "cal_risk_ucb": float(best_ucb),
            "cal_emp_S": float(emp_s[best_idx]),
            "offset": 0.0,
            "delta_eff": delta_eff,
            "ltt_mode": "holm_compact",
            "m_tested": m_test,
            "n_rejected": len(rejected_indices),
            "best_pvalue": float(pvals[best_idx]),
            "fit_locked": no_skip,
        }

    # --- Fixed-Sequence LTT (strict) or Legacy Unadjusted CP Scan ---
    offsets = (0.0,) if use_ltt_fwer else (0.0, -0.06, -0.03, 0.03, 0.06)
    delta_eff = float(delta) / max(len(offsets) * max(int(n_branches_for_bonferroni), 1), 1) if use_ltt_fwer else float(delta)
    no_skip = bool(strict_no_cal_skip) and use_ltt_fwer
    if use_ltt_fwer and fit_scores is not None and weights is None and gamma_shift <= 1.0:
        grid = select_fit_locked_ltt_grid(
            fit_scores=fit_scores,
            n_cal_expected=n,
            alpha=alpha,
            delta_eff=delta_eff,
            base_grid=tau_grid,
            ltt_mode="fixed_sequence",
        )
        no_skip = True
    elif tau_grid is None:
        grid = np.linspace(0.99, 0.35, 65)
    else:
        grid = np.sort(np.asarray(tau_grid, dtype=np.float64))[::-1]

    n_min_req = clopper_pearson_min_n(alpha, delta_eff) if (use_ltt_fwer and weights is None and gamma_shift <= 1.0) else 3
    if min_accepted_start is not None and use_ltt_fwer:
        n_min_req = max(n_min_req, int(min_accepted_start))

    best_g = -1.0
    best_pair = (1.01, 1.01)
    best_meta: Dict[str, Any] = {
        "cal_accepted": 0,
        "cal_risk_ucb": 1.0,
        "cal_emp_S": 0.0,
        "delta_eff": delta_eff,
        "ltt_mode": "fixed_sequence" if use_ltt_fwer else "unadjusted_cp",
        "fit_locked": no_skip,
    }

    for off in offsets:
        for t1 in grid:
            t2 = float(np.clip(t1 + off, 0.25, 0.999))
            acc = (stay_mask & (s1 >= t1)) | (move_mask & (s2 >= t2))
            n_acc = int(np.sum(acc))
            if (not no_skip) and n_acc < n_min_req:
                continue
            if n_acc <= 0:
                if use_ltt_fwer:
                    break
                continue
            errs = (1 - y_deliv[acc]).astype(np.float64)
            if weights is None and gamma_shift <= 1.0:
                ucb = clopper_pearson_ucb(int(np.sum(errs)), n_acc, delta_eff)
            else:
                w_sub = np.ones(n_acc, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)[acc]
                ucb = weighted_risk_ucb(errs, w_sub, delta=delta_eff, gamma_shift=gamma_shift)

            if ucb <= alpha:
                g_score = float(np.sum(y_deliv[acc])) / max(n, 1)
                if g_score > best_g + 1e-12:
                    best_g = g_score
                    best_pair = (float(t1), float(t2))
                    best_meta = {
                        "cal_accepted": n_acc,
                        "cal_risk_ucb": float(ucb),
                        "cal_emp_S": g_score,
                        "offset": float(off),
                        "delta_eff": delta_eff,
                        "ltt_mode": "fixed_sequence" if use_ltt_fwer else "unadjusted_cp",
                        "fit_locked": no_skip,
                    }
            elif use_ltt_fwer:
                # Strict fixed-sequence stopping rule: halt at VERY FIRST failure
                break

    return best_pair[0], best_pair[1], best_meta


@dataclass
class PoolActionSpec:
    """Metadata for one candidate action in a K-model + verification pool."""

    action_id: int
    name: str
    kind: str  # "stay" | "verify_info" | "verify_ensemble" | "route_model"
    extra_cost_ms: float


def select_optimal_pool_actions(
    p0: np.ndarray,
    action_expected_hinge: Dict[int, np.ndarray],
    action_costs_ms: Dict[int, float],
    tau_star: float,
    cost_lambda: float,
    tau_dual: Optional[float] = None,
    skip_if_already_safe_margin: Optional[float] = None,
) -> np.ndarray:
    """Exact Bayes-optimal multi-action router across a K-model + verification pool.

    For each request i, chooses:
        a*(i) = argmax_{a in {0} U A_paid}  { E[payoff(p_a(i); tau_acc, tau_dual)]
                                              - payoff(p0(i); tau_acc, tau_dual) - cost_lambda * c(a) },
    where action 0 ("stay" = accept/defer at Stage 1) has net value 0 and extra cost 0.
    """
    p0_a = np.asarray(p0, dtype=np.float64)
    n = len(p0_a)
    v0 = certifiable_payoff(p0_a, tau_accept=tau_star, tau_dual=tau_dual)

    best_act = np.zeros(n, dtype=np.int64)
    best_net = np.zeros(n, dtype=np.float64)  # action 0 ("stay") has net gain 0.0

    for aid, exp_h in action_expected_hinge.items():
        delta_v = np.asarray(exp_h, dtype=np.float64) - v0
        net = delta_v - float(cost_lambda) * float(action_costs_ms[aid])
        if skip_if_already_safe_margin is not None:
            net = np.where(p0_a >= tau_star + float(skip_if_already_safe_margin), -1e9, net)
        better = net > best_net + 1e-12
        best_act = np.where(better, int(aid), best_act)
        best_net = np.where(better, net, best_net)

    return best_act


def calibrate_mondrian_pipeline_ltt(
    s1_scores: np.ndarray,
    s1_pass: np.ndarray,
    action_ids: np.ndarray,
    post_scores: np.ndarray,
    post_pass: np.ndarray,
    strata: np.ndarray,
    alpha: float,
    delta: float = 0.20,
    tau_grid: Optional[Sequence[float]] = None,
    use_ltt_fwer: bool = True,
    ltt_mode: str = "fixed_sequence",
) -> Tuple[Dict[int, Tuple[float, float]], Dict[str, Any]]:
    """Group-Conditional (Mondrian) LTT calibration across observable online strata (Corollary 3.1).

    Each observable stratum g in unique(strata) receives independent fixed-sequence
    LTT calibration at Bonferroni-adjusted level delta_g = delta / G so that:
        P(max_{g in 1..G} R_g(pi) > alpha) <= delta.
    No ground-truth labels or city identifiers are needed at test time—only observable
    online state attributes (e.g., predicted building coverage density tier).
    """
    st = np.asarray(strata, dtype=np.int64)
    uniq = sorted(int(g) for g in np.unique(st))
    n_groups = max(len(uniq), 1)
    delta_g = float(delta) / n_groups if use_ltt_fwer else float(delta)

    taus_by_stratum: Dict[int, Tuple[float, float]] = {}
    meta_by_stratum: Dict[str, Any] = {}
    for g in uniq:
        mask = st == g
        if int(np.sum(mask)) < 5:
            taus_by_stratum[g] = (1.01, 1.01)
            meta_by_stratum[str(g)] = {"cal_n": int(np.sum(mask)), "cal_accepted": 0, "skipped_too_small": True}
            continue
        t1, t2, m = calibrate_joint_pipeline_ltt(
            s1_scores=np.asarray(s1_scores)[mask],
            s1_pass=np.asarray(s1_pass)[mask],
            action_ids=np.asarray(action_ids)[mask],
            post_scores=np.asarray(post_scores)[mask],
            post_pass=np.asarray(post_pass)[mask],
            alpha=alpha,
            delta=delta_g,
            tau_grid=tau_grid,
            use_ltt_fwer=use_ltt_fwer,
            n_branches_for_bonferroni=1,
            ltt_mode=ltt_mode,
        )
        taus_by_stratum[g] = (float(t1), float(t2))
        m["cal_n"] = int(np.sum(mask))
        meta_by_stratum[str(g)] = m
    return taus_by_stratum, {
        "n_strata": n_groups,
        "delta_per_stratum": delta_g,
        "strata_meta": meta_by_stratum,
    }


def crc_marginal_risk_threshold(
    scores: np.ndarray,
    y_pass: np.ndarray,
    alpha: float,
    candidate_taus: Optional[Sequence[float]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Conformal Risk Control (Angelopoulos et al., ICLR 2024) on monotone marginal loss.

    Defines bounded monotone loss L_i(tau) = 1[score_i >= tau] * (1 - y_i) in [0, 1],
    which is non-increasing in tau. CRC selects the smallest (most permissive) tau with:
        (sum_i L_i(tau) + 1) / (n + 1) <= alpha.
    Crucially, CRC controls MARGINAL error E[1[Acc](1-Y)] <= alpha, NOT the non-monotone
    conditional selective error rate R = E[1[Acc](1-Y)] / E[1[Acc]] <= alpha!
    """
    sc = np.asarray(scores, dtype=np.float64)
    yp = np.asarray(y_pass, dtype=np.int64)
    n = len(sc)
    if n <= 0:
        return 1.01, {"crc_marginal_risk": 1.0, "cal_n": 0}
    grid = np.linspace(0.99, 0.05, 95) if candidate_taus is None else np.sort(np.asarray(candidate_taus, dtype=np.float64))[::-1]
    best_tau = 1.01
    best_mr = 1.0
    for tau in grid:
        acc = sc >= tau
        loss_sum = float(np.sum(acc & (yp == 0)))
        crc_val = (loss_sum + 1.0) / (n + 1.0)
        if crc_val <= alpha:
            best_tau = float(tau)
            best_mr = crc_val
    return best_tau, {"tau": best_tau, "crc_marginal_bound": best_mr, "cal_n": n}


def fit_temperature_scaling(
    probs: np.ndarray,
    y_true: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Fit 1D post-hoc temperature scaling T > 0 on binary probability logits via NLL minimization."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=np.float64)
    logits = np.log(p / (1.0 - p))
    best_t = 1.0
    best_nll = float("inf")
    for t in np.geomspace(0.15, 6.0, 80):
        z = np.clip(logits / t, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-z))
        nll = -float(np.mean(y * np.log(np.clip(q, eps, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - q, eps, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def apply_temperature_scaling(probs: np.ndarray, temperature: float, eps: float = 1e-6) -> np.ndarray:
    """Apply fitted scalar temperature T > 0 to binary probability estimates."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p))
    z = np.clip(logits / max(float(temperature), 1e-4), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def l2d_three_action_scores(
    p0: np.ndarray,
    p1: np.ndarray,
    alpha: float,
    cost_penalty: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mozannar & Sontag (ICML 2020) / Cao et al. cost-sensitive Learning-to-Defer (L2D) decision rule.

    Given calibrated class/expert pass probabilities (p0, p1), the Bayes-consistent L2D
    expected utility for each of the 3 actions {accept_m0, escalate_m1, defer_human} under
    false-delivery penalty 1/alpha and abstention utility (1 - alpha) is:
        U(accept_m0)   = p0 - (1 - alpha)
        U(escalate_m1) = p1 - (1 - alpha) - cost_penalty   (when escalating to expert m1)
        U(defer_human) = 0
    Returns (escalate_score, accept_score_m0) so L2D can be swept across escalation budgets
    and calibrated with the exact same risk layer for apples-to-apples comparison.
    """
    p0_a = np.asarray(p0, dtype=np.float64)
    p1_a = np.asarray(p1, dtype=np.float64)
    thr = 1.0 - float(alpha)
    u_stay = np.maximum(p0_a - thr, 0.0)
    u_esc = (p1_a - thr) - float(cost_penalty)
    esc_margin = u_esc - u_stay
    return esc_margin, p0_a


# =============================================================================
# Phase 2 Extensions: Empirical KKT Dual Solver & Spatial-Block LTT Calibration
# =============================================================================

def solve_empirical_kkt_tau(
    probs: np.ndarray,
    alpha: float,
    min_count: int = 20,
    eps: float = 1e-9,
) -> Dict[str, Any]:
    """Solve the implicit KKT complementary-slackness equation empirically on fitting-fold posteriors.

    Corollary 1 states that under a binding selective risk constraint R(pi*) = alpha with
    continuous terminal posterior P_t, the Bayes-optimal dual threshold tau*(mu*) satisfies:
        E[ P_t | P_t >= tau* ] = 1 - alpha   <=>   E[ 1 - P_t | P_t >= tau* ] = alpha.

    This solver computes tau_KKT strictly from out-of-fold / fitting-fold calibrated posteriors
    without assuming a parametric Beta tail density (zero calibration/test leakage).
    """
    p = np.asarray(probs, dtype=np.float64)
    p = p[np.isfinite(p)]
    n = len(p)
    anchor = (1.0 - float(alpha)) ** 2
    target = 1.0 - float(alpha)
    if n == 0:
        return {
            "tau_kkt": float(anchor),
            "tail_mean": float("nan"),
            "tail_frac": 0.0,
            "n_samples": 0,
            "status": "empty_fallback",
        }
    p_sorted = np.sort(np.clip(p, 0.0, 1.0))[::-1]  # descending: p_(1) >= ... >= p_(n)
    csum = np.cumsum(p_sorted)
    ks = np.arange(1, n + 1, dtype=np.float64)
    prefix_mean = csum / ks  # monotonically non-increasing in k

    k_min = min(max(int(min_count), 1), n)
    # Case 1: Even full acceptance satisfies risk <= alpha -> constraint slack, mu*=0, tau*=0
    if prefix_mean[-1] >= target - eps:
        return {
            "tau_kkt": 0.0,
            "tail_mean": float(prefix_mean[-1]),
            "tail_frac": 1.0,
            "n_samples": int(n),
            "status": "slack_zero",
        }
    # Case 2: Even the top k_min samples have expected accuracy < 1 - alpha -> infeasible tail
    if prefix_mean[k_min - 1] < target - eps:
        tau_hi = float(min(p_sorted[k_min - 1], target))
        return {
            "tau_kkt": tau_hi,
            "tail_mean": float(prefix_mean[k_min - 1]),
            "tail_frac": float(k_min / n),
            "n_samples": int(n),
            "status": "infeasible_tail",
        }
    # Case 3: Interior crossing: largest k >= k_min with prefix_mean[k-1] >= target
    valid_idx = np.where(prefix_mean >= target - eps)[0]
    k_idx = int(valid_idx[-1])  # 0-based index
    # Smooth linear interpolation between p_sorted[k_idx] and p_sorted[k_idx + 1]
    if k_idx + 1 < n:
        m0 = float(prefix_mean[k_idx])
        m1 = float(prefix_mean[k_idx + 1])
        denom = max(m0 - m1, 1e-12)
        frac = float(np.clip((m0 - target) / denom, 0.0, 1.0))
        tau_kkt = float((1.0 - frac) * p_sorted[k_idx] + frac * p_sorted[k_idx + 1])
    else:
        tau_kkt = float(p_sorted[k_idx])
    tau_kkt = float(np.clip(tau_kkt, 0.0, target))
    return {
        "tau_kkt": tau_kkt,
        "tail_mean": float(prefix_mean[k_idx]),
        "tail_frac": float((k_idx + 1) / n),
        "n_samples": int(n),
        "status": "interior",
    }


def estimate_spatial_icc(
    values: np.ndarray,
    group_ids: Sequence[Any],
) -> Dict[str, float]:
    """Estimate one-way random-effects intraclass correlation (ICC) and Kish design effect.

    Given binary errors (or residuals) clustered within geographic orthophotos / spatial blocks:
        ICC = max(0, (MSB - MSW) / (MSB + (m0 - 1) * MSW))
        DEFF_Kish = 1 + (m_bar - 1) * ICC
        n_eff = N / DEFF_Kish.
    """
    y = np.asarray(values, dtype=np.float64)
    g_arr = np.asarray(group_ids)
    n = len(y)
    if n < 4:
        return {"icc": 0.0, "deff": 1.0, "n_total": float(n), "n_groups": float(len(set(g_arr.tolist()))), "m_bar": float(n), "n_eff": float(n)}
    uniq, inv = np.unique(g_arr, return_inverse=True)
    B = len(uniq)
    if B < 2 or n <= B:
        return {"icc": 0.0, "deff": 1.0, "n_total": float(n), "n_groups": float(B), "m_bar": float(n / max(B, 1)), "n_eff": float(n)}
    grand_mean = float(np.mean(y))
    counts = np.bincount(inv).astype(np.float64)
    sums = np.bincount(inv, weights=y).astype(np.float64)
    means = sums / np.maximum(counts, 1.0)

    ssb = float(np.sum(counts * (means - grand_mean) ** 2))
    ssw = float(np.sum((y - means[inv]) ** 2))
    msb = ssb / float(B - 1)
    msw = ssw / float(n - B)
    # Effective group size m0 for unbalanced cluster sizes
    m0 = float((n - np.sum(counts * counts) / n) / (B - 1))
    denom = msb + max(m0 - 1.0, 0.0) * msw
    icc = float(np.clip((msb - msw) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
    m_bar = float(np.mean(counts))
    deff = float(1.0 + max(m_bar - 1.0, 0.0) * icc)
    return {
        "icc": icc,
        "deff": deff,
        "n_total": float(n),
        "n_groups": float(B),
        "m_bar": m_bar,
        "n_eff": float(n / max(deff, 1.0)),
    }


_BLK_BET_FRACS = np.array([0.85, 0.995], dtype=np.float64)
_BLK_BET_WEIGHTS = np.array([0.25, 0.75], dtype=np.float64)


def block_mixture_betting_evalue(
    block_errors: np.ndarray,
    block_counts: np.ndarray,
    alpha: float,
    bet_fracs: np.ndarray = _BLK_BET_FRACS,
    bet_weights: np.ndarray = _BLK_BET_WEIGHTS,
) -> Tuple[float, float]:
    """Exact cluster-valid Mixture Betting E-value for testing H0: R(tau | X) > alpha.

    Conditioned on unlabeled covariates X across independent geographic blocks b in B_+(tau)
    (with N_b = block_counts[b] > 0 and N_max = max_b N_b), define the [0,1]-valued block variable:
        X_tilde_b = (E_b - alpha * N_b) / N_max + alpha in [0, 1].
    Under H0: (1/|B_+|) sum_b E[X_tilde_b | X] > alpha, independence across blocks + AM-GM gives
        E[ prod_{b in B_+} (1 + lam * (alpha - X_tilde_b)) | X ] <= (1 + lam * (alpha - mu_bar))^{|B_+|} <= 1
    for every fixed lam in (0, 1/(1 - alpha)). Averaging over a pre-specified prior mixture yields
    an exact valid E-value E_blk with P(E_blk >= 1/delta | X, H0) <= delta under ARBITRARY
    intra-block spatial autocorrelation (rho in [0, 1]).

    Returns:
        (e_value, max_possible_evalue_given_covariates)
    """
    n_b = np.asarray(block_counts, dtype=np.float64)
    e_b = np.asarray(block_errors, dtype=np.float64)
    active = n_b > 0
    if not np.any(active):
        return 0.0, 0.0
    n_act = n_b[active]
    e_act = e_b[active]
    n_max = float(np.max(n_act))
    if n_max <= 0.0:
        return 0.0, 0.0

    # alpha - X_tilde_b = (alpha * N_b - E_b) / N_max
    margin = (float(alpha) * n_act - e_act) / n_max
    # Best-case covariate-only margin (E_b = 0 for all active blocks)
    margin_best = (float(alpha) * n_act) / n_max

    lams = np.asarray(bet_fracs, dtype=np.float64) / max(1.0 - float(alpha), 1e-9)
    ws = np.asarray(bet_weights, dtype=np.float64)
    ws = ws / np.sum(ws)

    def _eval_mixture(m_vec: np.ndarray) -> float:
        log_terms = []
        for lam, w in zip(lams, ws):
            factors = 1.0 + lam * m_vec
            if np.any(factors <= 0.0):
                log_terms.append(-np.inf)
            else:
                log_terms.append(float(np.log(w) + np.sum(np.log(factors))))
        arr = np.asarray(log_terms, dtype=np.float64)
        mx = float(np.max(arr))
        if not np.isfinite(mx):
            return 0.0
        return float(np.exp(mx) * np.sum(np.exp(arr - mx)))

    return _eval_mixture(margin), _eval_mixture(margin_best)


def calibrate_block_betting_ltt(
    scores: np.ndarray,
    y_pass: np.ndarray,
    group_ids: Sequence[Any],
    alpha: float,
    delta: float,
    candidate_taus: Optional[Sequence[float]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Strict covariate-anchored fixed-sequence LTT using exact Cluster-Level Mixture Betting E-values.

    Provably controls FWER <= delta under arbitrary intra-block spatial autocorrelation across
    geographic orthophotos / scanline blocks without any i.i.d.-tile assumption.
    """
    sc = np.asarray(scores, dtype=np.float64)
    yp = np.asarray(y_pass, dtype=np.int64)
    g_arr = np.asarray(group_ids)
    uniq_g, inv_g = np.unique(g_arr, return_inverse=True)
    n_blocks = len(uniq_g)
    if len(sc) == 0 or n_blocks == 0:
        return 1.01, {"tau": 1.01, "cal_accepted": 0, "n_blocks": 0, "e_value": 0.0, "ltt_mode": "block_betting"}

    grid = np.linspace(0.99, 0.05, 95) if candidate_taus is None else np.sort(np.asarray(candidate_taus, dtype=np.float64))[::-1]
    e_thresh = 1.0 / max(float(delta), 1e-12)

    best_tau = 1.01
    best_info: Dict[str, Any] = {
        "tau": 1.01,
        "cal_accepted": 0,
        "cal_active_blocks": 0,
        "n_blocks": int(n_blocks),
        "cal_emp_risk": None,
        "e_value": 0.0,
        "e_threshold": float(e_thresh),
        "ltt_mode": "block_betting",
    }

    for tau in grid:
        acc = sc >= float(tau)
        n_b = np.bincount(inv_g, weights=acc.astype(np.float64), minlength=n_blocks)
        e_b = np.bincount(inv_g, weights=(acc & (yp == 0)).astype(np.float64), minlength=n_blocks)
        e_val, e_max_cov = block_mixture_betting_evalue(e_b, n_b, alpha=alpha)
        # Covariate-only testability filter (zero labels used!): skip if impossible to pass even at 0 errors
        if e_max_cov < e_thresh - 1e-12:
            continue
        if e_val >= e_thresh:
            n_acc = int(np.sum(acc))
            k_err = int(np.sum(acc & (yp == 0)))
            best_tau = float(tau)
            best_info = {
                "tau": best_tau,
                "cal_accepted": n_acc,
                "cal_active_blocks": int(np.sum(n_b > 0)),
                "n_blocks": int(n_blocks),
                "cal_emp_risk": float(k_err / max(n_acc, 1)),
                "e_value": float(e_val),
                "e_threshold": float(e_thresh),
                "ltt_mode": "block_betting",
            }
        else:
            # Strict fixed-sequence FWER halt on very first testable failure
            break
    return best_tau, best_info


def calibrate_orthophoto_mean_betting_ltt(
    scores: np.ndarray,
    y_pass: np.ndarray,
    group_ids: Sequence[Any],
    alpha: float,
    delta: float,
    candidate_taus: Optional[Sequence[float]] = None,
    min_tiles_per_block: int = 1,
) -> Tuple[float, Dict[str, Any]]:
    """Exact cluster-valid fixed-sequence LTT for Orthophoto-Mean Selective Risk.

    Targets the equal-orthophoto-weighted selective risk:
        R_ortho(tau | X) := (1 / |B_+(tau)|) * sum_{b in B_+(tau)} E[ E_b(tau) / N_b(tau) | X ],
    where B_+(tau) = {b : N_b(tau) >= min_tiles_per_block} is strictly covariate-determined.
    Because each active geographic block yields a [0, 1]-valued rate r_b = E_b / N_b WITHOUT
    1/N_max dilution, the AM-GM Mixture Betting E-value
        E_ortho(tau) = sum_l w_l * prod_{b in B_+} (1 + lam_l * (alpha - r_b))
    achieves exact finite-sample FWER <= delta under ARBITRARY intra-block spatial correlation
    while maintaining near-optimal block sample complexity (B_+ >= 20 at alpha=0.10, delta=0.20).
    """
    sc = np.asarray(scores, dtype=np.float64)
    yp = np.asarray(y_pass, dtype=np.int64)
    g_arr = np.asarray(group_ids)
    uniq_g, inv_g = np.unique(g_arr, return_inverse=True)
    n_blocks = len(uniq_g)
    if len(sc) == 0 or n_blocks == 0:
        return 1.01, {"tau": 1.01, "cal_accepted": 0, "n_blocks": 0, "e_value": 0.0, "ltt_mode": "ortho_mean_betting"}

    grid = np.linspace(0.99, 0.05, 95) if candidate_taus is None else np.sort(np.asarray(candidate_taus, dtype=np.float64))[::-1]
    e_thresh = 1.0 / max(float(delta), 1e-12)
    lams = _BLK_BET_FRACS / max(1.0 - float(alpha), 1e-9)
    ws = _BLK_BET_WEIGHTS / np.sum(_BLK_BET_WEIGHTS)

    def _eval_mix(margins: np.ndarray) -> float:
        log_terms = []
        for lam, w in zip(lams, ws):
            fac = 1.0 + lam * margins
            if np.any(fac <= 0.0):
                log_terms.append(-np.inf)
            else:
                log_terms.append(float(np.log(w) + np.sum(np.log(fac))))
        arr = np.asarray(log_terms, dtype=np.float64)
        mx = float(np.max(arr))
        if not np.isfinite(mx):
            return 0.0
        return float(np.exp(mx) * np.sum(np.exp(arr - mx)))

    best_tau = 1.01
    best_info: Dict[str, Any] = {
        "tau": 1.01,
        "cal_accepted": 0,
        "cal_active_blocks": 0,
        "n_blocks": int(n_blocks),
        "cal_ortho_risk": None,
        "e_value": 0.0,
        "e_threshold": float(e_thresh),
        "ltt_mode": "ortho_mean_betting",
    }

    for tau in grid:
        acc = sc >= float(tau)
        n_b = np.bincount(inv_g, weights=acc.astype(np.float64), minlength=n_blocks)
        active = n_b >= float(max(int(min_tiles_per_block), 1))
        b_act = int(np.sum(active))
        if b_act == 0:
            continue
        # Covariate-only testability check (zero labels used!): E_max assuming r_b = 0 for all active blocks
        e_max_cov = _eval_mix(np.full(b_act, float(alpha), dtype=np.float64))
        if e_max_cov < e_thresh - 1e-12:
            continue
        e_b = np.bincount(inv_g, weights=(acc & (yp == 0)).astype(np.float64), minlength=n_blocks)
        r_act = e_b[active] / n_b[active]
        e_val = _eval_mix(float(alpha) - r_act)
        if e_val >= e_thresh:
            best_tau = float(tau)
            best_info = {
                "tau": best_tau,
                "cal_accepted": int(np.sum(acc)),
                "cal_active_blocks": b_act,
                "n_blocks": int(n_blocks),
                "cal_ortho_risk": float(np.mean(r_act)),
                "e_value": float(e_val),
                "e_threshold": float(e_thresh),
                "ltt_mode": "ortho_mean_betting",
            }
        else:
            break
    return best_tau, best_info


def calibrate_pooled_block_betting_ltt(
    scores: np.ndarray,
    y_pass: np.ndarray,
    group_ids: Sequence[Any],
    alpha: float,
    delta: float,
    candidate_taus: Optional[Sequence[float]] = None,
    max_tiles_per_block: Optional[int] = None,
    ltt_mode: str = "fixed_sequence",
    min_cov_headroom: float = 2.5,
    fit_scores: Optional[np.ndarray] = None,
    strict_no_cal_skip: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """Exact cluster-valid LTT aligned DIRECTLY with Eq. (2) Pooled Selective Risk R_pooled(tau) <= alpha.

    For independent geographic blocks b = 1, ..., B (each with m_b <= M_max tiles), define:
        W_b(tau) := E_b(tau) - alpha * N_b(tau) in [-alpha * M_max, (1 - alpha) * M_max],
        U_b(tau) := (W_b(tau) + alpha * M_max) / M_max in [0, 1].
    When `fit_scores` is provided (from disjoint D_fit) or `strict_no_cal_skip=True` with a
    pre-specified `candidate_taus`, both candidate thresholds and starting entry are locked
    completely independent of all calibration blocks (ZERO calibration peeking!). Thus
    U_1(tau), ..., U_B(tau) are strictly i.i.d. in [0, 1] at every fixed tau, and E_pool(tau)
    is an exact unconditional E-value under arbitrary intra-block spatial autocorrelation
    rho in [0, 1] and arbitrary non-monotonic risk R_pooled(tau).
    """
    sc = np.asarray(scores, dtype=np.float64)
    yp = np.asarray(y_pass, dtype=np.int64)
    g_arr = np.asarray(group_ids)
    uniq_g, inv_g = np.unique(g_arr, return_inverse=True)
    n_blocks = len(uniq_g)
    if len(sc) == 0 or n_blocks == 0:
        return 1.01, {"tau": 1.01, "cal_accepted": 0, "n_blocks": 0, "e_value": 0.0, "ltt_mode": f"pooled_block_{ltt_mode}"}

    block_sizes = np.bincount(inv_g, minlength=n_blocks).astype(np.float64)
    m_max = float(max_tiles_per_block) if max_tiles_per_block is not None else float(np.max(block_sizes))
    m_max = max(m_max, 1.0)
    e_thresh = 1.0 / max(float(delta), 1e-12)
    lams = _BLK_BET_FRACS / max(1.0 - float(alpha), 1e-9)
    ws = _BLK_BET_WEIGHTS / np.sum(_BLK_BET_WEIGHTS)

    def _eval_mix(margins: np.ndarray) -> float:
        log_terms = []
        for lam, w in zip(lams, ws):
            fac = 1.0 + lam * margins
            if np.any(fac <= 0.0):
                log_terms.append(-np.inf)
            else:
                log_terms.append(float(np.log(w) + np.sum(np.log(fac))))
        arr = np.asarray(log_terms, dtype=np.float64)
        mx = float(np.max(arr))
        if not np.isfinite(mx):
            return 0.0
        return float(np.exp(mx) * np.sum(np.exp(arr - mx)))

    def _block_stats(tau: float) -> Tuple[float, float, int, int]:
        acc = sc >= float(tau)
        n_b = np.bincount(inv_g, weights=acc.astype(np.float64), minlength=n_blocks)
        e_b = np.bincount(inv_g, weights=(acc & (yp == 0)).astype(np.float64), minlength=n_blocks)
        margin = (float(alpha) * n_b - e_b) / m_max
        margin_best = (float(alpha) * n_b) / m_max
        return _eval_mix(margin), _eval_mix(margin_best), int(np.sum(acc)), int(np.sum(acc & (yp == 0)))

    no_skip = bool(strict_no_cal_skip)

    if ltt_mode == "holm_compact":
        if fit_scores is not None:
            grid = select_fit_locked_wb_grid(
                fit_scores=fit_scores,
                n_cal_blocks=n_blocks,
                alpha=alpha,
                delta=delta,
                base_grid=candidate_taus,
                ltt_mode="holm_compact",
                min_cov_headroom=min_cov_headroom,
            )
            no_skip = True
        elif candidate_taus is None:
            cov_q = np.array([0.45, 0.55, 0.65, 0.75, 0.85, 0.95], dtype=np.float64)
            cand_raw = np.quantile(sc, 1.0 - cov_q)
            grid = np.unique(np.round(cand_raw, 6))[::-1]
        else:
            grid = np.sort(np.asarray(candidate_taus, dtype=np.float64))[::-1]

        testable = []
        for tau in grid:
            e_val, e_max_cov, n_acc, k_err = _block_stats(float(tau))
            if no_skip or e_max_cov >= e_thresh - 1e-12:
                testable.append((float(tau), e_val, min(1.0, 1.0 / max(e_val, 1e-12)), n_acc, k_err))
        m_test = len(testable)
        if m_test == 0:
            return 1.01, {"tau": 1.01, "cal_accepted": 0, "n_blocks": int(n_blocks), "e_value": 0.0, "ltt_mode": "pooled_block_holm", "fit_locked": no_skip}
        order = np.argsort([t[2] for t in testable])
        rejected = []
        for rank, idx in enumerate(order):
            pval = testable[idx][2]
            if pval <= float(delta) / float(m_test - rank):
                rejected.append(testable[idx])
            else:
                break
        if not rejected:
            return 1.01, {"tau": 1.01, "cal_accepted": 0, "n_blocks": int(n_blocks), "e_value": 0.0, "ltt_mode": "pooled_block_holm", "fit_locked": no_skip}
        best = min(rejected, key=lambda t: t[0])
        return best[0], {
            "tau": best[0],
            "cal_accepted": best[3],
            "cal_emp_risk": float(best[4] / max(best[3], 1)),
            "n_blocks": int(n_blocks),
            "m_max": m_max,
            "e_value": best[1],
            "e_threshold": float(e_thresh),
            "m_tested": m_test,
            "ltt_mode": "pooled_block_holm",
            "fit_locked": no_skip,
        }

    # Strict fixed_sequence over pooled W_b (fit-locked when fit_scores is supplied)
    if fit_scores is not None:
        grid = select_fit_locked_wb_grid(
            fit_scores=fit_scores,
            n_cal_blocks=n_blocks,
            alpha=alpha,
            delta=delta,
            base_grid=candidate_taus,
            ltt_mode="fixed_sequence",
            min_cov_headroom=min_cov_headroom,
        )
        no_skip = True
    else:
        grid = np.linspace(0.98, 0.10, 89) if candidate_taus is None else np.sort(np.asarray(candidate_taus, dtype=np.float64))[::-1]
    start_e_req = max(float(min_cov_headroom), 1.0) * e_thresh
    best_tau = 1.01
    best_info: Dict[str, Any] = {
        "tau": 1.01,
        "cal_accepted": 0,
        "n_blocks": int(n_blocks),
        "m_max": m_max,
        "e_value": 0.0,
        "e_threshold": float(e_thresh),
        "ltt_mode": "pooled_block_fixed_sequence",
        "fit_locked": no_skip,
    }
    started = bool(no_skip)
    for tau in grid:
        e_val, e_max_cov, n_acc, k_err = _block_stats(float(tau))
        if not started:
            if e_max_cov < start_e_req:
                continue
            started = True
        if e_val >= e_thresh:
            best_tau = float(tau)
            best_info = {
                "tau": best_tau,
                "cal_accepted": n_acc,
                "cal_emp_risk": float(k_err / max(n_acc, 1)),
                "n_blocks": int(n_blocks),
                "m_max": m_max,
                "e_value": float(e_val),
                "e_threshold": float(e_thresh),
                "ltt_mode": "pooled_block_fixed_sequence",
                "fit_locked": no_skip,
            }
        else:
            break
    return best_tau, best_info


def decompose_cascade_yield(
    acc_init: np.ndarray,
    acc_casc: np.ndarray,
    esc_mask: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    extra_cost_ms: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Exact additive decomposition of cascade auto-correct yield relative to Init-Only.

    Exact algebraic identity:
        S_casc - S_init == (esc_new_correct - esc_lost_correct) + (stay_gained_thr - stay_lost_thr)
                        == delta_S_esc_net + delta_S_thr_shift.

    Also computes ground-truth (router-independent!) futile/trap escalation share and
    net new correct deliveries per escalated tile (and per 100 ms extra compute).
    """
    a0 = np.asarray(acc_init, dtype=bool)
    a1 = np.asarray(acc_casc, dtype=bool)
    e = np.asarray(esc_mask, dtype=bool)
    p0 = np.asarray(y0, dtype=np.int64) == 1
    p1 = np.asarray(y1, dtype=np.int64) == 1
    n = max(len(a0), 1)

    init_ok = a0 & p0
    casc_ok = a1 & np.where(e, p1, p0)

    stay = ~e
    stay_gained_thr = float(np.sum(stay & (~init_ok) & casc_ok) / n)
    stay_lost_thr = float(np.sum(stay & init_ok & (~casc_ok)) / n)
    delta_s_thr = stay_gained_thr - stay_lost_thr

    esc_new_correct = float(np.sum(e & (~init_ok) & casc_ok) / n)
    esc_retained_correct = float(np.sum(e & init_ok & casc_ok) / n)
    esc_lost_correct = float(np.sum(e & init_ok & (~casc_ok)) / n)
    delta_s_esc_net = esc_new_correct - esc_lost_correct

    s_init = float(np.mean(init_ok))
    s_casc = float(np.mean(casc_ok))
    esc_rate = float(np.mean(e))

    # Independent ground-truth futile/trap share among escalated tiles:
    # escalated tiles that either fail Stage-2 GT (y1 == 0) OR fail final delivery certification (~a1)
    n_esc = max(int(np.sum(e)), 1)
    gt_futile_esc_share = float(np.sum(e & (~(a1 & p1))) / n_esc)
    gt_y1_fail_esc_share = float(np.sum(e & (~p1)) / n_esc)
    redundant_esc_share = float(np.sum(e & init_ok & casc_ok) / n_esc)
    net_new_per_esc = float(delta_s_esc_net / max(esc_rate, 1e-9))

    out = {
        "S_init": s_init,
        "S_casc": s_casc,
        "delta_S_total": s_casc - s_init,
        "esc_new_correct": esc_new_correct,
        "esc_retained_correct": esc_retained_correct,
        "esc_lost_correct": esc_lost_correct,
        "delta_S_esc_net": delta_s_esc_net,
        "stay_gained_thr": stay_gained_thr,
        "stay_lost_thr": stay_lost_thr,
        "delta_S_thr_shift": delta_s_thr,
        "esc_rate": esc_rate,
        "net_new_per_esc": net_new_per_esc,
        "redundant_esc_share": redundant_esc_share,
        "gt_futile_esc_share": gt_futile_esc_share,
        "gt_y1_fail_esc_share": gt_y1_fail_esc_share,
    }
    if extra_cost_ms is not None:
        mean_extra = float(np.mean(np.asarray(extra_cost_ms, dtype=np.float64)))
        out["mean_extra_cost_ms"] = mean_extra
        out["net_new_per_100ms"] = float(delta_s_esc_net / max(mean_extra / 100.0, 1e-9))
    return out


def calibrate_kish_ess_ltt(
    scores: np.ndarray,
    y_pass: np.ndarray,
    alpha: float,
    delta: float,
    deff: float,
    candidate_taus: Optional[Sequence[float]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Kish effective-sample-size adjusted fixed-sequence Clopper-Pearson LTT.

    Scales accepted count and error count by 1 / DEFF (where DEFF >= 1 is estimated strictly on
    the fitting fold via `estimate_spatial_icc`) before applying Clopper-Pearson UCB.
    """
    sc = np.asarray(scores, dtype=np.float64)
    yp = np.asarray(y_pass, dtype=np.int64)
    d_eff = max(float(deff), 1.0)
    grid = np.linspace(0.99, 0.05, 95) if candidate_taus is None else np.sort(np.asarray(candidate_taus, dtype=np.float64))[::-1]
    min_n_eff = clopper_pearson_min_n(alpha, delta)

    best_tau = 1.01
    best_info: Dict[str, Any] = {
        "tau": 1.01,
        "cal_accepted": 0,
        "cal_n_eff": 0.0,
        "deff": d_eff,
        "cal_ucb": 1.0,
        "ltt_mode": "kish_ess_cp",
    }
    for tau in grid:
        acc = sc >= float(tau)
        n_acc = int(np.sum(acc))
        n_eff_int = int(math.floor(n_acc / d_eff))
        if n_eff_int < min_n_eff:
            continue
        k_err = int(np.sum(acc & (yp == 0)))
        # Conservative ceiling on effective error count
        k_eff_int = min(n_eff_int, int(math.ceil(k_err / d_eff)))
        ucb = clopper_pearson_ucb(k_eff_int, n_eff_int, delta)
        if ucb <= float(alpha):
            best_tau = float(tau)
            best_info = {
                "tau": best_tau,
                "cal_accepted": n_acc,
                "cal_n_eff": float(n_eff_int),
                "deff": d_eff,
                "cal_emp_risk": float(k_err / max(n_acc, 1)),
                "cal_ucb": float(ucb),
                "ltt_mode": "kish_ess_cp",
            }
        else:
            break
    return best_tau, best_info


# =============================================================================
# Phase 5 Extensions: Boundary-Band, Risk-Aware Cascade (Trust-or-Escalate),
#                     and Fitting-Fold Expected Calibrated Threshold Router
# =============================================================================

def boundary_band_scores(
    p0: np.ndarray,
    tau_route: float,
) -> np.ndarray:
    """Action-value-free Boundary-Band escalation score below tau_route.

    Ranks tiles strictly below `tau_route` highest when `p0` is closest to `tau_route`
    from below (selecting the contiguous band `[tau_route - w, tau_route)` under any
    escalation budget), while placing already-above-threshold tiles (`p0 > tau_route`)
    below all sub-threshold candidates. Isolates boundary-targeting from the Gaussian
    action-value heads `(mu_a, sigma_a)`.
    """
    p = np.asarray(p0, dtype=np.float64)
    tr = float(tau_route)
    return np.where(p <= tr, 1.0 - (tr - p), -(p - tr))


def fit_trust_or_escalate_cascade(
    p0_fit: np.ndarray,
    p1_fit: np.ndarray,
    y0_fit: np.ndarray,
    y1_fit: np.ndarray,
    alpha: float,
    delta: float = 0.20,
    esc_rate: float = 0.20,
    candidate_trust_taus: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Risk-aware cascaded selective routing tuned directly on D_fit (Jung et al., ICLR 2025 style).

    Searches Stage-1 trust thresholds `tau_trust` strictly on out-of-fold fitting posteriors:
    tiles with `p0 >= tau_trust` trust m_0, up to fraction `esc_rate` immediately below
    `tau_trust` (`p0 in [tau_low, tau_trust)`) escalate to m_1, and lower-confidence tiles
    remain unescalated (deferred). Selects `tau_trust*` maximizing finite-sample LTT-certified
    selective yield on `D_fit` under `R <= alpha`.
    """
    p0f = np.asarray(p0_fit, dtype=np.float64)
    p1f = np.asarray(p1_fit, dtype=np.float64)
    y0f = np.asarray(y0_fit, dtype=np.int64)
    y1f = np.asarray(y1_fit, dtype=np.int64)
    grid = (
        np.linspace(0.55, 0.98, 44)
        if candidate_trust_taus is None
        else np.asarray(candidate_trust_taus, dtype=np.float64)
    )
    er = float(np.clip(esc_rate, 0.0, 0.999))
    best_trust = float((1.0 - alpha) ** 2)
    best_yield = -1.0
    best_acc_tau = 1.01

    for t_tr in grid:
        rk = boundary_band_scores(p0f, float(t_tr))
        if er <= 1e-9:
            esc_f = np.zeros(len(p0f), dtype=bool)
        else:
            q_thr = float(np.quantile(rk, 1.0 - er))
            esc_f = rk >= q_thr
        s_del = np.where(esc_f, p1f, p0f)
        y_del = np.where(esc_f, y1f, y0f)
        t_acc, _ = ltt_fixed_sequence_threshold(
            s_del, y_del, alpha=alpha, delta=delta, fit_scores=s_del
        )
        acc_f = s_del >= t_acc
        yld = float(np.mean(acc_f & (y_del == 1)))
        # Tie-break toward proximity to (1 - alpha)
        score_tie = yld - 1e-4 * abs(float(t_tr) - (1.0 - float(alpha)))
        if score_tie > best_yield:
            best_yield = score_tie
            best_trust = float(t_tr)
            best_acc_tau = float(t_acc)

    return {
        "tau_trust_star": best_trust,
        "fit_certified_yield": float(max(best_yield, 0.0)),
        "fit_ltt_tau": best_acc_tau,
    }


def estimate_expected_ltt_tau_on_fit(
    fit_scores: np.ndarray,
    fit_y: np.ndarray,
    n_cal_target: int,
    alpha: float,
    delta: float = 0.20,
    fit_groups: Optional[Sequence[Any]] = None,
    mode: str = "tile",
    n_draws: int = 60,
    seed: int = 42,
) -> Dict[str, float]:
    """Estimate E[tau_hat_LTT] strictly on D_fit by resampling calibration-sized subsets.

    Provides a data-driven finite-sample routing threshold `tau_route = E_fit[tau_hat_LTT]`
    without touching calibration or test imagery. Falls back to `(1 - alpha)^2` when
    calibration budget is below the non-abstention floor.
    """
    fs = np.asarray(fit_scores, dtype=np.float64)
    fy = np.asarray(fit_y, dtype=np.int64)
    fallback = float((1.0 - float(alpha)) ** 2)
    if len(fs) == 0:
        return {"tau_expected_ltt": fallback, "active_frac": 0.0}

    rng = np.random.default_rng(seed)
    active_taus: List[float] = []

    if mode == "block_wb" and fit_groups is not None:
        fg = np.asarray(fit_groups)
        uniq_g = np.unique(fg)
        blk_idx = [np.where(fg == g)[0] for g in uniq_g]
        b_tgt = max(int(n_cal_target), 1)
        for _ in range(n_draws):
            picks = rng.integers(0, len(uniq_g), size=b_tgt)
            sc_sub = np.concatenate([fs[blk_idx[p]] for p in picks])
            yp_sub = np.concatenate([fy[blk_idx[p]] for p in picks])
            gp_sub = np.concatenate([np.full(len(blk_idx[p]), j, dtype=np.int64) for j, p in enumerate(picks)])
            t_hat, _ = calibrate_pooled_block_betting_ltt(
                sc_sub, yp_sub, gp_sub, alpha=alpha, delta=delta,
                max_tiles_per_block=81, ltt_mode="fixed_sequence", fit_scores=fs,
            )
            if t_hat <= 1.0:
                active_taus.append(float(t_hat))
    else:
        n_tgt = max(int(n_cal_target), 1)
        for _ in range(n_draws):
            idx = rng.integers(0, len(fs), size=n_tgt)
            t_hat, _ = ltt_fixed_sequence_threshold(
                fs[idx], fy[idx], alpha=alpha, delta=delta, fit_scores=fs
            )
            if t_hat <= 1.0:
                active_taus.append(float(t_hat))

    if not active_taus:
        return {"tau_expected_ltt": fallback, "active_frac": 0.0}
    return {
        "tau_expected_ltt": float(np.clip(np.mean(active_taus), 0.30, 0.98)),
        "active_frac": float(len(active_taus) / max(n_draws, 1)),
    }


def mean_only_hinge_scores(
    p0: np.ndarray,
    mu_a: np.ndarray,
    tau_route: float,
) -> np.ndarray:
    """Deterministic Mean-Only Hinge routing score (P1-1 ablation, sigma_a -> 0+).

    Evaluates `(mu_a - tau_route)_+ - (p0 - tau_route)_+` without the Gaussian
    epistemic tail integral `sigma_a * phi(z_a)`. Suffers from zero-truncation
    collapse (`score == 0`) whenever both `p0 <= tau_route` and `mu_a <= tau_route`.
    """
    return certifiable_hinge(mu_a, tau_route) - certifiable_hinge(p0, tau_route)


def decompose_cascade_yield_rigorous(
    p0: np.ndarray,
    s_deliv: np.ndarray,
    esc_mask: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    tau_init: float,
    tau_casc: float,
) -> Dict[str, float]:
    """Rigorous functional counterfactual & Shapley decomposition of finite-sample yield (P1-3).

    Let `S(pi, tau) := mean(1[score_pi >= tau] * Y_pi)` denote certified auto-correct yield
    of policy `pi` at terminal threshold `tau`. Between `(pi_0, tau_init)` and `(pi, tau_casc)`:
      - Path A (post-cascade threshold reference):
          `delta_S_esc_at_tau_casc = S(pi, tau_casc) - S(pi_0, tau_casc)`
          `delta_S_thr_on_pi0      = S(pi_0, tau_casc) - S(pi_0, tau_init)`
      - Path B (pre-cascade threshold reference):
          `delta_S_esc_at_tau_init = S(pi, tau_init) - S(pi_0, tau_init)`
          `delta_S_thr_on_pi       = S(pi, tau_casc) - S(pi, tau_init)`
      - Symmetric Shapley / Marshall-Edgeworth additive decomposition:
          `shapley_esc = 0.5 * (delta_S_esc_at_tau_init + delta_S_esc_at_tau_casc)`
          `shapley_thr = 0.5 * (delta_S_thr_on_pi0 + delta_S_thr_on_pi)`
        satisfying `shapley_esc + shapley_thr == S(pi, tau_casc) - S(pi_0, tau_init)` identically,
        while assigning ZERO escalation credit to redundant upper-tail escalations where
        `p0 >= tau_casc` and `Y_0 == 1` already held prior to escalation.
    """
    p0_arr = np.asarray(p0, dtype=np.float64)
    sd_arr = np.asarray(s_deliv, dtype=np.float64)
    e = np.asarray(esc_mask, dtype=bool)
    ok0 = np.asarray(y0, dtype=np.int64) == 1
    ok_pi = np.where(e, np.asarray(y1, dtype=np.int64) == 1, ok0)

    t0 = float(tau_init)
    tc = float(tau_casc)

    s_pi0_t0 = float(np.mean((p0_arr >= t0) & ok0))
    s_pi0_tc = float(np.mean((p0_arr >= tc) & ok0))
    s_pi_t0 = float(np.mean((sd_arr >= t0) & ok_pi))
    s_pi_tc = float(np.mean((sd_arr >= tc) & ok_pi))

    esc_at_tc = s_pi_tc - s_pi0_tc
    thr_on_pi0 = s_pi0_tc - s_pi0_t0

    esc_at_t0 = s_pi_t0 - s_pi0_t0
    thr_on_pi = s_pi_tc - s_pi_t0

    shapley_esc = 0.5 * (esc_at_t0 + esc_at_tc)
    shapley_thr = 0.5 * (thr_on_pi0 + thr_on_pi)
    total = s_pi_tc - s_pi0_t0

    # True boundary-crossing rescues at tau_casc: failed/rejected at tau_casc under pi_0 -> accepted & correct under pi
    n = max(len(p0_arr), 1)
    true_rescue_tc = float(np.sum(e & (~((p0_arr >= tc) & ok0)) & ((sd_arr >= tc) & ok_pi)) / n)
    true_harm_tc = float(np.sum(e & ((p0_arr >= tc) & ok0) & (~((sd_arr >= tc) & ok_pi))) / n)
    redundant_tc = float(np.sum(e & ((p0_arr >= tc) & ok0) & ((sd_arr >= tc) & ok_pi)) / max(int(np.sum(e)), 1))

    return {
        "S_pi0_tau_init": s_pi0_t0,
        "S_pi0_tau_casc": s_pi0_tc,
        "S_pi_tau_init": s_pi_t0,
        "S_pi_tau_casc": s_pi_tc,
        "delta_S_total": total,
        "delta_S_esc_at_tau_casc": esc_at_tc,
        "delta_S_thr_on_pi0": thr_on_pi0,
        "delta_S_esc_at_tau_init": esc_at_t0,
        "delta_S_thr_on_pi": thr_on_pi,
        "shapley_delta_S_esc": shapley_esc,
        "shapley_delta_S_thr": shapley_thr,
        "identity_residual": abs((shapley_esc + shapley_thr) - total),
        "true_rescue_at_tau_casc": true_rescue_tc,
        "true_harm_at_tau_casc": true_harm_tc,
        "redundant_upper_tail_share_at_tau_casc": redundant_tc,
    }

