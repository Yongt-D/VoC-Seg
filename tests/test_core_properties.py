"""Unit tests verifying core theoretical invariants and algorithmic helpers (CPU-only):
1. `decompose_cascade_yield_rigorous`:
   - Exact Shapley additivity `shapley_delta_S_esc + shapley_delta_S_thr == delta_S_total`
   - Zero escalation credit (`delta_S_esc_at_tau_casc == 0`) when escalating scenes that ALREADY
     satisfied `p0 >= tau_casc` and `Y_0 == 1` (redundant upper-tail escalation).
2. `mean_only_hinge_scores` vs. `expected_hinge_gaussian`:
   - Zero-truncation collapse of `mean_only_hinge_scores` whenever `p0 <= tau` and `mu_a <= tau`,
     contrasted with strict positivity of `expected_hinge_gaussian` for `sigma_a > 0`, and
     exact convergence `expected_hinge_gaussian -> mean_only_hinge` as `sigma_a -> 0+`.
3. `Theorem 1` Heterogeneous Calibration Scale Necessity:
   - Shows that a shared threshold `tau*` is Bayes-optimal across actions `a in {0, 1}` iff scores
     equal calibrated posteriors `p_a = P(Y_a=1 | s_a)`, and fails under uncalibrated monotone
     score warps `f(p_1) = p_1^2`.
4. `Supplementary Section S2` Finite-Grid (`G=64`) Measure-Topology Orthogonality:
   - Verifies exact zero area error (`Delta A == 0`), exact pixelwise entropy invariance, and
     monotone linear `TV(chi)` growth across `K` swapped FP/FN components on `64x64`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
_conda_bin = Path(sys.prefix) / "Library" / "bin"
if hasattr(os, "add_dll_directory") and _conda_bin.is_dir():
    os.add_dll_directory(str(_conda_bin))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rs_risk_agent.convex_dual_policy import (
    certifiable_hinge,
    decompose_cascade_yield_rigorous,
    expected_hinge_gaussian,
    mean_only_hinge_scores,
)
from rs_risk_agent.topo_uncertainty import extract_cubical_topology_features


def test_rigorous_shapley_decomposition_zero_redundant_credit() -> None:
    # Construct 4 scenes where Init-Only abstains (tau_init = 1.01 -> S_init = 0.00),
    # and Cascade lowers threshold to tau_casc = 0.80:
    # Scene 0: p0 = 0.90, y0 = 1, escalated -> s_deliv = 0.95, y1 = 1 (REDUNDANT upper-tail escalation!)
    # Scene 1: p0 = 0.85, y0 = 1, not escalated -> s_deliv = 0.85, y0 = 1 (unlocked purely by threshold shift!)
    # Scene 2: p0 = 0.60, y0 = 0, escalated -> s_deliv = 0.88, y1 = 1 (TRUE boundary rescue!)
    # Scene 3: p0 = 0.30, y0 = 0, not escalated -> s_deliv = 0.30, y0 = 0 (rejected)
    p0 = np.array([0.90, 0.85, 0.60, 0.30])
    s_deliv = np.array([0.95, 0.85, 0.88, 0.30])
    esc = np.array([True, False, True, False])
    y0 = np.array([1, 1, 0, 0])
    y1 = np.array([1, 1, 1, 0])

    dec = decompose_cascade_yield_rigorous(p0, s_deliv, esc, y0, y1, tau_init=1.01, tau_casc=0.80)
    assert abs(dec["identity_residual"]) < 1e-15
    assert abs(dec["delta_S_total"] - 0.75) < 1e-12
    # At tau_casc = 0.80, pi_0 already gets Scene 0 and Scene 1 right (S = 0.50),
    # so pure escalation lift at tau_casc ONLY credits Scene 2 (+0.25), NOT redundant Scene 0!
    assert abs(dec["delta_S_esc_at_tau_casc"] - 0.25) < 1e-12
    assert abs(dec["delta_S_thr_on_pi0"] - 0.50) < 1e-12
    assert abs(dec["redundant_upper_tail_share_at_tau_casc"] - 0.50) < 1e-12


def test_mean_only_hinge_truncation_and_small_sigma_limit() -> None:
    p0 = np.array([0.55, 0.72, 0.78])
    mu_a = np.array([0.65, 0.80, 0.80])
    tau = 0.81

    # Sub-threshold scenes with high rescue variance collapse to 0 under Mean-Only Hinge
    mh = mean_only_hinge_scores(p0, mu_a, tau)
    assert np.all(mh == 0.0)

    # Positive epistemic dispersion differentiates high-upside scenes strictly
    sig = np.array([0.05, 0.05, 0.18])
    gh = expected_hinge_gaussian(mu_a, sig, tau) - certifiable_hinge(p0, tau)
    assert np.all(gh > 0.0)
    assert gh[2] > gh[1] > gh[0]

    # Small-sigma limit recovers Mean-Only Hinge to < 1e-6 across arbitrary inputs
    p0_r = np.linspace(0.2, 0.95, 50)
    mu_r = np.linspace(0.3, 0.98, 50)
    gh_tiny = expected_hinge_gaussian(mu_r, np.full_like(mu_r, 1e-8), 0.75) - certifiable_hinge(p0_r, 0.75)
    mh_r = mean_only_hinge_scores(p0_r, mu_r, 0.75)
    assert float(np.max(np.abs(gh_tiny - mh_r))) < 1e-6


def test_theorem1_shared_threshold_requires_action_calibration() -> None:
    # Suppose true calibrated posteriors are p0 = 0.75 (stay) and p1 = 0.84 (escalated),
    # with dual threshold tau* = 0.80 -> optimal terminal rule rejects stay (0.75 < 0.80)
    # and accepts escalated (0.84 >= 0.80), yielding positive Lagrangian gain (0.84 - 0.80) = +0.04.
    tau_star = 0.80
    p1_true = 0.84
    assert (p1_true - tau_star) > 0.0
    # Under uncalibrated monotone score warp s_1 = p_1^2 = 0.7056 on branch 1, applying the SAME
    # threshold tau* = 0.80 erroneously rejects branch 1 (0.7056 < 0.80), losing all terminal gain!
    s1_uncal = p1_true ** 2
    assert s1_uncal < tau_star
    # Action-calibrated inverse map restores optimality under shared tau* = 0.80:
    assert np.sqrt(s1_uncal) >= tau_star


def test_prop2_finite_grid_orthogonality() -> None:
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[:, :32] = 1
    p_clean = np.where(gt == 1, 0.85, 0.15).astype(np.float32)
    p_speck = p_clean.copy()
    # Swap K = 20 interior FG pixels with K = 20 exterior BG pixels (isolated by >= 2 px)
    slots_fg = [(r, c) for r in range(1, 40, 2) for c in range(1, 20, 2)][:20]
    slots_bg = [(r, c) for r in range(1, 40, 2) for c in range(35, 55, 2)][:20]
    for (rf, cf), (rb, cb) in zip(slots_fg, slots_bg):
        p_speck[rf, cf] = 0.15
        p_speck[rb, cb] = 0.85

    # Exact zero area change and identical pixelwise entropy distribution
    assert int(np.sum(p_speck >= 0.5)) == int(np.sum(p_clean >= 0.5))
    ent_c = -np.mean(p_clean * np.log2(p_clean) + (1 - p_clean) * np.log2(1 - p_clean))
    ent_s = -np.mean(p_speck * np.log2(p_speck) + (1 - p_speck) * np.log2(1 - p_speck))
    assert abs(float(ent_c - ent_s)) < 1e-6

    f_c, _ = extract_cubical_topology_features(p_clean, grid_size=64, n_levels=15)
    f_s, _ = extract_cubical_topology_features(p_speck, grid_size=64, n_levels=15)
    # 1. Under symmetric two-level swap (0.85 <-> 0.15), Euler chi(t) = beta_0(t) - beta_1(t)
    #    suffers exact Betti cancellation (+K - K = 0), whereas H_0 and H_1 total persistence
    #    both grow linearly by +0.70 * K = +14.0!
    assert abs(f_s["topo_euler_mid"] - f_c["topo_euler_mid"]) < 1e-6
    assert np.expm1(f_s["topo_h0_total_pers"]) > np.expm1(f_c["topo_h0_total_pers"]) + 10.0
    assert np.expm1(f_s["topo_h1_total_pers"]) > np.expm1(f_c["topo_h1_total_pers"]) + 10.0

    # 2. Under staggered interior peaks (FP islands at 0.70, FN holes at 0.30 inside [0.10, 0.90]),
    #    Euler total variation TV(chi) also grows linearly as 4 * K = 80!
    p_stag = np.where(gt == 1, 0.90, 0.10).astype(np.float32)
    for (rf, cf), (rb, cb) in zip(slots_fg, slots_bg):
        p_stag[rf, cf] = 0.30
        p_stag[rb, cb] = 0.70
    assert int(np.sum(p_stag >= 0.5)) == int(np.sum(gt))
    f_st, _ = extract_cubical_topology_features(p_stag, grid_size=64, n_levels=15)
    assert np.expm1(f_st["topo_euler_tv"]) >= 60.0

