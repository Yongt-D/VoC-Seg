"""Unit tests for the public `voc_seg` TPAMI API."""
from __future__ import annotations

import numpy as np
import torch

from voc_seg import (
    FourStateExtraTrees,
    META_MISSING_ABSTENTION,
    S4MLP,
    VocCascadePipeline,
    block_betting_ltt,
    cd_cav_expected_hinge,
    compute_frechet_violations,
    continuous_loss_block_betting_ltt,
    extract_multiclass_moments,
    fit_locked_fp_ltt_threshold,
    solve_multi_action_dual_bisection,
    tile_ltt,
)


def test_multiclass_moments_distinguish_cancellation_from_coherent_blob():
    probs_cancel = np.full((3, 64, 64), 0.10, dtype=np.float64)
    probs_cancel[0] = 0.80
    probs_cancel[1, :32, :32] = 0.56
    probs_cancel[0, :32, :32] = 0.44
    probs_cancel[1, 32:, :32] = 0.44
    probs_cancel[0, 32:, :32] = 0.56
    probs_cancel /= probs_cancel.sum(axis=0, keepdims=True)

    probs_blob = np.full((3, 64, 64), 0.10, dtype=np.float64)
    probs_blob[0] = 0.80
    probs_blob[1, :48, :48] = 0.56
    probs_blob[0, :48, :48] = 0.44
    probs_blob /= probs_blob.sum(axis=0, keepdims=True)

    m_c = extract_multiclass_moments(probs_cancel, scales=(4, 16, 64), super_groups=[[1], [1, 2]])
    m_b = extract_multiclass_moments(probs_blob, scales=(4, 16, 64), super_groups=[[1], [1, 2]])
    assert m_c.shape == m_b.shape
    assert np.all(np.isfinite(m_c)) and np.all(np.isfinite(m_b))
    # Mean bias ratio (index 9) must be strictly larger on coherent blob than balanced cancellation
    assert m_b[9] > m_c[9] + 0.15


def test_s4mlp_and_4state_trees_zero_frechet_violations():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(300, 24)).astype(np.float32)
    ym = (rng.uniform(size=300) < 0.7).astype(np.int64)
    ya = (rng.uniform(size=300) < 0.65).astype(np.int64)

    net = S4MLP(in_dim=24, hidden_dim=48, num_actions=2)
    with torch.no_grad():
        out = net(torch.from_numpy(x))
    v_nn = compute_frechet_violations(out["p_mask"].numpy(), out["p_area"].numpy(), out["p_joint"].numpy())
    assert v_nn["any_viol_rate"] == 0.0

    et = FourStateExtraTrees(n_estimators=40, class_weight=None, random_state=7)
    et.fit(x, ym, ya, p_action_oof=np.full(300, 0.85))
    pred = et.predict_marginals(x)
    v_et = compute_frechet_violations(pred["p_mask"], pred["p_area"], pred["p_joint"])
    assert v_et["any_viol_rate"] == 0.0
    assert pred["mu_a"].shape == (300,) and np.all(pred["sigma_a"] > 0)


def test_cd_cav_threshold_truncation_and_multi_action_bisection():
    # Scene 0: big linear jump 0.10 -> 0.55, but far below tau_r = 0.85 (uncertifiable)
    # Scene 1: smaller linear jump 0.78 -> 0.94, crossing above tau_r = 0.85 (certifiable!)
    p0 = np.array([0.10, 0.78])
    mu1 = np.array([0.55, 0.94])
    sig1 = np.array([0.05, 0.05])
    gains = cd_cav_expected_hinge(p0, mu1, sig1, tau_route=0.85)
    assert gains[1] > gains[0] * 10.0

    rng = np.random.default_rng(11)
    p0_f = rng.uniform(0.4, 0.95, size=200)
    mu_pool = np.stack([p0_f, np.clip(p0_f + 0.10, 0, 0.99), np.clip(p0_f + 0.25, 0, 0.99)], axis=1)
    sig_pool = np.stack([np.full(200, 1e-4), np.full(200, 0.05), np.full(200, 0.06)], axis=1)
    costs = np.array([0.0, 5.0, 20.0])
    lam, act = solve_multi_action_dual_bisection(p0_f, mu_pool, sig_pool, costs, tau_route=0.81, budget_esc=6.0)
    assert lam >= 0.0
    assert float(costs[act].mean()) <= 6.0 + 1e-6


def test_prop4_prop5_continuous_loss_and_algorithm1_metadata_safeguard():
    rng = np.random.default_rng(77)
    n_clusters, m = 120, 6
    cids = np.repeat(np.arange(n_clusters), m)
    scores = np.clip(rng.beta(4.5, 0.6, size=n_clusters * m), 0.10, 0.995)
    labels = (rng.uniform(size=n_clusters * m) < scores).astype(np.float64)

    grid = np.unique(np.quantile(scores, np.linspace(0.10, 0.65, 12)))
    r_tile = tile_ltt(scores, labels, alpha=0.10, delta=0.10, candidate_grid=grid, compact_holm=False)
    r_holm = tile_ltt(scores, labels, alpha=0.10, delta=0.10, candidate_grid=grid, compact_holm=True)
    assert r_tile.tau_hat <= 1.0 and r_holm.tau_hat <= 1.0

    r_blk = block_betting_ltt(scores, labels, cids, alpha=0.10, delta=0.05, candidate_grid=grid)
    assert r_blk.tau_hat <= 1.0 and r_blk.e_pool_at_tau >= 20.0

    losses = np.clip((1.0 - labels) * 0.7, 0.0, 1.0)
    r_cont = continuous_loss_block_betting_ltt(scores, losses, cids, alpha=0.12, delta=0.05, candidate_grid=grid)
    assert r_cont.tau_hat <= 1.0

    tau_fp, cert_rate = fit_locked_fp_ltt_threshold(
        scores, labels, np.clip(scores + 0.08, 0, 0.99), np.maximum(labels, (rng.uniform(size=len(labels)) < 0.95)),
        np.clip(scores + 0.08, 0, 0.99), np.full_like(scores, 0.05), cids,
        b_cal=100, q_esc=0.25, alpha=0.10, delta=0.05, n_boot=25, n_iters=1, seed=5,
    )
    assert 0.5 <= tau_fp <= 1.0 and 0.0 <= cert_rate <= 1.0

    pipe = VocCascadePipeline(tau_route=0.81, shadow_price=0.01, tau_ltt=r_blk.tau_hat, action_costs=[0.0, 10.0])
    d_meta = pipe.step("T-area", has_metric_spacing=False, p0=0.95, mu_actions=[0.95, 0.98], sigma_actions=[0.0, 0.04])
    assert d_meta.status == META_MISSING_ABSTENTION
    d_ok = pipe.step("T-mask", has_metric_spacing=False, p0=0.99, mu_actions=[0.99, 0.995], sigma_actions=[0.0, 0.02])
    assert d_ok.status == "deliver"
