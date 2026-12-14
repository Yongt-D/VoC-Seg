"""End-to-End Quickstart Demo for VoC-Seg (No External Datasets Required).

Demonstrates the full 4-step Value-of-Computation cascade on synthetic
correlated multi-cluster segmentation probability maps:
  1. Signed-measure multi-scale moments (Eq. (7)) separating balanced FP/FN
     boundary cancellation from coherent single-sign bias blobs.
  2. Fréchet-coherent 4-state controller (S4-MLP & unweighted 4-state ExtraTrees)
     achieving exact 0.0% Fréchet violations.
  3. Convex-dual expected-hinge routing (CD-CAV) with zero-parameter D_fit-only
     Self-Consistent Fixed-Point LTT (FP-LTT) and multi-action dual bisection.
  4. Linearized pooled-risk Block-Betting LTT (Proposition 5) certifying both
     binary contracts and continuous bounded losses on unseen clusters.
"""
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
)


def main() -> None:
    rng = np.random.default_rng(2026)

    print("=== 1. Signed-Measure Error Geometry (Prop. 1 / Eq. (7)) ===")
    # Scene A: Balanced FP/FN boundary cancellation -> low net bias B_c, high unsigned mass U_c
    probs_cancel = np.full((3, 64, 64), 0.10, dtype=np.float64)
    probs_cancel[0] = 0.80
    probs_cancel[1, :32, :32] = 0.55  # predicted class 1 with 0.45 residual (+)
    probs_cancel[0, :32, :32] = 0.45
    probs_cancel[1, 32:, :32] = 0.45  # predicted class 0 with -0.45 residual (-)
    probs_cancel[0, 32:, :32] = 0.55
    probs_cancel /= probs_cancel.sum(axis=0, keepdims=True)
    m_cancel = extract_multiclass_moments(probs_cancel, scales=(4, 16, 64))

    # Scene B: Coherent single-sign bias blob -> large block energy M_64 & bias ratio
    probs_blob = np.full((3, 64, 64), 0.10, dtype=np.float64)
    probs_blob[0] = 0.80
    probs_blob[1, :48, :48] = 0.56
    probs_blob[0, :48, :48] = 0.44
    probs_blob /= probs_blob.sum(axis=0, keepdims=True)
    m_blob = extract_multiclass_moments(probs_blob, scales=(4, 16, 64))
    print(f"  Multi-class moment vector dim: {m_cancel.shape[0]}")
    print(f"  Balanced cancellation vs. coherent blob bias-ratio mean: {m_cancel[9]:.3f} vs. {m_blob[9]:.3f}")

    print("\n=== 2. Fréchet-Coherent 4-State Controller (S4-MLP & 4-State ExtraTrees) ===")
    n_fit, d_mom = 1200, 36
    x_fit = rng.normal(size=(n_fit, d_mom)).astype(np.float32)
    z_m = x_fit[:, 0] * 1.4 + 0.4
    z_a = x_fit[:, 0] * 0.8 + x_fit[:, 1] * 1.1 + 0.5
    y_m = (rng.uniform(size=n_fit) < 1.0 / (1.0 + np.exp(-z_m))).astype(np.int64)
    y_a = (rng.uniform(size=n_fit) < 1.0 / (1.0 + np.exp(-z_a))).astype(np.int64)

    # Neural S4-MLP forward check
    model = S4MLP(in_dim=d_mom, hidden_dim=96, num_actions=2)
    with torch.no_grad():
        out_nn = model(torch.from_numpy(x_fit[:128]))
    viol_nn = compute_frechet_violations(
        out_nn["p_mask"].numpy(), out_nn["p_area"].numpy(), out_nn["p_joint"].numpy()
    )
    print(f"  S4-MLP Fréchet violations: {viol_nn['any_viol_rate']*100:.2f}% (exact 0.0% by construction)")

    # Nonparametric unweighted 4-state ExtraTrees (class_weight=None default on N_fit >= 10^3)
    et = FourStateExtraTrees(n_estimators=80, class_weight=None, random_state=42)
    p1_oof_proxy = np.clip(1.0 / (1.0 + np.exp(-(z_m + 1.2))), 0.05, 0.99)
    et.fit(x_fit, y_m, y_a, p_action_oof=p1_oof_proxy)
    pred_et = et.predict_marginals(x_fit[:256])
    viol_et = compute_frechet_violations(pred_et["p_mask"], pred_et["p_area"], pred_et["p_joint"])
    print(f"  4-State ExtraTrees Fréchet violations: {viol_et['any_viol_rate']*100:.2f}%")

    print("\n=== 3. Fit-Locked FP-LTT & Multi-Action CD-CAV Bisection ===")
    # Correlated cluster data: B_fit=60 fit clusters, B_cal=100 cal clusters, B_test=100 test clusters
    def synth_clusters(n_clusters: int, m_size: int, seed_val: int):
        r = np.random.default_rng(seed_val)
        cids = np.repeat(np.arange(n_clusters), m_size)
        n = n_clusters * m_size
        cluster_shift = np.repeat(r.normal(0.0, 0.25, size=n_clusters), m_size)
        base_logit = r.normal(2.2, 1.6, size=n) + cluster_shift
        p0 = 1.0 / (1.0 + np.exp(-base_logit))
        p1 = 1.0 / (1.0 + np.exp(-(base_logit + 2.4)))
        y0 = (r.uniform(size=n) < p0).astype(np.float64)
        y1 = (r.uniform(size=n) < p1).astype(np.float64)
        mu1 = np.clip(p1 + r.normal(0.0, 0.03, size=n), 0.01, 0.99)
        sig1 = np.full(n, 0.08, dtype=np.float64)
        return p0, y0, p1, y1, mu1, sig1, cids

    p0_f, y0_f, p1_f, y1_f, mu1_f, sig1_f, cid_f = synth_clusters(80, 8, 101)
    p0_c, y0_c, p1_c, y1_c, mu1_c, sig1_c, cid_c = synth_clusters(150, 8, 202)
    p0_t, y0_t, p1_t, y1_t, mu1_t, sig1_t, cid_t = synth_clusters(150, 8, 303)

    tau_fp, self_cert = fit_locked_fp_ltt_threshold(
        p0_f, y0_f, p1_f, y1_f, mu1_f, sig1_f, cid_f,
        b_cal=150, q_esc=0.30, alpha=0.10, delta=0.05, n_boot=60, seed=7,
    )
    print(f"  Fit-locked FP-LTT tau_route = {tau_fp:.3f} (D_fit self-cert rate = {self_cert*100:.1f}%)")

    # 3-action pool: Stay (0 ms), Mid-Tier (5 ms), VFM (20 ms), budget_esc = 6.0 ms
    mu_pool_f = np.stack([p0_f, np.clip(0.5 * (p0_f + mu1_f), 0.01, 0.99), mu1_f], axis=1)
    sig_pool_f = np.stack([np.full_like(p0_f, 1e-4), np.full_like(p0_f, 0.06), sig1_f], axis=1)
    costs = np.array([0.0, 5.0, 20.0])
    lam_star, act_f = solve_multi_action_dual_bisection(
        p0_f, mu_pool_f, sig_pool_f, costs, tau_route=tau_fp, budget_esc=6.0
    )
    print(f"  Multi-action dual bisection: shadow price lambda = {lam_star:.4f}, fit mean cost = {costs[act_f].mean():.2f} ms")

    print("\n=== 4. Cluster-Valid Block-Betting LTT (Binary & Continuous Bounded Loss) ===")
    gains_f = cd_cav_expected_hinge(p0_f, mu1_f, sig1_f, tau_fp)
    cut = float(np.quantile(gains_f, 0.70))  # 30% escalation budget locked on D_fit

    def apply_route(p0, y0, p1, y1, mu1, sig1):
        esc = cd_cav_expected_hinge(p0, mu1, sig1, tau_fp) >= cut
        return np.where(esc, p1, p0), np.where(esc, y1, y0), float(esc.mean())

    s_c, y_c, _ = apply_route(p0_c, y0_c, p1_c, y1_c, mu1_c, sig1_c)
    s_t, y_t, esc_t = apply_route(p0_t, y0_t, p1_t, y1_t, mu1_t, sig1_t)
    grid_fit = np.unique(np.quantile(np.where(gains_f >= cut, p1_f, p0_f), np.linspace(0.05, 0.65, 25)))

    cert = block_betting_ltt(s_c, y_c, cid_c, alpha=0.10, delta=0.05, candidate_grid=grid_fit)
    acc_t = s_t >= cert.tau_hat
    emp_s = float(np.mean(acc_t * y_t))
    emp_r = float(np.mean(1.0 - y_t[acc_t])) if np.any(acc_t) else 0.0
    print(f"  Binary Prop. 5 LTT (alpha=0.10, delta=0.05): tau_hat={cert.tau_hat:.3f}, Test S={emp_s:.3f}, Test R={emp_r:.3f}, Esc={esc_t*100:.1f}%")

    # Continuous bounded loss generalization E[l_pi | Acc] <= 0.15
    cont_loss_c = np.clip((1.0 - y_c) * rng.uniform(0.35, 0.95, size=len(y_c)) + y_c * rng.uniform(0.0, 0.12, size=len(y_c)), 0.0, 1.0)
    cont_loss_t = np.clip((1.0 - y_t) * rng.uniform(0.35, 0.95, size=len(y_t)) + y_t * rng.uniform(0.0, 0.12, size=len(y_t)), 0.0, 1.0)
    cert_cont = continuous_loss_block_betting_ltt(s_c, cont_loss_c, cid_c, alpha=0.15, delta=0.05, candidate_grid=grid_fit)
    acc_tc = s_t >= cert_cont.tau_hat
    emp_cl = float(np.mean(cont_loss_t[acc_tc])) if np.any(acc_tc) else 0.0
    print(f"  Continuous-Loss LTT (alpha_cont=0.15): tau_hat={cert_cont.tau_hat:.3f}, Cov={acc_tc.mean():.3f}, E[l|Acc]={emp_cl:.3f}")

    # Algorithm 1 metadata-missing abstention check
    pipe = VocCascadePipeline(tau_route=tau_fp, shadow_price=lam_star, tau_ltt=cert.tau_hat, action_costs=costs)
    dec_meta = pipe.step(query="T-area", has_metric_spacing=False, p0=0.92, mu_actions=[0.92, 0.95, 0.98], sigma_actions=[0.0, 0.05, 0.05])
    assert dec_meta.status == META_MISSING_ABSTENTION
    print(f"  Algorithm 1 metadata-missing safeguard verified: status = {dec_meta.status}")


if __name__ == "__main__":
    main()
