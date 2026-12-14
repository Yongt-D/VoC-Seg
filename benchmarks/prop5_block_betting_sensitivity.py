"""Experiment C: Proposition 5 M_max Heterogeneity Sensitivity & Betting Prior Sensitivity.

Part C1: Cluster-size heterogeneity / M_max padding ratio M_max / m_bar in {1.0, 1.5, 2.0, 3.0}
         holding mean cluster size m_bar=12.0, E[N_b]=6.0, rho=0.30, and true R_pooled in {0.05, 0.10, 0.12}
         strictly identical (10,000 independent replicates, alpha=delta=0.10, B in {100, 200}).
Part C2: Betting prior sensitivity across 5 exact valid e-value schemes:
         1. Locked 2-pt default: w=(0.25, 0.75), f={0.85, 0.995}
         2. Uniform 5-pt grid:   f={0.20, 0.40, 0.60, 0.80, 0.95}
         3. Uniform 9-pt grid:   f={0.10, 0.20, ..., 0.90}
         4. Conservative single: f=0.50
         5. WSR aGRAPA (zero-tuning predictable plug-in Kelly bet, Waudby-Smith & Ramdas 2024)
         Evaluated on both the 10,000-rep hierarchical simulation AND real WHU 164-block spatial splits!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from cache_gt_eval_labels_cpu import load_cached_gt
from rs_risk_agent.convex_dual_policy import certifiable_hinge, expected_hinge_gaussian
from run_tpami_cd_cav_benchmark import (
    ALL_MOMENT_KEYS,
    _fit_predict_proba_two,
    _make_clf,
    _make_reg,
    compute_online_cross_features,
    extract_feature_matrix,
    load_model_cache,
)

RUNS = ROOT / "remote_backup_30007" / "rs_risk_agent_exp" / "runs"
OUT_DIR = ROOT / "results" / "benchmark_audits"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def eval_mixture_evalue(diff: np.ndarray, alpha: float, fracs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """diff = (alpha * N_b - E_b) / M_max = alpha - U_b, shape (..., B)."""
    lams = np.asarray(fracs, dtype=np.float64) / (1.0 - alpha)
    ws = np.asarray(weights, dtype=np.float64)
    ws = ws / ws.sum()
    log_terms = []
    for lam, w in zip(lams, ws):
        fac = 1.0 + lam * diff
        lt = np.where(np.all(fac > 0.0, axis=-1), np.log(w) + np.sum(np.log(np.clip(fac, 1e-15, None)), axis=-1), -np.inf)
        log_terms.append(lt)
    arr = np.stack(log_terms, axis=0)  # (L, ...)
    mx = np.max(arr, axis=0)
    out = np.where(np.isfinite(mx), np.exp(mx) * np.sum(np.exp(arr - np.where(np.isfinite(mx), mx, 0.0)), axis=0), 0.0)
    return out


def eval_agrapa_evalue(diff: np.ndarray, alpha: float, c_cap: float = 0.95) -> np.ndarray:
    """Exact sequential predictable plug-in Kelly bet (WSR aGRAPA, zero benchmark tuning).

    Uses U_b = alpha - diff_b in [0, 1]. At step b, lambda_b depends strictly on U_1..U_{b-1},
    so E[prod_b (1 + lambda_b * (alpha - U_b)) | H0] <= 1 holds unconditionally for any B.
    """
    U = alpha - diff  # shape (nb, B)
    nb, B = U.shape
    lam_max = c_cap / (1.0 - alpha)
    # Online running sums with weak neutral prior pseudo-observation (mu0 = alpha/2, var0 = 0.005)
    # To avoid order bias, blocks are already i.i.d. / randomly permuted independently of labels.
    log_e = np.zeros(nb, dtype=np.float64)
    s1 = np.full(nb, 0.5 * alpha, dtype=np.float64)
    s2 = np.full(nb, (0.5 * alpha) ** 2 + 0.0025, dtype=np.float64)
    cnt = 1.0
    for b in range(B):
        mu_hat = s1 / cnt
        var_hat = np.maximum(s2 / cnt - mu_hat * mu_hat, 1e-4)
        gap = alpha - mu_hat
        lam_b = np.clip(gap / (var_hat + gap * gap), 0.0, lam_max)
        fac = 1.0 + lam_b * diff[:, b]
        log_e += np.log(np.clip(fac, 1e-15, None))
        ub = U[:, b]
        s1 += ub
        s2 += ub * ub
        cnt += 1.0
    return np.exp(np.clip(log_e, -50.0, 50.0))


def run_part_c1_mmax_sensitivity(n_reps: int = 10_000, seed: int = 20261204) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    alpha, delta = 0.10, 0.10
    fracs = np.array([0.85, 0.995])
    weights = np.array([0.25, 0.75])

    # All 4 configs have exact m_bar = 12.0, exact E[N_b] = 6.0, c1=c2=0.5 -> E[N_1]/E[N]=p1*m1/12
    # Type 1 has r1=0.04, Type 2 has r2 solved so R_pooled is exact!
    configs = [
        ("1.0x (Uniform m=12)", 0.5, 12, 12, 12),
        ("1.5x (m in {6,18})", 0.5, 6, 18, 18),
        ("2.0x (m in {4,24})", 0.6, 4, 24, 24),
        ("3.0x (m in {9,36})", 8.0 / 9.0, 9, 36, 36),
    ]
    rows = []
    print("=== Part C1: M_max / m_bar Heterogeneity Sensitivity (10,000 reps, rho=0.30, a=d=0.10) ===", flush=True)
    for cname, p1, m1, m2, m_max in configs:
        m_bar = p1 * m1 + (1.0 - p1) * m2
        w1 = (p1 * m1) / m_bar
        w2 = 1.0 - w1
        for r_pooled in (0.05, 0.10, 0.12):
            r1 = 0.04
            r2 = (r_pooled - w1 * r1) / w2
            for B in (100, 200):
                pass_cnt = 0
                for start in range(0, n_reps, 2000):
                    nb = min(2000, n_reps - start)
                    is_t1 = rng.random((nb, B)) < p1
                    m_arr = np.where(is_t1, m1, m2)
                    r_arr = np.where(is_t1, r1, r2)
                    kappa = (1.0 / 0.30) - 1.0
                    theta = rng.beta(kappa * r_arr, kappa * (1.0 - r_arr))
                    N_b = rng.binomial(m_arr, 0.5)
                    E_b = rng.binomial(N_b, theta)
                    diff = (alpha * N_b - E_b) / float(m_max)
                    ev = eval_mixture_evalue(diff, alpha, fracs, weights)
                    pass_cnt += int(np.sum(ev >= (1.0 / delta)))
                rate = pass_cnt / n_reps
                rows.append({
                    "config": cname,
                    "ratio": round(m_max / m_bar, 2),
                    "m_max": m_max,
                    "R_pooled": r_pooled,
                    "B": B,
                    "pass_pct": round(rate * 100.0, 2),
                })
        # Print concise summary for this ratio
        sub = [r for r in rows if r["config"] == cname]
        p05_100 = [r["pass_pct"] for r in sub if r["R_pooled"] == 0.05 and r["B"] == 100][0]
        p05_200 = [r["pass_pct"] for r in sub if r["R_pooled"] == 0.05 and r["B"] == 200][0]
        p10_200 = [r["pass_pct"] for r in sub if r["R_pooled"] == 0.10 and r["B"] == 200][0]
        p12_200 = [r["pass_pct"] for r in sub if r["R_pooled"] == 0.12 and r["B"] == 200][0]
        print(f"  {cname:22s} | Power(R=.05): B100={p05_100:5.2f}%, B200={p05_200:5.2f}% | FalseCert(B200): R=.10->{p10_200:.2f}%, R=.12->{p12_200:.2f}%", flush=True)
    return {"m_bar": 12.0, "c": 0.5, "rho": 0.30, "alpha": alpha, "delta": delta, "rows": rows}


def run_part_c2_prior_sensitivity_sim(n_reps: int = 10_000, seed: int = 20261205) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    alpha, delta = 0.10, 0.10
    m_max = 20
    schemes = [
        ("Locked_2pt", "mix", np.array([0.85, 0.995]), np.array([0.25, 0.75])),
        ("Uniform_5pt", "mix", np.array([0.20, 0.40, 0.60, 0.80, 0.95]), np.ones(5) / 5.0),
        ("Uniform_9pt", "mix", np.linspace(0.10, 0.90, 9), np.ones(9) / 9.0),
        ("Single_f0.50", "mix", np.array([0.50]), np.array([1.0])),
        ("WSR_aGRAPA", "agrapa", None, None),
    ]
    rows = []
    print("\n=== Part C2-a: Betting Prior Sensitivity on Table S15-D Simulation (10,000 reps, rho=0.30) ===", flush=True)
    for r_pooled in (0.05, 0.10, 0.12):
        r1 = 0.04
        r2 = (12.0 * r_pooled - 0.16) / 8.0
        for B in (100, 200):
            counts = {s[0]: 0 for s in schemes}
            for start in range(0, n_reps, 2000):
                nb = min(2000, n_reps - start)
                t_type = rng.integers(0, 2, size=(nb, B))
                m_arr = np.where(t_type == 0, 5, 20)
                c_arr = np.where(t_type == 0, 0.8, 0.4)
                r_arr = np.where(t_type == 0, r1, r2)
                kappa = (1.0 / 0.30) - 1.0
                theta = rng.beta(kappa * r_arr, kappa * (1.0 - r_arr))
                N_b = rng.binomial(m_arr, c_arr)
                E_b = rng.binomial(N_b, theta)
                diff = (alpha * N_b - E_b) / float(m_max)
                for sname, stype, fr, wt in schemes:
                    ev = eval_mixture_evalue(diff, alpha, fr, wt) if stype == "mix" else eval_agrapa_evalue(diff, alpha)
                    counts[sname] += int(np.sum(ev >= (1.0 / delta)))
            entry = {"R_pooled": r_pooled, "B": B}
            for sname, _, _, _ in schemes:
                entry[sname] = round(100.0 * counts[sname] / n_reps, 2)
            rows.append(entry)
            print(f"  R={r_pooled:.2f} B={B:3d}: " + " | ".join(f"{s[0]}={entry[s[0]]:5.2f}%" for s in schemes), flush=True)
    return {"alpha": alpha, "delta": delta, "rho": 0.30, "rows": rows}


def fast_calibrate_prior(nb_sub: np.ndarray, eb_sub: np.ndarray, grid: np.ndarray, alpha: float, delta: float, m_max: float, stype: str, fracs, weights) -> float:
    """nb_sub, eb_sub: shape (B_cal, G) along descending grid."""
    e_thr = 1.0 / delta
    G = len(grid)
    best_tau = 1.01
    for g in range(G):
        nb = nb_sub[:, g]
        eb = eb_sub[:, g]
        diff = (alpha * nb - eb) / m_max
        diff_best = (alpha * nb) / m_max
        if stype == "mix":
            ev = float(eval_mixture_evalue(diff[None, :], alpha, fracs, weights)[0])
            ev_best = float(eval_mixture_evalue(diff_best[None, :], alpha, fracs, weights)[0])
        else:
            ev = float(eval_agrapa_evalue(diff[None, :], alpha)[0])
            ev_best = float(eval_agrapa_evalue(diff_best[None, :], alpha)[0])
        if ev_best < e_thr - 1e-12:
            continue
        if ev >= e_thr:
            best_tau = float(grid[g])
        else:
            break
    return best_tau


def run_part_c2_whu_real() -> Dict[str, Any]:
    """Evaluate betting prior sensitivity on real WHU 164-block spatial splits (200 splits)."""
    print("\n=== Part C2-b: Betting Prior Sensitivity on Real WHU 164-Block Spatial Splits ===", flush=True)
    wv_dir = RUNS / "tpami_val_cache" / "whu_val"
    wt_dir = RUNS / "m2_test_cache" / "whu_test"

    rv_d, _ = load_model_cache(wv_dir, "halora_fpn_ema_whu")
    rt_d, _ = load_model_cache(wt_dir, "halora_fpn_ema_whu")
    lv_d = load_cached_gt("whu_val", "halora_fpn_ema_whu")
    lt_d = load_cached_gt("whu_test", "halora_fpn_ema_whu")
    xv_d = extract_feature_matrix(rv_d, ALL_MOMENT_KEYS)
    xt_d = extract_feature_matrix(rt_d, ALL_MOMENT_KEYS)

    # WHU val split: 829 val_fit / 207 val_cal (exact same 80/20 contiguous split as run_phase5_review_revision.py)
    n_val = len(rv_d)
    n_fit = int(round(0.8 * n_val))
    fit_i = np.arange(0, n_fit)
    cal_i = np.arange(n_fit, n_val)

    schemes = [
        ("Locked_2pt", "mix", np.array([0.85, 0.995]), np.array([0.25, 0.75])),
        ("Uniform_5pt", "mix", np.array([0.20, 0.40, 0.60, 0.80, 0.95]), np.ones(5) / 5.0),
        ("Uniform_9pt", "mix", np.linspace(0.10, 0.90, 9), np.ones(9) / 9.0),
        ("Single_f0.50", "mix", np.array([0.50]), np.array([1.0])),
        ("WSR_aGRAPA", "agrapa", None, None),
    ]
    out: Dict[str, Any] = {}
    for m0 in ("meta_segnet_whu", "segnet_whu"):
        rv0, _ = load_model_cache(wv_dir, m0)
        rt0, _ = load_model_cache(wt_dir, m0)
        lv0 = load_cached_gt("whu_val", m0)
        lt0 = load_cached_gt("whu_test", m0)
        xv0 = extract_feature_matrix(rv0, ALL_MOMENT_KEYS)
        xt0 = extract_feature_matrix(rt0, ALL_MOMENT_KEYS)

        y0_f, ys_f = lv0["T-area"][fit_i], lv_d["T-area"][fit_i]
        y0_u = np.concatenate([lv0["T-area"][cal_i], lt0["T-area"]])
        ys_u = np.concatenate([lv_d["T-area"][cal_i], lt_d["T-area"]])
        x0_u = np.vstack([xv0[cal_i], xt0])
        xd_u = np.vstack([xv_d[cal_i], xt_d])

        p0_f, p0_u = _fit_predict_proba_two(_make_clf("et", 11), xv0[fit_i], y0_f, xv0[fit_i], x0_u)
        cr_v = compute_online_cross_features(wv_dir, rv0, rv_d, m0, "halora_fpn_ema_whu")
        cr_t = compute_online_cross_features(wt_dir, rt0, rt_d, m0, "halora_fpn_ema_whu")
        cr_u = np.vstack([cr_v[cal_i], cr_t])
        xs2_f = np.hstack([xv0[fit_i], xv_d[fit_i], cr_v[fit_i]])
        xs2_u = np.hstack([x0_u, xd_u, cr_u])
        p1_f_raw, p1_u_raw = _fit_predict_proba_two(_make_clf("et", 21), xs2_f, ys_f, xs2_f, xs2_u)
        p1_u = np.maximum(p0_u, p1_u_raw)

        # Action value head for CD-CAV on T-area (alpha=0.05 -> tau_route = 0.95^2 = 0.9025)
        reg_mu = _make_reg(31).fit(xv0[fit_i], p1_f_raw)
        mu_f = reg_mu.predict(xv0[fit_i])
        mu_u = reg_mu.predict(x0_u)
        sig_val = float(np.clip(np.std(p1_f_raw - mu_f), 0.03, 0.25))
        tau_r = 0.95 ** 2
        r_f = expected_hinge_gaussian(mu_f, np.full_like(mu_f, sig_val), tau_r) - certifiable_hinge(p0_f, tau_r)
        r_u = expected_hinge_gaussian(mu_u, np.full_like(mu_u, sig_val), tau_r) - certifiable_hinge(p0_u, tau_r)
        esc_u = r_u >= float(np.quantile(r_f, 0.80))
        sc_u = np.where(esc_u, p1_u, p0_u)
        y_u = np.where(esc_u, ys_u, y0_u)

        # Partition 2,623 unseen tiles into 164 contiguous blocks (163x16 + 1x15, M_max=16)
        n_u = len(sc_u)
        blk_slices = [np.arange(i, min(i + 16, n_u)) for i in range(0, n_u, 16)]
        n_blk = len(blk_slices)
        m_max = 16.0
        alpha, delta = 0.05, 0.20

        grid = np.linspace(0.99, 0.50, 50)
        nb_mat = np.zeros((n_blk, len(grid)), dtype=np.float64)
        eb_mat = np.zeros((n_blk, len(grid)), dtype=np.float64)
        for bi, sl in enumerate(blk_slices):
            for gi, t in enumerate(grid):
                ac = sc_u[sl] >= t
                nb_mat[bi, gi] = float(np.sum(ac))
                eb_mat[bi, gi] = float(np.sum(ac & (y_u[sl] == 0)))

        rng = np.random.default_rng(202655)
        perms = [rng.permutation(n_blk) for _ in range(200)]

        out[m0] = {}
        for B in (75, 100, 125):
            out[m0][f"B{B}"] = {}
            parts = []
            for sname, stype, fr, wt in schemes:
                sl_s, viol = [], 0
                for pm in perms:
                    ic, it = pm[:B], pm[B:]
                    tau_hat = fast_calibrate_prior(nb_mat[ic], eb_mat[ic], grid, alpha, delta, m_max, stype, fr, wt)
                    te_idx = np.concatenate([blk_slices[p] for p in it])
                    ac = sc_u[te_idx] >= tau_hat
                    na = int(np.sum(ac))
                    err = int(np.sum(ac & (y_u[te_idx] == 0)))
                    r_te = (err / na) if na > 0 else 0.0
                    if r_te > alpha + 1e-12:
                        viol += 1
                    sl_s.append(float(np.mean(ac & (y_u[te_idx] == 1))))
                out[m0][f"B{B}"][sname] = {"mean_S": round(float(np.mean(sl_s)), 4), "viol_200": viol}
                parts.append(f"{sname}={np.mean(sl_s):.3f}({viol}/200)")
            print(f"  WHU {m0:16s} T-area a=.05 B={B:3d}: " + " | ".join(parts), flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    res = {
        "part_c1_mmax_heterogeneity": run_part_c1_mmax_sensitivity(),
        "part_c2a_prior_sensitivity_sim": run_part_c2_prior_sensitivity_sim(),
        "part_c2b_prior_sensitivity_whu": run_part_c2_whu_real(),
    }
    res["wall_sec"] = round(time.perf_counter() - t0, 1)
    out_path = OUT_DIR / "expC_prop5_sensitivity.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path} in {res['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
