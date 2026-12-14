"""Round-6 Pure-CPU Audits on Existing MSD & Cityscapes Feature Caches (Zero Leakage).

Runs three targeted audits addressing major peer-review questions:
  Audit 1 (MSD Strong Domain-CNN Top Tier):
    Evaluates FastLightUNet/SegNetLite -> MidResASPP (3.96M, 2.67ms, 0.863 3D Dice, highest-accuracy
    in-domain CNN) under exact Table IV-A patient-disjoint Block-Betting LTT (200 patients, B_cal=125,
    250 splits, alpha=0.10, delta=0.05) + Exhaustive MidResASPP calibrator audit & stacked-3D Patient-LTT.
  Audit 2 (Theorem 1(1) balanced_subsample Cross-Branch Probability-Scale Audit):
    Compares 4 fit-locked tree predictor calibration modes across Cityscapes (SegNet/MidRes -> DINOv3-L)
    and MSD MRI (SegNet/LightU -> DINOv3-L & SegNet -> MidResASPP):
      (a) Balanced-ET (raw class_weight='balanced_subsample')
      (b) Balanced-ET + Exact Bayes Prior-Odds Inverse (psi_a^{-1} using fit base rate pi_a^fit)
      (c) Balanced-ET + OOF Platt Scaling (2-param logistic fitted on D_fit 4-fold OOF logits)
      (d) Unweighted-ET (class_weight=None, native Bayes posterior scale)
    Reports both branch probability distortion (mean bias, Tail-ECE) and downstream certified yield S.
  Audit 3 (Continuous Bounded-Loss Selective Risk Control: E[l_pi | Acc] <= alpha_cont):
    Implements Theorem 1 + Proposition 5 directly for bounded continuous losses l in [0, 1]:
      - MSD MRI (200 patients, B_cal=125, delta=0.05):
          l_mask = 1 - IoU_WT (empty slices: min(1, FP_mm2 / 150))
          l_area = min(1, |dA_WT| / (200 + 0.50 * A_gt))
      - Cityscapes (130 blocks, B_cal=95, delta=0.10):
          l_mask = 1 - 0.5 * (macro_iou + safety_iou)
    Compares Continuous CD-CAV vs Init-Only, AccGain, ToE, CSD, and Exhaustive VFM, plus behavioral
    contrast against binary contract LTT (near-miss acceptance & catastrophic-error rejection).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "${VOC_SEG_DATA_ROOT:-./data}/src")
sys.path.insert(0, "${VOC_SEG_DATA_ROOT:-./data}/scripts")

from rs_risk_agent.convex_dual_policy import (
    _BLK_BET_FRACS,
    _BLK_BET_WEIGHTS,
    boundary_band_scores,
    certifiable_hinge,
    expected_hinge_gaussian,
    fit_trust_or_escalate_cascade,
    l2d_three_action_scores,
    select_fit_locked_wb_grid,
)
from rs_risk_agent.tmoe_rvnet import compute_ece


def safe_auroc(s: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, np.nan_to_num(s, nan=0.0)))


def tail_ece(p: np.ndarray, y: np.ndarray, thr: float = 0.65) -> float:
    m = p >= thr
    if int(np.sum(m)) < 10:
        return float(compute_ece(p, y))
    return float(compute_ece(p[m], y[m], n_bins=8))


def make_group_kfolds(groups: np.ndarray, k: int = 4) -> np.ndarray:
    uniq = sorted(set(groups.tolist()))
    g_to_f = {g: i % k for i, g in enumerate(uniq)}
    return np.array([g_to_f[g] for g in groups], dtype=np.int64)


def make_et_clf(seed: int, balanced: bool = True) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight=("balanced_subsample" if balanced else None),
        n_jobs=8,
        random_state=seed,
    )


def make_et_reg(seed: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=4, n_jobs=8, random_state=seed)


def prior_odds_inverse(p_bal: np.ndarray, pi_fit: float) -> np.ndarray:
    """Invert class_weight='balanced_subsample' odds warp back onto Bayes posterior scale."""
    pb = np.clip(np.asarray(p_bal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pi = float(np.clip(pi_fit, 1e-4, 1.0 - 1e-4))
    num = pb * pi
    den = num + (1.0 - pb) * (1.0 - pi)
    return np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0)


def fit_platt_oof(p_oof: np.ndarray, y_fit: np.ndarray) -> LogisticRegression:
    z = np.log(np.clip(p_oof, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_oof, 1e-5, 1.0 - 1e-5)).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(z, y_fit.astype(np.int64))
    return lr


def apply_platt(lr: LogisticRegression, p: np.ndarray) -> np.ndarray:
    z = np.log(np.clip(p, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p, 1e-5, 1.0 - 1e-5)).reshape(-1, 1)
    return lr.predict_proba(z)[:, 1]


def fast_wb_calibrate(
    nb_sub: np.ndarray,
    eb_sub: np.ndarray,
    grid_r: np.ndarray,
    alpha: float,
    delta: float,
    m_max: float,
) -> float:
    """Exact Prop. 5 mixture betting calibration (works identically for binary errors or bounded losses in [0,1])."""
    margin_sub = (float(alpha) * nb_sub - eb_sub) / float(m_max)
    lams = _BLK_BET_FRACS / max(1.0 - float(alpha), 1e-9)
    ws = _BLK_BET_WEIGHTS / np.sum(_BLK_BET_WEIGHTS)
    e_thr = 1.0 / max(float(delta), 1e-12)
    best_t = 1.01
    for gi in range(len(grid_r)):
        mv = margin_sub[:, gi]
        lterms = []
        for lam, w in zip(lams, ws):
            fac = 1.0 + lam * mv
            if np.any(fac <= 0.0):
                lterms.append(-np.inf)
            else:
                lterms.append(float(np.log(w) + np.sum(np.log(fac))))
        mx = max(lterms)
        ev = float(np.exp(mx) * sum(np.exp(t - mx) for t in lterms)) if np.isfinite(mx) else 0.0
        if ev >= e_thr:
            best_t = float(grid_r[gi])
        else:
            break
    return best_t


def compute_fpltt_tau_on_fit(
    p0_oof: np.ndarray,
    mu_f: np.ndarray,
    sig_f: np.ndarray,
    p1_oof: np.ndarray,
    y0_f: np.ndarray,
    y1_f: np.ndarray,
    blk_fit: np.ndarray,
    b_cal: int,
    alpha: float,
    delta: float,
    esc_q: float = 0.20,
    n_boot: int = 200,
    seed: int = 202612,
    continuous_loss: bool = False,
) -> Dict[str, Any]:
    """Strictly D_fit-only Self-Consistent Fixed-Point LTT (FP-LTT)."""
    tau0 = (1.0 - alpha) ** 2
    r0 = expected_hinge_gaussian(mu_f, sig_f, tau0) - certifiable_hinge(p0_oof, tau0)
    r0_tb = r0 + 1e-8 * np.linspace(0, 1, len(r0))
    thr = float(np.quantile(r0_tb, 1.0 - esc_q))
    ef = r0_tb >= thr
    fit_sc = np.where(ef, p1_oof, p0_oof)
    fit_err = np.where(ef, y1_f, y0_f) if continuous_loss else (1.0 - np.where(ef, y1_f, y0_f))

    uniq_fb = sorted(set(blk_fit.tolist()))
    fb_idx = [np.where(blk_fit == b)[0] for b in uniq_fb]
    m_max_f = float(max(len(ix) for ix in fb_idx))

    gr = select_fit_locked_wb_grid(fit_sc, n_cal_blocks=b_cal, alpha=alpha, delta=delta)
    nb_f = np.zeros((len(uniq_fb), len(gr)), dtype=np.float64)
    eb_f = np.zeros((len(uniq_fb), len(gr)), dtype=np.float64)
    for bi, ix in enumerate(fb_idx):
        sb, eb = fit_sc[ix], fit_err[ix]
        for gi, tv in enumerate(gr):
            ac = sb >= tv
            nb_f[bi, gi] = float(np.sum(ac))
            eb_f[bi, gi] = float(np.sum(eb[ac]))

    rng = np.random.default_rng(seed)
    taus = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq_fb), size=b_cal)
        t_b = fast_wb_calibrate(nb_f[pick], eb_f[pick], gr, alpha, delta, m_max_f)
        taus.append(t_b)
    taus_a = np.array(taus, dtype=np.float64)
    cert = taus_a <= 1.0
    cert_rate = float(np.mean(cert))
    triggered = bool(cert_rate >= (1.0 - delta))
    tau_fp = float(np.mean(taus_a[cert])) if triggered else tau0
    return {"tau_fp": tau_fp, "tau0": tau0, "cert_rate": cert_rate, "triggered": triggered}


def eval_block_betting_250(
    fit_sc: np.ndarray,
    sd_u: np.ndarray,
    err_u: np.ndarray,
    util_u: np.ndarray,
    ub_indices: List[np.ndarray],
    b_cal: int,
    alpha: float,
    delta: float,
    m_max: float,
    n_splits: int = 250,
    seed: int = 202608,
) -> Dict[str, Any]:
    gr = select_fit_locked_wb_grid(fit_sc, n_cal_blocks=b_cal, alpha=alpha, delta=delta)
    n_blk = len(ub_indices)
    nb_m = np.zeros((n_blk, len(gr)), dtype=np.float64)
    eb_m = np.zeros((n_blk, len(gr)), dtype=np.float64)
    for bi, ix in enumerate(ub_indices):
        sb, eb = sd_u[ix], err_u[ix]
        for gi, tv in enumerate(gr):
            ac = sb >= tv
            nb_m[bi, gi] = float(np.sum(ac))
            eb_m[bi, gi] = float(np.sum(eb[ac]))

    rng = np.random.default_rng(seed)
    s_list, cov_list, r_list = [], [], []
    viol = 0
    for _ in range(n_splits):
        perm = rng.permutation(n_blk)
        ic = perm[:b_cal]
        it = np.concatenate([ub_indices[p] for p in perm[b_cal:]])
        tc = fast_wb_calibrate(nb_m[ic], eb_m[ic], gr, alpha, delta, m_max)
        ac = sd_u[it] >= tc
        na = int(np.sum(ac))
        if na == 0:
            s_list.append(0.0)
            cov_list.append(0.0)
            r_list.append(0.0)
        else:
            sv = float(np.mean(np.where(ac, util_u[it], 0.0)))
            rv = float(np.sum(err_u[it][ac]) / na)
            s_list.append(sv)
            cov_list.append(float(np.mean(ac)))
            r_list.append(rv)
            if rv > alpha + 1e-12:
                viol += 1
    return {
        "mean_S": round(float(np.mean(s_list)), 4),
        "mean_Cov": round(float(np.mean(cov_list)), 4),
        "mean_R": round(float(np.mean(r_list)), 4),
        "viol_250": int(viol),
    }


def load_domain(work_dir: Path, mmap_sub: str, block_key: str, models: List[str]) -> Dict[str, Any]:
    meta = json.loads((work_dir / mmap_sub / "splits_meta.json").read_text(encoding="utf-8"))
    fdir = work_dir / "feature_cache"
    blks = {sp: np.array([str(r[block_key]) for r in meta[sp]]) for sp in ("val_fit", "val_cal", "test")}
    data = {}
    for m in models:
        data[m] = {}
        for sp in ("val_fit", "val_cal", "test"):
            z = np.load(fdir / f"feats_{sp}_{m}.npz")
            d = {k: z[k] for k in z.files}
            d["dual_full"] = np.hstack([d["moments36"], d["topo18"]]).astype(np.float64)
            d["mom_full"] = d["moments36"].astype(np.float64)
            data[m][sp] = d
    return {"blocks": blks, "models": data}


def build_pair_predictions(
    d0: Dict[str, Dict[str, np.ndarray]],
    d1: Dict[str, Dict[str, np.ndarray]],
    blk_fit: np.ndarray,
    ykey: str,
    feat_key: str = "dual_full",
    cal_mode: str = "balanced_raw",
    use_max_p1: bool = True,
) -> Dict[str, Any]:
    """Fit 4-fold OOF and full Stage-1/Stage-2 ExtraTrees predictors under specified calibration mode."""
    f_folds = make_group_kfolds(blk_fit, k=4)
    x0_f, x0_c, x0_t = d0["val_fit"][feat_key], d0["val_cal"][feat_key], d0["test"][feat_key]
    x1_f = np.hstack([x0_f, d1["val_fit"][feat_key]])
    x1_c = np.hstack([x0_c, d1["val_cal"][feat_key]])
    x1_t = np.hstack([x0_t, d1["test"][feat_key]])
    y0_f, y0_c, y0_t = d0["val_fit"][ykey], d0["val_cal"][ykey], d0["test"][ykey]
    y1_f, y1_c, y1_t = d1["val_fit"][ykey], d1["val_cal"][ykey], d1["test"][ykey]

    balanced = (cal_mode != "unweighted_none")
    p0_oof_raw = np.zeros(len(y0_f), dtype=np.float64)
    p1_oof_raw = np.zeros(len(y1_f), dtype=np.float64)
    for kf in range(4):
        va = f_folds == kf
        tr = ~va
        c0 = make_et_clf(11 + kf, balanced=balanced).fit(x0_f[tr], y0_f[tr])
        c1 = make_et_clf(21 + kf, balanced=balanced).fit(x1_f[tr], y1_f[tr])
        p0_oof_raw[va] = c0.predict_proba(x0_f[va])[:, 1]
        p1_oof_raw[va] = c1.predict_proba(x1_f[va])[:, 1]

    c0_full = make_et_clf(51, balanced=balanced).fit(x0_f, y0_f)
    c1_full = make_et_clf(61, balanced=balanced).fit(x1_f, y1_f)
    p0_c_raw, p0_t_raw = c0_full.predict_proba(x0_c)[:, 1], c0_full.predict_proba(x0_t)[:, 1]
    p1_c_raw, p1_t_raw = c1_full.predict_proba(x1_c)[:, 1], c1_full.predict_proba(x1_t)[:, 1]

    if cal_mode == "balanced_prior_inv":
        pi0, pi1 = float(np.mean(y0_f)), float(np.mean(y1_f))
        p0_oof = prior_odds_inverse(p0_oof_raw, pi0)
        p1_oof_b = prior_odds_inverse(p1_oof_raw, pi1)
        p0_c, p0_t = prior_odds_inverse(p0_c_raw, pi0), prior_odds_inverse(p0_t_raw, pi0)
        p1_c_b, p1_t_b = prior_odds_inverse(p1_c_raw, pi1), prior_odds_inverse(p1_t_raw, pi1)
    elif cal_mode == "balanced_platt":
        lr0 = fit_platt_oof(p0_oof_raw, y0_f)
        lr1 = fit_platt_oof(p1_oof_raw, y1_f)
        # Nested OOF Platt for p0_oof / p1_oof to avoid fit leakage
        p0_oof = np.zeros_like(p0_oof_raw)
        p1_oof_b = np.zeros_like(p1_oof_raw)
        for kf in range(4):
            va = f_folds == kf
            tr = ~va
            p0_oof[va] = apply_platt(fit_platt_oof(p0_oof_raw[tr], y0_f[tr]), p0_oof_raw[va])
            p1_oof_b[va] = apply_platt(fit_platt_oof(p1_oof_raw[tr], y1_f[tr]), p1_oof_raw[va])
        p0_c, p0_t = apply_platt(lr0, p0_c_raw), apply_platt(lr0, p0_t_raw)
        p1_c_b, p1_t_b = apply_platt(lr1, p1_c_raw), apply_platt(lr1, p1_t_raw)
    else:
        p0_oof, p1_oof_b = p0_oof_raw, p1_oof_raw
        p0_c, p0_t = p0_c_raw, p0_t_raw
        p1_c_b, p1_t_b = p1_c_raw, p1_t_raw

    if use_max_p1:
        p1_oof = np.maximum(p0_oof, p1_oof_b)
        p1_c = np.maximum(p0_c, p1_c_b)
        p1_t = np.maximum(p0_t, p1_t_b)
    else:
        p1_oof, p1_c, p1_t = p1_oof_b, p1_c_b, p1_t_b

    mu_oof = np.zeros(len(y0_f), dtype=np.float64)
    for kf in range(4):
        va = f_folds == kf
        tr = ~va
        mu_oof[va] = np.clip(make_et_reg(31 + kf).fit(x0_f[tr], p1_oof[tr]).predict(x0_f[va]), 0.0, 1.0)
    reg_mu = make_et_reg(71).fit(x0_f, p1_oof)
    mu_f = np.clip(reg_mu.predict(x0_f), 0.0, 1.0)
    mu_c = np.clip(reg_mu.predict(x0_c), 0.0, 1.0)
    mu_t = np.clip(reg_mu.predict(x0_t), 0.0, 1.0)
    reg_sig = make_et_reg(72).fit(x0_f, np.abs(p1_oof - mu_oof) * math.sqrt(math.pi / 2.0))
    sig_f = np.clip(reg_sig.predict(x0_f), 0.025, 0.30)
    sig_c = np.clip(reg_sig.predict(x0_c), 0.025, 0.30)
    sig_t = np.clip(reg_sig.predict(x0_t), 0.025, 0.30)

    # Branch scale diagnostics on unseen test split (using raw/calibrated branch scores before max)
    diag = {
        "m0_base_rate": round(float(np.mean(y0_t)), 4),
        "m1_base_rate": round(float(np.mean(y1_t)), 4),
        "m0_mean_score": round(float(np.mean(p0_t)), 4),
        "m1_mean_score": round(float(np.mean(p1_t_b)), 4),
        "m0_bias": round(float(np.mean(p0_t) - np.mean(y0_t)), 4),
        "m1_bias": round(float(np.mean(p1_t_b) - np.mean(y1_t)), 4),
        "m0_tail_ece": round(tail_ece(p0_t, y0_t), 4),
        "m1_tail_ece": round(tail_ece(p1_t_b, y1_t), 4),
        "m0_auroc": round(safe_auroc(p0_t, y0_t), 4),
        "m1_auroc": round(safe_auroc(p1_t_b, y1_t), 4),
    }
    return {
        "p0_oof": p0_oof, "p1_oof": p1_oof, "p1_oof_standalone": p1_oof_b,
        "p0_c": p0_c, "p0_t": p0_t, "p1_c": p1_c, "p1_t": p1_t,
        "p1_c_standalone": p1_c_b, "p1_t_standalone": p1_t_b,
        "y0_f": y0_f, "y0_c": y0_c, "y0_t": y0_t,
        "y1_f": y1_f, "y1_c": y1_c, "y1_t": y1_t,
        "mu_f": mu_f, "mu_c": mu_c, "mu_t": mu_t,
        "sig_f": sig_f, "sig_c": sig_c, "sig_t": sig_t,
        "diag": diag,
    }


def run_pair_methods(
    pr: Dict[str, Any],
    blk_fit: np.ndarray,
    blk_unseen: np.ndarray,
    b_cal: int,
    alpha: float,
    delta: float,
    esc_q: float = 0.20,
) -> Dict[str, Any]:
    uniq_ub = sorted(set(blk_unseen.tolist()))
    ub_idx = [np.where(blk_unseen == b)[0] for b in uniq_ub]
    m_max = float(max(len(ix) for ix in ub_idx))

    p0_oof, p1_oof = pr["p0_oof"], pr["p1_oof"]
    p0_u = np.concatenate([pr["p0_c"], pr["p0_t"]])
    p1_u = np.concatenate([pr["p1_c"], pr["p1_t"]])
    p1_st_u = np.concatenate([pr["p1_c_standalone"], pr["p1_t_standalone"]])
    y0_u = np.concatenate([pr["y0_c"], pr["y0_t"]])
    y1_u = np.concatenate([pr["y1_c"], pr["y1_t"]])
    mu_u = np.concatenate([pr["mu_c"], pr["mu_t"]])
    sig_u = np.concatenate([pr["sig_c"], pr["sig_t"]])

    tau0 = (1.0 - alpha) ** 2
    fp = compute_fpltt_tau_on_fit(
        p0_oof, pr["mu_f"], pr["sig_f"], p1_oof, pr["y0_f"], pr["y1_f"],
        blk_fit, b_cal=b_cal, alpha=alpha, delta=delta, esc_q=esc_q,
    )
    tau_fp = fp["tau_fp"]
    toe_tau = fit_trust_or_escalate_cascade(p0_oof, p1_oof, pr["y0_f"], pr["y1_f"], alpha=alpha, delta=0.10, esc_rate=esc_q)["tau_trust_star"]

    routers = {
        "Init_Only": None,
        "Exh_Top": "ALL",
        "AccGain": (pr["mu_f"] - p0_oof, mu_u - p0_u),
        "TrustOrEscalate": (boundary_band_scores(p0_oof, toe_tau), boundary_band_scores(p0_u, toe_tau)),
        "CSD": (l2d_three_action_scores(p0_oof, pr["mu_f"], alpha=alpha, cost_penalty=0.04)[0],
                l2d_three_action_scores(p0_u, mu_u, alpha=alpha, cost_penalty=0.04)[0]),
        "CD_CAV_tau0": (expected_hinge_gaussian(pr["mu_f"], pr["sig_f"], tau0) - certifiable_hinge(p0_oof, tau0),
                        expected_hinge_gaussian(mu_u, sig_u, tau0) - certifiable_hinge(p0_u, tau0)),
        "CD_CAV_FP": (expected_hinge_gaussian(pr["mu_f"], pr["sig_f"], tau_fp) - certifiable_hinge(p0_oof, tau_fp),
                      expected_hinge_gaussian(mu_u, sig_u, tau_fp) - certifiable_hinge(p0_u, tau_fp)),
    }

    res: Dict[str, Any] = {"fp_meta": fp, "diag": pr["diag"], "methods": {}}
    for rn, spec in routers.items():
        if spec is None:
            fit_sc, sdu, ydu = p0_oof, p0_u, y0_u
        elif spec == "ALL":
            fit_sc, sdu, ydu = pr["p1_oof_standalone"], p1_st_u, y1_u
        else:
            rf, ru = spec
            rf_tb = rf + 1e-8 * np.linspace(0, 1, len(rf))
            ru_tb = ru + 1e-8 * np.linspace(0, 1, len(ru))
            thr = float(np.quantile(rf_tb, 1.0 - esc_q))
            ef, eu = rf_tb >= thr, ru_tb >= thr
            fit_sc = np.where(ef, p1_oof, p0_oof)
            sdu = np.where(eu, p1_u, p0_u)
            ydu = np.where(eu, y1_u, y0_u)
        res["methods"][rn] = eval_block_betting_250(
            fit_sc, sdu, 1.0 - ydu.astype(np.float64), ydu.astype(np.float64),
            ub_idx, b_cal=b_cal, alpha=alpha, delta=delta, m_max=m_max,
        )
    return res


def run_continuous_loss_audit(
    domain_name: str,
    d0: Dict[str, Dict[str, np.ndarray]],
    d1: Dict[str, Dict[str, np.ndarray]],
    blk_fit: np.ndarray,
    blk_unseen: np.ndarray,
    loss_fn,
    b_cal: int,
    alphas: List[float],
    delta: float,
    esc_q: float = 0.20,
    near_miss_fn=None,
    severe_fn=None,
) -> Dict[str, Any]:
    """Exact Theorem 1 + Prop. 5 bounded continuous-loss selective risk control E[l_pi | Acc] <= alpha_cont."""
    f_folds = make_group_kfolds(blk_fit, k=4)
    x0_f, x0_c, x0_t = d0["val_fit"]["mom_full"], d0["val_cal"]["mom_full"], d0["test"]["mom_full"]
    x1_f = np.hstack([x0_f, d1["val_fit"]["mom_full"]])
    x1_c = np.hstack([x0_c, d1["val_cal"]["mom_full"]])
    x1_t = np.hstack([x0_t, d1["test"]["mom_full"]])

    l0_f, l0_c, l0_t = loss_fn(d0["val_fit"]), loss_fn(d0["val_cal"]), loss_fn(d0["test"])
    l1_f, l1_c, l1_t = loss_fn(d1["val_fit"]), loss_fn(d1["val_cal"]), loss_fn(d1["test"])
    u0_f, u1_f = 1.0 - l0_f, 1.0 - l1_f

    # Predict expected quality q_a = 1 - E[l_a | x] in [0, 1] using ExtraTreesRegressor strictly on D_fit
    q0_oof = np.zeros(len(u0_f), dtype=np.float64)
    q1_oof_b = np.zeros(len(u1_f), dtype=np.float64)
    for kf in range(4):
        va = f_folds == kf
        tr = ~va
        q0_oof[va] = np.clip(make_et_reg(111 + kf).fit(x0_f[tr], u0_f[tr]).predict(x0_f[va]), 0.0, 1.0)
        q1_oof_b[va] = np.clip(make_et_reg(121 + kf).fit(x1_f[tr], u1_f[tr]).predict(x1_f[va]), 0.0, 1.0)

    r0_full = make_et_reg(151).fit(x0_f, u0_f)
    r1_full = make_et_reg(161).fit(x1_f, u1_f)
    q0_c = np.clip(r0_full.predict(x0_c), 0.0, 1.0)
    q0_t = np.clip(r0_full.predict(x0_t), 0.0, 1.0)
    q1_c_b = np.clip(r1_full.predict(x1_c), 0.0, 1.0)
    q1_t_b = np.clip(r1_full.predict(x1_t), 0.0, 1.0)

    q1_oof = np.maximum(q0_oof, q1_oof_b)
    q1_c = np.maximum(q0_c, q1_c_b)
    q1_t = np.maximum(q0_t, q1_t_b)

    mu_oof = np.zeros(len(u0_f), dtype=np.float64)
    for kf in range(4):
        va = f_folds == kf
        tr = ~va
        mu_oof[va] = np.clip(make_et_reg(131 + kf).fit(x0_f[tr], q1_oof[tr]).predict(x0_f[va]), 0.0, 1.0)
    reg_mu = make_et_reg(171).fit(x0_f, q1_oof)
    mu_f = np.clip(reg_mu.predict(x0_f), 0.0, 1.0)
    mu_c = np.clip(reg_mu.predict(x0_c), 0.0, 1.0)
    mu_t = np.clip(reg_mu.predict(x0_t), 0.0, 1.0)
    reg_sig = make_et_reg(172).fit(x0_f, np.abs(q1_oof - mu_oof) * math.sqrt(math.pi / 2.0))
    sig_f = np.clip(reg_sig.predict(x0_f), 0.015, 0.30)
    sig_c = np.clip(reg_sig.predict(x0_c), 0.015, 0.30)
    sig_t = np.clip(reg_sig.predict(x0_t), 0.015, 0.30)

    q0_u = np.concatenate([q0_c, q0_t])
    q1_u = np.concatenate([q1_c, q1_t])
    q1_st_u = np.concatenate([q1_c_b, q1_t_b])
    l0_u = np.concatenate([l0_c, l0_t])
    l1_u = np.concatenate([l1_c, l1_t])
    mu_u = np.concatenate([mu_c, mu_t])
    sig_u = np.concatenate([sig_c, sig_t])

    uniq_ub = sorted(set(blk_unseen.tolist()))
    ub_idx = [np.where(blk_unseen == b)[0] for b in uniq_ub]
    m_max = float(max(len(ix) for ix in ub_idx))

    out = {
        "domain": domain_name,
        "mean_l0_test": round(float(np.mean(l0_t)), 4),
        "mean_l1_test": round(float(np.mean(l1_t)), 4),
        "alphas": {},
    }
    for alpha in alphas:
        tau0 = (1.0 - alpha) ** 2
        fp = compute_fpltt_tau_on_fit(
            q0_oof, mu_f, sig_f, q1_oof, l0_f, l1_f,
            blk_fit, b_cal=b_cal, alpha=alpha, delta=delta, esc_q=esc_q, continuous_loss=True,
        )
        tau_fp = fp["tau_fp"]
        routers = {
            "Init_Only": None,
            "Exh_VFM": "ALL",
            "AccGain": (mu_f - q0_oof, mu_u - q0_u),
            "CSD": (l2d_three_action_scores(q0_oof, mu_f, alpha=alpha, cost_penalty=0.04)[0],
                    l2d_three_action_scores(q0_u, mu_u, alpha=alpha, cost_penalty=0.04)[0]),
            "CD_CAV_tau0": (expected_hinge_gaussian(mu_f, sig_f, tau0) - certifiable_hinge(q0_oof, tau0),
                            expected_hinge_gaussian(mu_u, sig_u, tau0) - certifiable_hinge(q0_u, tau0)),
            "CD_CAV_FP": (expected_hinge_gaussian(mu_f, sig_f, tau_fp) - certifiable_hinge(q0_oof, tau_fp),
                          expected_hinge_gaussian(mu_u, sig_u, tau_fp) - certifiable_hinge(q0_u, tau_fp)),
        }
        a_res: Dict[str, Any] = {"fp_meta": fp, "methods": {}}
        for rn, spec in routers.items():
            if spec is None:
                fit_sc, sdu, lu = q0_oof, q0_u, l0_u
                eu = np.zeros(len(q0_u), dtype=bool)
            elif spec == "ALL":
                fit_sc, sdu, lu = q1_oof_b, q1_st_u, l1_u
                eu = np.ones(len(q0_u), dtype=bool)
            else:
                rf, ru = spec
                rf_tb = rf + 1e-8 * np.linspace(0, 1, len(rf))
                ru_tb = ru + 1e-8 * np.linspace(0, 1, len(ru))
                thr = float(np.quantile(rf_tb, 1.0 - esc_q))
                ef, eu = rf_tb >= thr, ru_tb >= thr
                fit_sc = np.where(ef, q1_oof, q0_oof)
                sdu = np.where(eu, q1_u, q0_u)
                lu = np.where(eu, l1_u, l0_u)
            st = eval_block_betting_250(
                fit_sc, sdu, lu, 1.0 - lu,
                ub_idx, b_cal=b_cal, alpha=alpha, delta=delta, m_max=m_max,
            )
            # Behavioral audit on canonical split (val_cal -> test) for CD_CAV_FP
            if rn == "CD_CAV_FP" and near_miss_fn is not None:
                n_c = len(q0_c)
                blk_c = blk_unseen[:n_c]
                uc = sorted(set(blk_c.tolist()))
                gr = select_fit_locked_wb_grid(fit_sc, n_cal_blocks=len(uc), alpha=alpha, delta=delta)
                nb_c = np.zeros((len(uc), len(gr)))
                eb_c = np.zeros((len(uc), len(gr)))
                for bi, b in enumerate(uc):
                    ix = np.where(blk_c == b)[0]
                    for gi, tv in enumerate(gr):
                        ac = sdu[ix] >= tv
                        nb_c[bi, gi] = float(np.sum(ac))
                        eb_c[bi, gi] = float(np.sum(lu[ix][ac]))
                m_c = float(max(int(np.sum(blk_c == b)) for b in uc))
                tc_can = fast_wb_calibrate(nb_c, eb_c, gr, alpha, delta, m_c)
                ac_te = sdu[n_c:] >= tc_can
                eu_te = eu[n_c:]
                nm_arr = np.where(eu_te, near_miss_fn(d1["test"]), near_miss_fn(d0["test"]))
                sev_arr = np.where(eu_te, severe_fn(d1["test"]), severe_fn(d0["test"]))
                na_te = max(int(np.sum(ac_te)), 1)
                st["canon_near_miss_acc_rate"] = round(float(np.mean(ac_te[nm_arr])) if np.any(nm_arr) else 0.0, 4)
                st["canon_severe_in_acc_rate"] = round(float(np.sum(ac_te & sev_arr) / na_te), 4)
                st["canon_severe_base_rate"] = round(float(np.mean(sev_arr)), 4)
            a_res["methods"][rn] = st
        out["alphas"][f"{alpha:.2f}"] = a_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    msd_dir = Path("${VOC_SEG_DATA_ROOT:-./data}/runs/msd_braintumour_general")
    cs_dir = Path("${VOC_SEG_DATA_ROOT:-./data}/runs/cityscapes_general")

    msd = load_domain(msd_dir, "mmap_256x256", "patient_id",
                      ["msd_fast_light_unet", "msd_segnet_lite", "msd_mid_resaspp", "msd_dinov3_vitl_halora"])
    cs_d = load_domain(cs_dir, "mmap_256x512", "block_id",
                       ["cs_segnet_lite", "cs_mid_resaspp", "cs_dinov3_vitl_halora"])

    msd_blk_fit = msd["blocks"]["val_fit"]
    msd_blk_u = np.concatenate([msd["blocks"]["val_cal"], msd["blocks"]["test"]])
    cs_blk_fit = cs_d["blocks"]["val_fit"]
    cs_blk_u = np.concatenate([cs_d["blocks"]["val_cal"], cs_d["blocks"]["test"]])

    results: Dict[str, Any] = {}

    # =========================================================================
    # AUDIT 1: MSD Strong Domain-CNN Top Tier (-> MidResASPP)
    # =========================================================================
    print("=== AUDIT 1: MSD Strong Domain-CNN Top Tier (-> MidResASPP) ===", flush=True)
    a1: Dict[str, Any] = {}
    for m0_name in ("msd_fast_light_unet", "msd_segnet_lite"):
        for task, yk in (("T_mask", "Y_mask"), ("T_area", "Y_area")):
            key = f"{m0_name}__to__msd_mid_resaspp__{task}"
            pr = build_pair_predictions(msd["models"][m0_name], msd["models"]["msd_mid_resaspp"], msd_blk_fit, yk)
            r = run_pair_methods(pr, msd_blk_fit, msd_blk_u, b_cal=125, alpha=0.10, delta=0.05)
            a1[key] = r
            ms = r["methods"]
            print(f"  {key}: Init={ms['Init_Only']['mean_S']:.3f} ExhMid={ms['Exh_Top']['mean_S']:.3f} "
                  f"AccG={ms['AccGain']['mean_S']:.3f} ToE={ms['TrustOrEscalate']['mean_S']:.3f} "
                  f"CSD={ms['CSD']['mean_S']:.3f} CDCAV={ms['CD_CAV_FP']['mean_S']:.3f} "
                  f"(viol={ms['CD_CAV_FP']['viol_250']}/250, AUROC m0={r['diag']['m0_auroc']:.3f} vs Mid={r['diag']['m1_auroc']:.3f})", flush=True)
    results["audit1_msd_strong_cnn_top_tier"] = a1

    # =========================================================================
    # AUDIT 2: Theorem 1(1) balanced_subsample Cross-Branch Probability-Scale Audit
    # =========================================================================
    print("\n=== AUDIT 2: balanced_subsample Cross-Branch Scale Audit ===", flush=True)
    a2: Dict[str, Any] = {}
    audit2_specs = [
        ("CS_SegNet_DINO_Tmask", cs_d, "cs_segnet_lite", "cs_dinov3_vitl_halora", "Y_mask", cs_blk_fit, cs_blk_u, 95, 0.10, 0.10),
        ("CS_SegNet_DINO_Tarea", cs_d, "cs_segnet_lite", "cs_dinov3_vitl_halora", "Y_area", cs_blk_fit, cs_blk_u, 95, 0.10, 0.10),
        ("CS_MidRes_DINO_Tmask", cs_d, "cs_mid_resaspp", "cs_dinov3_vitl_halora", "Y_mask", cs_blk_fit, cs_blk_u, 95, 0.10, 0.10),
        ("CS_MidRes_DINO_Tarea", cs_d, "cs_mid_resaspp", "cs_dinov3_vitl_halora", "Y_area", cs_blk_fit, cs_blk_u, 95, 0.10, 0.10),
        ("MSD_SegNet_DINO_Tmask", msd, "msd_segnet_lite", "msd_dinov3_vitl_halora", "Y_mask", msd_blk_fit, msd_blk_u, 125, 0.10, 0.05),
        ("MSD_SegNet_DINO_Tarea", msd, "msd_segnet_lite", "msd_dinov3_vitl_halora", "Y_area", msd_blk_fit, msd_blk_u, 125, 0.10, 0.05),
        ("MSD_LightU_DINO_Tmask", msd, "msd_fast_light_unet", "msd_dinov3_vitl_halora", "Y_mask", msd_blk_fit, msd_blk_u, 125, 0.10, 0.05),
        ("MSD_LightU_DINO_Tarea", msd, "msd_fast_light_unet", "msd_dinov3_vitl_halora", "Y_area", msd_blk_fit, msd_blk_u, 125, 0.10, 0.05),
    ]
    for tag, dom, m0n, m1n, yk, bf, bu, bcal, alp, dlt in audit2_specs:
        a2[tag] = {}
        line_parts = []
        for mode in ("balanced_raw", "balanced_prior_inv", "balanced_platt", "unweighted_none"):
            pr = build_pair_predictions(dom["models"][m0n], dom["models"][m1n], bf, yk, cal_mode=mode)
            r = run_pair_methods(pr, bf, bu, b_cal=bcal, alpha=alp, delta=dlt)
            a2[tag][mode] = r
            d = r["diag"]
            ms = r["methods"]
            line_parts.append(
                f"{mode}:S_FP={ms['CD_CAV_FP']['mean_S']:.3f}(v={ms['CD_CAV_FP']['viol_250']},tau={r['fp_meta']['tau_fp']:.2f},"
                f"bias={d['m0_bias']:+.2f}/{d['m1_bias']:+.2f},AccG={ms['AccGain']['mean_S']:.3f})"
            )
        print(f"  {tag} | " + " | ".join(line_parts), flush=True)
    results["audit2_balanced_subsample_scale_shift"] = a2

    # =========================================================================
    # AUDIT 3: Continuous Bounded-Loss Selective Risk Control E[l_pi | Acc] <= alpha_cont
    # =========================================================================
    print("\n=== AUDIT 3: Continuous Bounded-Loss Selective Risk Control ===", flush=True)
    def msd_l_mask(sp_d):
        empty = sp_d["wt_gt_mm2"] < 1e-6
        l_ne = np.clip(1.0 - sp_d["wt_iou"], 0.0, 1.0)
        l_em = np.clip(sp_d["wt_err_mm2"] / 150.0, 0.0, 1.0)
        return np.where(empty, l_em, l_ne).astype(np.float64)

    def msd_l_area(sp_d):
        tol_scale = 200.0 + 0.50 * np.maximum(sp_d["wt_gt_mm2"], 0.0)
        return np.clip(np.abs(sp_d["wt_err_mm2"]) / tol_scale, 0.0, 1.0).astype(np.float64)

    def msd_near_miss_mask(sp_d):
        # Borderline near-misses failing binary IoU>=0.70 yet close (0.60<=IoU<0.70)
        return (sp_d["wt_gt_mm2"] >= 1e-6) & (sp_d["wt_iou"] >= 0.60) & (sp_d["wt_iou"] < 0.70)

    def msd_severe_mask(sp_d):
        return (sp_d["wt_gt_mm2"] >= 1e-6) & (sp_d["wt_iou"] < 0.30)

    def cs_l_mask(sp_d):
        return np.clip(1.0 - 0.5 * (sp_d["macro_iou"] + sp_d["safety_iou"]), 0.0, 1.0).astype(np.float64)

    def cs_near_miss_mask(sp_d):
        return (sp_d["Y_mask"] == 0) & (sp_d["macro_iou"] >= 0.52) & (sp_d["safety_iou"] >= 0.60)

    def cs_severe_mask(sp_d):
        return (sp_d["macro_iou"] < 0.45) | (sp_d["safety_iou"] < 0.45)

    a3 = {}
    a3["MSD_SegNet_DINO_cont_mask"] = run_continuous_loss_audit(
        "MSD_SegNet_DINO_cont_mask", msd["models"]["msd_segnet_lite"], msd["models"]["msd_dinov3_vitl_halora"],
        msd_blk_fit, msd_blk_u, msd_l_mask, b_cal=125, alphas=[0.10, 0.15], delta=0.05,
        near_miss_fn=msd_near_miss_mask, severe_fn=msd_severe_mask,
    )
    a3["MSD_SegNet_DINO_cont_area"] = run_continuous_loss_audit(
        "MSD_SegNet_DINO_cont_area", msd["models"]["msd_segnet_lite"], msd["models"]["msd_dinov3_vitl_halora"],
        msd_blk_fit, msd_blk_u, msd_l_area, b_cal=125, alphas=[0.10, 0.15], delta=0.05,
    )
    a3["CS_SegNet_DINO_cont_mask"] = run_continuous_loss_audit(
        "CS_SegNet_DINO_cont_mask", cs_d["models"]["cs_segnet_lite"], cs_d["models"]["cs_dinov3_vitl_halora"],
        cs_blk_fit, cs_blk_u, cs_l_mask, b_cal=95, alphas=[0.20, 0.25], delta=0.10,
        near_miss_fn=cs_near_miss_mask, severe_fn=cs_severe_mask,
    )
    for k, v in a3.items():
        print(f"  {k} (mean l0={v['mean_l0_test']:.3f}, l1={v['mean_l1_test']:.3f}):", flush=True)
        for ak, av in v["alphas"].items():
            ms = av["methods"]
            print(f"    alpha={ak}: Init={ms['Init_Only']['mean_S']:.3f}(Cov={ms['Init_Only']['mean_Cov']:.3f}) "
                  f"AccG={ms['AccGain']['mean_S']:.3f} CSD={ms['CSD']['mean_S']:.3f} "
                  f"CDCAV_FP={ms['CD_CAV_FP']['mean_S']:.3f}(Cov={ms['CD_CAV_FP']['mean_Cov']:.3f},R={ms['CD_CAV_FP']['mean_R']:.3f},v={ms['CD_CAV_FP']['viol_250']}) "
                  f"ExhVFM={ms['Exh_VFM']['mean_S']:.3f}", flush=True)
    results["audit3_continuous_bounded_loss"] = a3
    results["wall_sec"] = round(time.perf_counter() - t0, 1)

    out_p = Path("${VOC_SEG_DATA_ROOT:-./data}/runs/round6_cpu_audits_dyt.json")
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_p} in {results['wall_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
