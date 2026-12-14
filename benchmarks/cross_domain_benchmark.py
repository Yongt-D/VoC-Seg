"""Step 2 & P1-5 Unified Cross-Domain General-Vision Benchmark Suite
(`Autonomous Driving: Cityscapes 19-Class` + `3D Medical MRI: MSD Task01_BrainTumour`).

Evaluates the complete theoretical and algorithmic pipeline on both newly trained
5-tier heterogeneous model pools (`FastLightUNet`, `SegNetLite`, `MidResASPP`,
`DINOv3-ViT-S/16`, `DINOv3-ViT-L/16-HALoRA`):
  1. Dual-Geometry Error Detection (Propositions 1 & 2):
     Task disagreement (`T-mask` vs `T-area`), unsupervised confidence inversion vs
     zero-training Block-Bias ratio, and supervised `Legacy-14` vs `Moments-36` vs
     `Simple-Topo@0.5` vs `Dual-Geometry 54d` AUROC across all 10 models (completing
     the 26-spoke Cross-Domain Polar Radar alongside 16 Earth Observation models!).
  2. 4-State `TMoE-RVNet` (`S4-HCal`) Coherence, Calibration, & On-Demand `Lazy-PH`:
     Fréchet violation rate (`0.0%` vs independent heads), H-Calibration ECE & Tail-ECE,
     and matched-budget `No-PH` vs `Simple-Topo@0.5` vs `Full-PH` vs `Lazy-PH`.
  3. Two-Stage & 5-Tier `K-Pool` Routing + Action-Valuation & Strong Deferral Baselines:
     Compares `CD-CAV` & `Cal-CD-CAV` against `Init-Only`, `Conf-Casc`, `DOCTOR-g`,
     `CPS-SetSize`, `AccGain`, `Jitkrittum-PostHoc`, `Boundary-Band`, `Trust-or-Escalate`,
     `L2D`, `Mean-Only Hinge`, `Direct Hinge Reg`, and `Marginal-CRC`.
  4. Cluster-Valid `Block-Betting LTT` (Proposition 4) Across Video Sequences & 3D Patients:
     - Cityscapes: 130 disjoint street-drive blocks across 7 unseen cities (`val_cal` + `test`)
     - MSD BrainTumour: 200 genuinely independent 3D MRI patients (`100 val_cal + 100 test`)
       evaluated without replacement across `B_cal in {50, 75, 100, 125, 150}` and
       `delta in {0.05, 0.10, 0.20}` with exact Shapley decomposition!
  5. Counterfactual `T-mask <-> T-area` Route Swap + Orthogonal TTA VOI (Theorem 2).
  6. Live Uncached End-to-End GPU Streaming Inference Benchmark (`P1-5`):
     Streams raw test scenes `bs=1` on GPU (`m_0` -> online moments + `Lazy-PH` ->
     TorchScript `TMoE-RVNet` -> conditional `DINOv3-ViT-L/16-HALoRA`) vs exhaustive
     `DINOv3-ViT-L/16`, measuring true end-to-end wall-clock latency (ms/scene & FPS).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from rs_risk_agent.convex_dual_policy import (  # noqa: E402
    _BLK_BET_FRACS,
    _BLK_BET_WEIGHTS,
    boundary_band_scores,
    calibrate_joint_pipeline_ltt,
    certifiable_hinge,
    decompose_cascade_yield_rigorous,
    estimate_expected_ltt_tau_on_fit,
    exact_voi_orthogonal_decomposition,
    expected_hinge_gaussian,
    fit_trust_or_escalate_cascade,
    l2d_three_action_scores,
    mean_only_hinge_scores,
    select_fit_locked_wb_grid,
    select_optimal_pool_actions,
)
from rs_risk_agent.tmoe_rvnet import (  # noqa: E402
    compute_ece,
    compute_frechet_violations,
    predict_tmoe_rvnet,
    train_tmoe_rvnet,
)


def safe_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, np.nan_to_num(s, nan=0.0, posinf=1e6, neginf=-1e6)))


def upper_tail_ece(probs: np.ndarray, y: np.ndarray, thr: float = 0.65, n_bins: int = 8) -> float:
    m = probs >= thr
    if int(np.sum(m)) < 10:
        return float(compute_ece(probs, y))
    return float(compute_ece(probs[m], y[m], n_bins=n_bins))


def make_et_clf(seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=8, random_state=seed
    )


def make_et_reg(seed: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=4, n_jobs=8, random_state=seed)


def make_group_kfolds(groups: np.ndarray, k: int = 4) -> np.ndarray:
    uniq = sorted(set(groups.tolist()))
    g_to_f = {g: idx % k for idx, g in enumerate(uniq)}
    return np.array([g_to_f[g] for g in groups], dtype=np.int64)


def oracle_equal_risk_yield(sc: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[float, float, float]:
    order = np.argsort(sc)[::-1]
    s_ord = sc[order]
    err_ord = (1 - y[order]).astype(np.float64)
    cum_err = np.cumsum(err_ord)
    ks = np.arange(1, len(sc) + 1, dtype=np.float64)
    valid = np.where((cum_err / ks) <= alpha + 1e-12)[0]
    if len(valid) == 0:
        return 0.0, 0.0, 1.01
    tau_star = float(s_ord[int(valid[-1])])
    acc = sc >= tau_star
    na = int(np.sum(acc))
    if na == 0:
        return 0.0, 0.0, 1.01
    return float(np.mean(acc & (y == 1))), float(np.sum(acc & (y == 0)) / na), tau_star


def marginal_crc_threshold(sc_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> float:
    """Marginal Conformal Risk Control (Angelopoulos et al., ICLR 2024): bounds E[1[Acc]*(1-Y)] <= alpha."""
    n = len(sc_cal)
    grid = np.linspace(0.99, 0.05, 190)
    best_t = 1.01
    for t in grid:
        emp_marg = (float(np.sum((sc_cal >= t) & (y_cal == 0))) + 1.0) / float(n + 1)
        if emp_marg <= alpha:
            best_t = float(t)
        else:
            break
    return best_t


def fast_wb_calibrate(
    nb_sub: np.ndarray,
    eb_sub: np.ndarray,
    grid_r: np.ndarray,
    alpha: float,
    delta: float,
    m_max: float,
) -> float:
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


def load_domain_pool(
    work_dir: Path,
    mmap_subdir: str,
    summary_filename: str,
    model_names: List[str],
    block_key: str,
) -> Dict[str, Any]:
    summary = json.loads((work_dir / summary_filename).read_text(encoding="utf-8"))
    splits_meta = json.loads((work_dir / mmap_subdir / "splits_meta.json").read_text(encoding="utf-8"))
    feat_dir = work_dir / "feature_cache"

    blocks = {
        sp: np.array([str(r[block_key]) for r in splits_meta[sp]])
        for sp in ("val_fit", "val_cal", "test")
    }

    models_data: Dict[str, Dict[str, Any]] = {}
    for m in model_names:
        m_entry: Dict[str, Any] = {
            "gpu_ms": float(summary["models"][m]["gpu_ms_median"]),
            "params_M": float(summary["models"][m]["params_M"]),
            "splits": {},
        }
        for sp in ("val_fit", "val_cal", "test"):
            z = np.load(feat_dir / f"feats_{sp}_{m}.npz")
            d_sp = {k: z[k] for k in z.files}
            d_sp["sp5"] = np.load(feat_dir / f"sp5_{sp}_{m}.npy")
            # Note: `moments36` (36d) = [legacy14 (14d), prop1_moments (22d)]
            d_sp["mom_full"] = d_sp["moments36"].astype(np.float64)
            d_sp["mom_cc"] = np.hstack([d_sp["moments36"], d_sp["cc8"]]).astype(np.float64)
            d_sp["dual_full"] = np.hstack([d_sp["moments36"], d_sp["topo18"]]).astype(np.float64)
            m_entry["splits"][sp] = d_sp
        models_data[m] = m_entry

    return {"summary": summary, "blocks": blocks, "models": models_data}


def evaluate_domain(
    domain_name: str,
    pool: Dict[str, Any],
    model_order: List[str],
    pair_list: List[Tuple[str, str]],
    b_cal_grid: Sequence[int],
    device: str,
) -> Dict[str, Any]:
    blocks = pool["blocks"]
    models = pool["models"]
    f_folds = make_group_kfolds(blocks["val_fit"], k=4)
    m_strong = model_order[-1]

    out: Dict[str, Any] = {
        "domain": domain_name,
        "exp1_dual_geometry_auroc": {},
        "exp2_tmoe_coherence_and_lazy_ph": {},
        "exp3_pair_routing_and_baselines": {},
        "exp4_kpool_5tier": {},
        "exp5_block_betting_multidelta": {},
        "exp6_route_swap_and_tta_voi": {},
    }

    # -------------------------------------------------------------------------
    # EXP 1: Dual-Geometry Error-Detection AUROC (Propositions 1 & 2) across all 5 models
    # -------------------------------------------------------------------------
    is_cs = "Cityscapes" in domain_name
    for m in model_order:
        sf = models[m]["splits"]["val_fit"]
        st = models[m]["splits"]["test"]
        # Unsupervised proxies on test:
        #   Cityscapes: legacy14[0]=mean_top1, legacy14[9]=macro_sdc; moments36[14:24]=multi-scale block bias
        #   MSD MRI   : legacy14[0]=sdc_wt, legacy14[3]=mean_top1; moments36[14:26]=mm^2 signed/block bias
        if is_cs:
            sdc_err_score = 1.0 - 0.5 * (st["legacy14"][:, 0] + st["legacy14"][:, 9])
            blk_cols = slice(14, 24)
        else:
            sdc_err_score = 1.0 - 0.5 * (st["legacy14"][:, 0] + st["legacy14"][:, 3])
            blk_cols = slice(14, 26)
        blk_bias_fit = StandardScaler().fit(sf["moments36"][:, blk_cols])
        unsup_blk = np.linalg.norm(blk_bias_fit.transform(st["moments36"][:, blk_cols]), axis=1)

        err_mask = 1 - st["Y_mask"]
        err_area = 1 - st["Y_area"]

        # Supervised ExtraTrees error-detection AUROC (predicting failure 1 - Y, matching Fig. 3 radar!)
        auroc_row: Dict[str, Any] = {
            "params_M": models[m]["params_M"],
            "gpu_ms": models[m]["gpu_ms"],
            "pass_mask_test": float(np.mean(st["Y_mask"])),
            "pass_area_test": float(np.mean(st["Y_area"])),
            "pass_joint_test": float(np.mean(st["Y_joint"])),
            "task_disagree_pct": float(np.mean(st["Y_mask"] != st["Y_area"]) * 100.0),
            "unsup_T_mask_conf_auroc": safe_auroc(sdc_err_score, err_mask),
            "unsup_T_area_conf_auroc": safe_auroc(sdc_err_score, err_area),
            "unsup_T_area_blkbias_auroc": safe_auroc(unsup_blk, err_area),
        }
        for feat_tag, fk in (
            ("Legacy14", "legacy14"),
            ("Moments36", "mom_full"),
            ("Moments_SimpleCC44", "mom_cc"),
            ("DualGeom54", "dual_full"),
        ):
            for t_tag, yk in (("T_mask", "Y_mask"), ("T_area", "Y_area"), ("joint", "Y_joint")):
                clf = make_et_clf(42)
                clf.fit(sf[fk], sf[yk])
                p_pass = clf.predict_proba(st[fk])[:, 1]
                auroc_row[f"sup_{t_tag}_{feat_tag}_auroc"] = safe_auroc(1.0 - p_pass, 1 - st[yk])
        out["exp1_dual_geometry_auroc"][m] = auroc_row
        print(
            f"  [{domain_name} Exp1 {m}] disagr={auroc_row['task_disagree_pct']:.1f}% | "
            f"T-area AUROC: Conf={auroc_row['unsup_T_area_conf_auroc']:.3f}, BlkBias={auroc_row['unsup_T_area_blkbias_auroc']:.3f}, "
            f"Leg14={auroc_row['sup_T_area_Legacy14_auroc']:.3f} -> Mom={auroc_row['sup_T_area_Moments36_auroc']:.3f} -> Dual={auroc_row['sup_T_area_DualGeom54_auroc']:.3f}",
            flush=True,
        )

    # Precompute Stage-2 OOF / Cal / Test pass probabilities for strong foundation model `m_strong`
    ds_f = models[m_strong]["splits"]["val_fit"]
    ds_c = models[m_strong]["splits"]["val_cal"]
    ds_t = models[m_strong]["splits"]["test"]

    # -------------------------------------------------------------------------
    # EXP 2: 4-State TMoE-RVNet (S4-HCal) Coherence, Calibration, & Lazy-PH
    # -------------------------------------------------------------------------
    for m0 in model_order[:3]:
        d0_f = models[m0]["splits"]["val_fit"]
        d0_c = models[m0]["splits"]["val_cal"]
        d0_t = models[m0]["splits"]["test"]

        xs2_f = np.hstack([d0_f["mom_full"], ds_f["mom_full"]])
        xs2_c = np.hstack([d0_c["mom_full"], ds_c["mom_full"]])
        xs2_t = np.hstack([d0_t["mom_full"], ds_t["mom_full"]])

        p1_oof_mat = np.zeros((len(f_folds), 3), dtype=np.float32)
        p1_c_mat = np.zeros((len(d0_c["Y_mask"]), 3), dtype=np.float64)
        p1_t_mat = np.zeros((len(d0_t["Y_mask"]), 3), dtype=np.float64)
        for ti, yk in enumerate(("Y_mask", "Y_area", "Y_joint")):
            for kf in range(4):
                va = f_folds == kf
                tr = ~va
                c_kf = make_et_clf(21 + kf).fit(xs2_f[tr], ds_f[yk][tr])
                p1_oof_mat[va, ti] = c_kf.predict_proba(xs2_f[va])[:, 1]
            c_full = make_et_clf(61).fit(xs2_f, ds_f[yk])
            p1_c_mat[:, ti] = c_full.predict_proba(xs2_c)[:, 1]
            p1_t_mat[:, ti] = c_full.predict_proba(xs2_t)[:, 1]

        y0_fit_mat = np.column_stack([d0_f["Y_mask"], d0_f["Y_area"], d0_f["Y_joint"]]).astype(np.float32)
        y0_te_mat = np.column_stack([d0_t["Y_mask"], d0_t["Y_area"], d0_t["Y_joint"]]).astype(np.int64)

        # Independent ET Fréchet violation rate
        et_te_probs = np.column_stack([
            make_et_clf(10 + ti).fit(d0_f["dual_full"], d0_f[yk]).predict_proba(d0_t["dual_full"])[:, 1]
            for ti, yk in enumerate(("Y_mask", "Y_area", "Y_joint"))
        ])
        et_frechet = compute_frechet_violations(et_te_probs)

        sc_dual = StandardScaler().fit(d0_f["dual_full"])
        net_nohc, _ = train_tmoe_rvnet(
            sc_dual.transform(d0_f["dual_full"]), y0_fit_mat, x_sp_tr=d0_f["sp5"],
            act_post_tr=p1_oof_mat[:, None, :], groups_tr=blocks["val_fit"],
            device=device, lam_hcal=0.0, lam_val=0.45, joint_head_mode="softmax4", epochs=38, batch_size=64, seed=42,
        )
        net_hcal, _ = train_tmoe_rvnet(
            sc_dual.transform(d0_f["dual_full"]), y0_fit_mat, x_sp_tr=d0_f["sp5"],
            act_post_tr=p1_oof_mat[:, None, :], groups_tr=blocks["val_fit"],
            device=device, lam_hcal=0.65, lam_val=0.45, joint_head_mode="softmax4", epochs=38, batch_size=64, seed=42,
        )
        pr_nohc_t = predict_tmoe_rvnet(net_nohc, sc_dual.transform(d0_t["dual_full"]), d0_t["sp5"], device=device)
        pr_hcal_f = predict_tmoe_rvnet(net_hcal, sc_dual.transform(d0_f["dual_full"]), d0_f["sp5"], device=device)
        pr_hcal_c = predict_tmoe_rvnet(net_hcal, sc_dual.transform(d0_c["dual_full"]), d0_c["sp5"], device=device)
        pr_hcal_t = predict_tmoe_rvnet(net_hcal, sc_dual.transform(d0_t["dual_full"]), d0_t["sp5"], device=device)

        # Also Simple-Topo@0.5 & No-PH for On-Demand Lazy-PH comparison!
        sc_simp = StandardScaler().fit(d0_f["mom_cc"])
        net_simp, _ = train_tmoe_rvnet(
            sc_simp.transform(d0_f["mom_cc"]), y0_fit_mat, x_sp_tr=d0_f["sp5"][:, :4],
            act_post_tr=p1_oof_mat[:, None, :], groups_tr=blocks["val_fit"],
            device=device, lam_hcal=0.65, lam_val=0.45, joint_head_mode="softmax4", epochs=38, batch_size=64, seed=42,
        )
        pr_simp_f = predict_tmoe_rvnet(net_simp, sc_simp.transform(d0_f["mom_cc"]), d0_f["sp5"][:, :4], device=device)
        pr_simp_t = predict_tmoe_rvnet(net_simp, sc_simp.transform(d0_t["mom_cc"]), d0_t["sp5"][:, :4], device=device)

        sc_noph = StandardScaler().fit(d0_f["mom_full"])
        net_noph, _ = train_tmoe_rvnet(
            sc_noph.transform(d0_f["mom_full"]), y0_fit_mat, x_sp_tr=d0_f["sp5"][:, :4],
            act_post_tr=p1_oof_mat[:, None, :], groups_tr=blocks["val_fit"],
            device=device, lam_hcal=0.65, lam_val=0.45, joint_head_mode="softmax4", epochs=38, batch_size=64, seed=42,
        )
        pr_noph_f = predict_tmoe_rvnet(net_noph, sc_noph.transform(d0_f["mom_full"]), d0_f["sp5"][:, :4], device=device)
        pr_noph_t = predict_tmoe_rvnet(net_noph, sc_noph.transform(d0_t["mom_full"]), d0_t["sp5"][:, :4], device=device)

        ph_med_ms = float(np.median(d0_t["ph_ms"]))
        cc_med_ms = float(np.median(d0_t["cc_ms"]))
        gate_t = (pr_simp_t["probs"][:, 0] >= 0.55) & (pr_simp_t["probs"][:, 0] <= 0.92)
        lazy_frac = float(np.mean(gate_t))
        lazy_ms = cc_med_ms + lazy_frac * ph_med_ms

        # Matched-budget 20% base escalation (reinvesting saved PH ms into extra escalations!)
        c_strong_ms = models[m_strong]["gpu_ms"]
        lazy_compare = {}
        for ti, tn, yk in ((0, "T_mask", "Y_mask"), (1, "T_area", "Y_area")):
            y0t, y1t = d0_t[yk], ds_t[yk]
            p1t_raw = p1_t_mat[:, ti]
            row_t = {}
            for vname, pf_o, pt_o, saved_ms in (
                ("No_PH", pr_noph_f, pr_noph_t, ph_med_ms),
                ("Simple_Topo05", pr_simp_f, pr_simp_t, max(ph_med_ms - cc_med_ms, 0.0)),
                ("Full_PH", pr_hcal_f, pr_hcal_t, 0.0),
            ):
                esc_r = float(np.clip(0.20 + saved_ms / max(c_strong_ms, 1.0), 0.05, 0.85))
                rf = expected_hinge_gaussian(pf_o["act_mu"][:, 0, ti], pf_o["act_sig"][:, 0, ti], 0.81) - certifiable_hinge(pf_o["probs"][:, ti], 0.81)
                rt_s = expected_hinge_gaussian(pt_o["act_mu"][:, 0, ti], pt_o["act_sig"][:, 0, ti], 0.81) - certifiable_hinge(pt_o["probs"][:, ti], 0.81)
                et_m = rt_s >= float(np.quantile(rf, 1.0 - esc_r))
                sd = np.where(et_m, np.maximum(pt_o["probs"][:, ti], p1t_raw), pt_o["probs"][:, ti])
                yd = np.where(et_m, y1t, y0t)
                s_eq, _, _ = oracle_equal_risk_yield(sd, yd, 0.10)
                row_t[vname] = {"esc_rate": esc_r, "equal_risk_S": s_eq}
            # Lazy-PH
            gf = (pr_simp_f["probs"][:, ti] >= 0.55) & (pr_simp_f["probs"][:, ti] <= 0.92)
            gt_b = (pr_simp_t["probs"][:, ti] >= 0.55) & (pr_simp_t["probs"][:, ti] <= 0.92)
            saved_lz = max(ph_med_ms - (cc_med_ms + float(np.mean(gt_b)) * ph_med_ms), 0.0)
            esc_lz = float(np.clip(0.20 + saved_lz / max(c_strong_ms, 1.0), 0.05, 0.85))
            p0f_l = np.where(gf, pr_hcal_f["probs"][:, ti], pr_simp_f["probs"][:, ti])
            p0t_l = np.where(gt_b, pr_hcal_t["probs"][:, ti], pr_simp_t["probs"][:, ti])
            muf_l = np.where(gf, pr_hcal_f["act_mu"][:, 0, ti], pr_simp_f["act_mu"][:, 0, ti])
            mut_l = np.where(gt_b, pr_hcal_t["act_mu"][:, 0, ti], pr_simp_t["act_mu"][:, 0, ti])
            sgf_l = np.where(gf, pr_hcal_f["act_sig"][:, 0, ti], pr_simp_f["act_sig"][:, 0, ti])
            sgt_l = np.where(gt_b, pr_hcal_t["act_sig"][:, 0, ti], pr_simp_t["act_sig"][:, 0, ti])
            rf_l = expected_hinge_gaussian(muf_l, sgf_l, 0.81) - certifiable_hinge(p0f_l, 0.81)
            rt_l = expected_hinge_gaussian(mut_l, sgt_l, 0.81) - certifiable_hinge(p0t_l, 0.81)
            et_l = rt_l >= float(np.quantile(rf_l, 1.0 - esc_lz))
            sd_l = np.where(et_l, np.maximum(p0t_l, p1t_raw), p0t_l)
            yd_l = np.where(et_l, y1t, y0t)
            s_lz, _, _ = oracle_equal_risk_yield(sd_l, yd_l, 0.10)
            row_t["Lazy_PH"] = {"esc_rate": esc_lz, "equal_risk_S": s_lz, "ph_query_frac": float(np.mean(gt_b))}
            lazy_compare[tn] = row_t

        out["exp2_tmoe_coherence_and_lazy_ph"][m0] = {
            "et_frechet_any_viol_rate": et_frechet["any_viol_rate"],
            "s4_hcal_frechet_any_viol_rate": compute_frechet_violations(pr_hcal_t["probs"])["any_viol_rate"],
            "ece_T_mask_no_hcal": float(compute_ece(pr_nohc_t["probs"][:, 0], y0_te_mat[:, 0])),
            "ece_T_mask_hcal": float(compute_ece(pr_hcal_t["probs"][:, 0], y0_te_mat[:, 0])),
            "tail_ece_T_mask_no_hcal": upper_tail_ece(pr_nohc_t["probs"][:, 0], y0_te_mat[:, 0]),
            "tail_ece_T_mask_hcal": upper_tail_ece(pr_hcal_t["probs"][:, 0], y0_te_mat[:, 0]),
            "ph_median_ms": ph_med_ms,
            "cc_median_ms": cc_med_ms,
            "lazy_ph_avg_ms": lazy_ms,
            "matched_budget_topo_comparison": lazy_compare,
        }

        # Counterfactual Route Swap on m0 (`T-mask` <-> `T-area` at 20% escalation)
        rf_m = expected_hinge_gaussian(pr_hcal_f["act_mu"][:, 0, 0], pr_hcal_f["act_sig"][:, 0, 0], 0.81) - certifiable_hinge(pr_hcal_f["probs"][:, 0], 0.81)
        rt_m = expected_hinge_gaussian(pr_hcal_t["act_mu"][:, 0, 0], pr_hcal_t["act_sig"][:, 0, 0], 0.81) - certifiable_hinge(pr_hcal_t["probs"][:, 0], 0.81)
        rf_a = expected_hinge_gaussian(pr_hcal_f["act_mu"][:, 0, 1], pr_hcal_f["act_sig"][:, 0, 1], 0.81) - certifiable_hinge(pr_hcal_f["probs"][:, 1], 0.81)
        rt_a = expected_hinge_gaussian(pr_hcal_t["act_mu"][:, 0, 1], pr_hcal_t["act_sig"][:, 0, 1], 0.81) - certifiable_hinge(pr_hcal_t["probs"][:, 1], 0.81)
        em_t = rt_m >= float(np.quantile(rf_m, 0.80))
        ea_t = rt_a >= float(np.quantile(rf_a, 0.80))
        sm_match, _, _ = oracle_equal_risk_yield(np.where(em_t, np.maximum(pr_hcal_t["probs"][:, 0], p1_t_mat[:, 0]), pr_hcal_t["probs"][:, 0]), np.where(em_t, ds_t["Y_mask"], d0_t["Y_mask"]), 0.10)
        sm_swap, _, _ = oracle_equal_risk_yield(np.where(ea_t, np.maximum(pr_hcal_t["probs"][:, 0], p1_t_mat[:, 0]), pr_hcal_t["probs"][:, 0]), np.where(ea_t, ds_t["Y_mask"], d0_t["Y_mask"]), 0.10)
        sa_match, _, _ = oracle_equal_risk_yield(np.where(ea_t, np.maximum(pr_hcal_t["probs"][:, 1], p1_t_mat[:, 1]), pr_hcal_t["probs"][:, 1]), np.where(ea_t, ds_t["Y_area"], d0_t["Y_area"]), 0.10)
        sa_swap, _, _ = oracle_equal_risk_yield(np.where(em_t, np.maximum(pr_hcal_t["probs"][:, 1], p1_t_mat[:, 1]), pr_hcal_t["probs"][:, 1]), np.where(em_t, ds_t["Y_area"], d0_t["Y_area"]), 0.10)

        # Orthogonal TTA VOI (Theorem 2) if `tta4_feats` is cached on m0
        voi_info = None
        if "tta4_feats" in d0_f:
            x_info_f = np.hstack([d0_f["dual_full"], d0_f["tta4_feats"]])
            x_info_t = np.hstack([d0_t["dual_full"], d0_t["tta4_feats"]])
            p_orig_post = make_et_clf(91).fit(x_info_f, d0_f["Y_mask"]).predict_proba(x_info_t)[:, 1]
            p_ens_post = make_et_clf(92).fit(x_info_f, d0_f["tta4_Y_mask"]).predict_proba(x_info_t)[:, 1]
            p0_base = make_et_clf(90).fit(d0_f["dual_full"], d0_f["Y_mask"]).predict_proba(d0_t["dual_full"])[:, 1]
            vd = exact_voi_orthogonal_decomposition(p0_base, p_orig_post, p_ens_post, 0.81)
            voi_info = {
                "voi_pure_mean": float(np.mean(vd["voi_pure_info"])),
                "voi_refine_mean": float(np.mean(vd["voi_refinement"])),
                "voi_total_mean": float(np.mean(vd["voi_total"])),
            }
        out["exp6_route_swap_and_tta_voi"][m0] = {
            "route_flip_frac": float(np.mean(em_t != ea_t)),
            "T_mask_matched_vs_swapped": [sm_match, sm_swap, sm_match - sm_swap],
            "T_area_matched_vs_swapped": [sa_match, sa_swap, sa_match - sa_swap],
            "tta4_voi_T_mask": voi_info,
        }

    # -------------------------------------------------------------------------
    # EXP 3 & EXP 5: Pair Routing, Strong Baselines, & Multi-Delta Block-Betting LTT
    # -------------------------------------------------------------------------
    unseen_blocks = np.concatenate([blocks["val_cal"], blocks["test"]])
    uniq_ub = np.unique(unseen_blocks)
    ub_indices = [np.where(unseen_blocks == b)[0] for b in uniq_ub]
    m_max_blk = float(max(len(ix) for ix in ub_indices))

    for m0, m1 in pair_list:
        pk = f"{m0}__to__{m1}"
        d0_f, d0_c, d0_t = models[m0]["splits"]["val_fit"], models[m0]["splits"]["val_cal"], models[m0]["splits"]["test"]
        d1_f, d1_c, d1_t = models[m1]["splits"]["val_fit"], models[m1]["splits"]["val_cal"], models[m1]["splits"]["test"]
        xs2_f = np.hstack([d0_f["dual_full"], d1_f["dual_full"]])
        xs2_c = np.hstack([d0_c["dual_full"], d1_c["dual_full"]])
        xs2_t = np.hstack([d0_t["dual_full"], d1_t["dual_full"]])

        pk_out: Dict[str, Any] = {}
        blk_out: Dict[str, Any] = {"n_total_unseen_blocks": int(len(uniq_ub)), "m_max_per_block": m_max_blk}

        for tn, yk in (("T_mask", "Y_mask"), ("T_area", "Y_area"), ("joint", "Y_joint")):
            y0_f, y1_f = d0_f[yk], d1_f[yk]
            y0_c, y1_c = d0_c[yk], d1_c[yk]
            y0_t, y1_t = d0_t[yk], d1_t[yk]

            p0_oof = np.zeros(len(f_folds), dtype=np.float64)
            p1_oof = np.zeros(len(f_folds), dtype=np.float64)
            mu_oof = np.zeros(len(f_folds), dtype=np.float64)
            for kf in range(4):
                va = f_folds == kf
                tr = ~va
                p0_oof[va] = make_et_clf(11 + kf).fit(d0_f["dual_full"][tr], y0_f[tr]).predict_proba(d0_f["dual_full"][va])[:, 1]
                p1_oof[va] = np.maximum(p0_oof[va], make_et_clf(21 + kf).fit(xs2_f[tr], y1_f[tr]).predict_proba(xs2_f[va])[:, 1])
            for kf in range(4):
                va = f_folds == kf
                tr = ~va
                mu_oof[va] = np.clip(make_et_reg(31 + kf).fit(d0_f["dual_full"][tr], p1_oof[tr]).predict(d0_f["dual_full"][va]), 0.0, 1.0)

            c0_full = make_et_clf(51).fit(d0_f["dual_full"], y0_f)
            c1_full = make_et_clf(61).fit(xs2_f, y1_f)
            p0_c, p0_t = c0_full.predict_proba(d0_c["dual_full"])[:, 1], c0_full.predict_proba(d0_t["dual_full"])[:, 1]
            p1_c = np.maximum(p0_c, c1_full.predict_proba(xs2_c)[:, 1])
            p1_t = np.maximum(p0_t, c1_full.predict_proba(xs2_t)[:, 1])

            reg_mu = make_et_reg(71).fit(d0_f["dual_full"], p1_oof)
            mu_f = np.clip(reg_mu.predict(d0_f["dual_full"]), 0.0, 1.0)
            mu_c = np.clip(reg_mu.predict(d0_c["dual_full"]), 0.0, 1.0)
            mu_t = np.clip(reg_mu.predict(d0_t["dual_full"]), 0.0, 1.0)
            reg_sig = make_et_reg(72).fit(d0_f["dual_full"], np.abs(p1_oof - mu_oof) * math.sqrt(math.pi / 2.0))
            sig_f = np.clip(reg_sig.predict(d0_f["dual_full"]), 0.025, 0.30)
            sig_c = np.clip(reg_sig.predict(d0_c["dual_full"]), 0.025, 0.30)
            sig_t = np.clip(reg_sig.predict(d0_t["dual_full"]), 0.025, 0.30)

            alpha = 0.10
            tau_r = (1.0 - alpha) ** 2
            htgt = certifiable_hinge(p1_oof, tau_r) - certifiable_hinge(p0_oof, tau_r)
            rdh = make_et_reg(73).fit(d0_f["dual_full"], htgt)
            dh_f, dh_c, dh_t = rdh.predict(d0_f["dual_full"]), rdh.predict(d0_c["dual_full"]), rdh.predict(d0_t["dual_full"])

            toe_tau = fit_trust_or_escalate_cascade(p0_oof, p1_oof, y0_f, y1_f, alpha=alpha, delta=0.10, esc_rate=0.20)["tau_trust_star"]
            cal_tau = estimate_expected_ltt_tau_on_fit(p0_oof, y0_f, n_cal_target=len(p0_c), alpha=alpha, delta=0.10)["tau_expected_ltt"]

            # Doctor-g & CPS-SetSize (ent_col=6 on Cityscapes [1-mean_ent], ent_col=8 on MSD [1-mean_ent])
            ent_col = 6 if is_cs else 8
            gf_d, gc_d, gt_d = p0_oof**2 + (1 - p0_oof)**2, p0_c**2 + (1 - p0_c)**2, p0_t**2 + (1 - p0_t)**2
            doc_f = (1 - gf_d) / np.maximum(gf_d, 1e-6) + 0.25 * (1.0 - d0_f["legacy14"][:, ent_col])
            doc_c = (1 - gc_d) / np.maximum(gc_d, 1e-6) + 0.25 * (1.0 - d0_c["legacy14"][:, ent_col])
            doc_t = (1 - gt_d) / np.maximum(gt_d, 1e-6) + 0.25 * (1.0 - d0_t["legacy14"][:, ent_col])

            routers = {
                "Init_Only": None,
                "Conf_Casc": (-p0_oof, -p0_c, -p0_t),
                "DOCTOR_g": (doc_f, doc_c, doc_t),
                "CPS_SetSize": (d0_f["cc8"][:, -1], d0_c["cc8"][:, -1], d0_t["cc8"][:, -1]),
                "AccGain": (mu_f - p0_oof, mu_c - p0_c, mu_t - p0_t),
                "Jitkrittum_PostHoc": (mu_f - np.maximum(p0_oof, 1 - p0_oof), mu_c - np.maximum(p0_c, 1 - p0_c), mu_t - np.maximum(p0_t, 1 - p0_t)),
                "Boundary_Band": (boundary_band_scores(p0_oof, tau_r), boundary_band_scores(p0_c, tau_r), boundary_band_scores(p0_t, tau_r)),
                "TrustOrEscalate": (boundary_band_scores(p0_oof, toe_tau), boundary_band_scores(p0_c, toe_tau), boundary_band_scores(p0_t, toe_tau)),
                "L2D": (l2d_three_action_scores(p0_oof, mu_f, alpha=alpha, cost_penalty=0.04)[0], l2d_three_action_scores(p0_c, mu_c, alpha=alpha, cost_penalty=0.04)[0], l2d_three_action_scores(p0_t, mu_t, alpha=alpha, cost_penalty=0.04)[0]),
                "Direct_Hinge_Reg": (dh_f, dh_c, dh_t),
                "Mean_Only_Hinge": (mean_only_hinge_scores(p0_oof, mu_f, tau_r), mean_only_hinge_scores(p0_c, mu_c, tau_r), mean_only_hinge_scores(p0_t, mu_t, tau_r)),
                "CD_CAV": (expected_hinge_gaussian(mu_f, sig_f, tau_r) - certifiable_hinge(p0_oof, tau_r), expected_hinge_gaussian(mu_c, sig_c, tau_r) - certifiable_hinge(p0_c, tau_r), expected_hinge_gaussian(mu_t, sig_t, tau_r) - certifiable_hinge(p0_t, tau_r)),
                "Cal_CD_CAV": (expected_hinge_gaussian(mu_f, sig_f, cal_tau) - certifiable_hinge(p0_oof, cal_tau), expected_hinge_gaussian(mu_c, sig_c, cal_tau) - certifiable_hinge(p0_c, cal_tau), expected_hinge_gaussian(mu_t, sig_t, cal_tau) - certifiable_hinge(p0_t, cal_tau)),
            }

            t0_ltt10, _, _ = calibrate_joint_pipeline_ltt(
                p0_c, y0_c, np.zeros(len(p0_c), dtype=np.int64), p1_c, y1_c,
                alpha=alpha, delta=0.10, use_ltt_fwer=True, ltt_mode="fixed_sequence", fit_scores=p0_oof,
            )
            crc_t = marginal_crc_threshold(p0_c, y0_c, alpha=alpha)
            crc_acc = p0_t >= crc_t
            crc_R = float(np.sum(crc_acc & (y0_t == 0)) / max(int(np.sum(crc_acc)), 1))

            tn_res: Dict[str, Any] = {"marginal_crc_selective_R": crc_R, "marginal_crc_breach": crc_R > alpha, "methods": {}}
            unseen_router_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

            for rname, rtup in routers.items():
                if rtup is None:
                    ef, ec, et = np.zeros(len(p0_oof), dtype=bool), np.zeros(len(p0_c), dtype=bool), np.zeros(len(p0_t), dtype=bool)
                else:
                    rf, rc, rts = rtup
                    rf_tb = rf + 1e-8 * np.linspace(0, 1, len(rf))
                    rc_tb = rc + 1e-8 * np.linspace(0, 1, len(rc))
                    rt_tb = rts + 1e-8 * np.linspace(0, 1, len(rts))
                    thr = float(np.quantile(rf_tb, 0.80))
                    ef, ec, et = rf_tb >= thr, rc_tb >= thr, rt_tb >= thr

                sd_c = np.where(ec, p1_c, p0_c)
                yd_c = np.where(ec, y1_c, y0_c)
                sd_t = np.where(et, p1_t, p0_t)
                yd_t = np.where(et, y1_t, y0_t)
                fit_sc = np.where(ef, p1_oof, p0_oof)

                s_eq, r_eq, _ = oracle_equal_risk_yield(sd_t, yd_t, alpha)
                tc_10, _, _ = calibrate_joint_pipeline_ltt(
                    p0_c, y0_c, ec.astype(np.int64), p1_c, y1_c,
                    alpha=alpha, delta=0.10, use_ltt_fwer=True, ltt_mode="fixed_sequence", fit_scores=fit_sc,
                )
                tc_05, _, _ = calibrate_joint_pipeline_ltt(
                    p0_c, y0_c, ec.astype(np.int64), p1_c, y1_c,
                    alpha=alpha, delta=0.05, use_ltt_fwer=True, ltt_mode="fixed_sequence", fit_scores=fit_sc,
                )

                def _ev_sc(tv: float) -> Tuple[float, float]:
                    ac = sd_t >= tv
                    na = int(np.sum(ac))
                    if na == 0:
                        return 0.0, 0.0
                    return float(np.mean(ac & (yd_t == 1))), float(np.sum(ac & (yd_t == 0)) / na)

                s10, r10 = _ev_sc(tc_10)
                s05, r05 = _ev_sc(tc_05)
                dec10 = decompose_cascade_yield_rigorous(p0_t, sd_t, et, y0_t, y1_t, t0_ltt10, tc_10)

                tn_res["methods"][rname] = {
                    "equal_risk_S": s_eq,
                    "equal_risk_R": r_eq,
                    "ltt_d10_S": s10,
                    "ltt_d10_R": r10,
                    "ltt_d05_S": s05,
                    "ltt_d05_R": r05,
                    "shapley_esc_d10": dec10["shapley_delta_S_esc"],
                    "shapley_thr_d10": dec10["shapley_delta_S_thr"],
                }
                if rname in ("Init_Only", "AccGain", "TrustOrEscalate", "L2D", "Mean_Only_Hinge", "CD_CAV"):
                    unseen_router_cache[rname] = (
                        fit_sc,
                        np.concatenate([sd_c, sd_t]),
                        np.concatenate([yd_c, yd_t]),
                        np.concatenate([ec, et]),
                    )
            pk_out[tn] = tn_res

            # EXP 5: Multi-Delta Without-Replacement Spatial/Patient Block-Betting LTT!
            if tn in ("T_mask", "T_area"):
                blk_tn: Dict[str, Any] = {}
                p0_u = np.concatenate([p0_c, p0_t])
                y0_u = np.concatenate([y0_c, y0_t])
                y1_u = np.concatenate([y1_c, y1_t])
                for alpha_b in (0.10, 0.15):
                    for delta_b in (0.05, 0.10, 0.20):
                        for b_cal in b_cal_grid:
                            if b_cal >= len(uniq_ub) - 10:
                                continue
                            ckey = f"a{alpha_b:.2f}_d{delta_b:.2f}_B{b_cal}"
                            pre_b = {}
                            for rn, (fsc, sdu, ydu, eu) in unseen_router_cache.items():
                                gr = select_fit_locked_wb_grid(fsc, n_cal_blocks=b_cal, alpha=alpha_b, delta=delta_b)
                                nb_m = np.zeros((len(uniq_ub), len(gr)), dtype=np.float64)
                                eb_m = np.zeros((len(uniq_ub), len(gr)), dtype=np.float64)
                                for bi, b_ix in enumerate(ub_indices):
                                    sb_i = sdu[b_ix]
                                    yb_i = ydu[b_ix]
                                    for gi, tv in enumerate(gr):
                                        ac_b = sb_i >= tv
                                        nb_m[bi, gi] = float(np.sum(ac_b))
                                        eb_m[bi, gi] = float(np.sum(ac_b & (yb_i == 0)))
                                pre_b[rn] = (gr, sdu, ydu, nb_m, eb_m, eu)

                            rng_b = np.random.default_rng(202608)
                            n_sp = 250
                            b_stats = {rn: {"S": [], "R": [], "viol": 0} for rn in unseen_router_cache}
                            for _ in range(n_sp):
                                perm = rng_b.permutation(len(uniq_ub))
                                ic = perm[:b_cal]
                                it_idx = np.concatenate([ub_indices[p] for p in perm[b_cal:]])
                                for rn, (gr, sdu, ydu, nbm, ebm, _) in pre_b.items():
                                    tc_b = fast_wb_calibrate(nbm[ic], ebm[ic], gr, alpha_b, delta_b, m_max_blk)
                                    ac_te = sdu[it_idx] >= tc_b
                                    na = int(np.sum(ac_te))
                                    sv = float(np.mean(ac_te & (ydu[it_idx] == 1)))
                                    rv = float(np.sum(ac_te & (ydu[it_idx] == 0)) / na) if na > 0 else 0.0
                                    b_stats[rn]["S"].append(sv)
                                    b_stats[rn]["R"].append(rv)
                                    if rv > alpha_b:
                                        b_stats[rn]["viol"] += 1
                            blk_tn[ckey] = {
                                rn: {
                                    "mean_S": float(np.mean(st["S"])),
                                    "mean_R": float(np.mean(st["R"])),
                                    "viol_rate": st["viol"] / n_sp,
                                    "viol_count": f"{st['viol']}/{n_sp}",
                                }
                                for rn, st in b_stats.items()
                            }
                blk_out[tn] = blk_tn
        out["exp3_pair_routing_and_baselines"][pk] = pk_out
        out["exp5_block_betting_multidelta"][pk] = blk_out
        print(
            f"  [{domain_name} Exp3 {pk}] T-area EqRisk: AccG={pk_out['T_area']['methods']['AccGain']['equal_risk_S']:.3f}, "
            f"ToE={pk_out['T_area']['methods']['TrustOrEscalate']['equal_risk_S']:.3f}, "
            f"CDCAV={pk_out['T_area']['methods']['CD_CAV']['equal_risk_S']:.3f} | "
            f"LTT(d=.10): AccG={pk_out['T_area']['methods']['AccGain']['ltt_d10_S']:.3f}, "
            f"CalCDCAV={pk_out['T_area']['methods']['Cal_CD_CAV']['ltt_d10_S']:.3f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # EXP 4: 5-Tier Heterogeneous K-Pool Routing (FastLightUNet -> 4 Escalation Tiers)
    # -------------------------------------------------------------------------
    m_base = model_order[0]
    esc_tiers = model_order[1:]
    db_f, db_t = models[m_base]["splits"]["val_fit"], models[m_base]["splits"]["test"]
    c_base = models[m_base]["gpu_ms"] + float(np.median(db_t["mom_ms"]) + np.median(db_t["ph_ms"])) + 0.27
    c_esc_arr = np.array([models[m]["gpu_ms"] for m in esc_tiers], dtype=np.float64)

    for tn, yk in (("T_mask", "Y_mask"), ("T_area", "Y_area")):
        p0_f = np.zeros(len(f_folds), dtype=np.float64)
        for kf in range(4):
            va = f_folds == kf
            p0_f[va] = make_et_clf(11 + kf).fit(db_f["dual_full"][~va], db_f[yk][~va]).predict_proba(db_f["dual_full"][va])[:, 1]
        p0_t = make_et_clf(51).fit(db_f["dual_full"], db_f[yk]).predict_proba(db_t["dual_full"])[:, 1]

        mu_t_mat = np.zeros((len(p0_t), len(esc_tiers)), dtype=np.float64)
        sig_t_mat = np.zeros((len(p0_t), len(esc_tiers)), dtype=np.float64)
        p_tier_t = np.zeros((len(p0_t), len(esc_tiers)), dtype=np.float64)
        y_tier_t = np.column_stack([models[m]["splits"]["test"][yk] for m in esc_tiers])

        for ai, ma in enumerate(esc_tiers):
            da_f, da_t = models[ma]["splits"]["val_fit"], models[ma]["splits"]["test"]
            x2f = np.hstack([db_f["dual_full"], da_f["dual_full"]])
            x2t = np.hstack([db_t["dual_full"], da_t["dual_full"]])
            pa_oof = np.zeros(len(f_folds), dtype=np.float64)
            for kf in range(4):
                va = f_folds == kf
                pa_oof[va] = np.maximum(p0_f[va], make_et_clf(21 + kf).fit(x2f[~va], da_f[yk][~va]).predict_proba(x2f[va])[:, 1])
            p_tier_t[:, ai] = np.maximum(p0_t, make_et_clf(61 + ai).fit(x2f, da_f[yk]).predict_proba(x2t)[:, 1])
            rmu = make_et_reg(71 + ai).fit(db_f["dual_full"], pa_oof)
            mu_t_mat[:, ai] = np.clip(rmu.predict(db_t["dual_full"]), 0.0, 1.0)
            sig_t_mat[:, ai] = float(np.clip(np.std(pa_oof - rmu.predict(db_f["dual_full"])), 0.03, 0.25))

        pareto_pts = []
        for lam_price in (0.015, 0.008, 0.004, 0.002, 0.001, 0.0004):
            # CD-CAV optimal tier selection vs AccGain optimal tier selection at matched mean cost!
            v0 = certifiable_hinge(p0_t, 0.81)
            net_cdcav = np.column_stack([
                expected_hinge_gaussian(mu_t_mat[:, ai], sig_t_mat[:, ai], 0.81) - v0 - lam_price * c_esc_arr[ai]
                for ai in range(len(esc_tiers))
            ])
            best_a = np.argmax(net_cdcav, axis=1)
            do_esc = net_cdcav[np.arange(len(p0_t)), best_a] > 0.0
            act_cdcav = np.where(do_esc, best_a + 1, 0)
            mean_cost_cd = float(c_base + np.mean(np.where(do_esc, c_esc_arr[best_a], 0.0)))
            sd_cd = np.where(do_esc, p_tier_t[np.arange(len(p0_t)), best_a], p0_t)
            yd_cd = np.where(do_esc, y_tier_t[np.arange(len(p0_t)), best_a], db_t[yk])
            s_cd, r_cd, _ = oracle_equal_risk_yield(sd_cd, yd_cd, 0.10)

            # Match exact budget with AccGain (`(mu_a - p0) / c_a` bang-per-buck greedy allocation)
            bpb = np.column_stack([(mu_t_mat[:, ai] - p0_t) / max(c_esc_arr[ai], 1e-3) for ai in range(len(esc_tiers))])
            best_ag = np.argmax(bpb, axis=1)
            score_ag = bpb[np.arange(len(p0_t)), best_ag]
            order_ag = np.argsort(-score_ag)
            act_ag = np.zeros(len(p0_t), dtype=np.int64)
            rem_ms = (mean_cost_cd - c_base) * len(p0_t)
            for idx_i in order_ag:
                if score_ag[idx_i] <= 0:
                    break
                ca = c_esc_arr[best_ag[idx_i]]
                if rem_ms >= ca:
                    act_ag[idx_i] = best_ag[idx_i] + 1
                    rem_ms -= ca
            sd_ag = np.where(act_ag > 0, p_tier_t[np.arange(len(p0_t)), np.maximum(act_ag - 1, 0)], p0_t)
            yd_ag = np.where(act_ag > 0, y_tier_t[np.arange(len(p0_t)), np.maximum(act_ag - 1, 0)], db_t[yk])
            s_ag, r_ag, _ = oracle_equal_risk_yield(sd_ag, yd_ag, 0.10)

            shares = {
                "stay": float(np.mean(act_cdcav == 0)),
                **{esc_tiers[ai]: float(np.mean(act_cdcav == ai + 1)) for ai in range(len(esc_tiers))},
            }
            pareto_pts.append({
                "lambda": lam_price,
                "mean_cost_ms": mean_cost_cd,
                "cdcav_S": s_cd,
                "accgain_matched_S": s_ag,
                "gain_over_accgain": s_cd - s_ag,
                "action_shares": shares,
            })
        out["exp4_kpool_5tier"][tn] = pareto_pts
    return out


def _live_cs_fast_and_cc(probs: np.ndarray, rgb_u8: np.ndarray, cs_mod: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast online moments (36d) + simple threshold-0.5 CC/Euler (8d) + sp4 (4x64x64 float32), ZERO PH calls!"""
    import cv2

    c_num, h, w = probs.shape
    n_px = float(h * w)
    pred = np.argmax(probs, axis=0)

    part = np.partition(probs, -2, axis=0)
    top1 = part[-1]
    margin = top1 - part[-2]
    pc = np.clip(probs, 1e-6, 1.0)
    ent = -np.sum(pc * np.log2(pc), axis=0) / math.log2(c_num)

    sdc_active, abs_bias_all, tot_err_all = [], [], []
    blk4_all, blk16_all, blk64_all, exp_iou_all, cancel_all = [], [], [], [], []
    for c in range(c_num):
        p_c = probs[c]
        y_c = (pred == c).astype(np.float32)
        cov_c = float(np.mean(y_c))
        r_c = y_c - p_c
        ab = abs(float(np.mean(r_c)))
        te = float(np.mean(np.abs(r_c)))
        b4 = r_c.reshape(h // 4, 4, w // 4, 4).sum(axis=(1, 3))
        b16 = r_c.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3))
        b64 = r_c.reshape(h // 64, 64, w // 64, 64).sum(axis=(1, 3))
        blk4_all.append(float(np.sqrt(np.sum(b4 * b4)) / n_px))
        blk16_all.append(float(np.sqrt(np.sum(b16 * b16)) / n_px))
        blk64_all.append(float(np.sqrt(np.sum(b64 * b64)) / n_px))
        abs_bias_all.append(ab)
        tot_err_all.append(te)
        cancel_all.append(float(ab / (te + 1e-5)))
        denom = float(np.sum(p_c) + np.sum(y_c))
        sdc_c = float(2.0 * np.sum(p_c * y_c) / max(denom, 1.0)) if denom > 1.0 else 1.0
        if cov_c >= 0.005:
            sdc_active.append(sdc_c)
            inter_e = float(np.sum(p_c * y_c))
            union_e = float(np.sum(y_c) + np.sum(p_c * (1.0 - y_c)))
            exp_iou_all.append(inter_e / max(union_e, 1.0))

    macro_sdc = float(np.mean(sdc_active)) if sdc_active else 0.5
    min_sdc = float(np.min(sdc_active)) if sdc_active else 0.5

    p_saf = np.sum(probs[cs_mod.SAFETY_CLASSES], axis=0)
    y_saf = np.isin(pred, cs_mod.SAFETY_CLASSES).astype(np.float32)
    r_saf = y_saf - p_saf
    b16_saf = float(np.sqrt(np.sum(r_saf.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) / n_px)
    sdc_saf = float(2.0 * np.sum(p_saf * y_saf) / max(float(np.sum(p_saf) + np.sum(y_saf)), 1.0)) if (np.sum(y_saf) > 20) else 1.0

    p_drv = np.sum(probs[cs_mod.DRIVABLE_CLASSES], axis=0)
    y_drv = np.isin(pred, cs_mod.DRIVABLE_CLASSES).astype(np.float32)
    r_drv = y_drv - p_drv
    b16_drv = float(np.sqrt(np.sum(r_drv.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) / n_px)

    bnd = np.zeros_like(pred, dtype=bool)
    bnd[:, 1:] |= pred[:, 1:] != pred[:, :-1]
    bnd[1:, :] |= pred[1:, :] != pred[:-1, :]
    bnd_frac = float(np.mean(bnd))
    bnd_ent = float(np.mean(ent[bnd])) if np.any(bnd) else 0.0
    int_ent = float(np.mean(ent[~bnd])) if np.any(~bnd) else 0.0

    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    mom36 = np.array(
        [
            float(np.mean(top1)), float(np.std(top1)), float(np.percentile(top1, 10)),
            float(np.mean(margin)), float(np.std(margin)), float(np.percentile(margin, 10)),
            float(1.0 - np.mean(ent)), float(np.std(ent)), float(np.percentile(ent, 90)),
            macro_sdc, min_sdc, float(len(sdc_active) / c_num), bnd_frac, sdc_saf,
            float(np.max(abs_bias_all)), float(np.mean(abs_bias_all)),
            float(np.max(tot_err_all)), float(np.mean(tot_err_all)),
            float(np.max(blk4_all)), float(np.mean(blk4_all)),
            float(np.max(blk16_all)), float(np.mean(blk16_all)),
            float(np.max(blk64_all)), float(np.mean(blk64_all)),
            float(np.mean(exp_iou_all)) if exp_iou_all else 0.5,
            float(np.min(exp_iou_all)) if exp_iou_all else 0.5,
            float(np.max(cancel_all)), float(np.mean(cancel_all)),
            abs(float(np.mean(r_saf))), float(np.mean(np.abs(r_saf))), b16_saf, float(np.mean(y_saf)),
            abs(float(np.mean(r_drv))), b16_drv, bnd_ent - int_ent, float(np.mean(gmag)),
        ],
        dtype=np.float32,
    )

    saf_m = (y_saf > 0.5).astype(np.uint8)
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(saf_m, connectivity=4)
    areas_cc = stats_cc[1:, cv2.CC_STAT_AREA] if n_cc > 1 else np.zeros((0,), dtype=np.int32)
    n_specks = int(np.sum(areas_cc <= 16))
    inv_saf = np.pad(1 - saf_m, 1, mode="constant", constant_values=1).astype(np.uint8)
    n_holes = max(int(cv2.connectedComponents(inv_saf, connectivity=8)[0]) - 2, 0)
    drv_m = (y_drv > 0.5).astype(np.uint8)
    n_drv_cc = max(int(cv2.connectedComponents(drv_m, connectivity=4)[0]) - 1, 0)
    cc8 = np.array(
        [
            math.log1p(max(n_cc - 1, 0)), math.log1p(n_specks), float(n_specks / max(n_cc - 1, 1)),
            math.log1p(n_holes), float((max(n_cc - 1, 0) - n_holes) / 50.0), math.log1p(n_drv_cc),
            float(np.max(areas_cc) / n_px) if len(areas_cc) > 0 else 0.0, bnd_frac,
        ],
        dtype=np.float32,
    )

    p_top64 = cv2.resize(top1.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    ent64 = cv2.resize(ent.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    res_saf64 = cv2.resize(r_saf.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    grad64 = np.clip(cv2.resize(gmag, (64, 64), interpolation=cv2.INTER_AREA), 0.0, 1.6) / 1.6
    sp4 = np.stack([p_top64, ent64, res_saf64, grad64], axis=0).astype(np.float32)
    return mom36, cc8, sp4


def _live_cs_ph_only(probs: np.ndarray, cs_mod: Any) -> Tuple[np.ndarray, np.ndarray]:
    dom2 = np.argsort(-probs.mean(axis=(1, 2)))[:2]
    p_saf = np.sum(probs[cs_mod.SAFETY_CLASSES], axis=0)
    stack_ph = np.stack([probs[int(dom2[0])], probs[int(dom2[1])], np.clip(p_saf, 0.0, 1.0)], axis=0)
    topo_dict, instab64 = cs_mod.extract_multiclass_topo_features(stack_ph, grid_size=64, top_k_classes=3)
    topo18 = np.array([topo_dict[k] for k in cs_mod.TOPO_FEATURE_KEYS], dtype=np.float32)
    return topo18, instab64.astype(np.float32)


def _live_msd_fast_and_cc(probs: np.ndarray, img_u8: np.ndarray, px_area_mm2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast online moments (36d) + simple threshold-0.5 CC/Euler (8d) + sp4 (4x64x64 float32), ZERO PH calls!"""
    import cv2

    _, h, w = probs.shape
    n_px = float(h * w)
    pred = np.argmax(probs, axis=0)

    p_wt = np.clip(1.0 - probs[0], 0.0, 1.0)
    y_wt = (pred > 0).astype(np.float32)
    p_tc = np.clip(probs[2] + probs[3], 0.0, 1.0)
    y_tc = (pred >= 2).astype(np.float32)
    p_et = probs[3]
    y_et = (pred == 3).astype(np.float32)

    pc = np.clip(probs, 1e-6, 1.0)
    ent = -np.sum(pc * np.log2(pc), axis=0) / 2.0
    part = np.partition(probs, -2, axis=0)
    top1, margin = part[-1], part[-1] - part[-2]

    def _sdc(p_b: np.ndarray, y_b: np.ndarray) -> float:
        den = float(np.sum(p_b) + np.sum(y_b))
        return float(2.0 * np.sum(p_b * y_b) / den) if den > 1.0 else 0.0

    r_wt, r_tc, r_et = y_wt - p_wt, y_tc - p_tc, y_et - p_et
    wt_area_mm2 = float(np.sum(y_wt) * px_area_mm2)
    tc_area_mm2 = float(np.sum(y_tc) * px_area_mm2)
    tol_wt = 35.0 + 0.12 * wt_area_mm2
    tol_tc = 25.0 + 0.15 * tc_area_mm2

    bias_wt_mm2 = float(np.sum(r_wt) * px_area_mm2)
    tot_wt_mm2 = float(np.sum(np.abs(r_wt)) * px_area_mm2)
    b4_wt = float(np.sqrt(np.sum(r_wt.reshape(h // 4, 4, w // 4, 4).sum(axis=(1, 3)) ** 2)) * px_area_mm2)
    b16_wt = float(np.sqrt(np.sum(r_wt.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) * px_area_mm2)
    b64_wt = float(np.sqrt(np.sum(r_wt.reshape(h // 64, 64, w // 64, 64).sum(axis=(1, 3)) ** 2)) * px_area_mm2)
    bias_tc_mm2 = float(np.sum(r_tc) * px_area_mm2)
    tot_tc_mm2 = float(np.sum(np.abs(r_tc)) * px_area_mm2)
    b16_tc = float(np.sqrt(np.sum(r_tc.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) * px_area_mm2)
    b16_et = float(np.sqrt(np.sum(r_et.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) * px_area_mm2)

    bnd = np.zeros_like(pred, dtype=bool)
    bnd[:, 1:] |= pred[:, 1:] != pred[:, :-1]
    bnd[1:, :] |= pred[1:, :] != pred[:-1, :]
    bnd_frac = float(np.mean(bnd))
    bnd_ent = float(np.mean(ent[bnd])) if np.any(bnd) else 0.0

    gray = img_u8.mean(axis=-1).astype(np.float32) / 255.0
    brain_cov = float(np.mean(gray > 0.02))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    inter_wt = float(np.sum(p_wt * y_wt))
    union_wt = float(np.sum(y_wt) + np.sum(p_wt * (1.0 - y_wt)))
    exp_iou_wt = inter_wt / max(union_wt, 1.0) if np.sum(y_wt) >= 5 else float(1.0 - np.clip(np.sum(p_wt) / 20.0, 0.0, 1.0))

    mom36 = np.array(
        [
            _sdc(p_wt, y_wt), _sdc(p_tc, y_tc), _sdc(p_et, y_et),
            float(np.mean(top1)), float(np.std(top1)), float(np.percentile(top1, 10)),
            float(np.mean(margin)), float(np.percentile(margin, 10)),
            float(1.0 - np.mean(ent)), float(np.percentile(ent, 90)),
            float(np.mean(y_wt)), float(np.mean(y_tc)), float(np.mean(y_et)), bnd_frac,
            bias_wt_mm2 / tol_wt, abs(bias_wt_mm2) / tol_wt, tot_wt_mm2 / tol_wt,
            b4_wt / tol_wt, b16_wt / tol_wt, b64_wt / tol_wt,
            abs(bias_wt_mm2) / (tot_wt_mm2 + 1e-4),
            bias_tc_mm2 / tol_tc, abs(bias_tc_mm2) / tol_tc, tot_tc_mm2 / tol_tc,
            b16_tc / tol_tc, b16_et / 25.0, exp_iou_wt,
            float(np.max(p_wt)), float(np.max(p_tc)), float(np.max(p_et)),
            float(np.sum(p_wt >= 0.25) * px_area_mm2 / tol_wt),
            float(np.sum((p_wt >= 0.25) & (p_wt < 0.75)) / max(np.sum(p_wt >= 0.15), 1.0)),
            bnd_ent, brain_cov, float(np.mean(gmag)), math.log1p(wt_area_mm2),
        ],
        dtype=np.float32,
    )

    wt_m = (y_wt > 0.5).astype(np.uint8)
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(wt_m, connectivity=4)
    areas_cc = stats_cc[1:, cv2.CC_STAT_AREA] if n_cc > 1 else np.zeros((0,), dtype=np.int32)
    n_foci = max(n_cc - 1, 0)
    n_tiny = int(np.sum(areas_cc <= 12))
    inv_wt = np.pad(1 - wt_m, 1, mode="constant", constant_values=1).astype(np.uint8)
    n_holes = max(int(cv2.connectedComponents(inv_wt, connectivity=8)[0]) - 2, 0)
    tc_m = (y_tc > 0.5).astype(np.uint8)
    n_tc = max(int(cv2.connectedComponents(tc_m, connectivity=4)[0]) - 1, 0)
    cc8 = np.array(
        [
            math.log1p(n_foci), math.log1p(n_tiny), float(n_tiny / max(n_foci, 1)),
            math.log1p(n_holes), float(n_foci - n_holes), math.log1p(n_tc),
            float(np.max(areas_cc) / n_px) if len(areas_cc) > 0 else 0.0, bnd_frac,
        ],
        dtype=np.float32,
    )

    p_wt64 = cv2.resize(p_wt, (64, 64), interpolation=cv2.INTER_AREA)
    ent64 = cv2.resize(ent.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    res64 = cv2.resize(r_wt.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    grad64 = np.clip(cv2.resize(gmag, (64, 64), interpolation=cv2.INTER_AREA), 0.0, 1.6) / 1.6
    sp4 = np.stack([p_wt64, ent64, res64, grad64], axis=0).astype(np.float32)
    return mom36, cc8, sp4


def _live_msd_ph_only(probs: np.ndarray, msd_mod: Any) -> Tuple[np.ndarray, np.ndarray]:
    p_wt = np.clip(1.0 - probs[0], 0.0, 1.0)
    p_tc = np.clip(probs[2] + probs[3], 0.0, 1.0)
    fc_wt, instab_wt = msd_mod.extract_cubical_topology_features(p_wt, grid_size=64, n_levels=15)
    fc_tc, instab_tc = msd_mod.extract_cubical_topology_features(p_tc, grid_size=64, n_levels=11)
    topo18 = np.array([0.7 * fc_wt[k] + 0.3 * fc_tc[k] for k in msd_mod.TOPO_FEATURE_KEYS], dtype=np.float32)
    instab64 = np.maximum(instab_wt, instab_tc).astype(np.float32)
    return topo18, instab64


def benchmark_live_e2e_cityscapes_and_msd(
    cs_dir: Path,
    msd_dir: Path,
    dinov3_root: str,
    device: str,
    n_scenes: int = 200,
) -> Dict[str, Any]:
    """P1-5: True Live Uncached End-to-End Streaming GPU Inference Benchmark (`bs=1`).

    Streams raw unseen test images (`bs=1`) on GPU with ZERO cached probability maps:
      1. Runs frozen fast `m_0` (`MidResASPP` / `FastLightUNet`) on GPU;
      2. Computes online moments + `Lazy-PH` gate + `TMoE-RVNet` forward;
      3. Conditionally executes frozen 311M `DINOv3-ViT-L/16-HALoRA` ONLY when `CD-CAV` escalates;
      4. Compares true end-to-end wall-clock latency (ms/scene & FPS), certified yield `S`, and
         accepted error `R` against exhaustive 311M `DINOv3-ViT-L/16-HALoRA`!
    """
    import prepare_and_cache_cityscapes as cs_mod
    import prepare_and_cache_msd_braintumour as msd_mod

    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    live_res: Dict[str, Any] = {"device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"}

    # --- 1. Live Uncached Cityscapes (200 unseen test street scenes) ---
    cs_fast = cs_mod.MidResASPPNet(cs_mod.NUM_CLASSES)
    cs_fast.load_state_dict(torch.load(cs_dir / "checkpoints" / "cs_mid_resaspp.pt", map_location="cpu", weights_only=False))
    cs_fast = cs_fast.to(dev).eval()

    cs_strong = cs_mod.build_dinov3_seg(dinov3_root, "large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", True)
    cs_strong.load_state_dict(torch.load(cs_dir / "checkpoints" / "cs_dinov3_vitl_halora.pt", map_location="cpu", weights_only=False))
    cs_strong = cs_strong.to(dev).eval()

    # Train 4-state TMoE-RVNet on val_fit (matching exact cached 44d Simple-CC & 54d Dual-Geometry features)
    z_f = np.load(cs_dir / "feature_cache" / "feats_val_fit_cs_mid_resaspp.npz")
    z_c = np.load(cs_dir / "feature_cache" / "feats_val_cal_cs_mid_resaspp.npz")
    sp_f = np.load(cs_dir / "feature_cache" / "sp5_val_fit_cs_mid_resaspp.npy")
    sp_c = np.load(cs_dir / "feature_cache" / "sp5_val_cal_cs_mid_resaspp.npy")
    zs_f = np.load(cs_dir / "feature_cache" / "feats_val_fit_cs_dinov3_vitl_halora.npz")
    zs_c = np.load(cs_dir / "feature_cache" / "feats_val_cal_cs_dinov3_vitl_halora.npz")

    xf_simp = np.hstack([z_f["moments36"], z_f["cc8"]]).astype(np.float64)
    xc_simp = np.hstack([z_c["moments36"], z_c["cc8"]]).astype(np.float64)
    xf_dual = np.hstack([z_f["moments36"], z_f["topo18"]]).astype(np.float64)
    xc_dual = np.hstack([z_c["moments36"], z_c["topo18"]]).astype(np.float64)

    yf_mat = np.column_stack([z_f["Y_mask"], z_f["Y_area"], z_f["Y_joint"]]).astype(np.float32)
    ys_f_mat = np.column_stack([zs_f["Y_mask"], zs_f["Y_area"], zs_f["Y_joint"]]).astype(np.float32)

    sc_s = StandardScaler().fit(xf_simp)
    sc_d = StandardScaler().fit(xf_dual)
    net_s, _ = train_tmoe_rvnet(sc_s.transform(xf_simp), yf_mat, x_sp_tr=sp_f[:, :4], act_post_tr=ys_f_mat[:, None, :], device=device, lam_hcal=0.65, joint_head_mode="softmax4", epochs=32, batch_size=64, seed=42)
    net_d, _ = train_tmoe_rvnet(sc_d.transform(xf_dual), yf_mat, x_sp_tr=sp_f, act_post_tr=ys_f_mat[:, None, :], device=device, lam_hcal=0.65, joint_head_mode="softmax4", epochs=32, batch_size=64, seed=42)
    net_s.eval()
    net_d.eval()

    # Lock escalation threshold (22% esc) & Stage-2 predictor + LTT threshold strictly on val_fit / val_cal!
    prf_d = predict_tmoe_rvnet(net_d, sc_d.transform(xf_dual), sp_f, device=device)
    prc_d = predict_tmoe_rvnet(net_d, sc_d.transform(xc_dual), sp_c, device=device)
    rf_cs = expected_hinge_gaussian(prf_d["act_mu"][:, 0, 1], prf_d["act_sig"][:, 0, 1], 0.81) - certifiable_hinge(prf_d["probs"][:, 1], 0.81)
    rc_cs = expected_hinge_gaussian(prc_d["act_mu"][:, 0, 1], prc_d["act_sig"][:, 0, 1], 0.81) - certifiable_hinge(prc_d["probs"][:, 1], 0.81)
    esc_thr_cs = float(np.quantile(rf_cs, 0.78))
    clf_s2_cs = make_et_clf(61).fit(np.hstack([z_f["moments36"], zs_f["moments36"]]), zs_f["Y_area"])
    p1c_cs = np.maximum(prc_d["probs"][:, 1], clf_s2_cs.predict_proba(np.hstack([z_c["moments36"], zs_c["moments36"]]))[:, 1])
    tau_ltt_cs, _, _ = calibrate_joint_pipeline_ltt(
        prc_d["probs"][:, 1], z_c["Y_area"], (rc_cs >= esc_thr_cs).astype(np.int64), p1c_cs, zs_c["Y_area"],
        alpha=0.10, delta=0.10, use_ltt_fwer=True, ltt_mode="fixed_sequence",
    )

    rgb_te = np.load(cs_dir / "mmap_256x512" / "test_rgb.npy", mmap_mode="r")
    lbl_te = np.load(cs_dir / "mmap_256x512" / "test_lbl.npy", mmap_mode="r")
    n_cs = min(n_scenes, len(rgb_te))

    # Warmup GPU
    dummy_cs = torch.randn(1, 3, cs_mod.IMG_H, cs_mod.IMG_W, device=dev)
    for _ in range(8):
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            _ = cs_mod._forward_logits(cs_fast, dummy_cs)
            _ = cs_mod._forward_logits(cs_strong, dummy_cs)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    casc_ms_cs, exh_ms_cs = [], []
    ph_calls_cs, esc_calls_cs = 0, 0
    acc_flags_cs, y_deliv_cs, y_exh_cs = [], [], []

    for i in range(n_cs):
        rgb = np.asarray(rgb_te[i], dtype=np.uint8)
        gt = np.asarray(lbl_te[i], dtype=np.uint8)
        x_np = ((rgb.astype(np.float32).transpose(2, 0, 1) / 255.0 - cs_mod.IMAGENET_MEAN) / cs_mod.IMAGENET_STD).astype(np.float32)

        # (A) Live End-to-End Risk-Controlled Cascade (Lazy-PH + TMoE-RVNet + CD-CAV)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        xt = torch.from_numpy(x_np).unsqueeze(0).to(dev)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            p0_gpu = F.softmax(cs_mod._forward_logits(cs_fast, xt).float(), dim=1)[0]
        p0_np = p0_gpu.cpu().numpy()
        mom0, cc0, sp4 = _live_cs_fast_and_cc(p0_np, rgb, cs_mod)
        x_s_1 = sc_s.transform(np.concatenate([mom0, cc0])[None, :]).astype(np.float32)
        with torch.no_grad():
            o_s = net_s(torch.from_numpy(x_s_1).to(dev), torch.from_numpy(sp4[None]).to(dev))
            p0_s = float(o_s["probs"][0, 1].item())
        if 0.55 <= p0_s <= 0.92:
            ph_calls_cs += 1
            topo_v, imap = _live_cs_ph_only(p0_np, cs_mod)
            sp5_1 = np.concatenate([sp4, imap[None]], axis=0).astype(np.float32)[None]
            x_d_1 = sc_d.transform(np.concatenate([mom0, topo_v])[None, :]).astype(np.float32)
            with torch.no_grad():
                o_d = net_d(torch.from_numpy(x_d_1).to(dev), torch.from_numpy(sp5_1).to(dev))
                p0_fin = float(o_d["probs"][0, 1].item())
                mu_fin = float(o_d["act_mu"][0, 0, 1].item())
                sg_fin = float(o_d["act_sig"][0, 0, 1].item())
        else:
            p0_fin = p0_s
            mu_fin = float(o_s["act_mu"][0, 0, 1].item())
            sg_fin = float(o_s["act_sig"][0, 0, 1].item())

        r_sc = float(expected_hinge_gaussian(np.array([mu_fin]), np.array([sg_fin]), 0.81)[0] - max(p0_fin - 0.81, 0.0))
        if r_sc >= esc_thr_cs:
            esc_calls_cs += 1
            with torch.no_grad(), torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                ps_gpu = F.softmax(cs_mod._forward_logits(cs_strong, xt).float(), dim=1)[0]
            ps_np = ps_gpu.cpu().numpy()
            moms, _, _ = _live_cs_fast_and_cc(ps_np, rgb, cs_mod)
            p1_fin = max(p0_fin, float(clf_s2_cs.predict_proba(np.concatenate([mom0, moms])[None, :])[0, 1]))
            s_del = p1_fin
            pred_fin = np.argmax(ps_np, axis=0)
        else:
            s_del = p0_fin
            pred_fin = np.argmax(p0_np, axis=0)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        casc_ms_cs.append((time.perf_counter() - t0) * 1000.0)

        # (B) Exhaustive 311M DINOv3-ViT-L/16-HALoRA Baseline
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        xt2 = torch.from_numpy(x_np).unsqueeze(0).to(dev)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            ps_exh = F.softmax(cs_mod._forward_logits(cs_strong, xt2).float(), dim=1)[0]
        pred_exh = torch.argmax(ps_exh, dim=0).cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        exh_ms_cs.append((time.perf_counter() - t1) * 1000.0)

        acc_flags_cs.append(s_del >= tau_ltt_cs)
        y_deliv_cs.append(cs_mod.eval_cityscapes_gt_single(pred_fin, gt)["Y_area"])
        y_exh_cs.append(cs_mod.eval_cityscapes_gt_single(pred_exh, gt)["Y_area"])

    acc_arr_cs = np.array(acc_flags_cs, dtype=bool)
    yd_arr_cs = np.array(y_deliv_cs, dtype=np.int64)
    na_cs = int(np.sum(acc_arr_cs))
    live_res["Cityscapes_Live_E2E"] = {
        "n_streamed_scenes": n_cs,
        "cascade_mean_ms": float(np.mean(casc_ms_cs)),
        "cascade_median_ms": float(np.median(casc_ms_cs)),
        "cascade_fps": float(1000.0 / np.mean(casc_ms_cs)),
        "exhaustive_dinov3_mean_ms": float(np.mean(exh_ms_cs)),
        "exhaustive_dinov3_fps": float(1000.0 / np.mean(exh_ms_cs)),
        "e2e_speedup_x": float(np.mean(exh_ms_cs) / np.mean(casc_ms_cs)),
        "lazy_ph_trigger_rate": ph_calls_cs / n_cs,
        "escalation_rate": esc_calls_cs / n_cs,
        "certified_yield_S": float(np.mean(acc_arr_cs & (yd_arr_cs == 1))),
        "accepted_emp_risk_R": float(np.sum(acc_arr_cs & (yd_arr_cs == 0)) / max(na_cs, 1)),
        "unselective_dinov3_err": float(1.0 - np.mean(y_exh_cs)),
    }
    del cs_fast, cs_strong
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # --- 2. Live Uncached MSD BrainTumour (200 unseen test 3D MRI slices) ---
    msd_fast = msd_mod.FastLightUNet(msd_mod.NUM_CLASSES)
    msd_fast.load_state_dict(torch.load(msd_dir / "checkpoints" / "msd_fast_light_unet.pt", map_location="cpu", weights_only=False))
    msd_fast = msd_fast.to(dev).eval()

    msd_strong = msd_mod.build_dinov3_msd(dinov3_root, "large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", True)
    msd_strong.load_state_dict(torch.load(msd_dir / "checkpoints" / "msd_dinov3_vitl_halora.pt", map_location="cpu", weights_only=False))
    msd_strong = msd_strong.to(dev).eval()

    zm_f = np.load(msd_dir / "feature_cache" / "feats_val_fit_msd_fast_light_unet.npz")
    zm_c = np.load(msd_dir / "feature_cache" / "feats_val_cal_msd_fast_light_unet.npz")
    spm_f = np.load(msd_dir / "feature_cache" / "sp5_val_fit_msd_fast_light_unet.npy")
    spm_c = np.load(msd_dir / "feature_cache" / "sp5_val_cal_msd_fast_light_unet.npy")
    zms_f = np.load(msd_dir / "feature_cache" / "feats_val_fit_msd_dinov3_vitl_halora.npz")
    zms_c = np.load(msd_dir / "feature_cache" / "feats_val_cal_msd_dinov3_vitl_halora.npz")

    xmf_s = np.hstack([zm_f["moments36"], zm_f["cc8"]]).astype(np.float64)
    xmc_s = np.hstack([zm_c["moments36"], zm_c["cc8"]]).astype(np.float64)
    xmf_d = np.hstack([zm_f["moments36"], zm_f["topo18"]]).astype(np.float64)
    xmc_d = np.hstack([zm_c["moments36"], zm_c["topo18"]]).astype(np.float64)
    ymf_mat = np.column_stack([zm_f["Y_mask"], zm_f["Y_area"], zm_f["Y_joint"]]).astype(np.float32)
    yms_f_mat = np.column_stack([zms_f["Y_mask"], zms_f["Y_area"], zms_f["Y_joint"]]).astype(np.float32)

    scm_s = StandardScaler().fit(xmf_s)
    scm_d = StandardScaler().fit(xmf_d)
    netm_s, _ = train_tmoe_rvnet(scm_s.transform(xmf_s), ymf_mat, x_sp_tr=spm_f[:, :4], act_post_tr=yms_f_mat[:, None, :], device=device, lam_hcal=0.65, joint_head_mode="softmax4", epochs=30, batch_size=64, seed=42)
    netm_d, _ = train_tmoe_rvnet(scm_d.transform(xmf_d), ymf_mat, x_sp_tr=spm_f, act_post_tr=yms_f_mat[:, None, :], device=device, lam_hcal=0.65, joint_head_mode="softmax4", epochs=30, batch_size=64, seed=42)
    netm_s.eval()
    netm_d.eval()

    prmf_d = predict_tmoe_rvnet(netm_d, scm_d.transform(xmf_d), spm_f, device=device)
    prmc_d = predict_tmoe_rvnet(netm_d, scm_d.transform(xmc_d), spm_c, device=device)
    rf_msd = expected_hinge_gaussian(prmf_d["act_mu"][:, 0, 1], prmf_d["act_sig"][:, 0, 1], 0.81) - certifiable_hinge(prmf_d["probs"][:, 1], 0.81)
    rc_msd = expected_hinge_gaussian(prmc_d["act_mu"][:, 0, 1], prmc_d["act_sig"][:, 0, 1], 0.81) - certifiable_hinge(prmc_d["probs"][:, 1], 0.81)
    esc_thr_msd = float(np.quantile(rf_msd, 0.80))
    clf_s2_msd = make_et_clf(61).fit(np.hstack([zm_f["moments36"], zms_f["moments36"]]), zms_f["Y_area"])
    p1c_msd = np.maximum(prmc_d["probs"][:, 1], clf_s2_msd.predict_proba(np.hstack([zm_c["moments36"], zms_c["moments36"]]))[:, 1])
    tau_ltt_msd, _, _ = calibrate_joint_pipeline_ltt(
        prmc_d["probs"][:, 1], zm_c["Y_area"], (rc_msd >= esc_thr_msd).astype(np.int64), p1c_msd, zms_c["Y_area"],
        alpha=0.10, delta=0.10, use_ltt_fwer=True, ltt_mode="fixed_sequence",
    )

    img_te = np.load(msd_dir / "mmap_256x256" / "test_img.npy", mmap_mode="r")
    lbl_m_te = np.load(msd_dir / "mmap_256x256" / "test_lbl.npy", mmap_mode="r")
    pa_te = np.load(msd_dir / "mmap_256x256" / "test_px_area.npy", mmap_mode="r")
    n_msd = min(n_scenes, len(img_te))

    dummy_m = torch.randn(1, 3, msd_mod.PAD_SIZE, msd_mod.PAD_SIZE, device=dev)
    for _ in range(8):
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            _ = msd_mod._forward_logits(msd_fast, dummy_m)
            _ = msd_mod._forward_logits(msd_strong, dummy_m)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    casc_ms_m, exh_ms_m = [], []
    ph_calls_m, esc_calls_m = 0, 0
    acc_flags_m, y_deliv_m, y_exh_m = [], [], []

    for i in range(n_msd):
        im = np.asarray(img_te[i], dtype=np.uint8)
        gt = np.asarray(lbl_m_te[i], dtype=np.uint8)
        pa = float(pa_te[i])
        x_np = ((im.astype(np.float32).transpose(2, 0, 1) / 255.0 - msd_mod.IMAGENET_MEAN) / msd_mod.IMAGENET_STD).astype(np.float32)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        xt = torch.from_numpy(x_np).unsqueeze(0).to(dev)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            p0_gpu = F.softmax(msd_mod._forward_logits(msd_fast, xt).float(), dim=1)[0]
        p0_np = p0_gpu.cpu().numpy()
        mom0, cc0, sp4 = _live_msd_fast_and_cc(p0_np, im, pa)
        x_s_1 = scm_s.transform(np.concatenate([mom0, cc0])[None, :]).astype(np.float32)
        with torch.no_grad():
            o_s = netm_s(torch.from_numpy(x_s_1).to(dev), torch.from_numpy(sp4[None]).to(dev))
            p0_s = float(o_s["probs"][0, 1].item())
        if 0.55 <= p0_s <= 0.92:
            ph_calls_m += 1
            topo_v, imap = _live_msd_ph_only(p0_np, msd_mod)
            sp5_1 = np.concatenate([sp4, imap[None]], axis=0).astype(np.float32)[None]
            x_d_1 = scm_d.transform(np.concatenate([mom0, topo_v])[None, :]).astype(np.float32)
            with torch.no_grad():
                o_d = netm_d(torch.from_numpy(x_d_1).to(dev), torch.from_numpy(sp5_1).to(dev))
                p0_fin = float(o_d["probs"][0, 1].item())
                mu_fin = float(o_d["act_mu"][0, 0, 1].item())
                sg_fin = float(o_d["act_sig"][0, 0, 1].item())
        else:
            p0_fin = p0_s
            mu_fin = float(o_s["act_mu"][0, 0, 1].item())
            sg_fin = float(o_s["act_sig"][0, 0, 1].item())

        r_sc = float(expected_hinge_gaussian(np.array([mu_fin]), np.array([sg_fin]), 0.81)[0] - max(p0_fin - 0.81, 0.0))
        if r_sc >= esc_thr_msd:
            esc_calls_m += 1
            with torch.no_grad(), torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                ps_gpu = F.softmax(msd_mod._forward_logits(msd_strong, xt).float(), dim=1)[0]
            ps_np = ps_gpu.cpu().numpy()
            moms, _, _ = _live_msd_fast_and_cc(ps_np, im, pa)
            p1_fin = max(p0_fin, float(clf_s2_msd.predict_proba(np.concatenate([mom0, moms])[None, :])[0, 1]))
            s_del = p1_fin
            pred_fin = np.argmax(ps_np, axis=0)
        else:
            s_del = p0_fin
            pred_fin = np.argmax(p0_np, axis=0)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        casc_ms_m.append((time.perf_counter() - t0) * 1000.0)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        xt2 = torch.from_numpy(x_np).unsqueeze(0).to(dev)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            ps_exh = F.softmax(msd_mod._forward_logits(msd_strong, xt2).float(), dim=1)[0]
        pred_exh = torch.argmax(ps_exh, dim=0).cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        exh_ms_m.append((time.perf_counter() - t1) * 1000.0)

        acc_flags_m.append(s_del >= tau_ltt_msd)
        y_deliv_m.append(msd_mod.eval_msd_gt_single(pred_fin, gt, pa)["Y_area"])
        y_exh_m.append(msd_mod.eval_msd_gt_single(pred_exh, gt, pa)["Y_area"])

    acc_arr_m = np.array(acc_flags_m, dtype=bool)
    yd_arr_m = np.array(y_deliv_m, dtype=np.int64)
    na_m = int(np.sum(acc_arr_m))
    live_res["MSD_BrainTumour_Live_E2E"] = {
        "n_streamed_slices": n_msd,
        "cascade_mean_ms": float(np.mean(casc_ms_m)),
        "cascade_median_ms": float(np.median(casc_ms_m)),
        "cascade_fps": float(1000.0 / np.mean(casc_ms_m)),
        "exhaustive_dinov3_mean_ms": float(np.mean(exh_ms_m)),
        "exhaustive_dinov3_fps": float(1000.0 / np.mean(exh_ms_m)),
        "e2e_speedup_x": float(np.mean(exh_ms_m) / np.mean(casc_ms_m)),
        "lazy_ph_trigger_rate": ph_calls_m / n_msd,
        "escalation_rate": esc_calls_m / n_msd,
        "certified_yield_S": float(np.mean(acc_arr_m & (yd_arr_m == 1))),
        "accepted_emp_risk_R": float(np.sum(acc_arr_m & (yd_arr_m == 0)) / max(na_m, 1)),
        "unselective_dinov3_err": float(1.0 - np.mean(y_exh_m)),
    }
    print("  [P1-5 Live E2E]", json.dumps(live_res, indent=2), flush=True)
    return live_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cs-work-dir", required=True)
    ap.add_argument("--msd-work-dir", required=True)
    ap.add_argument("--dinov3-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cs_dir = Path(args.cs_work_dir)
    msd_dir = Path(args.msd_work_dir)

    cs_models = ["cs_fast_light_unet", "cs_segnet_lite", "cs_mid_resaspp", "cs_dinov3_vits", "cs_dinov3_vitl_halora"]
    msd_models = ["msd_fast_light_unet", "msd_segnet_lite", "msd_mid_resaspp", "msd_dinov3_vits", "msd_dinov3_vitl_halora"]

    print("=== [1/3] Evaluating Autonomous Driving: Cityscapes (19-Class) ===", flush=True)
    cs_pool = load_domain_pool(cs_dir, "mmap_256x512", "cityscapes_pool_summary.json", cs_models, block_key="block_id")
    cs_res = evaluate_domain(
        "Cityscapes_19Class_AutonomousDriving",
        cs_pool,
        cs_models,
        pair_list=[
            ("cs_fast_light_unet", "cs_dinov3_vitl_halora"),
            ("cs_segnet_lite", "cs_dinov3_vitl_halora"),
            ("cs_mid_resaspp", "cs_dinov3_vitl_halora"),
        ],
        b_cal_grid=(50, 75, 95),
        device=args.device,
    )

    print("\n=== [2/3] Evaluating 3D Clinical MRI: MSD Task01_BrainTumour (484 Patients) ===", flush=True)
    msd_pool = load_domain_pool(msd_dir, "mmap_256x256", "msd_pool_summary.json", msd_models, block_key="patient_id")
    msd_res = evaluate_domain(
        "MSD_Task01_BrainTumour_3DMRI",
        msd_pool,
        msd_models,
        pair_list=[
            ("msd_fast_light_unet", "msd_dinov3_vitl_halora"),
            ("msd_segnet_lite", "msd_dinov3_vitl_halora"),
            ("msd_mid_resaspp", "msd_dinov3_vitl_halora"),
        ],
        b_cal_grid=(50, 75, 100, 125, 150),
        device=args.device,
    )

    print("\n=== [3/3] Running P1-5 Live Uncached End-to-End GPU Streaming Benchmark ===", flush=True)
    live_e2e = benchmark_live_e2e_cityscapes_and_msd(cs_dir, msd_dir, args.dinov3_root, args.device, n_scenes=200)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "cityscapes_19class": cs_res,
        "msd_braintumour_3dmri": msd_res,
        "p1_5_live_end_to_end_gpu_benchmark": live_e2e,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nALL CROSS-DOMAIN & LIVE E2E BENCHMARKS DONE -> {out_path} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
