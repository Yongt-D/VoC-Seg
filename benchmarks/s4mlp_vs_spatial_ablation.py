"""Experiment A: Controlled Component-Level Ablation for Flat S4-MLP (Inria 5 Backbones, 3 Seeds).

Isolates:
  1. 4-State Simplex Head (Fréchet coherence): Indep-BCE vs. Softmax4
  2. 4-Channel Spatial CNN Branch S_sp^(4) & Residual Gate tanh(alpha_sp): reports learned alpha_sp
  3. Windowed H-Calibration (lam_hcal=0.65) vs. Standard BCE/NLL (lam_hcal=0.0):
     evaluates 4-State NLL, Upper-Tail ECE, Oracle Equal-Risk S, AND downstream certified LTT yield S
     (both Stage-1 Init-Only and 20%-escalation CD-CAV cascade to DINOv3-HALoRA across 100 42-ortho splits).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from cache_gt_eval_labels_cpu import load_cached_gt
from rs_risk_agent.convex_dual_policy import (
    calibrate_joint_pipeline_ltt,
    certifiable_hinge,
    expected_hinge_gaussian,
)
import rs_risk_agent.tmoe_rvnet as tm_mod
from rs_risk_agent.tmoe_rvnet import (
    compute_frechet_violations,
    predict_tmoe_rvnet,
    train_tmoe_rvnet,
)
from run_m2_frozen_test import fixed_inria_val_fit_cal_split
from run_tpami_cd_cav_benchmark import (
    ALL_MOMENT_KEYS,
    _fit_predict_proba_two,
    _make_clf,
    compute_online_cross_features,
    extract_feature_matrix,
    load_model_cache,
)

RUNS = ROOT / "remote_backup_30007" / "rs_risk_agent_exp" / "runs"
OUT_DIR = ROOT / "results" / "benchmark_audits"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def joint_4state_nll(probs: np.ndarray, y_m: np.ndarray, y_a: np.ndarray) -> float:
    pm = np.clip(probs[:, 0], 1e-6, 1.0 - 1e-6)
    pa = np.clip(probs[:, 1], 1e-6, 1.0 - 1e-6)
    pj = np.clip(probs[:, 2], 1e-6, 1.0 - 1e-6)
    q11 = np.clip(pj, 1e-6, 1.0)
    q10 = np.clip(pm - pj, 1e-6, 1.0)
    q01 = np.clip(pa - pj, 1e-6, 1.0)
    q00 = np.clip(1.0 - pm - pa + pj, 1e-6, 1.0)
    jp = np.column_stack([q00, q10, q01, q11])
    jp = jp / np.sum(jp, axis=1, keepdims=True)
    st = (y_m > 0.5).astype(np.int64) + 2 * (y_a > 0.5).astype(np.int64)
    return float(-np.mean(np.log(jp[np.arange(len(st)), st])))


def upper_tail_ece(probs: np.ndarray, y: np.ndarray, thr: float = 0.65, n_bins: int = 8) -> float:
    m = probs >= thr
    p, yt = (probs[m], y[m]) if np.sum(m) >= 15 else (probs, y)
    edges = np.linspace(float(np.min(p)), float(np.max(p)) + 1e-9, n_bins + 1)
    ece = 0.0
    n = len(p)
    for bi in range(n_bins):
        bm = (p >= edges[bi]) & (p < edges[bi + 1])
        if np.any(bm):
            ece += (np.sum(bm) / n) * abs(float(np.mean(p[bm])) - float(np.mean(yt[bm])))
    return float(ece)


def oracle_eq_risk(sc: np.ndarray, y: np.ndarray, alpha: float = 0.10) -> float:
    order = np.argsort(sc)[::-1]
    err = (1 - y[order]).astype(np.float64)
    ks = np.arange(1, len(sc) + 1, dtype=np.float64)
    valid = np.where((np.cumsum(err) / ks) <= alpha + 1e-12)[0]
    if len(valid) == 0:
        return 0.0
    tau = float(sc[order][int(valid[-1])])
    return float(np.mean((sc >= tau) & (y == 1)))


def eval_100split_tile_ltt(
    sc_u: np.ndarray,
    y_u: np.ndarray,
    sc_fit_ref: np.ndarray,
    os_ix: List[np.ndarray],
    perms: List[np.ndarray],
    alpha: float = 0.10,
    delta: float = 0.10,
    b_cal: int = 25,
) -> tuple[float, float]:
    sl, rl = [], []
    for pm in perms:
        ic = np.concatenate([os_ix[p] for p in pm[:b_cal]])
        it = np.concatenate([os_ix[p] for p in pm[b_cal:]])
        tk, _, _ = calibrate_joint_pipeline_ltt(
            sc_u[ic],
            y_u[ic],
            np.zeros(len(ic), dtype=np.int64),
            sc_u[ic],
            y_u[ic],
            alpha=alpha,
            delta=delta,
            use_ltt_fwer=True,
            ltt_mode="fixed_sequence",
            fit_scores=sc_fit_ref,
        )
        ac = sc_u[it] >= tk
        na = int(np.sum(ac))
        sl.append(float(np.mean(ac & (y_u[it] == 1))))
        rl.append(float(np.sum(ac & (y_u[it] == 0)) / na) if na > 0 else 0.0)
    return float(np.mean(sl)), float(np.mean(rl))


def train_flat_variant(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_sp_tr: np.ndarray | None,
    act_tr: np.ndarray,
    groups_tr: np.ndarray,
    use_spatial: bool,
    joint_head_mode: str,
    lam_hcal: float,
    hidden_dim: int = 96,
    device: str = "cuda",
    seed: int = 42,
):
    orig_cls = tm_mod.TMoE_RVNet

    class FlatS4MLP(orig_cls):
        def __init__(self, *args, **kwargs):
            kwargs["hidden_dim"] = hidden_dim
            kwargs["use_moe"] = False
            super().__init__(*args, **kwargs)

    tm_mod.TMoE_RVNet = FlatS4MLP
    try:
        net, _ = train_tmoe_rvnet(
            x_tr,
            y_tr,
            x_sp_tr=x_sp_tr if use_spatial else None,
            act_post_tr=act_tr,
            groups_tr=groups_tr,
            device=device,
            use_spatial=use_spatial,
            use_moe=False,
            joint_head_mode=joint_head_mode,
            lam_hcal=lam_hcal,
            epochs=40,
            batch_size=64,
            seed=seed,
        )
    finally:
        tm_mod.TMoE_RVNet = orig_cls
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    alpha_sp = float(net.sp_gate.detach().cpu().item()) if (use_spatial and hasattr(net, "sp_gate")) else None
    gate_val = float(0.5 * np.tanh(alpha_sp)) if alpha_sp is not None else None
    return net, n_params, alpha_sp, gate_val


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running S4-MLP component ablation on {device}", flush=True)

    iv_dir = RUNS / "tpami_val_cache" / "inria_val"
    it_dir = RUNS / "m2_test_cache" / "inria_test"
    topo_dir = RUNS / "method_v2" / "topo_cache"

    models_5 = ["meta_segnet_inria", "segnet_inria", "deeplabv3plus_inria", "swin_inria", "transunet_inria"]
    mcache: Dict[str, Dict[str, Any]] = {}
    for mid in models_5 + ["halora_fpn_ema_inria"]:
        rv, _ = load_model_cache(iv_dir, mid)
        rt, _ = load_model_cache(it_dir, mid)
        entry: Dict[str, Any] = {
            "rv": rv,
            "rt": rt,
            "lv": load_cached_gt("inria_val", mid),
            "lt": load_cached_gt("inria_test", mid),
            "xv_mom": extract_feature_matrix(rv, ALL_MOMENT_KEYS),
            "xt_mom": extract_feature_matrix(rt, ALL_MOMENT_KEYS),
            "groups_v": np.asarray([r["spatial_group_id"] for r in rv]),
            "groups_t": np.asarray([r["spatial_group_id"] for r in rt]),
        }
        sp_v = topo_dir / f"spatial64_v2_inria_val_{mid}.npy"
        if sp_v.is_file():
            # Strictly 4-channel S_sp^(4) = [p_fg, H(p), r_fg, ||grad I||] (no I_topo)
            entry["sp_v4"] = np.load(sp_v)[:, :4].astype(np.float32)
            entry["sp_t4"] = np.load(topo_dir / f"spatial64_v2_inria_test_{mid}.npy")[:, :4].astype(np.float32)
        mcache[mid] = entry

    d_dino = mcache["halora_fpn_ema_inria"]
    fit_i, cal_i, _, _ = fixed_inria_val_fit_cal_split(d_dino["rv"])
    ys_fit = np.column_stack([
        d_dino["lv"]["T-mask"][fit_i],
        d_dino["lv"]["T-area"][fit_i],
        d_dino["lv"]["joint"][fit_i],
    ]).astype(np.float32)

    orthos_u = np.concatenate([d_dino["groups_v"][cal_i], d_dino["groups_t"]])
    uniq_os = np.unique(orthos_u)
    os_ix = [np.where(orthos_u == o)[0] for o in uniq_os]
    rng = np.random.default_rng(202630)
    perms = [rng.permutation(len(uniq_os)) for _ in range(100)]

    variants = [
        ("V1_Indep_NoSp_NoHCal", False, "independent", 0.0),
        ("V2_S4_NoSp_NoHCal", False, "softmax4", 0.0),
        ("V3_S4_NoSp_HCal", False, "softmax4", 0.65),
        ("V4_S4_Sp_NoHCal", True, "softmax4", 0.0),
        ("V5_S4_Full_Sp_HCal", True, "softmax4", 0.65),
    ]
    seeds = [42, 43, 44]

    results: Dict[str, Any] = {"device": device, "seeds": seeds, "models": {}, "aggregate": {}}

    for m_name in models_5:
        dm = mcache[m_name]
        xv47, xt47 = dm["xv_mom"], dm["xt_mom"]
        sc47 = StandardScaler().fit(xv47[fit_i])
        xf_s, xc_s, xt_s = sc47.transform(xv47[fit_i]), sc47.transform(xv47[cal_i]), sc47.transform(xt47)
        yf_m = np.column_stack([
            dm["lv"]["T-mask"][fit_i],
            dm["lv"]["T-area"][fit_i],
            dm["lv"]["joint"][fit_i],
        ]).astype(np.float32)

        # Shared Stage-2 ET predictor for cascade evaluation (identical across all S4-MLP variants!)
        cr_v = compute_online_cross_features(iv_dir, dm["rv"], d_dino["rv"], m_name, "halora_fpn_ema_inria")
        cr_t = compute_online_cross_features(it_dir, dm["rt"], d_dino["rt"], m_name, "halora_fpn_ema_inria")
        xs2_f = np.hstack([xv47[fit_i], d_dino["xv_mom"][fit_i], cr_v[fit_i]])
        xs2_c = np.hstack([xv47[cal_i], d_dino["xv_mom"][cal_i], cr_v[cal_i]])
        xs2_t = np.hstack([xt47, d_dino["xt_mom"], cr_t])
        raw_s2_c_m, raw_s2_t_m = _fit_predict_proba_two(_make_clf("et", 61), xs2_f, d_dino["lv"]["T-mask"][fit_i], xs2_c, xs2_t)
        raw_s2_c_a, raw_s2_t_a = _fit_predict_proba_two(_make_clf("et", 62), xs2_f, d_dino["lv"]["T-area"][fit_i], xs2_c, xs2_t)
        s2_u_m = np.concatenate([raw_s2_c_m, raw_s2_t_m])
        s2_u_a = np.concatenate([raw_s2_c_a, raw_s2_t_a])

        y0_u_m = np.concatenate([dm["lv"]["T-mask"][cal_i], dm["lt"]["T-mask"]])
        y0_u_a = np.concatenate([dm["lv"]["T-area"][cal_i], dm["lt"]["T-area"]])
        ys_u_m = np.concatenate([d_dino["lv"]["T-mask"][cal_i], d_dino["lt"]["T-mask"]])
        ys_u_a = np.concatenate([d_dino["lv"]["T-area"][cal_i], d_dino["lt"]["T-area"]])
        ym_t, ya_t, yj_t = dm["lt"]["T-mask"], dm["lt"]["T-area"], dm["lt"]["joint"]

        results["models"][m_name] = {}
        print(f"\n--- Backbone: {m_name} ---", flush=True)

        for v_name, use_sp, jmode, lh in variants:
            seed_rows = []
            for sd in seeds:
                net, n_par, a_sp, g_sp = train_flat_variant(
                    xf_s, yf_m, dm["sp_v4"][fit_i], ys_fit[:, None, :], dm["groups_v"][fit_i],
                    use_spatial=use_sp, joint_head_mode=jmode, lam_hcal=lh,
                    hidden_dim=96, device=device, seed=sd,
                )
                pr_f = predict_tmoe_rvnet(net, xf_s, dm["sp_v4"][fit_i] if use_sp else None, device=device)
                pr_c = predict_tmoe_rvnet(net, xc_s, dm["sp_v4"][cal_i] if use_sp else None, device=device)
                pr_t = predict_tmoe_rvnet(net, xt_s, dm["sp_t4"] if use_sp else None, device=device)

                fv = compute_frechet_violations(pr_t["probs"])["any_viol_rate"]
                nll4 = joint_4state_nll(pr_t["probs"], ym_t, ya_t) if jmode == "softmax4" else None
                tece_m = upper_tail_ece(pr_t["probs"][:, 0], ym_t)
                tece_a = upper_tail_ece(pr_t["probs"][:, 1], ya_t)
                tece_j = upper_tail_ece(pr_t["probs"][:, 2], yj_t)
                tece_mean = float(np.mean([tece_m, tece_a, tece_j]))
                eq_m = oracle_eq_risk(pr_t["probs"][:, 0], ym_t, 0.10)
                eq_a = oracle_eq_risk(pr_t["probs"][:, 1], ya_t, 0.10)

                # Certified Tile-LTT (42-ortho 100-split, alpha=0.10, delta=0.10)
                # 1) Stage-1 Init-Only
                p0_u_m = np.concatenate([pr_c["probs"][:, 0], pr_t["probs"][:, 0]])
                p0_u_a = np.concatenate([pr_c["probs"][:, 1], pr_t["probs"][:, 1]])
                s_init_m, _ = eval_100split_tile_ltt(p0_u_m, y0_u_m, pr_f["probs"][:, 0], os_ix, perms)
                s_init_a, _ = eval_100split_tile_ltt(p0_u_a, y0_u_a, pr_f["probs"][:, 1], os_ix, perms)

                # 2) Full CD-CAV 20% escalation cascade
                s_casc_vals = []
                for ti, (p0_u, s2_u, y0_u, ys_u) in enumerate([(p0_u_m, s2_u_m, y0_u_m, ys_u_m), (p0_u_a, s2_u_a, y0_u_a, ys_u_a)]):
                    rf = expected_hinge_gaussian(pr_f["act_mu"][:, 0, ti], pr_f["act_sig"][:, 0, ti], 0.81) - certifiable_hinge(pr_f["probs"][:, ti], 0.81)
                    ru = expected_hinge_gaussian(
                        np.concatenate([pr_c["act_mu"][:, 0, ti], pr_t["act_mu"][:, 0, ti]]),
                        np.concatenate([pr_c["act_sig"][:, 0, ti], pr_t["act_sig"][:, 0, ti]]),
                        0.81,
                    ) - certifiable_hinge(p0_u, 0.81)
                    thr = float(np.quantile(rf, 0.80))
                    esc = ru >= thr
                    p1_u = np.maximum(p0_u, s2_u)
                    sc_deliv = np.where(esc, p1_u, p0_u)
                    y_deliv = np.where(esc, ys_u, y0_u)
                    s_c, _ = eval_100split_tile_ltt(sc_deliv, y_deliv, pr_f["probs"][:, ti], os_ix, perms)
                    s_casc_vals.append(s_c)

                seed_rows.append({
                    "seed": sd,
                    "params": n_par,
                    "alpha_sp": a_sp,
                    "gate_val": g_sp,
                    "frechet_viol": fv,
                    "nll_4state": nll4,
                    "tail_ece_mean": tece_mean,
                    "tail_ece_mask": tece_m,
                    "tail_ece_area": tece_a,
                    "eqS_mask": eq_m,
                    "eqS_area": eq_a,
                    "ltt_init_mask": s_init_m,
                    "ltt_init_area": s_init_a,
                    "ltt_casc_mask": s_casc_vals[0],
                    "ltt_casc_area": s_casc_vals[1],
                })

            agg_v: Dict[str, Any] = {"params": seed_rows[0]["params"], "seeds": seed_rows}
            for mk in [
                "frechet_viol", "tail_ece_mean", "tail_ece_mask", "tail_ece_area",
                "eqS_mask", "eqS_area", "ltt_init_mask", "ltt_init_area", "ltt_casc_mask", "ltt_casc_area"
            ]:
                vals = [r[mk] for r in seed_rows]
                agg_v[mk] = round(float(np.mean(vals)), 4)
                agg_v[f"{mk}_std"] = round(float(np.std(vals)), 4)
            if seed_rows[0]["nll_4state"] is not None:
                vals = [r["nll_4state"] for r in seed_rows]
                agg_v["nll_4state"] = round(float(np.mean(vals)), 4)
                agg_v["nll_4state_std"] = round(float(np.std(vals)), 4)
            if seed_rows[0]["alpha_sp"] is not None:
                av = [r["alpha_sp"] for r in seed_rows]
                gv = [r["gate_val"] for r in seed_rows]
                agg_v["alpha_sp_mean"] = round(float(np.mean(av)), 4)
                agg_v["abs_alpha_sp_mean"] = round(float(np.mean(np.abs(av))), 4)
                agg_v["abs_gate_mean"] = round(float(np.mean(np.abs(gv))), 4)
            results["models"][m_name][v_name] = agg_v
            sp_str = f"|a_sp|={agg_v['abs_alpha_sp_mean']:.3f}(g={agg_v['abs_gate_mean']:.3f})" if "abs_alpha_sp_mean" in agg_v else "no-sp"
            nll_str = f"{agg_v['nll_4state']:.3f}" if "nll_4state" in agg_v else "  ---"
            print(
                f"  {v_name:22s} ({agg_v['params']:5d}p, {sp_str:20s}) | "
                f"Fr={agg_v['frechet_viol']*100:4.1f}% NLL={nll_str} TECE={agg_v['tail_ece_mean']:.3f} | "
                f"InitS(M/A)={agg_v['ltt_init_mask']:.3f}/{agg_v['ltt_init_area']:.3f} | "
                f"CascS(M/A)={agg_v['ltt_casc_mask']:.3f}/{agg_v['ltt_casc_area']:.3f}",
                flush=True,
            )

    print("\n=== 5-BACKBONE AGGREGATE MEAN ===", flush=True)
    for v_name, _, _, _ in variants:
        row: Dict[str, Any] = {"params": results["models"][models_5[0]][v_name]["params"]}
        for mk in [
            "frechet_viol", "tail_ece_mean", "tail_ece_mask", "tail_ece_area",
            "eqS_mask", "eqS_area", "ltt_init_mask", "ltt_init_area", "ltt_casc_mask", "ltt_casc_area"
        ]:
            row[mk] = round(float(np.mean([results["models"][m][v_name][mk] for m in models_5])), 4)
        if "nll_4state" in results["models"][models_5[0]][v_name]:
            row["nll_4state"] = round(float(np.mean([results["models"][m][v_name]["nll_4state"] for m in models_5])), 4)
        if "abs_alpha_sp_mean" in results["models"][models_5[0]][v_name]:
            row["abs_alpha_sp_mean"] = round(float(np.mean([results["models"][m][v_name]["abs_alpha_sp_mean"] for m in models_5])), 4)
            row["abs_gate_mean"] = round(float(np.mean([results["models"][m][v_name]["abs_gate_mean"] for m in models_5])), 4)
        results["aggregate"][v_name] = row
        nll_s = f"{row['nll_4state']:.3f}" if "nll_4state" in row else "  ---"
        sp_s = f"|a_sp|={row['abs_alpha_sp_mean']:.3f},|g|={row['abs_gate_mean']:.3f}" if "abs_alpha_sp_mean" in row else "no-sp"
        print(
            f"  {v_name:22s} ({row['params']:5d}p, {sp_s:21s}) | "
            f"Fr={row['frechet_viol']*100:4.1f}% NLL={nll_s} TECE={row['tail_ece_mean']:.3f} | "
            f"EqS={row['eqS_mask']:.3f}/{row['eqS_area']:.3f} | "
            f"InitLTT={row['ltt_init_mask']:.3f}/{row['ltt_init_area']:.3f} | "
            f"CascLTT={row['ltt_casc_mask']:.3f}/{row['ltt_casc_area']:.3f}",
            flush=True,
        )

    results["wall_sec"] = round(time.perf_counter() - t0, 1)
    out_path = OUT_DIR / "expA_s4mlp_component_ablation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path} in {results['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
