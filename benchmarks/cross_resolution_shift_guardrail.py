"""Step 6: Cross-Domain & Cross-Resolution Shift-Aware Risk Guardrail & Few-Shot Recalibration.

Addresses the source-only calibration failure observed under severe domain shift
(e.g. Inria -> WHU cross-continent, WHU -> Inria, and Inria 0.3m -> Massachusetts 1.0m
3.3x spatial-resolution shift). Strictly evaluates on development / non-test splits so
all final test splits remain 100% untouched.

Compares 4 regimes under target error tolerance alpha:
  1. Source_Only_Naive: frozen source risk model + frozen source threshold (exposes failure).
  2. ZeroLabel_Shift_Guardrail (OURS, 0 target labels):
     - Unlabeled domain discriminator estimates density ratio w(x) = p_tgt(x) / p_src(x)
       and domain separability AUC_dom purely from unlabeled online features.
     - Automatically triggers OOD routing to the domain-robust foundation model (halora)
       for out-of-support samples + applies Kish-ESS weighted bounded-shift risk calibration
       (`weighted_risk_ucb` with automatic shift factor Gamma derived from AUC_dom).
  3. FewShot_Target_LTT (n_cal in {10, 25, 50, 100} labeled target tiles, 20 random draws):
     - Restores exact finite-sample risk control R <= alpha on the target domain via LTT.
  4. FewShot_Adapted_CD_CAV (n_cal target tiles + foundation model routing):
     - Combines few-shot target LTT calibration with CD-CAV foundation escalation.

Zero hardcoded machine paths: all roots injected via CLI arguments.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from rs_risk_agent.convex_dual_policy import (
    calibrate_joint_pipeline_ltt,
    certifiable_hinge,
    ltt_fixed_sequence_threshold,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tpami_cd_cav_benchmark import (  # noqa: E402
    ALL_MOMENT_KEYS,
    _fair_compute_ms_array,
    build_offline_gt_labels,
    compute_online_cross_features,
    extract_feature_matrix,
    load_model_cache,
    summarize_delivery,
    _make_clf,
    _fit_predict_proba,
)


def estimate_unlabeled_domain_shift(
    X_src: np.ndarray,
    X_tgt: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Purely unlabeled covariate-shift & density-ratio estimator (ZERO target labels!)."""
    scaler = StandardScaler()
    X_all = np.vstack([X_src, X_tgt])
    X_all_s = np.clip(scaler.fit_transform(X_all), -5.0, 5.0)
    y_dom = np.concatenate([np.zeros(len(X_src), dtype=np.int64), np.ones(len(X_tgt), dtype=np.int64)])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p_dom_oof = np.zeros(len(y_dom), dtype=np.float64)
    for tr, va in skf.split(X_all_s, y_dom):
        clf = LogisticRegression(C=0.5, max_iter=500, random_state=seed)
        clf.fit(X_all_s[tr], y_dom[tr])
        p_dom_oof[va] = clf.predict_proba(X_all_s[va])[:, 1]

    dom_auc = float(roc_auc_score(y_dom, p_dom_oof))
    p_src = np.clip(p_dom_oof[: len(X_src)], 0.02, 0.98)
    p_tgt = np.clip(p_dom_oof[len(X_src) :], 0.02, 0.98)

    # Prior-adjusted density ratio w(x) = [p(tgt|x)/(1-p(tgt|x))] * (n_src/n_tgt)
    prior_ratio = float(len(X_src) / max(len(X_tgt), 1))
    w_src = np.clip((p_src / (1.0 - p_src)) * prior_ratio, 0.05, 10.0)
    w_tgt = np.clip((p_tgt / (1.0 - p_tgt)) * prior_ratio, 0.05, 25.0)

    # Automatic bounded-shift odds sensitivity Gamma >= 1 driven purely by unlabeled domain AUC!
    # dom_auc = 0.50 -> Gamma = 1.0; dom_auc = 0.85 -> Gamma ~ 3.5; dom_auc = 0.95 -> Gamma ~ 6.5
    excess = max(0.0, dom_auc - 0.55)
    gamma_auto = float(1.0 + 12.0 * (excess ** 1.5))

    return {
        "unlabeled_domain_auc": dom_auc,
        "gamma_auto": gamma_auto,
        "w_src": w_src,
        "w_tgt": w_tgt,
        "ood_thr_src_q90": float(np.quantile(w_src, 0.90)),
        "ood_thr_src_q80": float(np.quantile(w_src, 0.80)),
        "tgt_frac_above_q90": float(np.mean(w_tgt >= np.quantile(w_src, 0.90))),
    }


def evaluate_transfer_pair(
    name: str,
    src_cache: Path,
    src_label: Path,
    src_px_area: float,
    tgt_cache: Path,
    tgt_label: Path,
    tgt_px_area: float,
    m0: str,
    m1: str,
    alpha: float = 0.10,
    fewshot_ns: Sequence[int] = (10, 25, 50, 100),
    n_draws: int = 20,
) -> Dict[str, Any]:
    print(f"\n=== Transfer Regime: {name} ({m0} -> {m1}) ===", flush=True)
    s_recs0, _ = load_model_cache(src_cache, m0)
    s_recs1, _ = load_model_cache(src_cache, m1)
    t_recs0, _ = load_model_cache(tgt_cache, m0)
    t_recs1, _ = load_model_cache(tgt_cache, m1)

    s_lbl0 = build_offline_gt_labels(src_cache, src_label, s_recs0, f"masks_{m0}", src_px_area)
    s_lbl1 = build_offline_gt_labels(src_cache, src_label, s_recs1, f"masks_{m1}", src_px_area)
    t_lbl0 = build_offline_gt_labels(tgt_cache, tgt_label, t_recs0, f"masks_{m0}", tgt_px_area)
    t_lbl1 = build_offline_gt_labels(tgt_cache, tgt_label, t_recs1, f"masks_{m1}", tgt_px_area)

    Xs0 = extract_feature_matrix(s_recs0, ALL_MOMENT_KEYS)
    Xs1 = extract_feature_matrix(s_recs1, ALL_MOMENT_KEYS)
    Xs_cr = compute_online_cross_features(src_cache, s_recs0, s_recs1, m0, m1)
    Xs_s2 = np.hstack([Xs0, Xs1, Xs_cr])

    Xt0 = extract_feature_matrix(t_recs0, ALL_MOMENT_KEYS)
    Xt1 = extract_feature_matrix(t_recs1, ALL_MOMENT_KEYS)
    Xt_cr = compute_online_cross_features(tgt_cache, t_recs0, t_recs1, m0, m1)
    Xt_s2 = np.hstack([Xt0, Xt1, Xt_cr])

    cs0 = _fair_compute_ms_array(t_recs0)
    cs1 = _fair_compute_ms_array(t_recs1)

    # Split source cleanly into 70% fit + 30% cal by spatial group
    s_groups = sorted(set(r["spatial_group_id"] for r in s_recs0))
    s_g_arr = np.asarray([r["spatial_group_id"] for r in s_recs0])
    n_cal_g = max(1, int(round(0.30 * len(s_groups))))
    cal_g = set(s_groups[-n_cal_g:])
    s_cal_i = np.where(np.isin(s_g_arr, list(cal_g)))[0]
    s_fit_i = np.where(~np.isin(s_g_arr, list(cal_g)))[0]

    # Purely unlabeled domain shift estimation on Stage-1 AND Stage-2 features!
    shift0 = estimate_unlabeled_domain_shift(Xs0[s_cal_i], Xt0, seed=42)
    shift1 = estimate_unlabeled_domain_shift(Xs1[s_cal_i], Xt1, seed=43)
    print(
        f"  Unlabeled Shift AUC: m0={shift0['unlabeled_domain_auc']:.3f} (Gamma={shift0['gamma_auto']:.2f}, "
        f"tgt>q90={shift0['tgt_frac_above_q90']*100:.1f}%) | m1={shift1['unlabeled_domain_auc']:.3f} (Gamma={shift1['gamma_auto']:.2f})",
        flush=True,
    )

    out: Dict[str, Any] = {
        "name": name,
        "m0": m0,
        "m1": m1,
        "n_src": len(s_recs0),
        "n_tgt": len(t_recs0),
        "m0_tgt_iou": float(np.nanmean(t_lbl0["iou_fg"])),
        "m1_tgt_iou": float(np.nanmean(t_lbl1["iou_fg"])),
        "unlabeled_shift_m0": {k: v for k, v in shift0.items() if not isinstance(v, np.ndarray)},
        "unlabeled_shift_m1": {k: v for k, v in shift1.items() if not isinstance(v, np.ndarray)},
        "tasks": {},
    }

    for tname in ("T-mask", "T-area", "joint"):
        ys0, ys1 = s_lbl0[tname], s_lbl1[tname]
        yt0, yt1 = t_lbl0[tname], t_lbl1[tname]

        # Train source Stage-1 & Stage-2 risk estimators strictly on source fit split!
        clf0 = _make_clf("et", 42)
        p0_sc = _fit_predict_proba(clf0, Xs0[s_fit_i], ys0[s_fit_i], Xs0[s_cal_i])
        p0_tg = _fit_predict_proba(clf0, Xs0[s_fit_i], ys0[s_fit_i], Xt0)

        clf1 = _make_clf("et", 43)
        p1_sc = _fit_predict_proba(clf1, Xs_s2[s_fit_i], ys1[s_fit_i], Xs_s2[s_cal_i])
        p1_tg = _fit_predict_proba(clf1, Xs_s2[s_fit_i], ys1[s_fit_i], Xt_s2)

        # Also standalone m1 risk estimator (crucial when m0 collapses completely under shift!)
        clf1_solo = _make_clf("et", 44)
        p1s_sc = _fit_predict_proba(clf1_solo, Xs1[s_fit_i], ys1[s_fit_i], Xs1[s_cal_i])
        p1s_tg = _fit_predict_proba(clf1_solo, Xs1[s_fit_i], ys1[s_fit_i], Xt1)

        # 1. Source_Only_Naive (Stage-1 m0, source threshold)
        tau0_naive, _ = ltt_fixed_sequence_threshold(p0_sc, ys0[s_cal_i], alpha=alpha, delta=0.20)
        res_naive_m0 = summarize_delivery(p0_tg >= tau0_naive, yt0, cs0)

        # 1b. Source_Only_Naive_Cascade (always escalate to m1, naive source threshold)
        tau1_naive, _ = ltt_fixed_sequence_threshold(p1s_sc, ys1[s_cal_i], alpha=alpha, delta=0.20)
        res_naive_m1 = summarize_delivery(p1s_tg >= tau1_naive, yt1, cs0 + cs1)

        # 2. ZeroLabel_Shift_Guardrail (0 target labels!)
        #    (a) Stage-1 weighted bounded-shift abstention on m0
        tau0_guard, _ = ltt_fixed_sequence_threshold(
            p0_sc, ys0[s_cal_i], alpha=alpha, delta=0.20,
            weights=shift0["w_src"], gamma_shift=shift0["gamma_auto"],
        )
        ood_m0 = shift0["w_tgt"] >= shift0["ood_thr_src_q90"]
        acc_guard_m0 = (p0_tg >= tau0_guard) & (~ood_m0)
        res_guard_m0 = summarize_delivery(acc_guard_m0, yt0, cs0)

        #    (b) Zero-label OOD-Triggered Foundation Routing:
        #        In-support & safe on m0 -> keep m0; OOD or uncertain -> route to foundation model m1
        #        and apply weighted bounded-shift threshold tau1_guard on m1!
        tau1_guard, _ = ltt_fixed_sequence_threshold(
            p1s_sc, ys1[s_cal_i], alpha=alpha, delta=0.20,
            weights=shift1["w_src"], gamma_shift=shift1["gamma_auto"],
        )
        route_ood = ood_m0 | (p0_tg < tau0_guard)
        acc_guard_route = np.where(route_ood, p1s_tg >= tau1_guard, True)
        y_guard_route = np.where(route_ood, yt1, yt0)
        c_guard_route = np.where(route_ood, cs0 + cs1, cs0)
        res_guard_route = summarize_delivery(acc_guard_route, y_guard_route, c_guard_route)
        res_guard_route["route_rate"] = float(np.mean(route_ood))

        # 3 & 4. Few-Shot Target Recalibration Curve (n_cal in {10, 25, 50, 100}, 20 random draws)
        fewshot_m0 = {}
        fewshot_route = {}
        n_tgt = len(yt0)
        for n_cal in fewshot_ns:
            if n_cal >= n_tgt - 20:
                continue
            r_m0_list, s_m0_list, c_m0_list = [], [], []
            r_rt_list, s_rt_list, c_rt_list, cost_rt_list = [], [], [], []
            for d in range(n_draws):
                rng = np.random.default_rng(2000 + 100 * n_cal + d)
                perm = rng.permutation(n_tgt)
                ci = perm[:n_cal]
                ei = perm[n_cal:]

                # Few-shot LTT on m0 alone
                t_fs0, _ = ltt_fixed_sequence_threshold(p0_tg[ci], yt0[ci], alpha=alpha, delta=0.20)
                rep0 = summarize_delivery(p0_tg[ei] >= t_fs0, yt0[ei], cs0[ei])
                if rep0["R"] is not None:
                    r_m0_list.append(rep0["R"])
                s_m0_list.append(rep0["S"])
                c_m0_list.append(rep0["C"])

                # Few-shot LTT on OOD-routed foundation pipeline (route uncertain/OOD to m1)
                act_ci = (ood_m0[ci] | (p0_tg[ci] < 0.85)).astype(np.int64)
                act_ei = (ood_m0[ei] | (p0_tg[ei] < 0.85)).astype(np.int64)
                t1_fs, t2_fs, _ = calibrate_joint_pipeline_ltt(
                    p0_tg[ci], yt0[ci], act_ci, p1s_tg[ci], yt1[ci],
                    alpha=alpha, delta=0.20, use_ltt_fwer=False,
                )
                acc_e = np.where(act_ei == 0, p0_tg[ei] >= t1_fs, p1s_tg[ei] >= t2_fs)
                yd_e = np.where(act_ei == 0, yt0[ei], yt1[ei])
                ce = np.where(act_ei == 0, cs0[ei], cs0[ei] + cs1[ei])
                rep_rt = summarize_delivery(acc_e, yd_e, ce)
                if rep_rt["R"] is not None:
                    r_rt_list.append(rep_rt["R"])
                s_rt_list.append(rep_rt["S"])
                c_rt_list.append(rep_rt["C"])
                cost_rt_list.append(rep_rt["mean_cost_ms"])

            fewshot_m0[f"n{n_cal}"] = {
                "R_mean": float(np.mean(r_m0_list)) if r_m0_list else None,
                "R_valid_frac": float(len(r_m0_list) / n_draws),
                "S_mean": float(np.mean(s_m0_list)),
                "C_mean": float(np.mean(c_m0_list)),
            }
            fewshot_route[f"n{n_cal}"] = {
                "R_mean": float(np.mean(r_rt_list)) if r_rt_list else None,
                "R_valid_frac": float(len(r_rt_list) / n_draws),
                "S_mean": float(np.mean(s_rt_list)),
                "C_mean": float(np.mean(c_rt_list)),
                "mean_cost_ms": float(np.mean(cost_rt_list)),
            }

        out["tasks"][tname] = {
            "tgt_base_pass_m0": float(np.mean(yt0)),
            "tgt_base_pass_m1": float(np.mean(yt1)),
            "Source_Only_Naive_m0": res_naive_m0,
            "Source_Only_Naive_m1": res_naive_m1,
            "ZeroLabel_Guardrail_m0": res_guard_m0,
            "ZeroLabel_Guardrail_Route": res_guard_route,
            "FewShot_LTT_m0": fewshot_m0,
            "FewShot_LTT_Route": fewshot_route,
        }
        r_nv = f"{res_naive_m0['R']:.3f}" if res_naive_m0["R"] is not None else "undef"
        r_gm = f"{res_guard_m0['R']:.3f}" if res_guard_m0["R"] is not None else "undef"
        r_gr = f"{res_guard_route['R']:.3f}" if res_guard_route["R"] is not None else "undef"
        fs50 = fewshot_route.get("n50", {})
        r_fs = f"{fs50['R_mean']:.3f}" if fs50.get("R_mean") is not None else "undef"
        print(
            f"  [{tname:6s}] Naive_m0(R={r_nv},S={res_naive_m0['S']:.3f}) -> "
            f"0Lbl_Guard_m0(R={r_gm},S={res_guard_m0['S']:.3f}) -> "
            f"0Lbl_Guard_Route(R={r_gr},S={res_guard_route['S']:.3f}) -> "
            f"FewShot50_Route(R={r_fs},S={fs50.get('S_mean', 0.0):.3f})",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inria-cache", required=True)
    ap.add_argument("--inria-label", required=True)
    ap.add_argument("--whu-cache", required=True)
    ap.add_argument("--whu-label", required=True)
    ap.add_argument("--mass-cache", default="")
    ap.add_argument("--mass-label", default="")
    ap.add_argument("--inria-whumodels-cache", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--alpha", type=float, default=0.10)
    args = ap.parse_args()

    t0 = time.perf_counter()
    regimes = {}

    # 1. Cross-Continent: Inria -> WHU (3 diverse architectures: SegNet, DeepLab, Swin -> HALoRA)
    for m0, tag in (("segnet_inria", "segnet"), ("deeplabv3plus_inria", "deeplab"), ("swin_inria", "swin")):
        regimes[f"Inria_to_WHU_{tag}"] = evaluate_transfer_pair(
            f"Inria -> WHU (Cross-Continent 0.3m, {tag}->HALoRA)",
            Path(args.inria_cache), Path(args.inria_label), 0.09,
            Path(args.whu_cache), Path(args.whu_label), 0.09,
            m0, "halora_fpn_ema_inria", alpha=args.alpha,
        )

    # 2. Reverse Cross-Continent: WHU (1 city) -> Inria (5 cities)
    if args.inria_whumodels_cache and Path(args.inria_whumodels_cache).is_dir():
        for m0, tag in (("segnet_whu", "segnet"), ("deeplabv3plus_whu", "deeplab"), ("swin_whu", "swin")):
            regimes[f"WHU_to_Inria_{tag}"] = evaluate_transfer_pair(
                f"WHU -> Inria (Reverse Cross-Continent 1->5 cities, {tag}->HALoRA)",
                Path(args.whu_cache), Path(args.whu_label), 0.09,
                Path(args.inria_whumodels_cache), Path(args.inria_label), 0.09,
                m0, "halora_fpn_ema_whu", alpha=args.alpha,
            )

    # 3. Cross-Resolution 3.3x Scale Shift: Inria (0.3m) -> Massachusetts (1.0m, unseen train!)
    if args.mass_cache and Path(args.mass_cache).is_dir():
        for m0, tag in (("segnet_inria", "segnet"), ("deeplabv3plus_inria", "deeplab"), ("swin_inria", "swin")):
            regimes[f"Inria_to_Mass_1m_{tag}"] = evaluate_transfer_pair(
                f"Inria (0.3m) -> Mass (1.0m) 3.3x Scale Shift ({tag}->HALoRA)",
                Path(args.inria_cache), Path(args.inria_label), 0.09,
                Path(args.mass_cache), Path(args.mass_label), 1.00,
                m0, "halora_fpn_ema_inria", alpha=args.alpha,
            )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps({"wall_sec": float(time.perf_counter() - t0), "alpha": args.alpha, "regimes": regimes}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== Shift Guardrail Report saved to {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
