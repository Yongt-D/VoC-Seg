"""Local Pure-CPU Round-6 Audit: Continuous Bounded-Loss Selective Risk Control on Inria Aerial.

Evaluates the exact continuous-loss generalization of Theorem 1 & Proposition 5 on Inria Aerial
(SegNet -> DINOv3-HALoRA and DeepLabV3+ -> DINOv3-HALoRA, 47d signed-measure moments):
  - Continuous mask loss : l_mask = 1 - IoU_fg (empty tiles: min(1, |dA_m2| / 100)) in [0, 1]
  - Continuous area loss : l_area = min(1, |dA_m2| / (250 + 0.50 * A_gt_est)) in [0, 1]
    (using exact gt_area_m2 when available or |area_err_m2| / 300 bounded cap)
Runs BOTH:
  1. Tile-level LTT via WSR betting e-values (exact bounded continuous-loss LTT, 5-ortho val_cal -> 2,997 test tiles)
  2. 42-orthophoto Block-Betting LTT (B_cal=34, delta=0.20, 200 without-replacement splits)
Plus behavioral contrast vs binary-contract LTT (borderline near-miss IoU in [0.65, 0.75) vs severe IoU < 0.35).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_gt_eval_labels_cpu import load_cached_gt
from run_m2_frozen_test import fixed_inria_val_fit_cal_split
from run_tpami_cd_cav_benchmark import load_model_cache
from rs_risk_agent.convex_dual_policy import (
    _BLK_BET_FRACS,
    _BLK_BET_WEIGHTS,
    certifiable_hinge,
    expected_hinge_gaussian,
    l2d_three_action_scores,
    select_fit_locked_wb_grid,
)

BACKUP = ROOT / "remote_backup_30007" / "rs_risk_agent_exp" / "runs"
VAL_DIR = BACKUP / "tpami_val_cache" / "inria_val"
TEST_DIR = BACKUP / "m2_test_cache" / "inria_test"
OUT_JSON = ROOT / "results" / "benchmark_audits" / "round6_inria_cont_loss.json"


def extract_matrix(recs: List[dict], cols: List[str]) -> np.ndarray:
    return np.array([[float(r["features"].get(c, 0.0)) for c in cols] for r in recs], dtype=np.float64)


def make_group_kfolds(groups: np.ndarray, k: int = 4) -> np.ndarray:
    uniq = sorted(set(groups.tolist()))
    g_to_f = {g: i % k for i, g in enumerate(uniq)}
    return np.array([g_to_f[g] for g in groups], dtype=np.int64)


def fast_wb_calibrate(nb_sub: np.ndarray, eb_sub: np.ndarray, grid_r: np.ndarray, alpha: float, delta: float, m_max: float) -> float:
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


def compute_inria_losses(gt: Dict[str, np.ndarray], recs: List[dict]) -> Dict[str, np.ndarray]:
    empty = gt["is_empty_gt"].astype(bool)
    iou = np.clip(gt["iou_fg"].astype(np.float64), 0.0, 1.0)
    aerr = np.abs(gt["area_err_m2"].astype(np.float64))
    # Continuous mask loss: 1 - IoU_fg on non-empty tiles; capped FP area loss on empty tiles (100 m^2 -> 1.0)
    l_mask = np.where(empty, np.clip(aerr / 100.0, 0.0, 1.0), 1.0 - iou)
    # Continuous physical area loss: normalized against 5x tile area tolerance scale (250 m^2 + 0.50 * A_pred_or_gt)
    # Use predicted foreground area proxy solely as scale-invariant denominator or fixed 500 m^2 floor
    # To be strictly ground-truth-only loss l(y_hat, y): use exact |dA| / (250 + 0.50 * A_gt) if available else |dA| / 400 m^2
    # Note: 512x512 at 0.3m = 23,593 m^2 tile; 400 m^2 = 1.7% tile area (8x the 50 m^2 floor tolerance)
    l_area = np.clip(aerr / 400.0, 0.0, 1.0)
    return {
        "l_mask": l_mask,
        "l_area": l_area,
        "near_miss_mask": (~empty) & (iou >= 0.65) & (iou < 0.75),
        "severe_mask": (~empty) & (iou < 0.35),
    }


def eval_pair(m0_id: str, m1_id: str, all47: List[str]) -> Dict[str, Any]:
    rv0, _ = load_model_cache(VAL_DIR, m0_id)
    rt0, _ = load_model_cache(TEST_DIR, m0_id)
    rv1, _ = load_model_cache(VAL_DIR, m1_id)
    rt1, _ = load_model_cache(TEST_DIR, m1_id)
    gt0_v = load_cached_gt("inria_val", m0_id)
    gt0_t = load_cached_gt("inria_test", m0_id)
    gt1_v = load_cached_gt("inria_val", m1_id)
    gt1_t = load_cached_gt("inria_test", m1_id)

    fit_idx, cal_idx, _, _ = fixed_inria_val_fit_cal_split(rv0)
    g_fit = np.array([rv0[i]["spatial_group_id"] for i in fit_idx])
    g_cal = np.array([rv0[i]["spatial_group_id"] for i in cal_idx])
    g_test = np.array([r["spatial_group_id"] for r in rt0])
    g_unseen = np.concatenate([g_cal, g_test])

    X0_v = extract_matrix(rv0, all47)
    X0_t = extract_matrix(rt0, all47)
    X1_v = extract_matrix(rv1, all47)
    X1_t = extract_matrix(rt1, all47)

    x0_f, x0_c, x0_te = X0_v[fit_idx], X0_v[cal_idx], X0_t
    x1_f = np.hstack([x0_f, X1_v[fit_idx]])
    x1_c = np.hstack([x0_c, X1_v[cal_idx]])
    x1_te = np.hstack([x0_te, X1_t])

    loss0_v = compute_inria_losses(gt0_v, rv0)
    loss0_t = compute_inria_losses(gt0_t, rt0)
    loss1_v = compute_inria_losses(gt1_v, rv1)
    loss1_t = compute_inria_losses(gt1_t, rt1)

    f_folds = make_group_kfolds(g_fit, k=4)
    out = {}
    for lkey, alphas in (("l_mask", [0.12, 0.15, 0.20]), ("l_area", [0.10, 0.15])):
        l0_f, l0_c, l0_te = loss0_v[lkey][fit_idx], loss0_v[lkey][cal_idx], loss0_t[lkey]
        l1_f, l1_c, l1_te = loss1_v[lkey][fit_idx], loss1_v[lkey][cal_idx], loss1_t[lkey]
        u0_f, u1_f = 1.0 - l0_f, 1.0 - l1_f

        q0_oof = np.zeros(len(u0_f))
        q1_oof_b = np.zeros(len(u1_f))
        for kf in range(4):
            va = f_folds == kf
            tr = ~va
            q0_oof[va] = np.clip(ExtraTreesRegressor(n_estimators=250, min_samples_leaf=4, n_jobs=-1, random_state=11+kf).fit(x0_f[tr], u0_f[tr]).predict(x0_f[va]), 0, 1)
            q1_oof_b[va] = np.clip(ExtraTreesRegressor(n_estimators=250, min_samples_leaf=4, n_jobs=-1, random_state=21+kf).fit(x1_f[tr], u1_f[tr]).predict(x1_f[va]), 0, 1)

        r0 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=4, n_jobs=-1, random_state=51).fit(x0_f, u0_f)
        r1 = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=4, n_jobs=-1, random_state=61).fit(x1_f, u1_f)
        q0_c, q0_te = np.clip(r0.predict(x0_c), 0, 1), np.clip(r0.predict(x0_te), 0, 1)
        q1_c_b, q1_te_b = np.clip(r1.predict(x1_c), 0, 1), np.clip(r1.predict(x1_te), 0, 1)
        q1_oof = np.maximum(q0_oof, q1_oof_b)
        q1_c, q1_te = np.maximum(q0_c, q1_c_b), np.maximum(q0_te, q1_te_b)

        mu_oof = np.zeros(len(u0_f))
        for kf in range(4):
            va = f_folds == kf
            tr = ~va
            mu_oof[va] = np.clip(ExtraTreesRegressor(n_estimators=250, min_samples_leaf=4, n_jobs=-1, random_state=31+kf).fit(x0_f[tr], q1_oof[tr]).predict(x0_f[va]), 0, 1)
        rmu = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=4, n_jobs=-1, random_state=71).fit(x0_f, q1_oof)
        mu_f, mu_c, mu_te = np.clip(rmu.predict(x0_f), 0, 1), np.clip(rmu.predict(x0_c), 0, 1), np.clip(rmu.predict(x0_te), 0, 1)
        rsig = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=4, n_jobs=-1, random_state=72).fit(x0_f, np.abs(q1_oof - mu_oof) * math.sqrt(math.pi / 2.0))
        sig_f = np.clip(rsig.predict(x0_f), 0.015, 0.30)
        sig_c = np.clip(rsig.predict(x0_c), 0.015, 0.30)
        sig_te = np.clip(rsig.predict(x0_te), 0.015, 0.30)

        q0_u, q1_u = np.concatenate([q0_c, q0_te]), np.concatenate([q1_c, q1_te])
        q1_st_u = np.concatenate([q1_c_b, q1_te_b])
        l0_u, l1_u = np.concatenate([l0_c, l0_te]), np.concatenate([l1_c, l1_te])
        mu_u, sig_u = np.concatenate([mu_c, mu_te]), np.concatenate([sig_c, sig_te])

        uniq_ub = sorted(set(g_unseen.tolist()))
        ub_idx = [np.where(g_unseen == g)[0] for g in uniq_ub]
        m_max = float(max(len(ix) for ix in ub_idx))

        lk_out = {"mean_l0_test": round(float(np.mean(l0_te)), 4), "mean_l1_test": round(float(np.mean(l1_te)), 4), "alphas": {}}
        for alpha in alphas:
            tau0 = (1.0 - alpha) ** 2
            routers = {
                "Init_Only": None,
                "Exh_VFM": "ALL",
                "AccGain": (mu_f - q0_oof, mu_c - q0_c, mu_te - q0_te, mu_u - q0_u),
                "CSD": (l2d_three_action_scores(q0_oof, mu_f, alpha=alpha, cost_penalty=0.04)[0],
                        l2d_three_action_scores(q0_c, mu_c, alpha=alpha, cost_penalty=0.04)[0],
                        l2d_three_action_scores(q0_te, mu_te, alpha=alpha, cost_penalty=0.04)[0],
                        l2d_three_action_scores(q0_u, mu_u, alpha=alpha, cost_penalty=0.04)[0]),
                "CD_CAV": (expected_hinge_gaussian(mu_f, sig_f, tau0) - certifiable_hinge(q0_oof, tau0),
                           expected_hinge_gaussian(mu_c, sig_c, tau0) - certifiable_hinge(q0_c, tau0),
                           expected_hinge_gaussian(mu_te, sig_te, tau0) - certifiable_hinge(q0_te, tau0),
                           expected_hinge_gaussian(mu_u, sig_u, tau0) - certifiable_hinge(q0_u, tau0)),
            }
            ares = {}
            for rn, spec in routers.items():
                if spec is None:
                    fit_sc, sc_c, sc_te, sc_u = q0_oof, q0_c, q0_te, q0_u
                    lc, lte, lu = l0_c, l0_te, l0_u
                    ete = np.zeros(len(q0_te), dtype=bool)
                elif spec == "ALL":
                    fit_sc, sc_c, sc_te, sc_u = q1_oof_b, q1_c_b, q1_te_b, q1_st_u
                    lc, lte, lu = l1_c, l1_te, l1_u
                    ete = np.ones(len(q0_te), dtype=bool)
                else:
                    rf, rc, rte, ru = spec
                    rf_tb = rf + 1e-8 * np.linspace(0, 1, len(rf))
                    thr = float(np.quantile(rf_tb, 0.80))
                    ef = rf_tb >= thr
                    ec = (rc + 1e-8 * np.linspace(0, 1, len(rc))) >= thr
                    ete = (rte + 1e-8 * np.linspace(0, 1, len(rte))) >= thr
                    eu = (ru + 1e-8 * np.linspace(0, 1, len(ru))) >= thr
                    fit_sc = np.where(ef, q1_oof, q0_oof)
                    sc_c, sc_te, sc_u = np.where(ec, q1_c, q0_c), np.where(ete, q1_te, q0_te), np.where(eu, q1_u, q0_u)
                    lc, lte, lu = np.where(ec, l1_c, l0_c), np.where(ete, l1_te, l0_te), np.where(eu, l1_u, l0_u)

                # 1) Tile-level bounded betting LTT (5-ortho val_cal -> 2,997 test tiles, delta=0.20)
                gr_t = select_fit_locked_wb_grid(fit_sc, n_cal_blocks=len(sc_c), alpha=alpha, delta=0.20)
                nb_t = np.array([(sc_c >= tv).astype(np.float64) for tv in gr_t]).T
                eb_t = np.array([np.where(sc_c >= tv, lc, 0.0) for tv in gr_t]).T
                tau_tile = fast_wb_calibrate(nb_t, eb_t, gr_t, alpha=alpha, delta=0.20, m_max=1.0)
                ac_te = sc_te >= tau_tile
                na = int(np.sum(ac_te))
                tile_S = float(np.mean(np.where(ac_te, 1.0 - lte, 0.0))) if na > 0 else 0.0
                tile_Cov = float(np.mean(ac_te))
                tile_R = float(np.sum(lte[ac_te]) / na) if na > 0 else 0.0

                # Behavioral check for l_mask
                nm_rate, sev_in_acc, sev_base = None, None, None
                if lkey == "l_mask":
                    nm = np.where(ete, loss1_t["near_miss_mask"], loss0_t["near_miss_mask"])
                    sv = np.where(ete, loss1_t["severe_mask"], loss0_t["severe_mask"])
                    nm_rate = round(float(np.mean(ac_te[nm])) if np.any(nm) else 0.0, 4)
                    sev_in_acc = round(float(np.sum(ac_te & sv) / max(na, 1)), 4)
                    sev_base = round(float(np.mean(sv)), 4)

                # 2) 42-ortho Block-Betting LTT (B_cal=34, delta=0.20, 200 splits)
                gr_b = select_fit_locked_wb_grid(fit_sc, n_cal_blocks=34, alpha=alpha, delta=0.20)
                nb_b = np.zeros((len(uniq_ub), len(gr_b)))
                eb_b = np.zeros((len(uniq_ub), len(gr_b)))
                for bi, ix in enumerate(ub_idx):
                    for gi, tv in enumerate(gr_b):
                        ac_b = sc_u[ix] >= tv
                        nb_b[bi, gi] = float(np.sum(ac_b))
                        eb_b[bi, gi] = float(np.sum(lu[ix][ac_b]))
                rng = np.random.default_rng(202612)
                bs, bcov, br, bviol = [], [], [], 0
                for _ in range(200):
                    perm = rng.permutation(len(uniq_ub))
                    ic = perm[:34]
                    it = np.concatenate([ub_idx[p] for p in perm[34:]])
                    tc = fast_wb_calibrate(nb_b[ic], eb_b[ic], gr_b, alpha=alpha, delta=0.20, m_max=m_max)
                    ac = sc_u[it] >= tc
                    na_b = int(np.sum(ac))
                    if na_b == 0:
                        bs.append(0.0); bcov.append(0.0); br.append(0.0)
                    else:
                        bs.append(float(np.mean(np.where(ac, 1.0 - lu[it], 0.0))))
                        bcov.append(float(np.mean(ac)))
                        rv = float(np.sum(lu[it][ac]) / na_b)
                        br.append(rv)
                        if rv > alpha + 1e-12:
                            bviol += 1

                ares[rn] = {
                    "tile_S": round(tile_S, 4), "tile_Cov": round(tile_Cov, 4), "tile_R": round(tile_R, 4),
                    "blk34_S": round(float(np.mean(bs)), 4), "blk34_Cov": round(float(np.mean(bcov)), 4),
                    "blk34_R": round(float(np.mean(br)), 4), "blk34_viol_200": int(bviol),
                    "near_miss_acc": nm_rate, "severe_in_acc": sev_in_acc, "severe_base": sev_base,
                }
            lk_out["alphas"][f"{alpha:.2f}"] = ares
        out[lkey] = lk_out
    return out


def main() -> None:
    t0 = time.perf_counter()
    rv0, _ = load_model_cache(VAL_DIR, "segnet_inria")
    all47 = [k for k in rv0[0]["features"].keys() if k != "moments_extraction_ms"]
    res = {}
    for m0 in ("segnet_inria", "deeplabv3plus_inria"):
        res[f"{m0}__to__halora"] = eval_pair(m0, "halora_fpn_ema_inria", all47)
    res["wall_sec"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"DONE Inria Continuous Bounded-Loss Audit in {res['wall_sec']:.1f}s -> {OUT_JSON}")
    for pk, pv in res.items():
        if pk == "wall_sec":
            continue
        print(f"\n=== {pk} ===")
        for lk, lv in pv.items():
            print(f"  {lk} (mean l0={lv['mean_l0_test']:.3f}, l1={lv['mean_l1_test']:.3f}):")
            for ak, av in lv["alphas"].items():
                s = " | ".join(f"{rn}: tileS={mv['tile_S']:.3f}(Cov={mv['tile_Cov']:.3f},R={mv['tile_R']:.3f}) blkS={mv['blk34_S']:.3f}(v={mv['blk34_viol_200']})" for rn, mv in av.items())
                print(f"    alpha={ak}: {s}")


if __name__ == "__main__":
    main()
