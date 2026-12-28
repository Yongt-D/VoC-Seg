"""CPU Certification Evaluation on Cached Cityscapes 512x1024 Pair.

Runs error-detection AUROC, 130-block multi-city evaluation (B_cal=95, 250 splits),
strict 4-city calibration (66 cal blocks -> 64 test blocks), yield-latency chord speedup, and
continuous bounded-loss risk control on the 512x1024 SegNetLite -> DINOv3-ViT-L-HALoRA pair.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "${VOC_SEG_DATA_ROOT:-./data}/src")
sys.path.insert(0, "${VOC_SEG_DATA_ROOT:-./data}/scripts")

import eval_domain_specialist_and_cont_loss as ext_eval


def load_cs512(work_dir: Path, meta_json: Path) -> Dict[str, Any]:
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    summary = json.loads((work_dir / "cs512_pool_summary.json").read_text(encoding="utf-8"))
    fdir = work_dir / "feature_cache"
    blks = {sp: np.array([str(r["block_id"]) for r in meta[sp]]) for sp in ("val_fit", "val_cal", "test")}
    models = {}
    for m in ("cs512_segnet_lite", "cs512_dinov3_vitl_halora"):
        models[m] = {}
        for sp in ("val_fit", "val_cal", "test"):
            z = np.load(fdir / f"feats_{sp}_{m}.npz")
            d = {k: z[k] for k in z.files}
            d["mom_full"] = d["moments36"].astype(np.float64)
            d["dual_full"] = d["moments36"].astype(np.float64)  # Moments-only default
            # Stricter high-res T-mask tolerance (locked before viewing cal/test): macro>=0.64, safety>=0.72
            d["Y_mask_strict"] = ((d["macro_iou"] >= 0.64) & (d["safety_iou"] >= 0.72)).astype(np.int32)
            models[m][sp] = d
    return {"summary": summary, "blocks": blks, "models": models}


def eval_strict_4city(
    pr: Dict[str, Any],
    blk_fit: np.ndarray,
    blk_cal: np.ndarray,
    alpha: float,
    delta: float,
    esc_q: float = 0.20,
) -> Dict[str, Any]:
    """Strict city-disjoint calibration: 4 cal cities (66 blocks) -> 3 official val test cities (500 scenes)."""
    uc = sorted(set(blk_cal.tolist()))
    cal_idx = [np.where(blk_cal == b)[0] for b in uc]
    m_max = float(max(len(ix) for ix in cal_idx))

    fp = ext_eval.compute_fpltt_tau_on_fit(
        pr["p0_oof"], pr["mu_f"], pr["sig_f"], pr["p1_oof"], pr["y0_f"], pr["y1_f"],
        blk_fit, b_cal=len(uc), alpha=alpha, delta=delta, esc_q=esc_q,
    )
    tau_fp = fp["tau_fp"]
    routers = {
        "Init_Only": None,
        "Exh_VFM": "ALL",
        "AccGain": (pr["mu_f"] - pr["p0_oof"], pr["mu_c"] - pr["p0_c"], pr["mu_t"] - pr["p0_t"]),
        "CSD": (ext_eval.l2d_three_action_scores(pr["p0_oof"], pr["mu_f"], alpha=alpha, cost_penalty=0.04)[0],
                ext_eval.l2d_three_action_scores(pr["p0_c"], pr["mu_c"], alpha=alpha, cost_penalty=0.04)[0],
                ext_eval.l2d_three_action_scores(pr["p0_t"], pr["mu_t"], alpha=alpha, cost_penalty=0.04)[0]),
        "CD_CAV_FP": (ext_eval.expected_hinge_gaussian(pr["mu_f"], pr["sig_f"], tau_fp) - ext_eval.certifiable_hinge(pr["p0_oof"], tau_fp),
                      ext_eval.expected_hinge_gaussian(pr["mu_c"], pr["sig_c"], tau_fp) - ext_eval.certifiable_hinge(pr["p0_c"], tau_fp),
                      ext_eval.expected_hinge_gaussian(pr["mu_t"], pr["sig_t"], tau_fp) - ext_eval.certifiable_hinge(pr["p0_t"], tau_fp)),
    }
    out = {}
    for rn, spec in routers.items():
        if spec is None:
            fsc, sdc, ydc, sdt, ydt = pr["p0_oof"], pr["p0_c"], pr["y0_c"], pr["p0_t"], pr["y0_t"]
            esc_te = 0.0
        elif spec == "ALL":
            fsc, sdc, ydc, sdt, ydt = pr["p1_oof_standalone"], pr["p1_c_standalone"], pr["y1_c"], pr["p1_t_standalone"], pr["y1_t"]
            esc_te = 1.0
        else:
            rf, rc, rt = spec
            rf_tb = rf + 1e-8 * np.linspace(0, 1, len(rf))
            thr = float(np.quantile(rf_tb, 1.0 - esc_q))
            ef = rf_tb >= thr
            ec = (rc + 1e-8 * np.linspace(0, 1, len(rc))) >= thr
            et = (rt + 1e-8 * np.linspace(0, 1, len(rt))) >= thr
            fsc = np.where(ef, pr["p1_oof"], pr["p0_oof"])
            sdc, ydc = np.where(ec, pr["p1_c"], pr["p0_c"]), np.where(ec, pr["y1_c"], pr["y0_c"])
            sdt, ydt = np.where(et, pr["p1_t"], pr["p0_t"]), np.where(et, pr["y1_t"], pr["y0_t"])
            esc_te = float(np.mean(et))
        gr = ext_eval.select_fit_locked_wb_grid(fsc, n_cal_blocks=len(uc), alpha=alpha, delta=delta)
        nb = np.zeros((len(uc), len(gr)))
        eb = np.zeros((len(uc), len(gr)))
        for bi, ix in enumerate(cal_idx):
            for gi, tv in enumerate(gr):
                ac = sdc[ix] >= tv
                nb[bi, gi] = float(np.sum(ac))
                eb[bi, gi] = float(np.sum(ac & (ydc[ix] == 0)))
        tc = ext_eval.fast_wb_calibrate(nb, eb, gr, alpha, delta, m_max)
        ac_t = sdt >= tc
        na = int(np.sum(ac_t))
        sv = float(np.mean(ac_t & (ydt == 1))) if na > 0 else 0.0
        rv = float(np.sum(ac_t & (ydt == 0)) / na) if na > 0 else 0.0
        out[rn] = {"S": round(sv, 4), "R": round(rv, 4), "Cov": round(float(np.mean(ac_t)), 4), "esc_te": round(esc_te, 4), "tau": round(tc, 4)}
    return out


def main() -> None:
    t0 = time.perf_counter()
    work_dir = Path("${VOC_SEG_DATA_ROOT:-./data}/runs/cityscapes_512x1024")
    meta_json = Path("${VOC_SEG_DATA_ROOT:-./data}/runs/cityscapes_general/mmap_256x512/splits_meta.json")
    cs512 = load_cs512(work_dir, meta_json)

    d0 = cs512["models"]["cs512_segnet_lite"]
    d1 = cs512["models"]["cs512_dinov3_vitl_halora"]
    blk_fit = cs512["blocks"]["val_fit"]
    blk_cal = cs512["blocks"]["val_cal"]
    blk_u = np.concatenate([blk_cal, cs512["blocks"]["test"]])

    # 1. Error-detection AUROC (Legacy-14 vs Moments-36) at 512x1024
    auroc_out = {}
    for mname, md in (("cs512_segnet_lite", d0), ("cs512_dinov3_vitl_halora", d1)):
        auroc_out[mname] = {}
        for yk in ("Y_mask", "Y_mask_strict", "Y_area"):
            yf, yt = md["val_fit"][yk], md["test"][yk]
            if len(np.unique(yf)) < 2 or len(np.unique(yt)) < 2:
                continue
            c_leg = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=8, random_state=42).fit(md["val_fit"]["legacy14"], yf)
            c_mom = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=8, random_state=42).fit(md["val_fit"]["moments36"], yf)
            auroc_out[mname][yk] = {
                "pass_rate_test": round(float(np.mean(yt)), 4),
                "leg14_auroc": round(float(roc_auc_score(yt, c_leg.predict_proba(md["test"]["legacy14"])[:, 1])), 4),
                "mom36_auroc": round(float(roc_auc_score(yt, c_mom.predict_proba(md["test"]["moments36"])[:, 1])), 4),
            }

    # 2. 130-block multi-city evaluation (B_cal=95, alpha=delta=0.10, 250 splits) & strict 4-city calibration
    cert_out = {}
    for task_tag, yk in (("T_mask_nom", "Y_mask"), ("T_mask_strict", "Y_mask_strict"), ("T_area", "Y_area")):
        cert_out[task_tag] = {}
        for cal_mode in ("balanced_raw", "unweighted_none"):
            pr = ext_eval.build_pair_predictions(d0, d1, blk_fit, yk, feat_key="mom_full", cal_mode=cal_mode)
            r20 = ext_eval.run_pair_methods(pr, blk_fit, blk_u, b_cal=95, alpha=0.10, delta=0.10, esc_q=0.20)
            r30 = ext_eval.run_pair_methods(pr, blk_fit, blk_u, b_cal=95, alpha=0.10, delta=0.10, esc_q=0.30)
            s4_10 = eval_strict_4city(pr, blk_fit, blk_cal, alpha=0.10, delta=0.10, esc_q=0.20)
            s4_12 = eval_strict_4city(pr, blk_fit, blk_cal, alpha=0.12, delta=0.15, esc_q=0.20)
            cert_out[task_tag][cal_mode] = {
                "b95_esc20": r20,
                "b95_esc30": r30,
                "strict_4city_10_10": s4_10,
                "strict_4city_12_15": s4_12,
            }
            m20 = r20["methods"]
            print(f"[{task_tag} | {cal_mode}] B95@20%: Init={m20['Init_Only']['mean_S']:.3f} AccG={m20['AccGain']['mean_S']:.3f} "
                  f"ToE={m20['TrustOrEscalate']['mean_S']:.3f} CSD={m20['CSD']['mean_S']:.3f} "
                  f"CDCAV={m20['CD_CAV_FP']['mean_S']:.3f}(v={m20['CD_CAV_FP']['viol_250']}) ExhVFM={m20['Exh_Top']['mean_S']:.3f} "
                  f"| 4city(.10,.10) CDCAV={s4_10['CD_CAV_FP']['S']:.3f}(R={s4_10['CD_CAV_FP']['R']:.3f}) "
                  f"4city(.12,.15) CDCAV={s4_12['CD_CAV_FP']['S']:.3f}(R={s4_12['CD_CAV_FP']['R']:.3f})", flush=True)

    # 3. Continuous bounded-loss at 512x1024
    def cs_l_mask(sp_d):
        return np.clip(1.0 - 0.5 * (sp_d["macro_iou"] + sp_d["safety_iou"]), 0.0, 1.0).astype(np.float64)

    cont_out = ext_eval.run_continuous_loss_audit(
        "CS512_SegNet_DINO_cont_mask", d0, d1, blk_fit, blk_u, cs_l_mask,
        b_cal=95, alphas=[0.18, 0.22], delta=0.10,
    )

    out = {
        "pool_summary": cs512["summary"],
        "auroc_512": auroc_out,
        "certification_512": cert_out,
        "continuous_loss_512": cont_out,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = work_dir / "cs512_cert_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_p} in {out['wall_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
