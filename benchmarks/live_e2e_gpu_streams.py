"""Major Comment 1 (Part B): Real Uncached bs=1 Live End-to-End GPU Streaming Audit on RTX 2080 Ti.

Compares side-by-side on the EXACT SAME RTX 2080 Ti (FP16 AMP, bs=1, uncached, synchronized):
  1. Exhaustive 311M DINOv3-ViT-L-HALoRA + LTT
  2. Fast m0 Only + LTT
  3. Eager Full-Moment Cascade (m0 -> Eager 36d/44d GPU -> Moments-Only S4-MLP + CD-CAV -> cond. VFM -> LTT)
  4. Compiled F2-Lite Cascade  (m0 -> torch.compile F2-Lite GPU -> Compiled S4-MLP + CD-CAV -> cond. VFM -> LTT)

Across all three benchmark domains:
  - Stream 1: Cityscapes 256x512 (19-class, real trained SegNetLite & DINOv3-ViT-L-HALoRA, strict 12/2/4/3 cities,
              200+ real held-out test frames + 130-block multi-split Block-Betting LTT yield parity)
  - Stream 2: Cityscapes Native HD 1024x2048 (50 real unseen HD frames, live uncached bs=1 wall-clock!)
  - Stream 3: MSD Task01 BrainTumour 256x256 (4-class MRI, real trained SegNetLite & DINOv3-ViT-L-HALoRA,
              strict 204/80/100/100 patients, 500 real unseen test slices + 200-patient Block-Betting LTT parity)
  - Stream 4: Inria Aerial 512x512 (real trained SegNet + lean Moments-Only S4-MLP + live 311M DINOv3-HALoRA-FPN
              forward on 200 stratified real test tiles; F2-Lite 20d vs Full 44d certified yield parity across all 2,997 test tiles)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

if "torchmetrics" not in sys.modules:
    _tm = types.ModuleType("torchmetrics")
    _tm.Metric = object  # type: ignore[attr-defined]
    sys.modules["torchmetrics"] = _tm
if "termcolor" not in sys.modules:
    _tc = types.ModuleType("termcolor")
    _tc.colored = lambda s, *a, **k: s  # type: ignore[attr-defined]
    sys.modules["termcolor"] = _tc

import prepare_and_cache_cityscapes as cs_mod
import prepare_and_cache_msd_braintumour as msd_mod
from rs_risk_agent.convex_dual_policy import (
    _BLK_BET_FRACS,
    _BLK_BET_WEIGHTS,
    calibrate_joint_pipeline_ltt,
    certifiable_hinge,
    expected_hinge_gaussian,
    select_fit_locked_wb_grid,
)
from rs_risk_agent.dinov3_adapters import _OfflineTorchvisionGuard, load_dinov3_building_model
from rs_risk_agent.task_moments import extract_analytical_task_moments_torch
from rs_risk_agent.tmoe_rvnet import TMoE_RVNet, predict_tmoe_rvnet, train_tmoe_rvnet
from run_2080ti_m1a_compiled_microbench_and_hd import (
    F2_BINARY_20D_KEYS,
    _F2BinWrapper,
    _McMomWrapper,
    extract_binary_f2_lite_20d_gpu,
    extract_multiclass_moments_gpu,
)

ALL_MOMENT_KEYS = (
    "sdc_original", "empty_pred", "fg_ratio", "mean_prob_all", "max_prob", "mean_prob_fg",
    "mean_entropy", "boundary_uncertainty", "p95_prob", "p99_prob", "uncertain_band_ratio",
    "n_components", "largest_cc_ratio", "border_fg_ratio", "exp_fp_ratio", "exp_fn_ratio",
    "signed_area_bias_ratio", "abs_signed_area_bias_ratio", "total_exp_err_ratio",
    "signed_cancellation_index", "expected_iou_analytic", "iid_area_std_ratio",
    "block_l2_s4", "block_l2_s16", "block_l2_s64", "spatial_error_coherence_s16",
    "area_sensitivity_wide", "area_sensitivity_narrow", "area_sensitivity_asym",
    "area_rel_sensitivity", "analytic_bias_tol_ratio", "analytic_block16_tol_ratio",
    "analytic_sens_tol_ratio", "interior_uncertainty", "perimeter_area_ratio",
    "small_cc_frac", "max_prob_block8", "high_prob_bg_mass", "img_lum_mean",
    "img_lum_std", "img_grad_energy", "img_exg_mean", "img_r_mean", "img_g_mean",
    "img_b_mean", "img_sat_mean",
)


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


def fixed_inria_val_fit_cal_split(recs: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    g_arr = np.asarray([r["spatial_group_id"] for r in recs])
    r_arr = np.asarray([r["region_id"] for r in recs])
    cal_groups: List[str] = []
    for city in sorted(set(r_arr.tolist())):
        city_groups = sorted(set(g_arr[r_arr == city].tolist()))
        cal_groups.append(city_groups[0])
    fit_groups = sorted(set(g_arr.tolist()) - set(cal_groups))
    cal_i = np.where(np.isin(g_arr, cal_groups))[0]
    fit_i = np.where(np.isin(g_arr, fit_groups))[0]
    return fit_i, cal_i, fit_groups, cal_groups


def load_model_cache_local(cache_dir: Path, mid: str) -> List[Dict[str, Any]]:
    p = cache_dir / f"online_{mid}.jsonl"
    return [json.loads(line) for line in p.open("r", encoding="utf-8") if line.strip()]


def extract_feature_matrix_local(recs: List[Dict[str, Any]], keys: List[str]) -> np.ndarray:
    return np.array([[float(r["features"].get(k, 0.0)) for k in keys] for r in recs], dtype=np.float32)


def train_or_load_fp16(
    model: nn.Module,
    name: str,
    dataset_tr,
    ckpt_dir: Path,
    dev: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    loss_fn,
    grad_accum: int = 1,
) -> nn.Module:
    """Train with native FP16 AMP + GradScaler on RTX 2080 Ti (or load cached checkpoint)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    if ckpt_path.is_file():
        print(f"  [ckpt] Loading cached {ckpt_path.name}...", flush=True)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
        return model.to(dev).eval()

    model = model.to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr_m = sum(p.numel() for p in trainable) / 1e6
    print(f"  [train] {name}: trainable={n_tr_m:.2f}M, epochs={epochs}, bs={batch_size}x{grad_accum}, lr={lr}", flush=True)

    loader = DataLoader(dataset_tr, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * len(loader) // grad_accum, 1))
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        for step, (x, y) in enumerate(loader):
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = cs_mod._forward_logits(model, x)
                loss = loss_fn(logits, y) / float(grad_accum)
            scaler.scale(loss).backward()
            ep_loss += float(loss.item()) * float(grad_accum)
            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        if (ep + 1) in (1, epochs // 2, epochs):
            print(f"    [{name}] ep {ep+1:02d}/{epochs} loss={ep_loss/max(len(loader),1):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt_path)
    print(f"  [saved] {ckpt_path.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return model.eval()


class _Stage2GPUMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


def _train_stage2_gpu(x_tr: np.ndarray, y_tr: np.ndarray, dev: torch.device, epochs: int = 55) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)
    x_clean = np.nan_to_num(x_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    mu = x_clean.mean(axis=0, keepdims=True).astype(np.float32)
    sd = (x_clean.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
    mu_t, sd_t = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)
    xt = ((torch.from_numpy(x_clean).to(dev) - mu_t) / sd_t).clamp(-10.0, 10.0)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    mlp = _Stage2GPUMLP(x_clean.shape[1]).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=2e-2)
    mlp.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy(mlp(xt).clamp(1e-6, 1.0 - 1e-6), yt)
        loss.backward()
        opt.step()
    return mlp.eval(), mu_t, sd_t


class _CompactRouterGPU(nn.Module):
    """Pure-GPU Stage-2 controller: Moments-Only S4-MLP Stage-1 + optional Ridge action-value head on small splits."""

    def __init__(self, s4_net: nn.Module, mu_t: torch.Tensor, sd_t: torch.Tensor, task_idx: int,
                 use_ridge_act: bool = False, ridge_w: torch.Tensor | None = None,
                 ridge_b: float = 0.0, ridge_sig: float = 0.10):
        super().__init__()
        self.s4_net = s4_net
        self.register_buffer("mu", mu_t)
        self.register_buffer("sd", sd_t)
        self.task_idx = int(task_idx)
        self.use_ridge_act = bool(use_ridge_act)
        if ridge_w is not None:
            self.register_buffer("ridge_w", ridge_w)
        else:
            self.register_buffer("ridge_w", torch.zeros(mu_t.shape[1], device=mu_t.device))
        self.ridge_b = float(ridge_b)
        self.ridge_sig = float(ridge_sig)

    def forward(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Input: x_raw (D,). Returns (p0, cd_cav_score) scalar GPU tensors."""
        xn = (x_raw.unsqueeze(0) - self.mu) / self.sd
        out = self.s4_net(xn)
        p0 = out["probs"][0, self.task_idx]
        if self.use_ridge_act:
            mu_a = (xn[0] * self.ridge_w).sum() + self.ridge_b
            mu_a = mu_a.clamp(0.01, 0.99)
            sig_a = torch.full_like(mu_a, self.ridge_sig)
        else:
            mu_a = out["act_mu"][0, 0, self.task_idx]
            sig_a = out["act_sig"][0, 0, self.task_idx].clamp(min=1e-3)
        tau_r = 0.81
        z = (mu_a - tau_r) / sig_a
        cdf = 0.5 * (1.0 + torch.erf(z * 0.7071067811865476))
        pdf = torch.exp(-0.5 * z * z) * 0.3989422804014327
        ev = (mu_a - tau_r) * cdf + sig_a * pdf
        score = ev - torch.clamp(p0 - tau_r, min=0.0)
        return p0, score


def fit_moments_only_controller(
    x0_fit: np.ndarray,
    y0_fit3: np.ndarray,
    ys_fit3: np.ndarray,
    x1_fit: np.ndarray,
    blk_fit: np.ndarray,
    task_idx: int,
    dev: torch.device,
    target_esc: float = 0.20,
    small_split_ridge: bool = False,
) -> Dict[str, Any]:
    """Fit lean Moments-Only S4-MLP (zero spatial CNN) + Stage-2 GPU MLP + fit-locked escalation cutoff on val_fit."""
    x0_fit = np.nan_to_num(x0_fit, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    x1_fit = np.nan_to_num(x1_fit, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    mu = x0_fit.mean(axis=0, keepdims=True).astype(np.float32)
    sd = (x0_fit.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
    x0_n = np.clip((x0_fit - mu) / sd, -10.0, 10.0)

    # Lean moments-only S4-MLP (use_spatial=False, use_moe=False, use_radial_head=False, softmax4)
    s4, _ = train_tmoe_rvnet(
        x0_n, y0_fit3.astype(np.float32), x_sp_tr=None,
        act_post_tr=ys_fit3[:, None, :].astype(np.float32),
        groups_tr=blk_fit, device=str(dev),
        use_spatial=False, use_moe=False, use_radial_head=False,
        lam_hcal=0.65, joint_head_mode="softmax4",
        epochs=45, batch_size=64, seed=42,
    )
    s4.eval()

    # Stage-2 terminal score MLP on [x0, x1]
    s2_mlp, mu_s2, sd_s2 = _train_stage2_gpu(np.hstack([x0_fit, x1_fit]), ys_fit3[:, task_idx], dev)

    # Check closed-form Ridge action-value head if small split (Cityscapes 2-city fit fold)
    ridge_w_t, ridge_b, ridge_sig = None, 0.0, 0.10
    if small_split_ridge:
        X_r = x0_n.astype(np.float64)
        y_r = ys_fit3[:, task_idx].astype(np.float64)
        y_mean = float(np.mean(y_r))
        w_r = np.linalg.solve(X_r.T @ X_r + 50.0 * np.eye(X_r.shape[1]), X_r.T @ (y_r - y_mean))
        pred_f = np.clip(X_r @ w_r + y_mean, 0.01, 0.99)
        resid_std = float(np.clip(np.std(y_r - pred_f), 0.03, 0.30))
        ridge_w_t = torch.from_numpy(w_r.astype(np.float32)).to(dev)
        ridge_b = y_mean
        ridge_sig = resid_std

    router = _CompactRouterGPU(
        s4, torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev), task_idx,
        use_ridge_act=small_split_ridge, ridge_w=ridge_w_t, ridge_b=ridge_b, ridge_sig=ridge_sig,
    ).to(dev).eval()

    # Fit-locked escalation cutoff on val_fit
    with torch.inference_mode():
        xf_t = torch.from_numpy(x0_fit.astype(np.float32)).to(dev)
        p0_f, sc_f = [], []
        for i in range(len(x0_fit)):
            p_i, s_i = router(xf_t[i])
            p0_f.append(float(p_i.item()))
            sc_f.append(float(s_i.item()))
    p0_f_arr = np.asarray(p0_f, dtype=np.float64)
    sc_f_arr = np.asarray(sc_f, dtype=np.float64)
    esc_thr = float(np.quantile(sc_f_arr, 1.0 - target_esc))

    return {
        "router": router,
        "s2_mlp": s2_mlp,
        "mu_s2": mu_s2,
        "sd_s2": sd_s2,
        "p0_fit": p0_f_arr,
        "esc_thr": esc_thr,
    }


def extract_domain_split_gpu(
    fast_m: nn.Module,
    strong_m: nn.Module,
    img_mmap: np.ndarray,
    lbl_mmap: np.ndarray,
    dev: torch.device,
    is_cs: bool,
    pa_mmap: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Extract BOTH Full-36d and F2-Lite-23d pure-GPU features + GT labels across a split."""
    g1 = torch.tensor(cs_mod.SAFETY_CLASSES if is_cs else [1, 2, 3], dtype=torch.long, device=dev)
    g2 = torch.tensor(cs_mod.DRIVABLE_CLASSES if is_cs else [2, 3], dtype=torch.long, device=dev)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=dev).view(3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=dev).view(3, 1, 1)

    n = len(img_mmap)
    f0_full = np.zeros((n, 36), dtype=np.float32)
    f1_full = np.zeros((n, 36), dtype=np.float32)
    f0_lite = np.zeros((n, 23), dtype=np.float32)
    f1_lite = np.zeros((n, 23), dtype=np.float32)
    y0 = np.zeros((n, 3), dtype=np.int32)
    y1 = np.zeros((n, 3), dtype=np.int32)

    with torch.inference_mode():
        for i in range(n):
            im_u8 = np.array(img_mmap[i], dtype=np.uint8, copy=True)
            gt = np.array(lbl_mmap[i], dtype=np.uint8, copy=True)
            xt = (torch.from_numpy(im_u8).to(dev).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0 = F.softmax(cs_mod._forward_logits(fast_m, xt.unsqueeze(0)).float(), dim=1)[0]
                p1 = F.softmax(cs_mod._forward_logits(strong_m, xt.unsqueeze(0)).float(), dim=1)[0]
            f0_full[i] = extract_multiclass_moments_gpu(p0, g1, g2, lite=False).cpu().numpy()
            f1_full[i] = extract_multiclass_moments_gpu(p1, g1, g2, lite=False).cpu().numpy()
            f0_lite[i] = extract_multiclass_moments_gpu(p0.half(), g1, g2, lite=True).cpu().numpy()
            f1_lite[i] = extract_multiclass_moments_gpu(p1.half(), g1, g2, lite=True).cpu().numpy()

            pr0 = p0.argmax(dim=0).cpu().numpy()
            pr1 = p1.argmax(dim=0).cpu().numpy()
            if is_cs:
                g0_d = cs_mod.eval_cityscapes_gt_single(pr0, gt)
                g1_d = cs_mod.eval_cityscapes_gt_single(pr1, gt)
            else:
                pa = float(pa_mmap[i])
                g0_d = msd_mod.eval_msd_gt_single(pr0, gt, pa)
                g1_d = msd_mod.eval_msd_gt_single(pr1, gt, pa)
            y0[i] = [g0_d["Y_mask"], g0_d["Y_area"], g0_d["Y_joint"]]
            y1[i] = [g1_d["Y_mask"], g1_d["Y_area"], g1_d["Y_joint"]]

    return {"f0_full": f0_full, "f1_full": f1_full, "f0_lite": f0_lite, "f1_lite": f1_lite, "y0": y0, "y1": y1}


def calibrate_block_ltt_bundle(
    p0_fit: np.ndarray,
    s_del_cal: np.ndarray,
    y_del_cal: np.ndarray,
    blocks_cal: np.ndarray,
    alpha: float,
    delta: float,
    fallback_alpha_delta: Tuple[float, float] | None = None,
) -> Tuple[float, Tuple[float, float]]:
    uniq_bc = np.unique(blocks_cal)
    bc_ix = [np.where(blocks_cal == b)[0] for b in uniq_bc]
    m_max_c = float(max(len(ix) for ix in bc_ix))
    for (al, dl) in [(alpha, delta)] + ([fallback_alpha_delta] if fallback_alpha_delta else []):
        gr_b = select_fit_locked_wb_grid(p0_fit, n_cal_blocks=len(uniq_bc), alpha=al, delta=dl)
        nb_c = np.zeros((len(uniq_bc), len(gr_b)), dtype=np.float64)
        eb_c = np.zeros((len(uniq_bc), len(gr_b)), dtype=np.float64)
        for bi, ix in enumerate(bc_ix):
            for gi, tv in enumerate(gr_b):
                ac = s_del_cal[ix] >= tv
                nb_c[bi, gi] = float(np.sum(ac))
                eb_c[bi, gi] = float(np.sum(ac & (y_del_cal[ix] == 0)))
        tau = float(fast_wb_calibrate(nb_c, eb_c, gr_b, al, dl, m_max_c))
        if tau <= 1.0:
            return tau, (al, dl)
    return 1.01, (alpha, delta)


def run_multiclass_live_comparison(
    tag: str,
    fast_m: nn.Module,
    strong_m: nn.Module,
    cache_dir: Path,
    img_prefix: str,
    block_key: str,
    task_idx: int,
    alpha: float,
    delta: float,
    b_cal_multisplit: int,
    dev: torch.device,
    is_cs: bool,
    n_stream: int = 200,
    target_esc: float = 0.20,
    fallback_ad: Tuple[float, float] | None = None,
) -> Dict[str, Any]:
    """Run FULL matched 2080 Ti uncached bs=1 live streaming: Exhaustive VFM vs Fast m0 vs Eager-36d vs Compiled F2-Lite."""
    print(f"\n=== Live E2E Streaming Audit: {tag} (task={task_idx}, esc={target_esc:.0%}) ===", flush=True)
    splits_meta = json.loads((cache_dir / "splits_meta.json").read_text(encoding="utf-8"))
    blk_fit = np.array([str(r[block_key]) for r in splits_meta["val_fit"]])
    blk_cal = np.array([str(r[block_key]) for r in splits_meta["val_cal"]])
    blk_te = np.array([str(r[block_key]) for r in splits_meta["test"]])

    d_fit = extract_domain_split_gpu(
        fast_m, strong_m,
        np.load(cache_dir / f"val_fit_{img_prefix}.npy", mmap_mode="r"),
        np.load(cache_dir / "val_fit_lbl.npy", mmap_mode="r"),
        dev, is_cs, None if is_cs else np.load(cache_dir / "val_fit_px_area.npy", mmap_mode="r"),
    )
    d_cal = extract_domain_split_gpu(
        fast_m, strong_m,
        np.load(cache_dir / f"val_cal_{img_prefix}.npy", mmap_mode="r"),
        np.load(cache_dir / "val_cal_lbl.npy", mmap_mode="r"),
        dev, is_cs, None if is_cs else np.load(cache_dir / "val_cal_px_area.npy", mmap_mode="r"),
    )
    d_te = extract_domain_split_gpu(
        fast_m, strong_m,
        np.load(cache_dir / f"test_{img_prefix}.npy", mmap_mode="r"),
        np.load(cache_dir / "test_lbl.npy", mmap_mode="r"),
        dev, is_cs, None if is_cs else np.load(cache_dir / "test_px_area.npy", mmap_mode="r"),
    )

    print(
        f"  [Base pass rate on test] m0={d_te['y0'][:, task_idx].mean():.3f} | "
        f"DINOv3-L={d_te['y1'][:, task_idx].mean():.3f} (n_test={len(d_te['y0'])})",
        flush=True,
    )

    # Fit BOTH Full-36d and F2-Lite-23d controllers strictly on val_fit
    c_full = fit_moments_only_controller(
        d_fit["f0_full"], d_fit["y0"], d_fit["y1"], d_fit["f1_full"], blk_fit,
        task_idx, dev, target_esc=target_esc, small_split_ridge=is_cs,
    )
    c_lite = fit_moments_only_controller(
        d_fit["f0_lite"], d_fit["y0"], d_fit["y1"], d_fit["f1_lite"], blk_fit,
        task_idx, dev, target_esc=target_esc, small_split_ridge=is_cs,
    )
    # Also standalone Exhaustive VFM terminal score MLP on F2-Lite VFM features
    vfm_mlp, mu_vfm, sd_vfm = _train_stage2_gpu(d_fit["f1_lite"], d_fit["y1"][:, task_idx], dev)

    def _eval_split_scores(ctrl_bundle: Dict[str, Any], f0: np.ndarray, f1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rtr, s2, m2, s2d = ctrl_bundle["router"], ctrl_bundle["s2_mlp"], ctrl_bundle["mu_s2"], ctrl_bundle["sd_s2"]
        with torch.inference_mode():
            x0t = torch.from_numpy(f0.astype(np.float32)).to(dev)
            p0s, scs = [], []
            for i in range(len(f0)):
                p_i, s_i = rtr(x0t[i])
                p0s.append(float(p_i.item()))
                scs.append(float(s_i.item()))
            p0_a = np.asarray(p0s, dtype=np.float64)
            esc_a = np.asarray(scs, dtype=np.float64) >= ctrl_bundle["esc_thr"]
            xs2 = (torch.from_numpy(np.hstack([f0, f1]).astype(np.float32)).to(dev) - m2) / s2d
            p1_a = np.maximum(p0_a, s2(xs2).cpu().numpy().astype(np.float64))
        return p0_a, esc_a, p1_a

    p0_c_f, esc_c_f, p1_c_f = _eval_split_scores(c_full, d_cal["f0_full"], d_cal["f1_full"])
    p0_c_l, esc_c_l, p1_c_l = _eval_split_scores(c_lite, d_cal["f0_lite"], d_cal["f1_lite"])
    p0_t_f, esc_t_f, p1_t_f = _eval_split_scores(c_full, d_te["f0_full"], d_te["f1_full"])
    p0_t_l, esc_t_l, p1_t_l = _eval_split_scores(c_lite, d_te["f0_lite"], d_te["f1_lite"])

    with torch.inference_mode():
        vfm_fit_sc = vfm_mlp((torch.from_numpy(d_fit["f1_lite"]).to(dev) - mu_vfm) / sd_vfm).cpu().numpy()
        vfm_cal_sc = vfm_mlp((torch.from_numpy(d_cal["f1_lite"]).to(dev) - mu_vfm) / sd_vfm).cpu().numpy()
        vfm_te_sc = vfm_mlp((torch.from_numpy(d_te["f1_lite"]).to(dev) - mu_vfm) / sd_vfm).cpu().numpy()

    y0_c, y1_c = d_cal["y0"][:, task_idx], d_cal["y1"][:, task_idx]
    y0_t, y1_t = d_te["y0"][:, task_idx], d_te["y1"][:, task_idx]

    # Calibrate Block-Betting LTT on canonical val_cal
    tau_m0, ad_m0 = calibrate_block_ltt_bundle(c_lite["p0_fit"], p0_c_l, y0_c, blk_cal, alpha, delta, fallback_ad)
    tau_full, ad_full = calibrate_block_ltt_bundle(
        c_full["p0_fit"], np.where(esc_c_f, p1_c_f, p0_c_f), np.where(esc_c_f, y1_c, y0_c), blk_cal, alpha, delta, fallback_ad
    )
    tau_lite, ad_lite = calibrate_block_ltt_bundle(
        c_lite["p0_fit"], np.where(esc_c_l, p1_c_l, p0_c_l), np.where(esc_c_l, y1_c, y0_c), blk_cal, alpha, delta, fallback_ad
    )
    tau_vfm, ad_vfm = calibrate_block_ltt_bundle(vfm_fit_sc, vfm_cal_sc, y1_c, blk_cal, alpha, delta, fallback_ad)

    # Also run 200-split multi-split Block-Betting LTT parity across val_cal + test (exact Table IV-A protocol!)
    blk_u = np.concatenate([blk_cal, blk_te])
    uniq_u = np.array(sorted(set(blk_u.tolist())))
    rng_sp = np.random.default_rng(202612)
    perms = [rng_sp.permutation(len(uniq_u)) for _ in range(200)]

    def _multisplit_eval(p_fit_ref, s_u, y_u):
        s_list, r_list, cov_list, viol = [], [], [], 0
        blk_ix_map = {b: np.where(blk_u == b)[0] for b in uniq_u}
        gr_b = select_fit_locked_wb_grid(p_fit_ref, n_cal_blocks=b_cal_multisplit, alpha=alpha, delta=delta)
        nb_all = np.zeros((len(uniq_u), len(gr_b)), dtype=np.float64)
        eb_all = np.zeros((len(uniq_u), len(gr_b)), dtype=np.float64)
        m_all = np.array([len(blk_ix_map[b]) for b in uniq_u], dtype=np.float64)
        for bi, b in enumerate(uniq_u):
            ix = blk_ix_map[b]
            for gi, tv in enumerate(gr_b):
                ac = s_u[ix] >= tv
                nb_all[bi, gi] = float(np.sum(ac))
                eb_all[bi, gi] = float(np.sum(ac & (y_u[ix] == 0)))
        for pm in perms:
            ci, ti_b = pm[:b_cal_multisplit], pm[b_cal_multisplit:]
            tau_k = float(fast_wb_calibrate(nb_all[ci], eb_all[ci], gr_b, alpha, delta, float(np.max(m_all[ci]))))
            te_ix = np.concatenate([blk_ix_map[uniq_u[j]] for j in ti_b])
            ac = s_u[te_ix] >= tau_k
            na = int(np.sum(ac))
            s_val = float(np.mean(ac & (y_u[te_ix] == 1)))
            r_val = float(np.sum(ac & (y_u[te_ix] == 0)) / na) if na > 0 else 0.0
            s_list.append(s_val)
            r_list.append(r_val)
            cov_list.append(float(np.mean(ac)))
            if na > 0 and r_val > alpha:
                viol += 1
        return {
            "mean_S": round(float(np.mean(s_list)), 4),
            "mean_R": round(float(np.mean(r_list)), 4),
            "mean_defer_pct": round(100.0 * (1.0 - float(np.mean(cov_list))), 1),
            "viol": f"{viol}/200",
        }

    ms_full = _multisplit_eval(
        c_full["p0_fit"],
        np.concatenate([np.where(esc_c_f, p1_c_f, p0_c_f), np.where(esc_t_f, p1_t_f, p0_t_f)]),
        np.concatenate([np.where(esc_c_f, y1_c, y0_c), np.where(esc_t_f, y1_t, y0_t)]),
    )
    ms_lite = _multisplit_eval(
        c_lite["p0_fit"],
        np.concatenate([np.where(esc_c_l, p1_c_l, p0_c_l), np.where(esc_t_l, p1_t_l, p0_t_l)]),
        np.concatenate([np.where(esc_c_l, y1_c, y0_c), np.where(esc_t_l, y1_t, y0_t)]),
    )
    ms_vfm = _multisplit_eval(vfm_fit_sc, np.concatenate([vfm_cal_sc, vfm_te_sc]), np.concatenate([y1_c, y1_t]))
    ms_m0 = _multisplit_eval(c_lite["p0_fit"], np.concatenate([p0_c_l, p0_t_l]), np.concatenate([y0_c, y0_t]))
    print(
        f"  [200-split Block-LTT B={b_cal_multisplit}] Fast_m0 S={ms_m0['mean_S']} | Full-36d S={ms_full['mean_S']} ({ms_full['viol']}) | "
        f"F2-Lite-23d S={ms_lite['mean_S']} ({ms_lite['viol']}) | Exh VFM S={ms_vfm['mean_S']} ({ms_vfm['viol']})",
        flush=True,
    )

    # ---------------- LIVE UNCACHED bs=1 GPU STREAMING ----------------
    g1_t = torch.tensor(cs_mod.SAFETY_CLASSES if is_cs else [1, 2, 3], dtype=torch.long, device=dev)
    g2_t = torch.tensor(cs_mod.DRIVABLE_CLASSES if is_cs else [2, 3], dtype=torch.long, device=dev)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=dev).view(3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=dev).view(3, 1, 1)

    mom_full_eager = _McMomWrapper(g1_t, g2_t, lite=False).to(dev).eval()
    mom_full_comp = torch.compile(_McMomWrapper(g1_t, g2_t, lite=False).to(dev).eval(), mode="reduce-overhead")
    mom_lite_comp = torch.compile(_McMomWrapper(g1_t, g2_t, lite=True).to(dev).eval(), mode="reduce-overhead")
    router_full = c_full["router"].eval()
    router_full_comp = torch.compile(c_full["router"].eval(), mode="reduce-overhead")
    router_lite_comp = torch.compile(c_lite["router"].eval(), mode="reduce-overhead")
    s2_full, mu2_f, sd2_f = c_full["s2_mlp"], c_full["mu_s2"], c_full["sd_s2"]
    s2_full_comp = torch.compile(c_full["s2_mlp"].eval(), mode="reduce-overhead")
    s2_lite = torch.compile(c_lite["s2_mlp"].eval(), mode="reduce-overhead")
    mu2_l, sd2_l = c_lite["mu_s2"], c_lite["sd_s2"]
    vfm_mlp_comp = torch.compile(vfm_mlp.eval(), mode="reduce-overhead")

    img_te = np.load(cache_dir / f"test_{img_prefix}.npy", mmap_mode="r")
    n_ev = min(n_stream, len(img_te))
    sel_ix = np.linspace(0, len(img_te) - 1, n_ev, dtype=int)

    # Warmup all compiled kernels & models (always mark CUDAGraph step & clone outputs!)
    H, W = int(img_te.shape[1]), int(img_te.shape[2])
    dum_x = torch.randn(1, 3, H, W, device=dev)
    with torch.inference_mode():
        for _ in range(12):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0_w = F.softmax(cs_mod._forward_logits(fast_m, dum_x).float(), dim=1)[0]
                _ = F.softmax(cs_mod._forward_logits(strong_m, dum_x).float(), dim=1)[0]
            vf_w = mom_full_eager(p0_w)
            torch.compiler.cudagraph_mark_step_begin()
            vfc_w = mom_full_comp(p0_w.half()).clone()
            torch.compiler.cudagraph_mark_step_begin()
            vl_w = mom_lite_comp(p0_w.half()).clone()
            _ = router_full(vf_w)
            torch.compiler.cudagraph_mark_step_begin()
            _ = router_full_comp(vfc_w)
            torch.compiler.cudagraph_mark_step_begin()
            _ = router_lite_comp(vl_w)
            torch.compiler.cudagraph_mark_step_begin()
            _ = s2_full_comp((torch.cat([vfc_w, vfc_w], dim=0).unsqueeze(0) - mu2_f) / sd2_f)
            torch.compiler.cudagraph_mark_step_begin()
            _ = s2_lite((torch.cat([vl_w, vl_w], dim=0).unsqueeze(0) - mu2_l) / sd2_l)
            torch.compiler.cudagraph_mark_step_begin()
            _ = vfm_mlp_comp((vl_w.unsqueeze(0) - mu_vfm) / sd_vfm)
    torch.cuda.synchronize(dev)

    # Measure all 5 live uncached bs=1 pipelines on the exact same n_ev real scenes!
    t_m0_all, t_exh_all, t_full_all, t_fullc_all, t_lite_all = [], [], [], [], []
    brk_full = {"m0": [], "st1": [], "st2": [], "vfm": []}
    brk_fullc = {"m0": [], "st1": [], "st2": [], "vfm": []}
    brk_lite = {"m0": [], "st1": [], "st2": [], "vfm": []}
    esc_f_cnt, esc_fc_cnt, esc_l_cnt = 0, 0, 0
    sf_arr, yf_arr, sfc_arr, yfc_arr, sl_arr, yl_arr, sv_arr, yv_arr, sm0_arr, ym0_arr = [], [], [], [], [], [], [], [], [], []

    with torch.inference_mode():
        for idx in sel_ix:
            im_u8 = np.array(img_te[idx], dtype=np.uint8, copy=True)

            # (1) Fast m0 + Compiled F2-Lite + LTT
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0_t = F.softmax(cs_mod._forward_logits(fast_m, xt.unsqueeze(0)).float(), dim=1)[0]
            torch.compiler.cudagraph_mark_step_begin()
            v0_l = mom_lite_comp(p0_t.half()).clone()
            torch.compiler.cudagraph_mark_step_begin()
            p0_hat_m0, _ = router_lite_comp(v0_l)
            s_m0 = float(p0_hat_m0.item())
            torch.cuda.synchronize(dev)
            t_m0_all.append((time.perf_counter() - t0) * 1000.0)
            sm0_arr.append(s_m0)
            ym0_arr.append(int(y0_t[idx]))

            # (2) Exhaustive DINOv3-L + Compiled F2-Lite + LTT
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p1_t = F.softmax(cs_mod._forward_logits(strong_m, xt.unsqueeze(0)).float(), dim=1)[0]
            torch.compiler.cudagraph_mark_step_begin()
            v1_l = mom_lite_comp(p1_t.half()).clone()
            torch.compiler.cudagraph_mark_step_begin()
            s_vfm = float(vfm_mlp_comp((v1_l.unsqueeze(0) - mu_vfm) / sd_vfm)[0].item())
            torch.cuda.synchronize(dev)
            t_exh_all.append((time.perf_counter() - t0) * 1000.0)
            sv_arr.append(s_vfm)
            yv_arr.append(int(y1_t[idx]))

            # (3) Eager Full-36d Cascade
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0_t = F.softmax(cs_mod._forward_logits(fast_m, xt.unsqueeze(0)).float(), dim=1)[0]
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            v0_f = mom_full_eager(p0_t)
            torch.cuda.synchronize(dev)
            t2 = time.perf_counter()
            p0_hat_f, sc_f_t = router_full(v0_f)
            do_esc_f = float(sc_f_t.item()) >= c_full["esc_thr"]
            p0_f_val = float(p0_hat_f.item())
            torch.cuda.synchronize(dev)
            t3 = time.perf_counter()
            if do_esc_f:
                esc_f_cnt += 1
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p1_t = F.softmax(cs_mod._forward_logits(strong_m, xt.unsqueeze(0)).float(), dim=1)[0]
                v1_f = mom_full_eager(p1_t)
                p1_f_val = max(p0_f_val, float(s2_full((torch.cat([v0_f, v1_f], dim=0).unsqueeze(0) - mu2_f) / sd2_f)[0].item()))
                s_del_f, y_del_f = p1_f_val, int(y1_t[idx])
            else:
                s_del_f, y_del_f = p0_f_val, int(y0_t[idx])
            torch.cuda.synchronize(dev)
            t4 = time.perf_counter()
            t_full_all.append((t4 - t0) * 1000.0)
            brk_full["m0"].append((t1 - t0) * 1000.0)
            brk_full["st1"].append((t2 - t1) * 1000.0)
            brk_full["st2"].append((t3 - t2) * 1000.0)
            brk_full["vfm"].append((t4 - t3) * 1000.0)
            sf_arr.append(s_del_f)
            yf_arr.append(y_del_f)

            # (4) Compiled Full-36d Cascade (Zero Feature Pruning, Pure torch.compile Fusion!)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0_t = F.softmax(cs_mod._forward_logits(fast_m, xt.unsqueeze(0)).float(), dim=1)[0]
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            torch.compiler.cudagraph_mark_step_begin()
            v0_fc = mom_full_comp(p0_t.half()).clone()
            torch.cuda.synchronize(dev)
            t2 = time.perf_counter()
            torch.compiler.cudagraph_mark_step_begin()
            p0_hat_fc, sc_fc_t = router_full_comp(v0_fc)
            do_esc_fc = float(sc_fc_t.item()) >= c_full["esc_thr"]
            p0_fc_val = float(p0_hat_fc.item())
            torch.cuda.synchronize(dev)
            t3 = time.perf_counter()
            if do_esc_fc:
                esc_fc_cnt += 1
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p1_t = F.softmax(cs_mod._forward_logits(strong_m, xt.unsqueeze(0)).float(), dim=1)[0]
                torch.compiler.cudagraph_mark_step_begin()
                v1_fc = mom_full_comp(p1_t.half()).clone()
                torch.compiler.cudagraph_mark_step_begin()
                p1_fc_val = max(p0_fc_val, float(s2_full_comp((torch.cat([v0_fc, v1_fc], dim=0).unsqueeze(0) - mu2_f) / sd2_f)[0].item()))
                s_del_fc, y_del_fc = p1_fc_val, int(y1_t[idx])
            else:
                s_del_fc, y_del_fc = p0_fc_val, int(y0_t[idx])
            torch.cuda.synchronize(dev)
            t4 = time.perf_counter()
            t_fullc_all.append((t4 - t0) * 1000.0)
            brk_fullc["m0"].append((t1 - t0) * 1000.0)
            brk_fullc["st1"].append((t2 - t1) * 1000.0)
            brk_fullc["st2"].append((t3 - t2) * 1000.0)
            brk_fullc["vfm"].append((t4 - t3) * 1000.0)
            sfc_arr.append(s_del_fc)
            yfc_arr.append(y_del_fc)

            # (5) Compiled F2-Lite-23d Cascade
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0_t = F.softmax(cs_mod._forward_logits(fast_m, xt.unsqueeze(0)).float(), dim=1)[0]
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            torch.compiler.cudagraph_mark_step_begin()
            v0_l = mom_lite_comp(p0_t.half()).clone()
            torch.cuda.synchronize(dev)
            t2 = time.perf_counter()
            torch.compiler.cudagraph_mark_step_begin()
            p0_hat_l, sc_l_t = router_lite_comp(v0_l)
            do_esc_l = float(sc_l_t.item()) >= c_lite["esc_thr"]
            p0_l_val = float(p0_hat_l.item())
            torch.cuda.synchronize(dev)
            t3 = time.perf_counter()
            if do_esc_l:
                esc_l_cnt += 1
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p1_t = F.softmax(cs_mod._forward_logits(strong_m, xt.unsqueeze(0)).float(), dim=1)[0]
                torch.compiler.cudagraph_mark_step_begin()
                v1_l = mom_lite_comp(p1_t.half()).clone()
                torch.compiler.cudagraph_mark_step_begin()
                p1_l_val = max(p0_l_val, float(s2_lite((torch.cat([v0_l, v1_l], dim=0).unsqueeze(0) - mu2_l) / sd2_l)[0].item()))
                s_del_l, y_del_l = p1_l_val, int(y1_t[idx])
            else:
                s_del_l, y_del_l = p0_l_val, int(y0_t[idx])
            torch.cuda.synchronize(dev)
            t4 = time.perf_counter()
            t_lite_all.append((t4 - t0) * 1000.0)
            brk_lite["m0"].append((t1 - t0) * 1000.0)
            brk_lite["st1"].append((t2 - t1) * 1000.0)
            brk_lite["st2"].append((t3 - t2) * 1000.0)
            brk_lite["vfm"].append((t4 - t3) * 1000.0)
            sl_arr.append(s_del_l)
            yl_arr.append(y_del_l)

    def _live_stats(ms_list, s_list, y_list, tau_val):
        s_a = np.asarray(s_list)
        y_a = np.asarray(y_list, dtype=np.int64)
        ac = s_a >= tau_val
        na = int(np.sum(ac))
        return {
            "mean_ms": round(float(np.mean(ms_list)), 2),
            "median_ms": round(float(np.median(ms_list)), 2),
            "fps": round(1000.0 / float(np.mean(ms_list)), 1),
            "S": round(float(np.mean(ac & (y_a == 1))), 4),
            "R": round(float(np.sum(ac & (y_a == 0)) / na), 4) if na > 0 else 0.0,
            "defer_pct": round(100.0 * (1.0 - float(np.mean(ac))), 1),
        }

    st_m0 = _live_stats(t_m0_all, sm0_arr, ym0_arr, tau_m0)
    st_vfm = _live_stats(t_exh_all, sv_arr, yv_arr, tau_vfm)
    st_full = _live_stats(t_full_all, sf_arr, yf_arr, tau_full)
    st_fullc = _live_stats(t_fullc_all, sfc_arr, yfc_arr, tau_full)
    st_lite = _live_stats(t_lite_all, sl_arr, yl_arr, tau_lite)

    out = {
        "tag": tag,
        "resolution": [H, W],
        "n_streamed": int(n_ev),
        "canonical_ltt_ad": {"m0": ad_m0, "vfm": ad_vfm, "full": ad_full, "lite": ad_lite},
        "live_fast_m0": st_m0,
        "live_exhaustive_vfm": st_vfm,
        "live_eager_full36": {
            **st_full,
            "esc_pct": round(100.0 * esc_f_cnt / n_ev, 1),
            "speedup_vs_vfm": round(st_vfm["mean_ms"] / st_full["mean_ms"], 2),
            "stage_ms": {k: round(float(np.mean(v)), 3) for k, v in brk_full.items()},
        },
        "live_compiled_full36": {
            **st_fullc,
            "esc_pct": round(100.0 * esc_fc_cnt / n_ev, 1),
            "speedup_vs_vfm": round(st_vfm["mean_ms"] / st_fullc["mean_ms"], 2),
            "speedup_vs_eager_full": round(st_full["mean_ms"] / st_fullc["mean_ms"], 2),
            "stage_ms": {k: round(float(np.mean(v)), 3) for k, v in brk_fullc.items()},
        },
        "live_compiled_f2lite": {
            **st_lite,
            "esc_pct": round(100.0 * esc_l_cnt / n_ev, 1),
            "speedup_vs_vfm": round(st_vfm["mean_ms"] / st_lite["mean_ms"], 2),
            "speedup_vs_eager_full": round(st_full["mean_ms"] / st_lite["mean_ms"], 2),
            "stage_ms": {k: round(float(np.mean(v)), 3) for k, v in brk_lite.items()},
        },
        "multisplit_200_parity": {
            "b_cal": b_cal_multisplit,
            "alpha": alpha,
            "delta": delta,
            "fast_m0": ms_m0,
            "eager_full36": ms_full,
            "compiled_f2lite": ms_lite,
            "exhaustive_vfm": ms_vfm,
        },
    }
    print(
        f"  [LIVE {tag}] Exh VFM={st_vfm['mean_ms']}ms ({st_vfm['fps']} FPS, S={st_vfm['S']}) | "
        f"Eager-36d={st_full['mean_ms']}ms ({out['live_eager_full36']['speedup_vs_vfm']}x, S={st_full['S']}, R={st_full['R']}) | "
        f"Comp-36d={st_fullc['mean_ms']}ms ({out['live_compiled_full36']['speedup_vs_vfm']}x, S={st_fullc['S']}, R={st_fullc['R']}) | "
        f"Comp-F2={st_lite['mean_ms']}ms ({out['live_compiled_f2lite']['speedup_vs_vfm']}x, S={st_lite['S']}, R={st_lite['R']}, esc={out['live_compiled_f2lite']['esc_pct']}%)",
        flush=True,
    )
    print(f"    Stage ms Eager-36d:   {out['live_eager_full36']['stage_ms']}", flush=True)
    print(f"    Stage ms Comp-36d:    {out['live_compiled_full36']['stage_ms']}", flush=True)
    print(f"    Stage ms Comp-F2:     {out['live_compiled_f2lite']['stage_ms']}", flush=True)
    torch._dynamo.reset()
    return out


def run_cityscapes_hd_1024x2048_live(
    fast_m: nn.Module,
    strong_m: nn.Module,
    hd_dir: Path,
    dev: torch.device,
    esc_rate_ref: float = 0.20,
) -> Dict[str, Any]:
    """Live uncached bs=1 Native HD (1024x2048) Cityscapes streaming on real val PNGs!"""
    imgs = sorted(hd_dir.glob("*.png"))[:50]
    if not imgs:
        return {"skipped": "no_hd_images"}
    print(f"\n=== Live Native HD 1024x2048 Cityscapes Streaming ({len(imgs)} real frames, bs=1, FP16 AMP) ===", flush=True)
    g1_t = torch.tensor(cs_mod.SAFETY_CLASSES, dtype=torch.long, device=dev)
    g2_t = torch.tensor(cs_mod.DRIVABLE_CLASSES, dtype=torch.long, device=dev)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=dev).view(3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=dev).view(3, 1, 1)

    mom_full_eager = _McMomWrapper(g1_t, g2_t, lite=False).to(dev).eval()
    mom_lite_comp = torch.compile(_McMomWrapper(g1_t, g2_t, lite=True).to(dev).eval(), mode="reduce-overhead")
    ctrl = torch.compile(
        TMoE_RVNet(geom_dim=23, n_actions=1, hidden_dim=96, use_spatial=False, use_moe=False, use_radial_head=False, joint_head_mode="softmax4").to(dev).eval(),
        mode="reduce-overhead",
    )

    # Warmup
    dum = torch.randn(1, 3, 1024, 2048, device=dev)
    with torch.inference_mode():
        for _ in range(5):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0_w = F.softmax(cs_mod._forward_logits(fast_m, dum).float(), dim=1)[0]
                _ = cs_mod._forward_logits(strong_m, dum)
            _ = mom_full_eager(p0_w)
            torch.compiler.cudagraph_mark_step_begin()
            vl_w = mom_lite_comp(p0_w.half()).clone()
            torch.compiler.cudagraph_mark_step_begin()
            _ = ctrl(vl_w.unsqueeze(0))
    torch.cuda.synchronize(dev)

    t_vfm, t_eager, t_lite = [], [], []
    brk_e = {"m0": [], "st1": [], "vfm": []}
    brk_l = {"m0": [], "st1": [], "st2": [], "vfm": []}
    esc_mask = [((i % 5) == 0) for i in range(len(imgs))]  # exact 20% escalation schedule across real HD frames

    with torch.inference_mode():
        for i, ip in enumerate(imgs):
            im_u8 = np.asarray(Image.open(ip).convert("RGB"), dtype=np.uint8)
            do_esc = esc_mask[i]

            # Exhaustive VFM
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p1 = F.softmax(cs_mod._forward_logits(strong_m, xt.unsqueeze(0)).float(), dim=1)[0]
            torch.compiler.cudagraph_mark_step_begin()
            _ = mom_lite_comp(p1.half()).clone()
            torch.cuda.synchronize(dev)
            t_vfm.append((time.perf_counter() - t0) * 1000.0)

            # Eager Full-36d Cascade (20% esc)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0 = F.softmax(cs_mod._forward_logits(fast_m, xt.unsqueeze(0)).float(), dim=1)[0]
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            _ = mom_full_eager(p0)
            torch.cuda.synchronize(dev)
            t2 = time.perf_counter()
            if do_esc:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p1 = F.softmax(cs_mod._forward_logits(strong_m, xt.unsqueeze(0)).float(), dim=1)[0]
                _ = mom_full_eager(p1)
            torch.cuda.synchronize(dev)
            t3 = time.perf_counter()
            t_eager.append((t3 - t0) * 1000.0)
            brk_e["m0"].append((t1 - t0) * 1000.0)
            brk_e["st1"].append((t2 - t1) * 1000.0)
            brk_e["vfm"].append((t3 - t2) * 1000.0)

            # Compiled F2-Lite Cascade (20% esc)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0 = F.softmax(cs_mod._forward_logits(fast_m, xt.unsqueeze(0)).float(), dim=1)[0]
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            torch.compiler.cudagraph_mark_step_begin()
            vl = mom_lite_comp(p0.half()).clone()
            torch.cuda.synchronize(dev)
            t2 = time.perf_counter()
            torch.compiler.cudagraph_mark_step_begin()
            _ = ctrl(vl.unsqueeze(0))
            torch.cuda.synchronize(dev)
            t3 = time.perf_counter()
            if do_esc:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p1 = F.softmax(cs_mod._forward_logits(strong_m, xt.unsqueeze(0)).float(), dim=1)[0]
                torch.compiler.cudagraph_mark_step_begin()
                _ = mom_lite_comp(p1.half()).clone()
            torch.cuda.synchronize(dev)
            t4 = time.perf_counter()
            t_lite.append((t4 - t0) * 1000.0)
            brk_l["m0"].append((t1 - t0) * 1000.0)
            brk_l["st1"].append((t2 - t1) * 1000.0)
            brk_l["st2"].append((t3 - t2) * 1000.0)
            brk_l["vfm"].append((t4 - t3) * 1000.0)

    out = {
        "n_frames": len(imgs),
        "resolution": [1024, 2048],
        "esc_rate": 0.20,
        "exhaustive_vfm_mean_ms": round(float(np.mean(t_vfm)), 2),
        "exhaustive_vfm_fps": round(1000.0 / float(np.mean(t_vfm)), 2),
        "eager_full36_mean_ms": round(float(np.mean(t_eager)), 2),
        "eager_full36_speedup": round(float(np.mean(t_vfm)) / float(np.mean(t_eager)), 2),
        "eager_stage_ms": {k: round(float(np.mean(v)), 2) for k, v in brk_e.items()},
        "compiled_f2lite_mean_ms": round(float(np.mean(t_lite)), 2),
        "compiled_f2lite_median_ms": round(float(np.median(t_lite)), 2),
        "compiled_f2lite_fps": round(1000.0 / float(np.mean(t_lite)), 2),
        "compiled_f2lite_speedup": round(float(np.mean(t_vfm)) / float(np.mean(t_lite)), 2),
        "compiled_stage_ms": {k: round(float(np.mean(v)), 2) for k, v in brk_l.items()},
    }
    print(
        f"  [LIVE HD 1024x2048] Exh VFM={out['exhaustive_vfm_mean_ms']}ms ({out['exhaustive_vfm_fps']} FPS) | "
        f"Eager-36d={out['eager_full36_mean_ms']}ms ({out['eager_full36_speedup']}x) | "
        f"Compiled-F2={out['compiled_f2lite_mean_ms']}ms ({out['compiled_f2lite_fps']} FPS, {out['compiled_f2lite_speedup']}x)",
        flush=True,
    )
    print(f"    HD Compiled-F2 stage ms: {out['compiled_stage_ms']}", flush=True)
    return out


def run_inria_live_stream(
    inria_dir: Path,
    dino_root: Path,
    dev: torch.device,
) -> Dict[str, Any]:
    """Live uncached bs=1 Inria 512x512 streaming using REAL trained segnet_inria + Moments-Only S4-MLP + 311M DINOv3-HALoRA-FPN."""
    print("\n=== Live Inria Aerial 512x512 Streaming (Real Trained SegNet + S4-MLP + Live 311M DINOv3-HALoRA) ===", flush=True)
    sys.path.insert(0, str(dino_root.resolve()))
    from model_halora_fpn import build_halora_fpn

    # 1. Fit lean Moments-Only S4-MLP (44d no-CC vs 20d F2-Lite) on exact 13-ortho Inria val_fit
    val_dir = inria_dir / "caches" / "inria_val"
    test_dir = inria_dir / "caches" / "inria_test"
    gt_dir = inria_dir / "gt_eval_cache"

    def _load_gt_local(split: str, mid: str):
        z = np.load(gt_dir / f"{split}__{mid}.npz")
        return {k: z[k] for k in z.files}

    rv0 = load_model_cache_local(val_dir, "segnet_inria")
    rv1 = load_model_cache_local(val_dir, "halora_fpn_ema_inria")
    rt0 = load_model_cache_local(test_dir, "segnet_inria")
    rt1 = load_model_cache_local(test_dir, "halora_fpn_ema_inria")
    lv0, lv1 = _load_gt_local("inria_val", "segnet_inria"), _load_gt_local("inria_val", "halora_fpn_ema_inria")
    lt0, lt1 = _load_gt_local("inria_test", "segnet_inria"), _load_gt_local("inria_test", "halora_fpn_ema_inria")

    fit_i, cal_i, _, _ = fixed_inria_val_fit_cal_split(rv0)
    cc_keys = {"n_components", "largest_cc_ratio", "small_cc_frac"}
    keys_44 = [k for k in ALL_MOMENT_KEYS if k not in cc_keys]
    keys_20 = list(F2_BINARY_20D_KEYS)

    y0_v = np.column_stack([lv0["T-mask"], lv0["T-area"], lv0["joint"]]).astype(np.int32)
    y1_v = np.column_stack([lv1["T-mask"], lv1["T-area"], lv1["joint"]]).astype(np.int32)
    y0_t = np.column_stack([lt0["T-mask"], lt0["T-area"], lt0["joint"]]).astype(np.int32)
    y1_t = np.column_stack([lt1["T-mask"], lt1["T-area"], lt1["joint"]]).astype(np.int32)
    blk_fit = np.array([r["spatial_group_id"] for r in rv0])[fit_i]

    # Fit both 44d and 20d Moments-Only S4-MLP strictly on val_fit for T-area (task_idx=1)
    Xv0_44, Xv1_44 = extract_feature_matrix_local(rv0, keys_44), extract_feature_matrix_local(rv1, keys_44)
    Xt0_44, Xt1_44 = extract_feature_matrix_local(rt0, keys_44), extract_feature_matrix_local(rt1, keys_44)
    Xv0_20, Xv1_20 = extract_feature_matrix_local(rv0, keys_20), extract_feature_matrix_local(rv1, keys_20)
    Xt0_20, Xt1_20 = extract_feature_matrix_local(rt0, keys_20), extract_feature_matrix_local(rt1, keys_20)

    c44 = fit_moments_only_controller(Xv0_44[fit_i], y0_v[fit_i], y1_v[fit_i], Xv1_44[fit_i], blk_fit, task_idx=1, dev=dev, target_esc=0.20)
    c20 = fit_moments_only_controller(Xv0_20[fit_i], y0_v[fit_i], y1_v[fit_i], Xv1_20[fit_i], blk_fit, task_idx=1, dev=dev, target_esc=0.20)

    def _eval_inria_tile_ltt(bundle, X0c, X1c, X0t, X1t):
        rtr, s2, m2, s2d = bundle["router"], bundle["s2_mlp"], bundle["mu_s2"], bundle["sd_s2"]
        res_out = {}
        with torch.inference_mode():
            for tag_s, X0, X1 in [("cal", X0c, X1c), ("test", X0t, X1t)]:
                xt = torch.from_numpy(X0.astype(np.float32)).to(dev)
                p0s, scs = [], []
                for i in range(len(X0)):
                    pi, si = rtr(xt[i])
                    p0s.append(float(pi.item()))
                    scs.append(float(si.item()))
                p0a = np.asarray(p0s)
                esca = (np.asarray(scs) >= bundle["esc_thr"]).astype(np.int64)
                p1a = np.maximum(p0a, s2((torch.from_numpy(np.hstack([X0, X1]).astype(np.float32)).to(dev) - m2) / s2d).cpu().numpy())
                res_out[tag_s] = (p0a, esca, p1a)
        p0c, ec, p1c = res_out["cal"]
        p0t, et, p1t = res_out["test"]
        tau1, tau2, _ = calibrate_joint_pipeline_ltt(p0c, y0_v[cal_i, 1], ec, p1c, y1_v[cal_i, 1], alpha=0.10, delta=0.10, use_ltt_fwer=True, ltt_mode="fixed_sequence")
        acc = np.where(et == 1, p1t >= tau2, p0t >= tau1)
        yd = np.where(et == 1, y1_t[:, 1], y0_t[:, 1])
        na = int(np.sum(acc))
        return {
            "tau1": round(float(tau1), 4), "tau2": round(float(tau2), 4),
            "full_2997_S": round(float(np.mean(acc & (yd == 1))), 4),
            "full_2997_R": round(float(np.sum(acc & (yd == 0)) / na), 4) if na > 0 else 0.0,
            "full_2997_defer_pct": round(100.0 * (1.0 - float(np.mean(acc))), 1),
            "full_2997_esc_pct": round(100.0 * float(np.mean(et)), 1),
            "test_esc_flags": et,
            "test_acc_flags": acc,
            "test_yd": yd,
        }

    ev44 = _eval_inria_tile_ltt(c44, Xv0_44[cal_i], Xv1_44[cal_i], Xt0_44, Xt1_44)
    ev20 = _eval_inria_tile_ltt(c20, Xv0_20[cal_i], Xv1_20[cal_i], Xt0_20, Xt1_20)
    print(
        f"  [Inria 2,997-tile Tile-LTT T-area] Full-44d S={ev44['full_2997_S']} (R={ev44['full_2997_R']}, esc={ev44['full_2997_esc_pct']}%) | "
        f"F2-Lite-20d S={ev20['full_2997_S']} (R={ev20['full_2997_R']}, esc={ev20['full_2997_esc_pct']}%)",
        flush=True,
    )

    # 2. Load real trained segnet_inria + live 311M DINOv3-HALoRA-FPN on RTX 2080 Ti
    m_seg = load_dinov3_building_model(
        str(inria_dir / "inria_outputs_slim" / "segnet_inria" / "best_model.pth"),
        str(dev),
        {"dinov3_root": str(dino_root), "model_arch": "segnet", "config_path": str(inria_dir / "inria_outputs_slim" / "segnet_inria" / "config.yaml")},
    )
    prev_cwd = os.getcwd()
    try:
        os.chdir(str(dino_root.resolve()))
        m_vfm = build_halora_fpn(
            model_size="large", repo_dir="./github",
            weights_path="./weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
            num_classes=1, fpn_channels=256, use_halora=True,
            lora_rank=16, shallow_rank=8, middle_rank=32, deep_rank=16,
            halora_alpha=16.0, halora_dropout=0.05, freeze_backbone=True, norm_type="gn",
        ).to(dev).eval()
    finally:
        os.chdir(prev_cwd)

    # Live uncached bs=1 stream over 200 real Inria 512x512 test tiles!
    tile_dir = inria_dir / "test_tiles_200"
    manifest = json.loads((tile_dir / "manifest.json").read_text(encoding="utf-8"))
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=dev).view(3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=dev).view(3, 1, 1)

    f2_comp = torch.compile(_F2BinWrapper(0.09).to(dev).eval(), mode="reduce-overhead")
    rtr20_comp = torch.compile(c20["router"].eval(), mode="reduce-overhead")
    rtr44_eager = c44["router"].eval()

    # Warmup
    dum_i = torch.randn(1, 3, 512, 512, device=dev)
    with torch.inference_mode():
        for _ in range(12):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _ = m_seg.model(dum_i)
                _ = m_vfm(dum_i)
            p_w = torch.rand(512, 512, device=dev)
            torch.compiler.cudagraph_mark_step_begin()
            v20_w = f2_comp(p_w).clone()
            torch.compiler.cudagraph_mark_step_begin()
            _ = rtr20_comp(v20_w)
    torch.cuda.synchronize(dev)

    t_vfm_l, t_e44_l, t_c20_l = [], [], []
    brk_e44 = {"m0": [], "st1": [], "st2": [], "vfm": []}
    brk_c20 = {"m0": [], "st1": [], "st2": [], "vfm": []}
    esc44_cnt, esc20_cnt = 0, 0
    sub_idx = []

    with torch.inference_mode():
        for rec in manifest:
            idx = int(rec["test_idx"])
            sub_idx.append(idx)
            im_u8 = np.asarray(Image.open(tile_dir / rec["file_name"]).convert("RGB"), dtype=np.uint8)

            # (A) Exhaustive DINOv3-L + F2-Lite
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_v = m_vfm(xt.unsqueeze(0))
                lg_v = out_v["logits"] if isinstance(out_v, dict) else out_v
                pv = torch.sigmoid(lg_v.float())[0, 0]
            torch.compiler.cudagraph_mark_step_begin()
            _ = f2_comp(pv).clone()
            torch.cuda.synchronize(dev)
            t_vfm_l.append((time.perf_counter() - t0) * 1000.0)

            # (B) Eager 44d Cascade
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            rgb_gpu = torch.from_numpy(im_u8).to(dev, non_blocking=True)
            xt = (rgb_gpu.permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg0 = m_seg.model(xt.unsqueeze(0))
                lg0 = lg0["logits"] if isinstance(lg0, dict) else lg0
                p0 = torch.sigmoid(lg0.float())[0, 0]
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            f_dict = extract_analytical_task_moments_torch(p0, pixel_area_m2=0.09, image_rgb=rgb_gpu, include_cpu_cc=False)
            v44_t = torch.tensor([float(f_dict.get(k, 0.0)) for k in keys_44], device=dev, dtype=torch.float32)
            torch.cuda.synchronize(dev)
            t2 = time.perf_counter()
            _, sc44 = rtr44_eager(v44_t)
            do_esc44 = float(sc44.item()) >= c44["esc_thr"]
            torch.cuda.synchronize(dev)
            t3 = time.perf_counter()
            if do_esc44:
                esc44_cnt += 1
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_v = m_vfm(xt.unsqueeze(0))
                    lg_v = out_v["logits"] if isinstance(out_v, dict) else out_v
                    pv = torch.sigmoid(lg_v.float())[0, 0]
                _ = extract_analytical_task_moments_torch(pv, pixel_area_m2=0.09, image_rgb=rgb_gpu, include_cpu_cc=False)
            torch.cuda.synchronize(dev)
            t4 = time.perf_counter()
            t_e44_l.append((t4 - t0) * 1000.0)
            brk_e44["m0"].append((t1 - t0) * 1000.0)
            brk_e44["st1"].append((t2 - t1) * 1000.0)
            brk_e44["st2"].append((t3 - t2) * 1000.0)
            brk_e44["vfm"].append((t4 - t3) * 1000.0)

            # (C) Compiled F2-Lite 20d Cascade
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            xt = (torch.from_numpy(im_u8).to(dev, non_blocking=True).permute(2, 0, 1).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg0 = m_seg.model(xt.unsqueeze(0))
                lg0 = lg0["logits"] if isinstance(lg0, dict) else lg0
                p0 = torch.sigmoid(lg0.float())[0, 0]
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            torch.compiler.cudagraph_mark_step_begin()
            v20_t = f2_comp(p0).clone()
            torch.cuda.synchronize(dev)
            t2 = time.perf_counter()
            torch.compiler.cudagraph_mark_step_begin()
            _, sc20 = rtr20_comp(v20_t)
            do_esc20 = float(sc20.item()) >= c20["esc_thr"]
            torch.cuda.synchronize(dev)
            t3 = time.perf_counter()
            if do_esc20:
                esc20_cnt += 1
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_v = m_vfm(xt.unsqueeze(0))
                    lg_v = out_v["logits"] if isinstance(out_v, dict) else out_v
                    pv = torch.sigmoid(lg_v.float())[0, 0]
                torch.compiler.cudagraph_mark_step_begin()
                _ = f2_comp(pv).clone()
            torch.cuda.synchronize(dev)
            t4 = time.perf_counter()
            t_c20_l.append((t4 - t0) * 1000.0)
            brk_c20["m0"].append((t1 - t0) * 1000.0)
            brk_c20["st1"].append((t2 - t1) * 1000.0)
            brk_c20["st2"].append((t3 - t2) * 1000.0)
            brk_c20["vfm"].append((t4 - t3) * 1000.0)

    out = {
        "n_live_tiles": len(manifest),
        "resolution": [512, 512],
        "exhaustive_vfm_mean_ms": round(float(np.mean(t_vfm_l)), 2),
        "exhaustive_vfm_fps": round(1000.0 / float(np.mean(t_vfm_l)), 1),
        "eager_44d_live": {
            "mean_ms": round(float(np.mean(t_e44_l)), 2),
            "median_ms": round(float(np.median(t_e44_l)), 2),
            "fps": round(1000.0 / float(np.mean(t_e44_l)), 1),
            "esc_pct": round(100.0 * esc44_cnt / len(manifest), 1),
            "speedup_vs_vfm": round(float(np.mean(t_vfm_l)) / float(np.mean(t_e44_l)), 2),
            "stage_ms": {k: round(float(np.mean(v)), 3) for k, v in brk_e44.items()},
            "full_2997_tile_ltt": {k: ev44[k] for k in ["full_2997_S", "full_2997_R", "full_2997_defer_pct", "full_2997_esc_pct"]},
        },
        "compiled_f2lite_20d_live": {
            "mean_ms": round(float(np.mean(t_c20_l)), 2),
            "median_ms": round(float(np.median(t_c20_l)), 2),
            "fps": round(1000.0 / float(np.mean(t_c20_l)), 1),
            "esc_pct": round(100.0 * esc20_cnt / len(manifest), 1),
            "speedup_vs_vfm": round(float(np.mean(t_vfm_l)) / float(np.mean(t_c20_l)), 2),
            "speedup_vs_eager44": round(float(np.mean(t_e44_l)) / float(np.mean(t_c20_l)), 2),
            "stage_ms": {k: round(float(np.mean(v)), 3) for k, v in brk_c20.items()},
            "full_2997_tile_ltt": {k: ev20[k] for k in ["full_2997_S", "full_2997_R", "full_2997_defer_pct", "full_2997_esc_pct"]},
        },
    }
    print(
        f"  [LIVE Inria 512x512] Exh VFM={out['exhaustive_vfm_mean_ms']}ms ({out['exhaustive_vfm_fps']} FPS) | "
        f"Eager-44d={out['eager_44d_live']['mean_ms']}ms ({out['eager_44d_live']['speedup_vs_vfm']}x, st1={out['eager_44d_live']['stage_ms']['st1']}ms) | "
        f"Compiled-F2={out['compiled_f2lite_20d_live']['mean_ms']}ms ({out['compiled_f2lite_20d_live']['speedup_vs_vfm']}x, st1={out['compiled_f2lite_20d_live']['stage_ms']['st1']}ms)",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--dinov3-root", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch._dynamo.config.cache_size_limit = 64
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda:0")
    work = Path(args.work_root)
    dino = Path(args.dinov3_root)
    res: Dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(dev),
        "torch_version": torch.__version__,
        "amp_dtype": "float16",
    }

    # --- 1. Cityscapes SegNetLite + DINOv3-ViT-L-HALoRA ---
    cs_cache = work / "data" / "cityscapes_general" / "mmap_256x512"
    cs_ckpts = work / "runs" / "cs_ckpts_2080ti"
    cs_tr = cs_mod.CityscapesMmapDataset(cs_cache, "seg_train", augment=True)

    def _cs_loss(logits, y):
        return F.cross_entropy(logits.float(), y, ignore_index=255) + 0.5 * cs_mod.multiclass_soft_dice_loss(logits, y, 255)

    cs_fast = train_or_load_fp16(cs_mod.SegNetLite(19), "cs_segnet_lite", cs_tr, cs_ckpts, dev, epochs=26, batch_size=16, lr=1.5e-3, loss_fn=_cs_loss)
    cs_strong = train_or_load_fp16(
        cs_mod.build_dinov3_seg(str(dino), "large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", True),
        "cs_dinov3_vitl_halora", cs_tr, cs_ckpts, dev, epochs=16, batch_size=8, lr=8.0e-4, loss_fn=_cs_loss, grad_accum=2,
    )

    res["cityscapes_256x512_tarea"] = run_multiclass_live_comparison(
        "CS_256x512_Tarea", cs_fast, cs_strong, cs_cache, "rgb", "block_id",
        task_idx=1, alpha=0.10, delta=0.10, b_cal_multisplit=95, dev=dev, is_cs=True,
        n_stream=200, target_esc=0.20, fallback_ad=(0.12, 0.15),
    )
    res["cityscapes_256x512_tmask"] = run_multiclass_live_comparison(
        "CS_256x512_Tmask", cs_fast, cs_strong, cs_cache, "rgb", "block_id",
        task_idx=0, alpha=0.10, delta=0.10, b_cal_multisplit=95, dev=dev, is_cs=True,
        n_stream=200, target_esc=0.20, fallback_ad=(0.12, 0.15),
    )
    res["cityscapes_hd_1024x2048_live"] = run_cityscapes_hd_1024x2048_live(
        cs_fast, cs_strong, work / "data" / "cs_hd_val_50", dev,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    del cs_fast, cs_strong
    torch._dynamo.reset()
    torch.cuda.empty_cache()

    # --- 2. MSD BrainTumour SegNetLite + DINOv3-ViT-L-HALoRA ---
    msd_cache = work / "data" / "msd_braintumour_general" / "mmap_256x256"
    msd_ckpts = work / "runs" / "msd_ckpts_2080ti"
    msd_tr = msd_mod.MSDMmapDataset(msd_cache, "seg_train", augment=True)

    def _msd_loss(logits, y):
        w = torch.tensor([0.25, 1.2, 1.8, 2.0], device=logits.device)
        return 0.50 * F.cross_entropy(logits.float(), y, weight=w) + 0.50 * cs_mod.multiclass_soft_dice_loss(logits, y, ignore_index=255)

    msd_fast = train_or_load_fp16(cs_mod.SegNetLite(4), "msd_segnet_lite", msd_tr, msd_ckpts, dev, epochs=22, batch_size=24, lr=1.5e-3, loss_fn=_msd_loss)
    msd_strong = train_or_load_fp16(
        msd_mod.build_dinov3_msd(str(dino), "large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", True),
        "msd_dinov3_vitl_halora", msd_tr, msd_ckpts, dev, epochs=14, batch_size=12, lr=8.0e-4, loss_fn=_msd_loss, grad_accum=2,
    )

    res["msd_mri_256x256_tmask"] = run_multiclass_live_comparison(
        "MSD_256x256_Tmask", msd_fast, msd_strong, msd_cache, "img", "patient_id",
        task_idx=0, alpha=0.10, delta=0.05, b_cal_multisplit=125, dev=dev, is_cs=False,
        n_stream=400, target_esc=0.20, fallback_ad=(0.10, 0.10),
    )
    res["msd_mri_256x256_tarea"] = run_multiclass_live_comparison(
        "MSD_256x256_Tarea", msd_fast, msd_strong, msd_cache, "img", "patient_id",
        task_idx=1, alpha=0.10, delta=0.05, b_cal_multisplit=125, dev=dev, is_cs=False,
        n_stream=400, target_esc=0.20, fallback_ad=(0.10, 0.10),
    )
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    del msd_fast, msd_strong
    torch._dynamo.reset()
    torch.cuda.empty_cache()

    # --- 3. Inria Aerial 512x512 Live Stream ---
    res["inria_512x512_live"] = run_inria_live_stream(work / "data" / "inria_bundle", dino, dev)

    res["wall_sec"] = round(time.perf_counter() - t_all, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nDONE Part B in {res['wall_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
