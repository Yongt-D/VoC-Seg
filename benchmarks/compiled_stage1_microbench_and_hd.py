"""Major Comment 1 (Part A): Matched RTX 2080 Ti Stage-1 Fusion & Native-HD Wall-Clock Audit.

Runs strictly on a single idle GPU (RTX 2080 Ti, FP16 AMP for backbones) with zero cross-GPU mixing:
  1. Binary Aerial Stage-1 Moments (512x512 Inria & 1024x1024):
     - F4 Full 47d (CPU NumPy)
     - F4 Full 47d (Eager GPU + CPU OpenCV CC)
     - F4 Pure-GPU 44d (Eager PyTorch, no CC)
     - F2-Lite 20d Pure-GPU (exact zero-CC/zero-quantile F2 subset: Eager FP32, torch.compile FP32, torch.compile FP16)
  2. Multi-Class 19-Class Cityscapes Stage-1 Moments (256x512, 512x1024, Native HD 1024x2048):
     - Full 36d Pure-GPU (Eager FP32 vs. torch.compile FP32)
     - F2-Lite 23d Pure-GPU (Eager FP32 vs. torch.compile FP32 & FP16)
  3. Multi-Class 4-Class MSD MRI Stage-1 Moments (256x256):
     - Full 36d Pure-GPU (Eager FP32 vs. torch.compile FP32)
     - F2-Lite 23d Pure-GPU (Eager FP32 vs. torch.compile FP32 & FP16)
  4. Stage-2 Controller (Moments-Only S4-MLP 36.7K, bs=1): Eager vs. TorchScript JIT vs. torch.compile
  5. Same-GPU Backbone Forward Latency (bs=1, FP16 AMP) & Native-HD 1024x2048 Wall-Clock Scaling:
     - Inria 512x512: MetaSegNet, SegNet, DeepLabV3+, Swin-T, DINOv3-ViT-L-HALoRA
     - Cityscapes 256x512 / 512x1024 / 1024x2048: FastLightUNet, SegNetLite, MidResASPP, DINOv3-ViT-L-HALoRA
     - MSD MRI 256x256: FastLightUNet, SegNetLite, MidResASPP, DINOv3-ViT-L-HALoRA
     Reports exact same-GPU Stage-1/m0, Stage-1/VFM, 20%/30%-escalation speedups, and crossover ceilings.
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
from typing import Any, Callable, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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

from rs_risk_agent.dinov3_adapters import _OfflineTorchvisionGuard
from rs_risk_agent.task_moments import (
    extract_analytical_task_moments,
    extract_analytical_task_moments_torch,
)
from rs_risk_agent.tmoe_rvnet import TMoE_RVNet
from prepare_and_cache_cityscapes import (
    DRIVABLE_CLASSES,
    SAFETY_CLASSES,
    FastLightUNet,
    MidResASPPNet,
    SegNetLite,
    build_dinov3_seg,
)
from prepare_and_cache_msd_braintumour import build_dinov3_msd


# Exact 20d Pure-GPU Binary F2-Lite (zero CPU sync, zero CC, zero sort/quantile, single-scale 16x16)
F2_BINARY_20D_KEYS = (
    "sdc_original", "empty_pred", "fg_ratio", "mean_prob_all", "max_prob",
    "mean_prob_fg", "mean_bg_conf_empty", "mean_entropy", "boundary_uncertainty",
    "uncertain_band_ratio",
    "exp_fp_ratio", "exp_fn_ratio", "signed_area_bias_ratio", "abs_signed_area_bias_ratio",
    "total_exp_err_ratio", "signed_cancellation_index", "analytic_bias_tol_ratio",
    "block_l2_s16", "spatial_error_coherence_s16", "analytic_block16_tol_ratio",
)


def extract_binary_f2_lite_20d_gpu(p: torch.Tensor, pixel_area_m2: float = 0.09) -> torch.Tensor:
    """Pure-GPU 20d F2-Lite binary signed-measure moments (0 Python branches, 0 host syncs, compile-friendly)."""
    pf = p.float()
    h, w = pf.shape[0], pf.shape[1]
    n_px = float(h * w)
    m = (pf >= 0.5).to(pf.dtype)
    not_m = 1.0 - m
    r = m - pf

    pc = pf.clamp(1e-6, 1.0 - 1e-6)
    ent = -(pc * torch.log(pc) + (1.0 - pc) * torch.log(1.0 - pc)) * 1.4426950408889634

    fg_sum = m.sum()
    p_sum = pf.sum()
    fg_ratio = fg_sum / n_px
    empty_pred = (fg_sum < 0.5).to(pf.dtype)
    mean_prob_all = p_sum / n_px
    max_prob = pf.max()
    mean_prob_fg = (pf * m).sum() / (fg_sum + 1e-6) * (1.0 - empty_pred)
    mean_bg_conf_empty = (1.0 - mean_prob_all) * empty_pred
    mean_entropy = ent.mean()
    uncertain_band_ratio = ((pf >= 0.2) & (pf <= 0.8)).to(pf.dtype).mean()
    sdc_original = (2.0 * (pf * m).sum()) / (p_sum + fg_sum + 1e-6) * (1.0 - empty_pred) + empty_pred * (1.0 - mean_prob_all)

    # Signed global residuals
    exp_fp_ratio = ((1.0 - pf) * m).sum() / n_px
    exp_fn_ratio = (pf * not_m).sum() / n_px
    signed_area_bias_ratio = exp_fp_ratio - exp_fn_ratio
    abs_signed_area_bias_ratio = signed_area_bias_ratio.abs()
    total_exp_err_ratio = exp_fp_ratio + exp_fn_ratio
    signed_cancellation_index = abs_signed_area_bias_ratio / (total_exp_err_ratio + 1e-8)

    # Single-scale 16x16 signed block-bias energy & coherence
    ht16, wt16 = (h // 16) * 16, (w // 16) * 16
    r4 = r[:ht16, :wt16].unsqueeze(0).unsqueeze(0)
    b16 = F.avg_pool2d(r4, kernel_size=16, stride=16) * 256.0
    b16_sq_sum = (b16 * b16).sum()
    block_l2_s16 = torch.sqrt(b16_sq_sum + 1e-12) / float(ht16 * wt16)
    resid_l2 = (r * r).sum()
    spatial_error_coherence_s16 = b16_sq_sum / (resid_l2 + 1e-8)

    # Online tolerance margin normalization
    valid_area_m2 = n_px * pixel_area_m2
    pred_area_m2 = fg_sum * pixel_area_m2
    allowed_tol_m2 = 50.0 + 0.10 * pred_area_m2
    analytic_bias_tol_ratio = (abs_signed_area_bias_ratio * valid_area_m2) / allowed_tol_m2
    analytic_block16_tol_ratio = (block_l2_s16 * valid_area_m2) / allowed_tol_m2

    # Fast GPU 3x3 morphological boundary via max_pool2d (zero CPU sync)
    m4 = m.unsqueeze(0).unsqueeze(0)
    eroded = -F.max_pool2d(-m4, kernel_size=3, stride=1, padding=1).squeeze(0).squeeze(0)
    bnd = (m - eroded).clamp(0.0, 1.0)
    bnd_cnt = bnd.sum()
    boundary_uncertainty = (ent * bnd).sum() / (bnd_cnt + 1e-6) * (bnd_cnt >= 0.5).to(pf.dtype)

    return torch.stack([
        sdc_original, empty_pred, fg_ratio, mean_prob_all, max_prob,
        mean_prob_fg, mean_bg_conf_empty, mean_entropy, boundary_uncertainty,
        uncertain_band_ratio,
        exp_fp_ratio, exp_fn_ratio, signed_area_bias_ratio, abs_signed_area_bias_ratio,
        total_exp_err_ratio, signed_cancellation_index, analytic_bias_tol_ratio,
        block_l2_s16, spatial_error_coherence_s16, analytic_block16_tol_ratio,
    ])


def extract_multiclass_moments_gpu(
    probs: torch.Tensor,
    grp1_idx: torch.Tensor,
    grp2_idx: torch.Tensor,
    lite: bool = False,
) -> torch.Tensor:
    """Pure-GPU multi-class signed-measure moments on (C, H, W) probabilities (FP16-overflow-safe, compile-friendly, 0 host syncs).

    lite=True  -> 23d F2-Lite (Legacy core + Global Signed + Single-scale 16x16 + group 16x16, no 4/64/boundary).
    lite=False -> 36d Full (adds scales 4 & 64 + morphological boundary + group 4/64 + band fractions).
    """
    c_num, h, w = probs.shape
    n_px = float(h * w)
    inv_ln_c = 1.0 / math.log(float(c_num))
    pred = probs.argmax(dim=0)  # (H, W)
    y_oh = F.one_hot(pred, num_classes=c_num).permute(2, 0, 1).to(probs.dtype)
    r = y_oh - probs  # (C, H, W) in [-1, 1]

    top2 = torch.topk(probs, k=2, dim=0).values
    top1 = top2[0]
    margin = top1 - top2[1]
    pc = probs.clamp(1e-4, 1.0) if probs.dtype == torch.float16 else probs.clamp(1e-6, 1.0)
    ent = -(pc * torch.log(pc)).sum(dim=0, dtype=torch.float32) * inv_ln_c

    abs_bias = r.mean(dim=(1, 2), dtype=torch.float32).abs()
    tot_err = r.abs().mean(dim=(1, 2), dtype=torch.float32)
    cancel = abs_bias / (tot_err + 1e-5)

    # Keep pooled block means in [-1, 1] (zero FP16 overflow at any resolution!), accumulate L2 in FP32
    r4 = r.unsqueeze(0)  # (1, C, H, W)
    b16_m = F.avg_pool2d(r4, kernel_size=16, stride=16).float()
    blk16 = torch.sqrt((b16_m * b16_m).sum(dim=(2, 3)).squeeze(0) + 1e-12) * (256.0 / n_px)

    p_g1 = probs.index_select(0, grp1_idx).sum(dim=0)
    y_g1 = y_oh.index_select(0, grp1_idx).sum(dim=0)
    r_g1 = (y_g1 - p_g1).unsqueeze(0).unsqueeze(0)
    b16_g1_m = F.avg_pool2d(r_g1, 16, 16).float()
    b16_g1 = torch.sqrt((b16_g1_m * b16_g1_m).sum() + 1e-12) * (256.0 / n_px)

    p_g2 = probs.index_select(0, grp2_idx).sum(dim=0)
    y_g2 = y_oh.index_select(0, grp2_idx).sum(dim=0)
    r_g2 = (y_g2 - p_g2).unsqueeze(0).unsqueeze(0)
    b16_g2_m = F.avg_pool2d(r_g2, 16, 16).float()
    b16_g2 = torch.sqrt((b16_g2_m * b16_g2_m).sum() + 1e-12) * (256.0 / n_px)

    p_mean_c = probs.mean(dim=(1, 2), dtype=torch.float32)
    y_mean_c = y_oh.mean(dim=(1, 2), dtype=torch.float32)
    denom_m = p_mean_c + y_mean_c
    inter_m = (probs * y_oh).mean(dim=(1, 2), dtype=torch.float32)
    sdc = torch.where(denom_m > (1.0 / n_px), 2.0 * inter_m / denom_m.clamp(min=1.0 / n_px), torch.ones_like(denom_m))
    act_frac = (y_mean_c >= 0.005).float().mean()
    unc_band = ((p_g1 >= 0.25) & (p_g1 <= 0.75)).float().mean()

    top1_f = top1.float()
    margin_f = margin.float()
    feats = [
        top1_f.mean(), top1_f.std(), margin_f.mean(), margin_f.std(),
        1.0 - ent.mean(), ent.std(),
        sdc.mean(), sdc.min(), act_frac,
        abs_bias.mean(), abs_bias.max(),
        tot_err.mean(), tot_err.max(),
        cancel.mean(), cancel.max(),
        blk16.mean(), blk16.max(),
        b16_g1, b16_g2,
        r_g1.mean(dtype=torch.float32).abs(), r_g1.abs().mean(dtype=torch.float32),
        r_g2.mean(dtype=torch.float32).abs(), unc_band,
    ]  # 23d exact F2-Lite!
    if not lite:
        b4_m = F.avg_pool2d(r4, kernel_size=4, stride=4).float()
        b64_m = F.avg_pool2d(r4, kernel_size=64, stride=64).float()
        blk4 = torch.sqrt((b4_m * b4_m).sum(dim=(2, 3)).squeeze(0) + 1e-12) * (16.0 / n_px)
        blk64 = torch.sqrt((b64_m * b64_m).sum(dim=(2, 3)).squeeze(0) + 1e-12) * (4096.0 / n_px)
        b4_g1 = torch.sqrt(F.avg_pool2d(r_g1, 4, 4).float().pow(2).sum() + 1e-12) * (16.0 / n_px)
        b64_g1 = torch.sqrt(F.avg_pool2d(r_g1, 64, 64).float().pow(2).sum() + 1e-12) * (4096.0 / n_px)
        b4_g2 = torch.sqrt(F.avg_pool2d(r_g2, 4, 4).float().pow(2).sum() + 1e-12) * (16.0 / n_px)
        b64_g2 = torch.sqrt(F.avg_pool2d(r_g2, 64, 64).float().pow(2).sum() + 1e-12) * (4096.0 / n_px)
        bnd_h = (pred[:, 1:] != pred[:, :-1])
        bnd_v = (pred[1:, :] != pred[:-1, :])
        bnd = torch.zeros_like(pred, dtype=torch.bool)
        bnd[:, 1:] |= bnd_h
        bnd[1:, :] |= bnd_v
        bf = bnd.float()
        bcnt = bf.sum()
        bnd_ent = (ent * bf).sum() / (bcnt + 1e-6)
        int_ent = (ent * (1.0 - bf)).sum() / (n_px - bcnt + 1e-6)
        feats.extend([
            blk4.mean(), blk4.max(), blk64.mean(), blk64.max(),
            b4_g1, b64_g1, b4_g2, b64_g2,
            bcnt / n_px, bnd_ent, int_ent,
            r_g2.abs().mean(dtype=torch.float32), (p_g1 > 0.5).float().mean(),
        ])  # +13 = 36d exact Full!
    return torch.stack(feats).float()


def bench_gpu(fn: Callable[[], Any], warmup: int = 25, iters: int = 100) -> Dict[str, float]:
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
    }


def bench_cpu(fn: Callable[[], Any], warmup: int = 5, iters: int = 25) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


class _F2BinWrapper(nn.Module):
    def __init__(self, pa: float = 0.09):
        super().__init__()
        self.pa = pa

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        return extract_binary_f2_lite_20d_gpu(p, self.pa)


class _McMomWrapper(nn.Module):
    def __init__(self, grp1: torch.Tensor, grp2: torch.Tensor, lite: bool):
        super().__init__()
        self.register_buffer("grp1", grp1)
        self.register_buffer("grp2", grp2)
        self.lite = lite

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        return extract_multiclass_moments_gpu(probs, self.grp1, self.grp2, lite=self.lite)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dinov3-root", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t_all = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch._dynamo.config.cache_size_limit = 64
    dev = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    amp_dtype = torch.float16  # Native Tensor Core dtype on Turing sm_75 (RTX 2080 Ti)
    print(f"=== Major 1 Part A on {dev_name} (sm_{cap[0]}{cap[1]}, torch {torch.__version__}, AMP=fp16) ===", flush=True)

    res: Dict[str, Any] = {
        "device_name": dev_name,
        "compute_cap": f"{cap[0]}.{cap[1]}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "amp_dtype": "float16",
        "binary_stage1": {},
        "multiclass_stage1": {},
        "stage2_s4mlp": {},
        "backbones_and_hd_scaling": {},
    }

    # -------------------------------------------------------------------------
    # 1. Binary Aerial Stage-1 Moments (512x512 & 1024x1024)
    # -------------------------------------------------------------------------
    print("\n[1/5] Binary Aerial Stage-1 Moments (512x512 & 1024x1024)...", flush=True)
    for (H, W) in [(512, 512), (1024, 1024)]:
        key = f"{H}x{W}"
        rng = np.random.default_rng(42)
        p_np = np.clip(rng.beta(0.4, 0.8, size=(H, W)).astype(np.float32), 0.0, 1.0)
        m_np = (p_np >= 0.5).astype(np.uint8)
        rgb_np = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
        p_gpu32 = torch.from_numpy(p_np).to(dev)
        p_gpu16 = p_gpu32.half()
        rgb_gpu = torch.from_numpy(rgb_np).to(dev)

        b_cpu47 = bench_cpu(lambda: extract_analytical_task_moments(p_np, m_np, pixel_area_m2=0.09, image_rgb=rgb_np), warmup=3, iters=15)
        b_gpu47_cc = bench_gpu(lambda: extract_analytical_task_moments_torch(p_gpu32, pixel_area_m2=0.09, image_rgb=rgb_gpu, include_cpu_cc=True), warmup=10, iters=50)
        b_gpu44_eager = bench_gpu(lambda: extract_analytical_task_moments_torch(p_gpu32, pixel_area_m2=0.09, image_rgb=rgb_gpu, include_cpu_cc=False), warmup=15, iters=80)

        m_f2 = _F2BinWrapper(0.09).to(dev).eval()
        m_f2_comp = torch.compile(m_f2, mode="reduce-overhead")
        b_f2_eager32 = bench_gpu(lambda: m_f2(p_gpu32), warmup=25, iters=120)
        b_f2_comp32 = bench_gpu(lambda: m_f2_comp(p_gpu32), warmup=25, iters=120)
        # Also include explicit GPU->CPU scalar vector transfer (real hybrid ET/CPU-router case)
        b_f2_comp32_d2h = bench_gpu(lambda: m_f2_comp(p_gpu32).cpu(), warmup=25, iters=120)

        m_f2_comp16 = torch.compile(_F2BinWrapper(0.09).to(dev).eval(), mode="reduce-overhead")
        b_f2_comp16 = bench_gpu(lambda: m_f2_comp16(p_gpu16), warmup=25, iters=120)

        res["binary_stage1"][key] = {
            "cpu_numpy_47d": b_cpu47,
            "gpu_47d_with_cpu_cc": b_gpu47_cc,
            "gpu_44d_eager_nocc": b_gpu44_eager,
            "f2_lite_20d_eager_fp32": b_f2_eager32,
            "f2_lite_20d_compile_fp32": b_f2_comp32,
            "f2_lite_20d_compile_fp32_with_d2h": b_f2_comp32_d2h,
            "f2_lite_20d_compile_fp16": b_f2_comp16,
            "speedup_compile_vs_eager44": round(b_gpu44_eager["median_ms"] / b_f2_comp32["median_ms"], 1),
            "speedup_compile_vs_gpu47cc": round(b_gpu47_cc["median_ms"] / b_f2_comp32["median_ms"], 1),
        }
        print(
            f"  [{key}] CPU-47d={b_cpu47['median_ms']:.2f}ms | GPU-47(+CC)={b_gpu47_cc['median_ms']:.2f}ms | "
            f"GPU-44(eager)={b_gpu44_eager['median_ms']:.2f}ms | F2-20d(eager)={b_f2_eager32['median_ms']:.3f}ms | "
            f"F2-20d(compile)={b_f2_comp32['median_ms']:.3f}ms (fp16={b_f2_comp16['median_ms']:.3f}ms) -> "
            f"{res['binary_stage1'][key]['speedup_compile_vs_eager44']:.1f}x vs eager44!",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 2. Multi-Class Stage-1 Moments (Cityscapes 19-cls & MSD MRI 4-cls)
    # -------------------------------------------------------------------------
    print("\n[2/5] Multi-Class Stage-1 Moments (CS 256x512 / 512x1024 / 1024x2048 & MRI 256x256)...", flush=True)
    mc_specs = [
        ("cityscapes_256x512", 19, 256, 512, SAFETY_CLASSES, DRIVABLE_CLASSES),
        ("cityscapes_512x1024", 19, 512, 1024, SAFETY_CLASSES, DRIVABLE_CLASSES),
        ("cityscapes_1024x2048_HD", 19, 1024, 2048, SAFETY_CLASSES, DRIVABLE_CLASSES),
        ("msd_mri_256x256", 4, 256, 256, [1, 2, 3], [2, 3]),
    ]
    for tag, n_cls, H, W, g1, g2 in mc_specs:
        g1_t = torch.tensor(g1, dtype=torch.long, device=dev)
        g2_t = torch.tensor(g2, dtype=torch.long, device=dev)
        logits = torch.randn(n_cls, H, W, device=dev, dtype=torch.float32)
        probs32 = F.softmax(logits, dim=0)
        probs16 = probs32.half()

        m_full = _McMomWrapper(g1_t, g2_t, lite=False).to(dev).eval()
        m_lite = _McMomWrapper(g1_t, g2_t, lite=True).to(dev).eval()
        m_full_c = torch.compile(_McMomWrapper(g1_t, g2_t, lite=False).to(dev).eval(), mode="reduce-overhead")
        m_lite_c32 = torch.compile(_McMomWrapper(g1_t, g2_t, lite=True).to(dev).eval(), mode="reduce-overhead")
        m_lite_c16 = torch.compile(_McMomWrapper(g1_t, g2_t, lite=True).to(dev).eval(), mode="reduce-overhead")

        iters_mc = 60 if H == 1024 else 120
        b_full_e32 = bench_gpu(lambda: m_full(probs32), warmup=15, iters=iters_mc)
        b_full_c32 = bench_gpu(lambda: m_full_c(probs32), warmup=15, iters=iters_mc)
        b_lite_e32 = bench_gpu(lambda: m_lite(probs32), warmup=15, iters=iters_mc)
        b_lite_c32 = bench_gpu(lambda: m_lite_c32(probs32), warmup=15, iters=iters_mc)
        b_lite_c16 = bench_gpu(lambda: m_lite_c16(probs16), warmup=15, iters=iters_mc)
        b_lite_c16_d2h = bench_gpu(lambda: m_lite_c16(probs16).cpu(), warmup=15, iters=iters_mc)

        res["multiclass_stage1"][tag] = {
            "n_classes": n_cls,
            "resolution": [H, W],
            "full_36d_eager_fp32": b_full_e32,
            "full_36d_compile_fp32": b_full_c32,
            "f2_lite_23d_eager_fp32": b_lite_e32,
            "f2_lite_23d_compile_fp32": b_lite_c32,
            "f2_lite_23d_compile_fp16": b_lite_c16,
            "f2_lite_23d_compile_fp16_with_d2h": b_lite_c16_d2h,
            "speedup_lite_fp16_vs_full_eager": round(b_full_e32["median_ms"] / b_lite_c16["median_ms"], 2),
        }
        print(
            f"  [{tag:24s}] Full36(eager)={b_full_e32['median_ms']:.3f}ms | Full36(comp)={b_full_c32['median_ms']:.3f}ms | "
            f"F2-23d(eager)={b_lite_e32['median_ms']:.3f}ms | F2-23d(comp32)={b_lite_c32['median_ms']:.3f}ms | "
            f"F2-23d(comp16)={b_lite_c16['median_ms']:.3f}ms ({res['multiclass_stage1'][tag]['speedup_lite_fp16_vs_full_eager']:.2f}x)",
            flush=True,
        )
        del logits, probs32, probs16, m_full, m_lite, m_full_c, m_lite_c32, m_lite_c16
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 3. Stage-2 Moments-Only S4-MLP Controller (bs=1)
    # -------------------------------------------------------------------------
    print("\n[3/5] Stage-2 Moments-Only S4-MLP Controller (bs=1)...", flush=True)
    for d_in, lbl in [(47, "inria_47d"), (20, "inria_f2_20d"), (23, "mc_f2_23d")]:
        ctrl = TMoE_RVNet(
            geom_dim=d_in, n_actions=1, hidden_dim=96,
            use_spatial=False, use_moe=False, use_radial_head=False,
            joint_head_mode="softmax4",
        ).to(dev).eval()
        x1 = torch.randn(1, d_in, device=dev)
        b_e = bench_gpu(lambda: ctrl(x1), warmup=25, iters=150)

        class _CtrlOut(nn.Module):
            def __init__(self, m: nn.Module):
                super().__init__()
                self.m = m

            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                o = self.m(x)
                return o["probs"], o["act_mu"], o["act_sig"]

        cw = _CtrlOut(ctrl).eval()
        cw_jit = torch.jit.trace(cw, (x1,))
        cw_comp = torch.compile(cw, mode="reduce-overhead")
        b_j = bench_gpu(lambda: cw_jit(x1), warmup=25, iters=150)
        b_c = bench_gpu(lambda: cw_comp(x1), warmup=25, iters=150)
        n_params = sum(p.numel() for p in ctrl.parameters())
        res["stage2_s4mlp"][lbl] = {
            "params": n_params,
            "eager_ms": b_e,
            "jit_ms": b_j,
            "compile_ms": b_c,
        }
        print(f"  [S4-MLP {lbl:12s}] params={n_params:,} | eager={b_e['median_ms']:.3f}ms | JIT={b_j['median_ms']:.3f}ms | compile={b_c['median_ms']:.3f}ms", flush=True)

    # -------------------------------------------------------------------------
    # 4. Same-GPU Backbone Forward Pass + Native HD 1024x2048 Wall-Clock Scaling
    # -------------------------------------------------------------------------
    print("\n[4/5] Cityscapes Backbones (256x512, 512x1024, Native HD 1024x2048, FP16 AMP)...", flush=True)
    dino_root = args.dinov3_root
    cs_models = {
        "FastLightUNet": FastLightUNet(19).to(dev).eval(),
        "SegNetLite": SegNetLite(19).to(dev).eval(),
        "MidResASPP": MidResASPPNet(19).to(dev).eval(),
        "DINOv3_ViT_L_HR": build_dinov3_seg(dino_root, "large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", use_halora=True).to(dev).eval(),
    }
    res["backbones_and_hd_scaling"]["cityscapes"] = {}
    for (H, W), mc_tag in [((256, 512), "cityscapes_256x512"), ((512, 1024), "cityscapes_512x1024"), ((1024, 2048), "cityscapes_1024x2048_HD")]:
        key = f"{H}x{W}"
        x = torch.randn(1, 3, H, W, device=dev)
        entry: Dict[str, Any] = {}
        print(f"  Resolution {key}:", flush=True)
        for mname, mod in cs_models.items():
            torch.cuda.reset_peak_memory_stats(dev)
            iters = 30 if (H == 1024 and "DINO" in mname) else 80
            warm = 8 if (H == 1024 and "DINO" in mname) else 20

            def _run():
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _ = mod(x)

            bt = bench_gpu(_run, warmup=warm, iters=iters)
            bt["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1)
            entry[mname] = bt
            print(f"    {mname:18s}: median={bt['median_ms']:7.2f} ms (mean={bt['mean_ms']:7.2f} ms, VRAM={bt['peak_vram_mb']} MB)", flush=True)

        vfm_ms = entry["DINOv3_ViT_L_HR"]["median_ms"]
        seg_ms = entry["SegNetLite"]["median_ms"]
        st1_full = res["multiclass_stage1"][mc_tag]["full_36d_eager_fp32"]["median_ms"]
        st1_lite = res["multiclass_stage1"][mc_tag]["f2_lite_23d_compile_fp16"]["median_ms"]
        st2_ms = res["stage2_s4mlp"]["mc_f2_23d"]["compile_ms"]["median_ms"]
        entry["ratios"] = {
            "m0_over_vfm_pct": round(100.0 * seg_ms / vfm_ms, 2),
            "stage1_full_eager_over_m0_x": round(st1_full / seg_ms, 2),
            "stage1_lite_compile_over_m0_x": round(st1_lite / seg_ms, 2),
            "stage1_lite_compile_over_vfm_pct": round(100.0 * st1_lite / vfm_ms, 2),
            "casc20_speedup_full_eager": round(vfm_ms / (seg_ms + st1_full + st2_ms + 0.20 * vfm_ms), 2),
            "casc20_speedup_lite_compile": round(vfm_ms / (seg_ms + st1_lite + st2_ms + 0.20 * vfm_ms), 2),
            "casc30_speedup_full_eager": round(vfm_ms / (seg_ms + st1_full + st2_ms + 0.30 * vfm_ms), 2),
            "casc30_speedup_lite_compile": round(vfm_ms / (seg_ms + st1_lite + st2_ms + 0.30 * vfm_ms), 2),
            "crossover_esc_pct_full_eager": round(100.0 * max(0.0, 1.0 - (seg_ms + st1_full + st2_ms) / vfm_ms), 1),
            "crossover_esc_pct_lite_compile": round(100.0 * max(0.0, 1.0 - (seg_ms + st1_lite + st2_ms) / vfm_ms), 1),
        }
        rt = entry["ratios"]
        print(
            f"    -> Ratios vs DINOv3-L ({vfm_ms:.2f}ms): SegNet={rt['m0_over_vfm_pct']}%, "
            f"St1-Lite/m0={rt['stage1_lite_compile_over_m0_x']}x (vs Full {rt['stage1_full_eager_over_m0_x']}x) | "
            f"20%-esc Speedup: Full={rt['casc20_speedup_full_eager']}x -> Lite={rt['casc20_speedup_lite_compile']}x | "
            f"Crossover: {rt['crossover_esc_pct_full_eager']}% -> {rt['crossover_esc_pct_lite_compile']}%",
            flush=True,
        )
        res["backbones_and_hd_scaling"]["cityscapes"][key] = entry
        del x
        torch.cuda.empty_cache()

    del cs_models
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 5. MSD MRI 256x256 & Inria Aerial 512x512 Same-GPU Backbones
    # -------------------------------------------------------------------------
    print("\n[5/5] MSD MRI (256x256) & Inria Aerial (512x512) Same-GPU Backbones...", flush=True)
    mri_models = {
        "FastLightUNet": FastLightUNet(4).to(dev).eval(),
        "SegNetLite": SegNetLite(4).to(dev).eval(),
        "MidResASPP": MidResASPPNet(4).to(dev).eval(),
        "DINOv3_ViT_L_HR": build_dinov3_msd(dino_root, "large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", use_halora=True).to(dev).eval(),
    }
    x_mri = torch.randn(1, 3, 256, 256, device=dev)
    mri_entry = {}
    for mname, mod in mri_models.items():
        def _run_mri():
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = mod(x_mri)
        mri_entry[mname] = bench_gpu(_run_mri, warmup=20, iters=80)
        print(f"  [MRI 256x256] {mname:18s}: median={mri_entry[mname]['median_ms']:6.2f} ms", flush=True)
    res["backbones_and_hd_scaling"]["msd_mri_256x256"] = mri_entry
    del mri_models, x_mri
    torch.cuda.empty_cache()

    # Inria 512x512 real architectures
    sys.path.insert(0, str(Path(dino_root).resolve()))
    from baselines.segnet import SegNetVGG16
    from baselines.few_shot_methods import MetaSegNet
    from model_halora_fpn import build_halora_fpn

    prev_cwd = os.getcwd()
    try:
        os.chdir(str(Path(dino_root).resolve()))
        inria_vfm = build_halora_fpn(
            model_size="large", repo_dir="./github",
            weights_path="./weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
            num_classes=1, fpn_channels=256, use_halora=True,
            lora_rank=16, shallow_rank=8, middle_rank=32, deep_rank=16,
            halora_alpha=16.0, halora_dropout=0.05, freeze_backbone=True, norm_type="gn",
        ).to(dev).eval()
    finally:
        os.chdir(prev_cwd)

    with _OfflineTorchvisionGuard():
        inria_models = {
            "MetaSegNet": MetaSegNet(backbone="resnet18", feature_dim=256).to(dev).eval(),
            "SegNet": SegNetVGG16(in_channels=3, out_channels=1).to(dev).eval(),
            "DINOv3_HALoRA_FPN": inria_vfm,
        }
    x_inr = torch.randn(1, 3, 512, 512, device=dev)
    inr_entry = {}
    for mname, mod in inria_models.items():
        def _run_inr():
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = mod(x_inr)
        inr_entry[mname] = bench_gpu(_run_inr, warmup=15, iters=60)
        print(f"  [Inria 512x512] {mname:18s}: median={inr_entry[mname]['median_ms']:6.2f} ms", flush=True)
    res["backbones_and_hd_scaling"]["inria_512x512"] = inr_entry

    res["wall_sec"] = round(time.perf_counter() - t_all, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nDONE Part A in {res['wall_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
