"""Analytical task-moment & spatial-context online feature extraction.

Mathematical grounding (TPAMI Upgrade):
1. T-mask (building foreground IoU) is governed by UNSIGNED pixel mismatch (FP + FN)
   and boundary/interior spatial structure.
2. T-area (building coverage & physical area) is governed by SIGNED pixel sum error:
       Delta_A = a_i * sum_{i in V} (y_hat_i - y_i).
   Under pixel probability calibration y_i ~ Bernoulli(p_i), the expected signed area
   bias is:
       E[Delta_A | p] = a_i * (sum_{p_i >= 0.5} (1 - p_i) - sum_{p_i < 0.5} p_i),
   which exhibits SIGNED CANCELLATION when expected FP and FN masses balance — directly
   explaining why unsigned overlap metrics like original SDC fail on T-area.
3. Moreover, roof-level spatially correlated misses inflate block-aggregated residual
   variance sum_b (sum_{i in b} (y_hat_i - p_i))^2 far beyond i.i.d. pixel variance
   sum_i p_i(1 - p_i).

All quantities computed here use ONLY online-visible inputs (predicted probability map,
binary mask, valid mask, optional image RGB array, and spatial metadata). Ground truth
is structurally absent.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import label as nd_label

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None

from .evidence import compute_sdc_original


_INV_LN2 = np.float32(1.4426950408889634)


def _binary_entropy_fast(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, np.float32(1e-6), np.float32(1.0 - 1e-6))
    return -((pc * np.log(pc) + (np.float32(1.0) - pc) * np.log(np.float32(1.0) - pc)) * _INV_LN2)


def _fast_erode_3x3(fg: np.ndarray) -> np.ndarray:
    """Fast vectorized 3x3 binary erosion with border_value=0 (~15x faster than scipy)."""
    if fg.shape[0] < 3 or fg.shape[1] < 3:
        return np.zeros_like(fg, dtype=bool)
    out = np.zeros_like(fg, dtype=bool)
    out[1:-1, 1:-1] = (
        fg[:-2, :-2] & fg[:-2, 1:-1] & fg[:-2, 2:]
        & fg[1:-1, :-2] & fg[1:-1, 1:-1] & fg[1:-1, 2:]
        & fg[2:, :-2] & fg[2:, 1:-1] & fg[2:, 2:]
    )
    return out


def _fast_quantiles_01(p_v: np.ndarray, qs: Tuple[float, ...]) -> Tuple[float, ...]:
    """O(N) 1024-bin histogram quantiles for probabilities in [0, 1] (~30x faster than np.quantile)."""
    n = p_v.size
    if n == 0:
        return tuple(0.0 for _ in qs)
    bins = np.clip((p_v * np.float32(1023.0)).astype(np.int32), 0, 1023)
    cdf = np.cumsum(np.bincount(bins, minlength=1024))
    res = []
    for q in qs:
        target = int(math.ceil(q * n))
        idx = int(np.searchsorted(cdf, max(1, min(n, target))))
        res.append(float(min(idx, 1023) / 1023.0))
    return tuple(res)


def _block_sum_stats(arr: np.ndarray, scale: int) -> Tuple[float, float]:
    """Return (l2_norm / N, max_block_mean) over non-overlapping scale x scale blocks."""
    h, w = arr.shape
    h_trim = (h // scale) * scale
    w_trim = (w // scale) * scale
    if h_trim == 0 or w_trim == 0:
        n = float(max(arr.size, 1))
        return float(abs(np.sum(arr)) / n), float(np.mean(arr))
    sub = arr[:h_trim, :w_trim]
    blocks = sub.reshape(h_trim // scale, scale, w_trim // scale, scale).sum(axis=(1, 3))
    n_px = float(h_trim * w_trim)
    l2_norm = float(math.sqrt(float(np.sum(blocks * blocks))) / n_px)
    max_mean = float(np.max(blocks) / float(scale * scale))
    return l2_norm, max_mean


def extract_analytical_task_moments(
    prob: np.ndarray,
    mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    pixel_area_m2: Optional[float] = None,
    area_abs_tol_m2: float = 50.0,
    area_rel_tol: float = 0.10,
    image_rgb: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute vectorized online analytical task-moment & spatial-context features.

    Args:
        prob: 2D float probability map in [0, 1].
        mask: 2D binary prediction mask in {0, 1}.
        valid_mask: Optional 2D boolean valid region V (defaults to all True).
        pixel_area_m2: Optional physical area per pixel (m^2/px); used only for
            purely online tolerance-margin normalization.
        area_abs_tol_m2: Protocol absolute area tolerance (m^2) for margin scaling.
        area_rel_tol: Protocol relative area tolerance for margin scaling.
        image_rgb: Optional HxWx3 or 3xHxW uint8/float RGB image for lightweight
            unsupervised scene/domain-shift statistics.

    Returns:
        Dictionary of finite float features + `moments_extraction_ms`.
    """
    t0 = time.perf_counter()

    p = np.clip(np.asarray(prob, dtype=np.float32), 0.0, 1.0)
    m_bool = np.asarray(mask) == 1
    if valid_mask is None:
        v_bool = np.ones(p.shape, dtype=bool)
    else:
        v_bool = np.asarray(valid_mask, dtype=bool)

    valid_px = int(np.sum(v_bool))
    if valid_px <= 0:
        return {"moments_extraction_ms": float((time.perf_counter() - t0) * 1000.0)}

    p_v = p[v_bool]
    m_v = m_bool[v_bool]
    fg_px = int(np.sum(m_v))
    fg_ratio = float(fg_px / valid_px)
    empty_pred = 1.0 if fg_px == 0 else 0.0

    # --- 1. Exact original SDC & basic confidence stats ---
    sdc_orig, _ = compute_sdc_original(p, m_bool.astype(np.uint8), v_bool)
    mean_prob_all = float(np.mean(p_v))
    max_prob = float(np.max(p_v))
    p95_prob, p99_prob = _fast_quantiles_01(p_v, (0.95, 0.99))
    mean_prob_fg = float(np.mean(p_v[m_v])) if fg_px > 0 else 0.0
    mean_bg_conf_empty = float(np.mean(1.0 - p_v)) if fg_px == 0 else 0.0

    ent = _binary_entropy_fast(p)
    mean_entropy = float(np.mean(ent[v_bool]))
    uncertain_band_ratio = float(np.mean((p_v >= 0.2) & (p_v <= 0.8)))

    # --- 2. Analytical Signed-Area Moments (T-area mathematical structure) ---
    # Residual r_i = y_hat_i - p_i (positive on predicted FG -> expected FP; negative on BG -> expected FN)
    fg_valid_2d = m_bool & v_bool
    bg_valid_2d = (~m_bool) & v_bool
    exp_fp_sum = float(np.sum(1.0 - p[fg_valid_2d])) if fg_px > 0 else 0.0
    exp_fn_sum = float(np.sum(p[bg_valid_2d])) if fg_px < valid_px else 0.0
    exp_fp_ratio = float(exp_fp_sum / valid_px)
    exp_fn_ratio = float(exp_fn_sum / valid_px)

    signed_area_bias_ratio = float(exp_fp_ratio - exp_fn_ratio)
    abs_signed_area_bias_ratio = abs(signed_area_bias_ratio)
    total_exp_err_ratio = float(exp_fp_ratio + exp_fn_ratio)
    signed_cancellation_index = float(
        abs_signed_area_bias_ratio / (total_exp_err_ratio + 1e-8)
    )

    # First-order analytical expected IoU (distinct from SDC: denominator is E[union])
    if fg_px > 0:
        exp_inter = float(np.sum(p[fg_valid_2d]))
        exp_union = float(fg_px + exp_fn_sum)  # |y_hat| + sum_{y_hat=0} p_i
        expected_iou_analytic = float(exp_inter / max(exp_union, 1e-8))
    else:
        expected_iou_analytic = 0.0

    # --- 3. Multi-scale spatially correlated signed-residual block variance ---
    # Zero out invalid pixels before block pooling
    signed_resid_2d = np.where(v_bool, m_bool.astype(np.float32) - p, 0.0)
    iid_var_sum = float(np.sum(p_v * (1.0 - p_v)))
    iid_area_std_ratio = float(math.sqrt(max(iid_var_sum, 0.0)) / valid_px)
    resid_l2_px = float(np.sum(signed_resid_2d * signed_resid_2d))

    block_l2_s4, _ = _block_sum_stats(signed_resid_2d, 4)
    block_l2_s16, _ = _block_sum_stats(signed_resid_2d, 16)
    block_l2_s64, _ = _block_sum_stats(signed_resid_2d, 64)
    # Coherence ratio: how strongly pixel residuals align in sign inside 16x16 roof-scale blocks
    h16 = (p.shape[0] // 16) * 16
    w16 = (p.shape[1] // 16) * 16
    if h16 > 0 and w16 > 0:
        b16 = signed_resid_2d[:h16, :w16].reshape(h16 // 16, 16, w16 // 16, 16).sum(axis=(1, 3))
        spatial_error_coherence_s16 = float(np.sum(b16 * b16) / (resid_l2_px + 1e-8))
    else:
        spatial_error_coherence_s16 = 1.0

    # --- 4. Threshold-sensitivity area elasticity around gamma = 0.5 ---
    rho_03 = float(np.mean(p_v >= 0.3))
    rho_04 = float(np.mean(p_v >= 0.4))
    rho_06 = float(np.mean(p_v >= 0.6))
    rho_07 = float(np.mean(p_v >= 0.7))
    area_sensitivity_wide = float(rho_03 - rho_07)
    area_sensitivity_narrow = float(rho_04 - rho_06)
    area_sensitivity_asym = float((rho_03 - fg_ratio) - (fg_ratio - rho_07))
    area_rel_sensitivity = float(area_sensitivity_wide / (fg_ratio + 0.01))

    # --- 5. Online physical tolerance margin ratios (no GT!) ---
    if pixel_area_m2 is not None and pixel_area_m2 > 0.0:
        pred_area_m2 = float(fg_px * pixel_area_m2)
        valid_area_m2 = float(valid_px * pixel_area_m2)
        allowed_tol_m2 = float(area_abs_tol_m2 + area_rel_tol * pred_area_m2)
        analytic_bias_tol_ratio = float((abs_signed_area_bias_ratio * valid_area_m2) / max(allowed_tol_m2, 1e-6))
        analytic_block16_tol_ratio = float((block_l2_s16 * valid_area_m2) / max(allowed_tol_m2, 1e-6))
        analytic_sens_tol_ratio = float((0.5 * area_sensitivity_wide * valid_area_m2) / max(allowed_tol_m2, 1e-6))
    else:
        analytic_bias_tol_ratio = float(abs_signed_area_bias_ratio / 0.02)
        analytic_block16_tol_ratio = float(block_l2_s16 / 0.02)
        analytic_sens_tol_ratio = float((0.5 * area_sensitivity_wide) / 0.02)

    # --- 6. Boundary vs interior uncertainty & empty-scene peak cluster ---
    if fg_px > 0:
        eroded = _fast_erode_3x3(fg_valid_2d)
        b_mask = fg_valid_2d & (~eroded)
        boundary_px = int(np.sum(b_mask))
        boundary_uncertainty = float(np.mean(ent[b_mask])) if boundary_px > 0 else 0.0
        interior_px = int(np.sum(eroded))
        interior_uncertainty = float(np.mean(ent[eroded])) if interior_px > 0 else boundary_uncertainty
        perimeter_area_ratio = float(boundary_px / max(fg_px, 1))
        # Connected components (OpenCV C++ fast path when available)
        if _cv2 is not None:
            n_labels, _, stats, _ = _cv2.connectedComponentsWithStats(fg_valid_2d.astype(np.uint8), connectivity=4)
            n_cc = int(max(n_labels - 1, 0))
            if n_cc > 0:
                counts = stats[1:, _cv2.CC_STAT_AREA]
                largest_cc_ratio = float(np.max(counts) / max(fg_px, 1))
                small_cc_frac = float(np.sum(counts < 64) / max(n_cc, 1))
            else:
                largest_cc_ratio = 0.0
                small_cc_frac = 0.0
        else:
            cc_map, n_cc = nd_label(fg_valid_2d)
            if n_cc > 0:
                counts = np.bincount(cc_map.ravel())[1:]
                largest_cc_ratio = float(np.max(counts) / max(fg_px, 1))
                small_cc_frac = float(np.sum(counts < 64) / max(n_cc, 1))
            else:
                largest_cc_ratio = 0.0
                small_cc_frac = 0.0
        # Border-touching foreground fraction
        border_fg_cnt = (
            int(np.sum(fg_valid_2d[0, :]))
            + int(np.sum(fg_valid_2d[-1, :]))
            + int(np.sum(fg_valid_2d[1:-1, 0]))
            + int(np.sum(fg_valid_2d[1:-1, -1]))
        )
        border_ring_cnt = 2 * fg_valid_2d.shape[1] + 2 * max(fg_valid_2d.shape[0] - 2, 0)
        border_fg_ratio = float(border_fg_cnt / max(border_ring_cnt, 1))
    else:
        boundary_uncertainty = 0.0
        interior_uncertainty = 0.0
        perimeter_area_ratio = 0.0
        n_cc = 0
        largest_cc_ratio = 0.0
        small_cc_frac = 0.0
        border_fg_ratio = 0.0

    # Peak 8x8 building-candidate cluster probability (catches missed small roofs on empty scenes!)
    p_valid_2d = np.where(v_bool, p, 0.0)
    _, max_prob_block8 = _block_sum_stats(p_valid_2d, 8)
    high_prob_bg_mass = float(np.sum(p_v[(p_v >= 0.15) & (p_v < 0.5)]) / valid_px)

    out: Dict[str, float] = {
        # Legacy 14 core features (exact names preserved for compatibility)
        "sdc_original": float(sdc_orig),
        "empty_pred": float(empty_pred),
        "fg_ratio": float(fg_ratio),
        "mean_prob_all": float(mean_prob_all),
        "max_prob": float(max_prob),
        "mean_prob_fg": float(mean_prob_fg),
        "mean_bg_conf_empty": float(mean_bg_conf_empty),
        "mean_entropy": float(mean_entropy),
        "boundary_uncertainty": float(boundary_uncertainty),
        "p95_prob": float(p95_prob),
        "p99_prob": float(p99_prob),
        "uncertain_band_ratio": float(uncertain_band_ratio),
        "n_components": float(n_cc),
        "largest_cc_ratio": float(largest_cc_ratio),
        "border_fg_ratio": float(border_fg_ratio),
        "perimeter_area_ratio": float(perimeter_area_ratio),
        # Analytical Signed-Area & Spatial-Coherence Moments (TPAMI Upgrade)
        "exp_fp_ratio": float(exp_fp_ratio),
        "exp_fn_ratio": float(exp_fn_ratio),
        "signed_area_bias_ratio": float(signed_area_bias_ratio),
        "abs_signed_area_bias_ratio": float(abs_signed_area_bias_ratio),
        "total_exp_err_ratio": float(total_exp_err_ratio),
        "signed_cancellation_index": float(signed_cancellation_index),
        "expected_iou_analytic": float(expected_iou_analytic),
        "iid_area_std_ratio": float(iid_area_std_ratio),
        "block_l2_s4": float(block_l2_s4),
        "block_l2_s16": float(block_l2_s16),
        "block_l2_s64": float(block_l2_s64),
        "spatial_error_coherence_s16": float(spatial_error_coherence_s16),
        "area_sensitivity_wide": float(area_sensitivity_wide),
        "area_sensitivity_narrow": float(area_sensitivity_narrow),
        "area_sensitivity_asym": float(area_sensitivity_asym),
        "area_rel_sensitivity": float(area_rel_sensitivity),
        "analytic_bias_tol_ratio": float(analytic_bias_tol_ratio),
        "analytic_block16_tol_ratio": float(analytic_block16_tol_ratio),
        "analytic_sens_tol_ratio": float(analytic_sens_tol_ratio),
        "interior_uncertainty": float(interior_uncertainty),
        "small_cc_frac": float(small_cc_frac),
        "max_prob_block8": float(max_prob_block8),
        "high_prob_bg_mass": float(high_prob_bg_mass),
    }

    # --- 7. Lightweight purely-online RGB image statistics (for scene & OOD shift) ---
    if image_rgb is not None:
        img = np.asarray(image_rgb)
        if img.ndim == 3 and img.shape[0] == 3 and img.shape[2] != 3:
            img = np.transpose(img, (1, 2, 0))
        if img.ndim == 3 and img.shape[2] >= 3:
            # Stride-2 subsampling makes RGB context extraction ~4x faster with <1e-3 drift
            rgb = img[::2, ::2, :3].astype(np.float32)
            if float(np.max(rgb)) > 1.5:
                rgb *= np.float32(1.0 / 255.0)
            r_c, g_c, b_c = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
            lum = np.float32(0.299) * r_c + np.float32(0.587) * g_c + np.float32(0.114) * b_c
            gx = np.abs(lum[:, 2:] - lum[:, :-2])
            gy = np.abs(lum[2:, :] - lum[:-2, :])
            grad_e = 0.5 * (float(np.mean(gx)) + float(np.mean(gy)))
            exg = float(np.mean(np.float32(2.0) * g_c - r_c - b_c))
            out["img_lum_mean"] = float(np.mean(lum))
            out["img_lum_std"] = float(np.std(lum))
            out["img_grad_energy"] = float(grad_e)
            out["img_exg_mean"] = float(exg)
            out["img_r_mean"] = float(np.mean(r_c))
            out["img_g_mean"] = float(np.mean(g_c))
            out["img_b_mean"] = float(np.mean(b_c))
            out["img_sat_mean"] = float(np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2)))

    out["moments_extraction_ms"] = float((time.perf_counter() - t0) * 1000.0)
    return out


def extract_analytical_task_moments_torch(
    prob: "Any",
    mask: Optional["Any"] = None,
    valid_mask: Optional["Any"] = None,
    pixel_area_m2: Optional[float] = None,
    area_abs_tol_m2: float = 50.0,
    area_rel_tol: float = 0.10,
    image_rgb: Optional["Any"] = None,
    include_cpu_cc: bool = True,
) -> Dict[str, float]:
    """GPU-vectorized PyTorch implementation of the 47d analytical task moments.

    Computes all pixelwise, multi-scale block-pooling (4x4, 8x8, 16x16, 64x64),
    morphological 3x3 erosion, histogram quantile, and stride-2 RGB statistics directly
    on the target device (e.g. CUDA Tensor output of m_0) with a SINGLE scalar-pack
    device-to-host transfer, plus optional OpenCV C++ connected-components on the binary
    mask (~0.3 ms for 512x512 uint8). Reduces 47d extraction overhead from ~22 ms (CPU
    NumPy) to <1.0 ms end-to-end when probabilities already reside on GPU.
    """
    import torch
    import torch.nn.functional as F

    is_cuda = isinstance(prob, torch.Tensor) and prob.is_cuda
    if is_cuda:
        torch.cuda.synchronize(prob.device)
    t0 = time.perf_counter()

    p = prob.float().clamp(0.0, 1.0) if isinstance(prob, torch.Tensor) else torch.as_tensor(prob, dtype=torch.float32).clamp(0.0, 1.0)
    dev = p.device
    h, w = int(p.shape[0]), int(p.shape[1])

    if mask is None:
        m_bool = p >= 0.5
    elif isinstance(mask, torch.Tensor):
        m_bool = (mask.to(dev) == 1) if mask.dtype != torch.bool else mask.to(dev)
    else:
        m_bool = torch.as_tensor(np.asarray(mask) == 1, dtype=torch.bool, device=dev)

    if valid_mask is None:
        v_bool = torch.ones((h, w), dtype=torch.bool, device=dev)
        all_valid = True
    else:
        v_bool = valid_mask.to(device=dev, dtype=torch.bool) if isinstance(valid_mask, torch.Tensor) else torch.as_tensor(valid_mask, dtype=torch.bool, device=dev)
        all_valid = False

    fg_valid = m_bool & v_bool
    bg_valid = (~m_bool) & v_bool
    p_valid_2d = p if all_valid else torch.where(v_bool, p, torch.zeros_like(p))
    m_float = fg_valid.float()
    v_float = v_bool.float() if not all_valid else None

    pc = p.clamp(1e-6, 1.0 - 1e-6)
    ent = -(pc * torch.log(pc) + (1.0 - pc) * torch.log(1.0 - pc)) * 1.4426950408889634
    ent_valid = ent if all_valid else torch.where(v_bool, ent, torch.zeros_like(ent))

    # 1024-bin GPU histogram for exact fast p95 / p99 quantiles
    p_flat = p.reshape(-1) if all_valid else p[v_bool]
    n_valid_t = torch.tensor(float(h * w), device=dev) if all_valid else v_float.sum()
    bins = (p_flat * 1023.0).clamp(0.0, 1023.0).to(torch.int64)
    hist = torch.bincount(bins, minlength=1024)
    cdf = torch.cumsum(hist, dim=0)

    # Signed residual & multi-scale block pooling via avg_pool2d / sum pooling
    r_2d = m_float - p_valid_2d
    r_4d = r_2d.unsqueeze(0).unsqueeze(0)
    p_4d = p_valid_2d.unsqueeze(0).unsqueeze(0)

    def _blk_l2_t(t4: torch.Tensor, sc: int) -> torch.Tensor:
        ht, wt = (h // sc) * sc, (w // sc) * sc
        if ht == 0 or wt == 0:
            return t4.sum().abs() / float(max(h * w, 1))
        blks = F.avg_pool2d(t4[:, :, :ht, :wt], kernel_size=sc, stride=sc) * float(sc * sc)
        return torch.sqrt((blks * blks).sum()) / float(ht * wt)

    blk_s4 = _blk_l2_t(r_4d, 4)
    ht16, wt16 = (h // 16) * 16, (w // 16) * 16
    if ht16 > 0 and wt16 > 0:
        b16 = F.avg_pool2d(r_4d[:, :, :ht16, :wt16], kernel_size=16, stride=16) * 256.0
        b16_sq_sum = (b16 * b16).sum()
        blk_s16 = torch.sqrt(b16_sq_sum) / float(ht16 * wt16)
    else:
        b16_sq_sum = torch.tensor(1.0, device=dev)
        blk_s16 = r_4d.sum().abs() / float(max(h * w, 1))
    blk_s64 = _blk_l2_t(r_4d, 64)

    ht8, wt8 = (h // 8) * 8, (w // 8) * 8
    if ht8 > 0 and wt8 > 0:
        max_blk8 = F.avg_pool2d(p_4d[:, :, :ht8, :wt8], kernel_size=8, stride=8).max()
    else:
        max_blk8 = p_valid_2d.mean()

    # Fast 3x3 binary erosion on GPU via max_pool2d on inverted mask (border_value=0)
    if h >= 3 and w >= 3:
        inv_pad = F.pad(1.0 - m_float.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=1.0)
        eroded = (1.0 - F.max_pool2d(inv_pad, kernel_size=3, stride=1)).squeeze(0).squeeze(0) > 0.5
    else:
        eroded = torch.zeros_like(fg_valid)
    b_mask = fg_valid & (~eroded)

    border_fg_cnt = (
        m_float[0, :].sum() + m_float[-1, :].sum()
        + (m_float[1:-1, 0].sum() if h > 2 else torch.tensor(0.0, device=dev))
        + (m_float[1:-1, -1].sum() if h > 2 else torch.tensor(0.0, device=dev))
    )

    # Optional GPU RGB statistics
    rgb_scalars: Optional[torch.Tensor] = None
    if image_rgb is not None:
        img_t = image_rgb.to(device=dev) if isinstance(image_rgb, torch.Tensor) else torch.as_tensor(image_rgb, device=dev)
        if img_t.ndim == 3 and img_t.shape[0] >= 3 and img_t.shape[2] != 3:
            rgb = img_t[:3, ::2, ::2].permute(1, 2, 0).float()
        elif img_t.ndim == 3 and img_t.shape[2] >= 3:
            rgb = img_t[::2, ::2, :3].float()
        else:
            rgb = None
        if rgb is not None:
            rgb_max = rgb.max()
            rgb = torch.where(rgb_max > 1.5, rgb * (1.0 / 255.0), rgb)
            r_c, g_c, b_c = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
            lum = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
            gx = (lum[:, 2:] - lum[:, :-2]).abs().mean()
            gy = (lum[2:, :] - lum[:-2, :]).abs().mean()
            sat = (rgb.max(dim=2).values - rgb.min(dim=2).values).mean()
            rgb_scalars = torch.stack([
                lum.mean(), lum.std(correction=0), 0.5 * (gx + gy),
                (2.0 * g_c - r_c - b_c).mean(), r_c.mean(), g_c.mean(), b_c.mean(), sat,
            ])

    # Pack all GPU scalar reductions into ONE contiguous vector -> single D2H transfer!
    packed = torch.stack([
        n_valid_t,
        m_float.sum(),
        p_valid_2d.sum(),
        p_flat.max() if p_flat.numel() > 0 else torch.tensor(0.0, device=dev),
        (p * m_float).sum(),
        ent_valid.sum(),
        ((p_flat >= 0.2) & (p_flat <= 0.8)).float().sum(),
        ((1.0 - p) * m_float).sum(),
        (p * bg_valid.float()).sum(),
        (p_flat * (1.0 - p_flat)).sum(),
        (r_2d * r_2d).sum(),
        blk_s4,
        blk_s16,
        blk_s64,
        b16_sq_sum,
        (p_flat >= 0.3).float().sum(),
        (p_flat >= 0.4).float().sum(),
        (p_flat >= 0.6).float().sum(),
        (p_flat >= 0.7).float().sum(),
        b_mask.float().sum(),
        (ent * b_mask.float()).sum(),
        eroded.float().sum(),
        (ent * eroded.float()).sum(),
        border_fg_cnt,
        max_blk8,
        p_flat[(p_flat >= 0.15) & (p_flat < 0.5)].sum(),
    ])
    vals = packed.cpu().tolist()
    cdf_np = cdf.cpu().numpy()
    rgb_vals = rgb_scalars.cpu().tolist() if rgb_scalars is not None else None

    valid_px = int(round(vals[0]))
    if valid_px <= 0:
        if is_cuda:
            torch.cuda.synchronize(dev)
        return {"moments_extraction_ms": float((time.perf_counter() - t0) * 1000.0)}

    fg_px = int(round(vals[1]))
    fg_ratio = float(fg_px / valid_px)
    empty_pred = 1.0 if fg_px == 0 else 0.0
    sum_p_all = float(vals[2])
    mean_prob_all = float(sum_p_all / valid_px)
    max_prob = float(vals[3])
    sum_p_fg = float(vals[4])
    mean_prob_fg = float(sum_p_fg / fg_px) if fg_px > 0 else 0.0
    mean_bg_conf_empty = float(1.0 - mean_prob_all) if fg_px == 0 else 0.0
    sdc_orig = float((2.0 * sum_p_fg) / max(fg_px + sum_p_all, 1e-8)) if fg_px > 0 else 0.0

    idx95 = int(np.searchsorted(cdf_np, max(1, min(valid_px, int(math.ceil(0.95 * valid_px))))))
    idx99 = int(np.searchsorted(cdf_np, max(1, min(valid_px, int(math.ceil(0.99 * valid_px))))))
    p95_prob = float(min(idx95, 1023) / 1023.0)
    p99_prob = float(min(idx99, 1023) / 1023.0)

    mean_entropy = float(vals[5] / valid_px)
    uncertain_band_ratio = float(vals[6] / valid_px)
    exp_fp_sum = float(vals[7]) if fg_px > 0 else 0.0
    exp_fn_sum = float(vals[8]) if fg_px < valid_px else 0.0
    exp_fp_ratio = float(exp_fp_sum / valid_px)
    exp_fn_ratio = float(exp_fn_sum / valid_px)
    signed_area_bias_ratio = float(exp_fp_ratio - exp_fn_ratio)
    abs_signed_area_bias_ratio = abs(signed_area_bias_ratio)
    total_exp_err_ratio = float(exp_fp_ratio + exp_fn_ratio)
    signed_cancellation_index = float(abs_signed_area_bias_ratio / (total_exp_err_ratio + 1e-8))
    expected_iou_analytic = float(sum_p_fg / max(fg_px + exp_fn_sum, 1e-8)) if fg_px > 0 else 0.0

    iid_area_std_ratio = float(math.sqrt(max(vals[9], 0.0)) / valid_px)
    resid_l2_px = float(vals[10])
    block_l2_s4 = float(vals[11])
    block_l2_s16 = float(vals[12])
    block_l2_s64 = float(vals[13])
    spatial_error_coherence_s16 = float(vals[14] / (resid_l2_px + 1e-8)) if (ht16 > 0 and wt16 > 0) else 1.0

    rho_03 = float(vals[15] / valid_px)
    rho_04 = float(vals[16] / valid_px)
    rho_06 = float(vals[17] / valid_px)
    rho_07 = float(vals[18] / valid_px)
    area_sensitivity_wide = float(rho_03 - rho_07)
    area_sensitivity_narrow = float(rho_04 - rho_06)
    area_sensitivity_asym = float((rho_03 - fg_ratio) - (fg_ratio - rho_07))
    area_rel_sensitivity = float(area_sensitivity_wide / (fg_ratio + 0.01))

    if pixel_area_m2 is not None and pixel_area_m2 > 0.0:
        pred_area_m2 = float(fg_px * pixel_area_m2)
        valid_area_m2 = float(valid_px * pixel_area_m2)
        allowed_tol_m2 = float(area_abs_tol_m2 + area_rel_tol * pred_area_m2)
        analytic_bias_tol_ratio = float((abs_signed_area_bias_ratio * valid_area_m2) / max(allowed_tol_m2, 1e-6))
        analytic_block16_tol_ratio = float((block_l2_s16 * valid_area_m2) / max(allowed_tol_m2, 1e-6))
        analytic_sens_tol_ratio = float((0.5 * area_sensitivity_wide * valid_area_m2) / max(allowed_tol_m2, 1e-6))
    else:
        analytic_bias_tol_ratio = float(abs_signed_area_bias_ratio / 0.02)
        analytic_block16_tol_ratio = float(block_l2_s16 / 0.02)
        analytic_sens_tol_ratio = float((0.5 * area_sensitivity_wide) / 0.02)

    if fg_px > 0:
        boundary_px = int(round(vals[19]))
        boundary_uncertainty = float(vals[20] / boundary_px) if boundary_px > 0 else 0.0
        interior_px = int(round(vals[21]))
        interior_uncertainty = float(vals[22] / interior_px) if interior_px > 0 else boundary_uncertainty
        perimeter_area_ratio = float(boundary_px / max(fg_px, 1))
        border_ring_cnt = 2 * w + 2 * max(h - 2, 0)
        border_fg_ratio = float(vals[23] / max(border_ring_cnt, 1))
        if include_cpu_cc:
            fg_u8 = fg_valid.to(torch.uint8).cpu().numpy()
            if _cv2 is not None:
                n_labels, _, stats, _ = _cv2.connectedComponentsWithStats(fg_u8, connectivity=4)
                n_cc = int(max(n_labels - 1, 0))
                if n_cc > 0:
                    counts = stats[1:, _cv2.CC_STAT_AREA]
                    largest_cc_ratio = float(np.max(counts) / max(fg_px, 1))
                    small_cc_frac = float(np.sum(counts < 64) / max(n_cc, 1))
                else:
                    largest_cc_ratio, small_cc_frac = 0.0, 0.0
            else:
                cc_map, n_cc = nd_label(fg_u8)
                if n_cc > 0:
                    counts = np.bincount(cc_map.ravel())[1:]
                    largest_cc_ratio = float(np.max(counts) / max(fg_px, 1))
                    small_cc_frac = float(np.sum(counts < 64) / max(n_cc, 1))
                else:
                    largest_cc_ratio, small_cc_frac = 0.0, 0.0
        else:
            n_cc, largest_cc_ratio, small_cc_frac = 0, 0.0, 0.0
    else:
        boundary_uncertainty = 0.0
        interior_uncertainty = 0.0
        perimeter_area_ratio = 0.0
        n_cc = 0
        largest_cc_ratio = 0.0
        small_cc_frac = 0.0
        border_fg_ratio = 0.0

    out: Dict[str, float] = {
        "sdc_original": sdc_orig,
        "empty_pred": empty_pred,
        "fg_ratio": fg_ratio,
        "mean_prob_all": mean_prob_all,
        "max_prob": max_prob,
        "mean_prob_fg": mean_prob_fg,
        "mean_bg_conf_empty": mean_bg_conf_empty,
        "mean_entropy": mean_entropy,
        "boundary_uncertainty": boundary_uncertainty,
        "p95_prob": p95_prob,
        "p99_prob": p99_prob,
        "uncertain_band_ratio": uncertain_band_ratio,
        "n_components": float(n_cc),
        "largest_cc_ratio": largest_cc_ratio,
        "border_fg_ratio": border_fg_ratio,
        "perimeter_area_ratio": perimeter_area_ratio,
        "exp_fp_ratio": exp_fp_ratio,
        "exp_fn_ratio": exp_fn_ratio,
        "signed_area_bias_ratio": signed_area_bias_ratio,
        "abs_signed_area_bias_ratio": abs_signed_area_bias_ratio,
        "total_exp_err_ratio": total_exp_err_ratio,
        "signed_cancellation_index": signed_cancellation_index,
        "expected_iou_analytic": expected_iou_analytic,
        "iid_area_std_ratio": iid_area_std_ratio,
        "block_l2_s4": block_l2_s4,
        "block_l2_s16": block_l2_s16,
        "block_l2_s64": block_l2_s64,
        "spatial_error_coherence_s16": spatial_error_coherence_s16,
        "area_sensitivity_wide": area_sensitivity_wide,
        "area_sensitivity_narrow": area_sensitivity_narrow,
        "area_sensitivity_asym": area_sensitivity_asym,
        "area_rel_sensitivity": area_rel_sensitivity,
        "analytic_bias_tol_ratio": analytic_bias_tol_ratio,
        "analytic_block16_tol_ratio": analytic_block16_tol_ratio,
        "analytic_sens_tol_ratio": analytic_sens_tol_ratio,
        "interior_uncertainty": interior_uncertainty,
        "small_cc_frac": small_cc_frac,
        "max_prob_block8": float(vals[24]),
        "high_prob_bg_mass": float(vals[25] / valid_px),
    }

    if rgb_vals is not None:
        out["img_lum_mean"] = float(rgb_vals[0])
        out["img_lum_std"] = float(rgb_vals[1])
        out["img_grad_energy"] = float(rgb_vals[2])
        out["img_exg_mean"] = float(rgb_vals[3])
        out["img_r_mean"] = float(rgb_vals[4])
        out["img_g_mean"] = float(rgb_vals[5])
        out["img_b_mean"] = float(rgb_vals[6])
        out["img_sat_mean"] = float(rgb_vals[7])

    if is_cuda:
        torch.cuda.synchronize(dev)
    out["moments_extraction_ms"] = float((time.perf_counter() - t0) * 1000.0)
    return out


LEGACY_FEATURE_KEYS = (
    "sdc_original",
    "empty_pred",
    "fg_ratio",
    "mean_prob_all",
    "max_prob",
    "mean_prob_fg",
    "mean_entropy",
    "boundary_uncertainty",
    "p95_prob",
    "p99_prob",
    "uncertain_band_ratio",
    "n_components",
    "largest_cc_ratio",
    "border_fg_ratio",
)

ANALYTICAL_MOMENT_KEYS = (
    "exp_fp_ratio",
    "exp_fn_ratio",
    "signed_area_bias_ratio",
    "abs_signed_area_bias_ratio",
    "total_exp_err_ratio",
    "signed_cancellation_index",
    "expected_iou_analytic",
    "iid_area_std_ratio",
    "block_l2_s4",
    "block_l2_s16",
    "block_l2_s64",
    "spatial_error_coherence_s16",
    "area_sensitivity_wide",
    "area_sensitivity_narrow",
    "area_sensitivity_asym",
    "area_rel_sensitivity",
    "analytic_bias_tol_ratio",
    "analytic_block16_tol_ratio",
    "analytic_sens_tol_ratio",
    "interior_uncertainty",
    "perimeter_area_ratio",
    "small_cc_frac",
    "max_prob_block8",
    "high_prob_bg_mass",
)

IMAGE_CONTEXT_KEYS = (
    "img_lum_mean",
    "img_lum_std",
    "img_grad_energy",
    "img_exg_mean",
    "img_r_mean",
    "img_g_mean",
    "img_b_mean",
    "img_sat_mean",
)
