"""Multi-scale signed-measure error moments (Section III-B, Eq. (7)).

Computes block-scale coherent residual energies M_{s,c} across s in {4, 16, 64},
global signed bias B_c, unsigned mass U_c, bias ratio B_c / (U_c + eps), and
predicted-tolerance normalized energies for binary and multi-class dense segmentation.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from rs_risk_agent.task_moments import (
    extract_analytical_task_moments,
    extract_analytical_task_moments_torch,
)

__all__ = [
    "extract_signed_measure_moments",
    "extract_signed_measure_moments_torch",
    "extract_multiclass_moments",
]


def extract_signed_measure_moments(
    prob_map: np.ndarray,
    pixel_area: float = 1.0,
    valid_mask: Optional[np.ndarray] = None,
    tol_abs: float = 50.0,
    tol_rel: float = 0.10,
    image_rgb: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Extract the 47-d binary signed-measure moment dictionary for a probability map."""
    return extract_analytical_task_moments(
        prob_map=prob_map,
        pixel_area_m2=pixel_area,
        valid_mask=valid_mask,
        tol_abs=tol_abs,
        tol_rel=tol_rel,
        image_rgb=image_rgb,
    )


def extract_signed_measure_moments_torch(
    prob_map,
    pixel_area: float = 1.0,
    valid_mask=None,
    tol_abs: float = 50.0,
    tol_rel: float = 0.10,
    image_rgb=None,
):
    """GPU/torch.compile-friendly Stage-1 binary signed-measure moment extractor."""
    return extract_analytical_task_moments_torch(
        prob_map=prob_map,
        pixel_area_m2=pixel_area,
        valid_mask=valid_mask,
        tol_abs=tol_abs,
        tol_rel=tol_rel,
        image_rgb=image_rgb,
    )


def _block_energy_2d(residual: np.ndarray, scale: int) -> float:
    """Eq. (7): M_s = sum_k (sum_{i in b_k^(s)} r_i)^2 over non-overlapping s x s blocks."""
    h, w = residual.shape
    h_pad = ((h + scale - 1) // scale) * scale
    w_pad = ((w + scale - 1) // scale) * scale
    if h_pad != h or w_pad != w:
        buf = np.zeros((h_pad, w_pad), dtype=np.float64)
        buf[:h, :w] = residual
    else:
        buf = residual
    blocks = buf.reshape(h_pad // scale, scale, w_pad // scale, scale).sum(axis=(1, 3))
    return float(np.sum(blocks * blocks))


def extract_multiclass_moments(
    probs: np.ndarray,
    scales: Sequence[int] = (4, 16, 64),
    valid_mask: Optional[np.ndarray] = None,
    unit_measure: float = 1.0,
    super_groups: Optional[Sequence[Sequence[int]]] = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Extract multi-class signed-measure moments (36-d core vector when C > 1).

    Parameters
    ----------
    probs : np.ndarray of shape (C, H, W)
        Class probabilities from frozen fast backbone m_0.
    scales : sequence of int
        Block pooling sizes s in {4, 16, 64}.
    valid_mask : optional bool array of shape (H, W)
        Excludes ignore/nodata pixels.
    unit_measure : float
        Calibrated unit area/volume weight a_i (e.g., g^2 or 1/|V|).
    super_groups : optional sequence of class-index lists
        Task-contract super-groups (e.g., safety actors / drivable corridor on Cityscapes,
        or whole tumor / tumor core on MSD MRI).

    Returns
    -------
    np.ndarray
        Compact fixed-length multi-class signed-measure moment vector.
    """
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 3:
        raise ValueError(f"Expected probs of shape (C, H, W), got {probs.shape}")
    num_classes, h, w = probs.shape
    if valid_mask is None:
        vm = np.ones((h, w), dtype=np.float64)
    else:
        vm = np.asarray(valid_mask, dtype=np.float64)
    n_valid = max(float(vm.sum()), 1.0)
    scale_weight = unit_measure if unit_measure > 0 else (1.0 / n_valid)

    pred = np.argmax(probs, axis=0)
    max_p = np.max(probs, axis=0)
    p_clip = np.clip(probs, 1e-7, 1.0)
    entropy = -np.sum(p_clip * np.log(p_clip), axis=0) / max(np.log(num_classes), 1.0)

    # Global uncertainty summaries
    unc_mean = float(np.sum((1.0 - max_p) * vm) / n_valid)
    ent_mean = float(np.sum(entropy * vm) / n_valid)
    ent_q90 = float(np.quantile(entropy[vm > 0.5], 0.90)) if np.any(vm > 0.5) else 0.0
    ent_q99 = float(np.quantile(entropy[vm > 0.5], 0.99)) if np.any(vm > 0.5) else 0.0

    # Per-class signed residuals r_{i,c} = 1[y_hat_i == c] - p_{i,c}
    per_class_bias = []
    per_class_unsigned = []
    per_class_ratio = []
    per_class_ms: Dict[int, list] = {s: [] for s in scales}
    active_classes = 0

    for c in range(num_classes):
        y_hat_c = (pred == c).astype(np.float64)
        p_c = probs[c]
        if (y_hat_c * vm).sum() < 1.0 and (p_c * vm).sum() < 1.0:
            continue
        active_classes += 1
        r_c = (y_hat_c - p_c) * vm * scale_weight
        b_c = abs(float(np.sum(r_c)))
        u_c = float(np.sum(np.abs(r_c)))
        per_class_bias.append(b_c)
        per_class_unsigned.append(u_c)
        per_class_ratio.append(b_c / (u_c + eps))
        for s in scales:
            per_class_ms[s].append(np.sqrt(_block_energy_2d(r_c, s) + eps))

    def _agg(vals: Iterable[float]) -> Tuple[float, float]:
        arr = list(vals)
        if not arr:
            return 0.0, 0.0
        return float(np.mean(arr)), float(np.max(arr))

    feats = [
        unc_mean,
        ent_mean,
        ent_q90,
        ent_q99,
        float(active_classes) / float(num_classes),
        *_agg(per_class_bias),
        *_agg(per_class_unsigned),
        *_agg(per_class_ratio),
    ]
    for s in scales:
        feats.extend(_agg(per_class_ms[s]))

    # Optional contract super-group channels (e.g., safety actors / corridor or WT / TC)
    if super_groups:
        for grp in super_groups:
            p_g = np.clip(np.sum(probs[list(grp)], axis=0), 0.0, 1.0)
            y_g = np.isin(pred, list(grp)).astype(np.float64)
            r_g = (y_g - p_g) * vm * scale_weight
            b_g = abs(float(np.sum(r_g)))
            u_g = float(np.sum(np.abs(r_g)))
            feats.extend([
                b_g,
                u_g,
                b_g / (u_g + eps),
                *(np.sqrt(_block_energy_2d(r_g, s) + eps) for s in scales),
            ])

    return np.asarray(feats, dtype=np.float32)
