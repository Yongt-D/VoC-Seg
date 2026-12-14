"""Online evidence & uncertainty extraction (including exact original SDC).

Key scientific discipline:
1. Original Soft Dice Confidence (Borges, Pacheco & Silva, Machine Learning 2026):
       SDC(p, y_hat) = 2 * sum_{i in V}(p_i * y_hat_i) / sum_{i in V}(p_i + y_hat_i)
   Under the original formula, an empty prediction (sum y_hat_i == 0) yields SDC = 0.0.
   We preserve this exact definition in `sdc_original` and separately expose
   `empty_prediction` and `mean_bg_confidence_on_empty` for stratified analysis.
2. When `probability_available` is False (hard mask only), `sdc_original`,
   `mean_entropy`, and `boundary_uncertainty` are strictly set to None (unavailable)
   and NEVER forged by casting a binary mask to float.
3. Physical area `area_m2` is computed ONLY when `spatial_meta.area_authority != 'unavailable'`.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import binary_erosion

from .contracts import ArtifactRecord, EvidenceRecord, SpatialMeta


def compute_sdc_original(
    prob: np.ndarray,
    mask: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[float, bool]:
    """Compute exact original Soft Dice Confidence over valid region V.

    Returns:
        (sdc_value, empty_prediction)
    """
    p_v = np.clip(prob[valid_mask].astype(np.float64), 0.0, 1.0)
    m_v = (mask[valid_mask] == 1).astype(np.float64)
    fg_sum = float(np.sum(m_v))
    empty_pred = fg_sum == 0.0
    if empty_pred:
        # Exact original SDC definition: numerator is 2 * sum(p_i * 0) = 0 -> 0.0
        return 0.0, True
    denom = float(np.sum(p_v) + fg_sum)
    if denom <= 0.0:
        return 0.0, True
    sdc = float(2.0 * np.sum(p_v * m_v) / denom)
    return float(np.clip(sdc, 0.0, 1.0)), False


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    eps = 1e-7
    pc = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def _extract_boundary_mask(mask_bool: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    fg_valid = mask_bool & valid_mask
    if not np.any(fg_valid):
        return np.zeros_like(fg_valid, dtype=bool)
    eroded = binary_erosion(fg_valid, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return fg_valid & (~eroded)


def extract_evidence(
    artifact: ArtifactRecord,
    mask: np.ndarray,
    prob: Optional[np.ndarray],
    valid_mask: np.ndarray,
    spatial_meta: SpatialMeta,
) -> EvidenceRecord:
    """Extract low-cost online features from an already-generated artifact."""
    t0 = time.perf_counter()

    valid_bool = valid_mask.astype(bool)
    valid_px = int(np.sum(valid_bool))
    mask_bool = mask == 1
    fg_px = int(np.sum(mask_bool & valid_bool)) if valid_px > 0 else 0
    fg_ratio = float(fg_px / valid_px) if valid_px > 0 else 0.0
    empty_pred = fg_px == 0

    # Area & coverage strictly respect spatial authority
    if (
        spatial_meta.area_authority != "unavailable"
        and spatial_meta.pixel_area_m2 is not None
        and valid_px > 0
    ):
        a_i = float(spatial_meta.pixel_area_m2)
        valid_area_m2: Optional[float] = float(valid_px * a_i)
        area_m2: Optional[float] = float(fg_px * a_i)
        coverage_ratio: Optional[float] = float(area_m2 / valid_area_m2) if valid_area_m2 > 0 else None
        coverage_basis = "physical_area_m2"
    else:
        valid_area_m2 = None
        area_m2 = None
        coverage_ratio = fg_ratio if valid_px > 0 else None
        coverage_basis = "pixel_ratio_only"

    # Probability-dependent signals
    if (
        artifact.probability_available
        and prob is not None
        and prob.shape == valid_bool.shape
        and valid_px > 0
        and np.issubdtype(prob.dtype, np.floating)
        and bool(np.all(np.isfinite(prob[valid_bool])))
    ):
        p_clip = np.clip(prob.astype(np.float64), 0.0, 1.0)
        p_valid = p_clip[valid_bool]
        sdc_orig, _ = compute_sdc_original(p_clip, mask, valid_bool)
        sdc_unavailable_reason: Optional[str] = None
        mean_prob_all: Optional[float] = float(np.mean(p_valid))
        max_prob: Optional[float] = float(np.max(p_valid))
        mean_prob_fg: Optional[float] = (
            float(np.mean(p_clip[mask_bool & valid_bool])) if not empty_pred else None
        )
        mean_bg_conf_empty: Optional[float] = (
            float(np.mean(1.0 - p_valid)) if empty_pred else None
        )
        ent_map = _binary_entropy(p_clip)
        mean_entropy: Optional[float] = float(np.mean(ent_map[valid_bool]))
        b_mask = _extract_boundary_mask(mask_bool, valid_bool)
        boundary_uncertainty: Optional[float] = (
            float(np.mean(ent_map[b_mask])) if np.any(b_mask) else None
        )
    else:
        sdc_orig = None
        sdc_unavailable_reason = (
            "hard_mask_only_no_probability_map"
            if not artifact.probability_available
            else "invalid_or_missing_probability_array"
        )
        mean_prob_all = None
        max_prob = None
        mean_prob_fg = None
        mean_bg_conf_empty = None
        mean_entropy = None
        boundary_uncertainty = None

    elapsed = float(time.perf_counter() - t0)
    return EvidenceRecord(
        artifact_id=artifact.artifact_id,
        model_id=artifact.model_id,
        probability_available=artifact.probability_available,
        empty_prediction=empty_pred,
        fg_pixel_count=fg_px,
        valid_pixel_count=valid_px,
        fg_ratio=fg_ratio,
        valid_fraction=spatial_meta.valid_fraction,
        area_m2=area_m2,
        valid_area_m2=valid_area_m2,
        coverage_ratio=coverage_ratio,
        coverage_basis=coverage_basis,
        sdc_original=sdc_orig,
        sdc_unavailable_reason=sdc_unavailable_reason,
        mean_prob_fg=mean_prob_fg,
        mean_prob_all=mean_prob_all,
        max_prob=max_prob,
        mean_bg_confidence_on_empty=mean_bg_conf_empty,
        mean_entropy=mean_entropy,
        boundary_uncertainty=boundary_uncertainty,
        extraction_cost_sec=elapsed,
    )
