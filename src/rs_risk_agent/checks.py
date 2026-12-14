"""Deterministic contract & geospatial validity checks (B2 baseline component).

Strictly separated from perceptual risk estimation:
- Deterministic failures (shape mismatch, invalid mask labels, NaN probabilities,
  corrupted files, semantic contradiction) block direct delivery.
- Missing required task/spatial authority (e.g. geographic CRS or missing resolution
  on a physical T-area request) triggers `needs_clarification` rather than guessing
  a default resolution or silently emitting invalid m^2 values.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .contracts import (
    ArtifactRecord,
    DeterministicCheckResult,
    SpatialMeta,
    TaskRequest,
    TaskType,
)


def check_request_prerequisites(
    request: TaskRequest,
    spatial_meta: SpatialMeta,
    protocol_cfg: Optional[Dict[str, Any]] = None,
) -> DeterministicCheckResult:
    """Pre-execution check for missing required spatial/semantic task info."""
    clarification_reasons: List[str] = []
    hard_failures: List[str] = []
    warnings: List[str] = []
    details: Dict[str, bool] = {}

    # Valid region check
    has_valid = spatial_meta.valid_pixel_count > 0
    details["valid_region_non_empty"] = has_valid
    if not has_valid:
        hard_failures.append("valid_region_empty_all_nodata")
    elif spatial_meta.valid_fraction < 1.0:
        warnings.append(
            f"valid_region_reduced: valid_fraction={spatial_meta.valid_fraction:.4f} "
            f"({spatial_meta.valid_pixel_count}/{spatial_meta.total_pixel_count} px); "
            "nodata/invalid pixels excluded from V and NOT treated as non-building."
        )

    # Physical area authority check for T-area and joint tasks
    needs_area = request.task_type in {TaskType.T_AREA.value, TaskType.JOINT.value} and request.require_physical_area
    if needs_area:
        if spatial_meta.is_geographic:
            details["physical_area_authority"] = False
            clarification_reasons.append(
                "geographic_crs_prohibits_planar_m2: input uses geographic degrees; "
                "reprojected metric CRS or verified area method is required."
            )
        elif spatial_meta.area_authority == "unavailable" or spatial_meta.pixel_area_m2 is None:
            details["physical_area_authority"] = False
            clarification_reasons.append(
                "missing_verified_area_authority: missing projected CRS and verified resolution; "
                "default resolution is forbidden."
            )
        else:
            details["physical_area_authority"] = True
    else:
        details["physical_area_authority"] = True
        if spatial_meta.is_geographic:
            warnings.append("geographic_crs_present_mask_only_allowed")

    # Optional protocol-level expected label semantic
    expected_sem = request.expected_label_semantic
    if expected_sem is None and protocol_cfg:
        expected_sem = protocol_cfg.get("t_area", {}).get("expected_label_semantic")
    if expected_sem is not None and expected_sem not in {"rooftop", "footprint"}:
        hard_failures.append(f"invalid_expected_label_semantic:{expected_sem}")
        details["expected_semantic_valid"] = False
    else:
        details["expected_semantic_valid"] = True

    passed = (len(hard_failures) == 0) and (len(clarification_reasons) == 0)
    return DeterministicCheckResult(
        passed=passed,
        clarification_required=len(clarification_reasons) > 0,
        hard_failure_reasons=hard_failures,
        clarification_reasons=clarification_reasons,
        warnings=warnings,
        checks_detail=details,
    )


def run_artifact_deterministic_checks(
    request: TaskRequest,
    artifact: ArtifactRecord,
    mask: np.ndarray,
    prob: Optional[np.ndarray],
    valid_mask: np.ndarray,
    spatial_meta: SpatialMeta,
    protocol_cfg: Optional[Dict[str, Any]] = None,
) -> DeterministicCheckResult:
    """Validate readability, geometry, binary values, probability contract, area authority, and semantics."""
    pre = check_request_prerequisites(request, spatial_meta, protocol_cfg=protocol_cfg)
    hard_failures = list(pre.hard_failure_reasons)
    clarification_reasons = list(pre.clarification_reasons)
    warnings = list(pre.warnings)
    details = dict(pre.checks_detail)

    # 1. Mask dimensionality & shape alignment
    mask_2d = isinstance(mask, np.ndarray) and mask.ndim == 2
    details["mask_is_2d"] = mask_2d
    if not mask_2d:
        hard_failures.append(f"mask_not_2d:ndim={getattr(mask, 'ndim', None)}")
    else:
        shape_ok = mask.shape == (spatial_meta.height, spatial_meta.width)
        details["mask_shape_matches_image"] = shape_ok
        if not shape_ok:
            hard_failures.append(
                f"mask_shape_mismatch:mask={mask.shape},image={(spatial_meta.height, spatial_meta.width)}"
            )

    # 2. Valid mask alignment & binary value legality inside V
    if mask_2d and mask.shape == valid_mask.shape and np.any(valid_mask):
        valid_vals = mask[valid_mask]
        finite_ok = bool(np.all(np.isfinite(valid_vals))) if np.issubdtype(valid_vals.dtype, np.floating) else True
        if not finite_ok:
            details["binary_mask_values_valid"] = False
            hard_failures.append("mask_contains_non_finite_values_in_V")
        else:
            uniq = set(np.unique(valid_vals).tolist())
            binary_ok = uniq.issubset({0, 1, False, True})
            details["binary_mask_values_valid"] = binary_ok
            if not binary_ok:
                hard_failures.append(f"mask_values_not_binary_0_1:found={sorted(uniq)[:10]}")
    else:
        details["binary_mask_values_valid"] = False
        if not hard_failures:
            hard_failures.append("cannot_validate_mask_values_due_to_shape_or_empty_V")

    # 3. Probability contract check (never forge probability from binary mask)
    if artifact.probability_available:
        if prob is None:
            details["probability_contract_valid"] = False
            hard_failures.append("probability_declared_available_but_missing")
        elif not isinstance(prob, np.ndarray) or prob.shape != (spatial_meta.height, spatial_meta.width):
            details["probability_contract_valid"] = False
            hard_failures.append(
                f"probability_shape_mismatch:prob={getattr(prob, 'shape', None)},"
                f"image={(spatial_meta.height, spatial_meta.width)}"
            )
        else:
            p_valid = prob[valid_mask] if valid_mask.shape == prob.shape and np.any(valid_mask) else prob
            if not np.issubdtype(prob.dtype, np.floating):
                details["probability_contract_valid"] = False
                hard_failures.append(f"probability_must_be_floating_dtype:got={prob.dtype}")
            elif not bool(np.all(np.isfinite(p_valid))):
                details["probability_contract_valid"] = False
                hard_failures.append("probability_contains_nan_or_inf_in_V")
            elif float(np.min(p_valid)) < -1e-6 or float(np.max(p_valid)) > 1.0 + 1e-6:
                details["probability_contract_valid"] = False
                hard_failures.append(
                    f"probability_out_of_0_1_range:min={float(np.min(p_valid)):.4f},"
                    f"max={float(np.max(p_valid)):.4f}"
                )
            else:
                details["probability_contract_valid"] = True
    else:
        if prob is not None:
            details["probability_contract_valid"] = False
            hard_failures.append("probability_unavailable_flag_violated_prob_array_supplied")
        else:
            details["probability_contract_valid"] = True
            warnings.append("probability_unavailable: entropy and SDC will be marked unavailable.")

    # 4. Rooftop vs footprint label semantics
    expected_sem = request.expected_label_semantic
    if expected_sem is None and protocol_cfg:
        expected_sem = protocol_cfg.get("t_area", {}).get("expected_label_semantic")
    if expected_sem is not None:
        art_sem = artifact.label_semantic or "unknown"
        if art_sem == "unknown":
            details["label_semantic_consistent"] = False
            clarification_reasons.append(
                f"artifact_label_semantic_unknown: expected '{expected_sem}' (rooftop vs footprint must be explicit)."
            )
        elif art_sem != expected_sem:
            details["label_semantic_consistent"] = False
            hard_failures.append(
                f"label_semantic_mismatch: expected='{expected_sem}', artifact='{art_sem}'"
            )
        else:
            details["label_semantic_consistent"] = True
    else:
        details["label_semantic_consistent"] = True

    passed = (len(hard_failures) == 0) and (len(clarification_reasons) == 0)
    return DeterministicCheckResult(
        passed=passed,
        clarification_required=(len(clarification_reasons) > 0) and (len(hard_failures) == 0),
        hard_failure_reasons=hard_failures,
        clarification_reasons=clarification_reasons,
        warnings=warnings,
        checks_detail=details,
    )
