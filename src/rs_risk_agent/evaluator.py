"""Independent offline evaluator and M1a diagnostic suite.

STRICT SEPARATION:
- This module is NEVER imported by online execution modules (`contracts`, `checks`,
  `evidence`, `adapters`, `runner`).
- Receives ground-truth masks via an independent `gt_manifest.jsonl`.
- Computes foreground building IoU (NOT background-averaged mIoU), explicit empty-scene
  FP counts/areas, valid-region hybrid-tolerance area error, separate coverage error,
  joint pass (T-mask AND T-area), and delivery metrics C=A/N, R=(A-G)/A (undefined if A=0),
  S=G/N while keeping failed/timeout/budget_exhausted/deferred in N and separating
  needs_clarification.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .contracts import TaskType, TerminalStatus
from .raster_io import read_2d_array, read_image_and_spatial_meta

EVALUATOR_VERSION = "0.1.0"


@dataclass
class OfflineGroundTruthRecord:
    request_id: Optional[str]
    image_id: str
    gt_mask_ref: str
    image_ref: str
    spatial_group_id: str
    region_id: str
    data_role: str = "unassigned"
    valid_mask_ref: Optional[str] = None
    declared_resolution_m: Optional[float] = None
    resolution_source: Optional[str] = None
    label_semantic: str = "unknown"


def _normalize_binary_gt_mask(gt_mask: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Normalize standard binary GT encodings ({0,1}, {False,True}, {0,255}) into bool foreground."""
    v = valid_mask.astype(bool)
    vals = gt_mask[v] if np.any(v) else gt_mask
    if vals.dtype == np.bool_:
        return gt_mask.astype(bool)
    uniq = set(np.unique(vals).tolist())
    if uniq.issubset({0, 1}):
        return gt_mask == 1
    if uniq.issubset({0, 255}):
        return gt_mask >= 128
    raise ValueError(
        f"Ground-truth mask contains unsupported binary values {sorted(uniq)[:10]}; "
        "expected subset of {0, 1} or {0, 255}."
    )


def compute_foreground_iou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray,
    pixel_area_m2: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute strictly building-foreground IoU inside valid region V, isolating empty GT scenes."""
    v = valid_mask.astype(bool)
    p = (pred_mask == 1) & v
    g = _normalize_binary_gt_mask(gt_mask, v) & v

    gt_fg_px = int(np.sum(g))
    pred_fg_px = int(np.sum(p))
    valid_px = int(np.sum(v))
    is_empty_gt = gt_fg_px == 0

    tp = int(np.sum(p & g))
    fp = int(np.sum(p & (~g)))
    fn = int(np.sum((~p) & g))

    if is_empty_gt:
        fp_rate = float(fp / valid_px) if valid_px > 0 else None
        fp_area = float(fp * pixel_area_m2) if pixel_area_m2 is not None else None
        return {
            "is_empty_gt": True,
            "iou_fg": None,  # Never fabricate a 0/0 library default
            "tp_px": 0,
            "fp_px": fp,
            "fn_px": 0,
            "gt_fg_px": 0,
            "pred_fg_px": pred_fg_px,
            "valid_px": valid_px,
            "empty_fp_pixels": fp,
            "empty_fp_rate": fp_rate,
            "empty_fp_area_m2": fp_area,
        }

    union = tp + fp + fn
    iou = float(tp / union) if union > 0 else 0.0
    return {
        "is_empty_gt": False,
        "iou_fg": iou,
        "tp_px": tp,
        "fp_px": fp,
        "fn_px": fn,
        "gt_fg_px": gt_fg_px,
        "pred_fg_px": pred_fg_px,
        "valid_px": valid_px,
        "empty_fp_pixels": None,
        "empty_fp_rate": None,
        "empty_fp_area_m2": None,
    }


def compute_boundary_f1(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray,
    tolerance_px: int = 2,
) -> Optional[float]:
    """Compute fixed-tolerance Boundary F1 inside valid region V. Returns None on empty GT."""
    v = valid_mask.astype(bool)
    p = (pred_mask == 1) & v
    g = _normalize_binary_gt_mask(gt_mask, v) & v
    if not np.any(g):
        return None
    if not np.any(p):
        return 0.0
    struct = np.ones((3, 3), dtype=bool)
    p_bnd = p & (~binary_erosion(p, structure=struct, border_value=0))
    g_bnd = g & (~binary_erosion(g, structure=struct, border_value=0))
    if not np.any(g_bnd):
        return None
    if not np.any(p_bnd):
        return 0.0
    dist_to_g = distance_transform_edt(~g_bnd)
    dist_to_p = distance_transform_edt(~p_bnd)
    prec = float(np.mean(dist_to_g[p_bnd] <= tolerance_px))
    rec = float(np.mean(dist_to_p[g_bnd] <= tolerance_px))
    if prec + rec <= 0.0:
        return 0.0
    return float(2.0 * prec * rec / (prec + rec))


def evaluate_mask_quality(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray,
    pixel_area_m2: Optional[float],
    checks_passed: bool,
    protocol_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate T-mask continuous metrics and (when thresholds exist) binary acceptance."""
    t_mask_cfg = protocol_cfg.get("t_mask", {})
    iou_info = compute_foreground_iou(pred_mask, gt_mask, valid_mask, pixel_area_m2=pixel_area_m2)
    tol_px = int(t_mask_cfg.get("boundary_tolerance_px", 2))
    bf1 = compute_boundary_f1(pred_mask, gt_mask, valid_mask, tolerance_px=tol_px)
    include_bf1 = bool(t_mask_cfg.get("include_boundary_f1_in_acceptance", False))
    bf1_thr = t_mask_cfg.get("boundary_f1_threshold")

    iou_thr = t_mask_cfg.get("iou_threshold")
    empty_fp_px_thr = t_mask_cfg.get("empty_max_fp_pixels")
    empty_fp_area_thr = t_mask_cfg.get("empty_max_fp_area_m2")

    passed: Optional[bool]
    fail_reason: Optional[str] = None
    if not checks_passed:
        passed = False
        fail_reason = "deterministic_checks_failed"
    elif iou_info["is_empty_gt"]:
        if empty_fp_px_thr is None and empty_fp_area_thr is None:
            passed = None
            fail_reason = "empty_scene_threshold_unset"
        else:
            ok_px = True if empty_fp_px_thr is None else (iou_info["empty_fp_pixels"] <= int(empty_fp_px_thr))
            ok_area = True
            if empty_fp_area_thr is not None:
                if iou_info["empty_fp_area_m2"] is None:
                    ok_area = False
                else:
                    ok_area = iou_info["empty_fp_area_m2"] <= float(empty_fp_area_thr)
            passed = bool(ok_px and ok_area)
            if not passed:
                fail_reason = "empty_scene_fp_exceeded"
    else:
        if iou_thr is None:
            passed = None
            fail_reason = "iou_threshold_unset"
        else:
            ok_iou = iou_info["iou_fg"] >= float(iou_thr)
            ok_bf1 = True
            if include_bf1 and bf1_thr is not None:
                ok_bf1 = (bf1 is not None) and (bf1 >= float(bf1_thr))
            passed = bool(ok_iou and ok_bf1)
            if not passed:
                fail_reason = "iou_or_boundary_f1_below_threshold"

    return {
        **iou_info,
        "boundary_f1": bf1,
        "boundary_tolerance_px": tol_px,
        "include_boundary_f1_in_acceptance": include_bf1,
        "t_mask_passed": passed,
        "t_mask_fail_reason": fail_reason,
    }


def evaluate_area_quality(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray,
    pixel_area_m2: Optional[float],
    area_authority: str,
    checks_passed: bool,
    protocol_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate T-area continuous metrics, hybrid area tolerance, and separate coverage error."""
    t_area_cfg = protocol_cfg.get("t_area", {})
    v = valid_mask.astype(bool)
    valid_px = int(np.sum(v))
    pred_fg_px = int(np.sum((pred_mask == 1) & v))
    gt_fg_px = int(np.sum(_normalize_binary_gt_mask(gt_mask, v) & v))

    # Supporting mask IoU for diagnostic transparency (area accuracy != localization accuracy)
    support_mask = compute_foreground_iou(pred_mask, gt_mask, valid_mask, pixel_area_m2=pixel_area_m2)

    if area_authority == "unavailable" or pixel_area_m2 is None or valid_px == 0:
        return {
            "has_valid_physical_area": False,
            "area_authority": area_authority,
            "gt_area_m2": None,
            "pred_area_m2": None,
            "valid_area_m2": None,
            "area_abs_error_m2": None,
            "area_rel_error": None,
            "gt_coverage_ratio": float(gt_fg_px / valid_px) if valid_px > 0 else None,
            "pred_coverage_ratio": float(pred_fg_px / valid_px) if valid_px > 0 else None,
            "coverage_abs_error_ratio": None,
            "coverage_abs_error_pp": None,
            "near_zero_gt_area": None,
            "supporting_mask_iou_fg": support_mask["iou_fg"],
            "is_empty_gt": support_mask["is_empty_gt"],
            "t_area_passed": False,
            "t_area_fail_reason": "missing_verified_physical_area_authority",
        }

    a_i = float(pixel_area_m2)
    valid_area = float(valid_px * a_i)
    gt_area = float(gt_fg_px * a_i)
    pred_area = float(pred_fg_px * a_i)
    abs_err = float(abs(pred_area - gt_area))
    rel_err = float(abs_err / gt_area) if gt_area > 0.0 else None

    gt_cov = float(gt_area / valid_area)
    pred_cov = float(pred_area / valid_area)
    cov_err_ratio = float(abs(pred_cov - gt_cov))
    cov_err_pp = float(cov_err_ratio * 100.0)

    near_zero_thr = float(t_area_cfg.get("near_zero_area_threshold_m2", 25.0))
    near_zero = gt_area <= near_zero_thr

    eps_abs = t_area_cfg.get("area_abs_tol_m2")
    eps_rel = t_area_cfg.get("area_rel_tol")
    eps_cov = t_area_cfg.get("coverage_abs_tol_ratio")

    passed: Optional[bool]
    fail_reason: Optional[str] = None
    if not checks_passed:
        passed = False
        fail_reason = "deterministic_checks_failed"
    elif eps_abs is None or eps_rel is None or eps_cov is None:
        passed = None
        fail_reason = "t_area_thresholds_unset"
    else:
        hybrid_limit = float(eps_abs) + float(eps_rel) * gt_area
        area_ok = abs_err <= hybrid_limit
        cov_ok = cov_err_ratio <= float(eps_cov)
        passed = bool(area_ok and cov_ok)
        if not passed:
            reasons = []
            if not area_ok:
                reasons.append(f"area_abs_err={abs_err:.2f} > hybrid_tol={hybrid_limit:.2f}")
            if not cov_ok:
                reasons.append(f"cov_err_pp={cov_err_pp:.2f} > tol_pp={float(eps_cov)*100.0:.2f}")
            fail_reason = "; ".join(reasons)

    return {
        "has_valid_physical_area": True,
        "area_authority": area_authority,
        "gt_area_m2": gt_area,
        "pred_area_m2": pred_area,
        "valid_area_m2": valid_area,
        "area_abs_error_m2": abs_err,
        "area_rel_error": rel_err,
        "gt_coverage_ratio": gt_cov,
        "pred_coverage_ratio": pred_cov,
        "coverage_abs_error_ratio": cov_err_ratio,
        "coverage_abs_error_pp": cov_err_pp,
        "near_zero_gt_area": near_zero,
        "supporting_mask_iou_fg": support_mask["iou_fg"],
        "is_empty_gt": support_mask["is_empty_gt"],
        "t_area_passed": passed,
        "t_area_fail_reason": fail_reason,
    }


def evaluate_artifact_against_gt(
    task_type: str,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray,
    pixel_area_m2: Optional[float],
    area_authority: str,
    checks_passed: bool,
    protocol_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute both T-mask & T-area metrics and resolve task-specific pass status."""
    if pred_mask.ndim != 2 or pred_mask.shape != gt_mask.shape:
        is_empty_gt = bool(np.sum(_normalize_binary_gt_mask(gt_mask, valid_mask.astype(bool)) & valid_mask.astype(bool)) == 0)
        return {
            "task_type": task_type,
            "task_passed": False,
            "cross_category": "both_fail",
            "t_mask": {
                "is_empty_gt": is_empty_gt,
                "iou_fg": None,
                "boundary_f1": None,
                "t_mask_passed": False,
                "t_mask_fail_reason": f"pred_mask_shape_mismatch:{pred_mask.shape}!=gt:{gt_mask.shape}",
            },
            "t_area": {
                "has_valid_physical_area": False,
                "area_abs_error_m2": None,
                "coverage_abs_error_ratio": None,
                "t_area_passed": False,
                "t_area_fail_reason": f"pred_mask_shape_mismatch:{pred_mask.shape}!=gt:{gt_mask.shape}",
            },
            "is_empty_gt": is_empty_gt,
            "thresholds_frozen": bool(protocol_cfg.get("thresholds_frozen", False)),
        }

    m_res = evaluate_mask_quality(
        pred_mask=pred_mask,
        gt_mask=gt_mask,
        valid_mask=valid_mask,
        pixel_area_m2=pixel_area_m2,
        checks_passed=checks_passed,
        protocol_cfg=protocol_cfg,
    )
    a_res = evaluate_area_quality(
        pred_mask=pred_mask,
        gt_mask=gt_mask,
        valid_mask=valid_mask,
        pixel_area_m2=pixel_area_m2,
        area_authority=area_authority,
        checks_passed=checks_passed,
        protocol_cfg=protocol_cfg,
    )

    mp = m_res["t_mask_passed"]
    ap = a_res["t_area_passed"]
    if mp is not None and ap is not None:
        if mp and ap:
            cross_cat = "both_pass"
        elif mp and not ap:
            cross_cat = "mask_only"
        elif (not mp) and ap:
            cross_cat = "area_only"
        else:
            cross_cat = "both_fail"
    else:
        cross_cat = "thresholds_unset"

    if task_type == TaskType.T_MASK.value:
        task_passed = mp
    elif task_type == TaskType.T_AREA.value:
        task_passed = ap
    elif task_type == TaskType.JOINT.value:
        if mp is None or ap is None:
            task_passed = None
        else:
            task_passed = bool(mp and ap)
    else:
        raise ValueError(f"Unknown task_type '{task_type}'")

    return {
        "task_type": task_type,
        "task_passed": task_passed,
        "cross_category": cross_cat,
        "t_mask": m_res,
        "t_area": a_res,
        "is_empty_gt": m_res["is_empty_gt"],
        "thresholds_frozen": bool(protocol_cfg.get("thresholds_frozen", False)),
    }


def compute_delivery_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute C=A/N, R=(A-G)/A (undefined if A=0), S=G/N with strict denominator discipline.

    - `needs_clarification` is tracked separately (`N_clarification`) and excluded from main `N`.
    - `accepted`, `deferred`, and `failed` (incl. timeout & budget_exhausted) remain in `N`.
    """
    clarify_recs = [r for r in records if r["status"] == TerminalStatus.NEEDS_CLARIFICATION.value]
    main_recs = [r for r in records if r["status"] != TerminalStatus.NEEDS_CLARIFICATION.value]

    N = len(main_recs)
    accepted_recs = [r for r in main_recs if r["status"] == TerminalStatus.ACCEPTED.value]
    deferred_recs = [r for r in main_recs if r["status"] == TerminalStatus.DEFERRED.value]
    failed_recs = [r for r in main_recs if r["status"] == TerminalStatus.FAILED.value]
    A = len(accepted_recs)

    any_missing_gt = any(r.get("has_ground_truth") is False for r in accepted_recs)
    any_unset = any(r.get("offline_passed") is None for r in accepted_recs)
    if any_missing_gt:
        G: Optional[int] = None
        R: Optional[float] = None
        S: Optional[float] = None
        r_status = "no_ground_truth"
    elif any_unset:
        G = None
        R = None
        S = None
        r_status = "thresholds_unset"
    else:
        G = sum(1 for r in accepted_recs if r.get("offline_passed") is True)
        if A == 0:
            R = None
            r_status = "undefined (A=0)"
        else:
            R = float((A - G) / A)
            r_status = "defined"
        S = float(G / N) if N > 0 else None

    C = float(A / N) if N > 0 else None

    mean_real_cost = float(np.mean([r["total_real_cost_sec"] for r in main_recs])) if N > 0 else None
    mean_replay_wall = float(np.mean([r["total_replay_wall_sec"] for r in main_recs])) if N > 0 else None
    mean_seg_calls = float(np.mean([r["segmentation_calls_used"] for r in main_recs])) if N > 0 else None

    return {
        "N_main": N,
        "N_clarification": len(clarify_recs),
        "N_total_inputs": len(records),
        "A_accepted": A,
        "G_accepted_and_passed": G,
        "deferred_count": len(deferred_recs),
        "failed_count": len(failed_recs),
        "C_auto_completion_rate": C,
        "R_accepted_error_rate": R,
        "R_status": r_status,
        "S_auto_correct_rate": S,
        "mean_real_cost_sec": mean_real_cost,
        "mean_replay_wall_sec": mean_replay_wall,
        "mean_segmentation_calls": mean_seg_calls,
    }


def compute_ranking_metrics(
    scores: List[float],
    losses: List[int],
) -> Dict[str, Any]:
    """Compute AUROC (for error detection) and discrete AURC on fixed artifacts.

    - `scores`: higher means MORE confident / LOWER predicted risk.
    - `losses`: binary task failure indicator in {0, 1} (1 = failure, 0 = pass).
    - Tie-invariant sorting via tie-group averaging of losses.
    """
    n = len(scores)
    if n == 0 or len(losses) != n:
        return {"n": 0, "auroc_error_detection": None, "aurc": None, "base_error_rate": None}

    s_arr = np.asarray(scores, dtype=np.float64)
    l_arr = np.asarray(losses, dtype=np.float64)
    base_err = float(np.mean(l_arr))

    # Tie-averaged ordering by descending confidence score
    uniq_scores = np.unique(s_arr)[::-1]
    ordered_losses: List[float] = []
    for us in uniq_scores:
        grp = l_arr[s_arr == us]
        avg_l = float(np.mean(grp))
        ordered_losses.extend([avg_l] * len(grp))
    cum_losses = np.cumsum(ordered_losses)
    ks = np.arange(1, n + 1, dtype=np.float64)
    selective_risks = cum_losses / ks
    aurc = float(np.mean(selective_risks))

    # Exact rank-based AUROC for error detection (higher risk = -score predicts loss=1)
    n_pos = int(np.sum(l_arr == 1.0))
    n_neg = int(np.sum(l_arr == 0.0))
    if n_pos == 0 or n_neg == 0:
        auroc: Optional[float] = None
    else:
        risk_scores = -s_arr
        order = np.argsort(risk_scores)
        sorted_r = risk_scores[order]
        sorted_l = l_arr[order]
        # Average ranks for ties (1-indexed)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sorted_r[j + 1] == sorted_r[i]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[i : j + 1] = avg_rank
            i = j + 1
        sum_pos_ranks = float(np.sum(ranks[sorted_l == 1.0]))
        auroc = float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    return {
        "n": n,
        "n_errors": n_pos,
        "base_error_rate": base_err,
        "auroc_error_detection": auroc,
        "aurc": aurc,
        "aurc_definition": "discrete_mean_selective_risk_binary_loss_lower_is_better",
    }


def compute_m1a_paired_diagnostics(
    initial_evals: List[Dict[str, Any]],
    alt_evals: List[Dict[str, Any]],
    avg_cost_budget_sec: Optional[float] = None,
    max_request_cost_sec: float = 30.0,
) -> Dict[str, Any]:
    """Generate M1a diagnostics: task cross-tab, two-model paired table, continuous deltas, and budget-matched offline oracle."""
    alt_by_req = {r["request_id"]: r for r in alt_evals}
    paired_rows = []
    for init_r in initial_evals:
        rid = init_r["request_id"]
        if rid in alt_by_req:
            paired_rows.append((init_r, alt_by_req[rid]))

    # 1. Same-image T-mask vs T-area cross-tab (on initial model)
    cross_counts = {"both_pass": 0, "mask_only": 0, "area_only": 0, "both_fail": 0, "thresholds_unset": 0}
    for init_r, _ in paired_rows:
        cat = init_r.get("cross_category", "thresholds_unset")
        cross_counts[cat] = cross_counts.get(cat, 0) + 1

    # 2. Two-model paired table (both_pass / corrected / degraded / both_fail)
    paired_counts = {"both_pass": 0, "corrected": 0, "degraded": 0, "both_fail": 0, "unset": 0}
    iou_deltas: List[float] = []
    area_err_deltas: List[float] = []
    cost_init_list: List[float] = []
    cost_alt_list: List[float] = []

    for init_r, alt_r in paired_rows:
        p0 = init_r.get("offline_passed")
        p1 = alt_r.get("offline_passed")
        if p0 is None or p1 is None:
            paired_counts["unset"] += 1
        elif p0 and p1:
            paired_counts["both_pass"] += 1
        elif (not p0) and p1:
            paired_counts["corrected"] += 1
        elif p0 and (not p1):
            paired_counts["degraded"] += 1
        else:
            paired_counts["both_fail"] += 1

        iou0 = init_r.get("t_mask", {}).get("iou_fg")
        iou1 = alt_r.get("t_mask", {}).get("iou_fg")
        if iou0 is not None and iou1 is not None:
            iou_deltas.append(float(iou1 - iou0))

        ae0 = init_r.get("t_area", {}).get("area_abs_error_m2")
        ae1 = alt_r.get("t_area", {}).get("area_abs_error_m2")
        if ae0 is not None and ae1 is not None:
            area_err_deltas.append(float(ae1 - ae0))

        cost_init_list.append(float(init_r.get("total_real_cost_sec", 0.0)))
        cost_alt_list.append(float(alt_r.get("total_real_cost_sec", 0.0)))

    n_valid_paired = sum(paired_counts[k] for k in ("both_pass", "corrected", "degraded", "both_fail"))
    net_gain_count = paired_counts["corrected"] - paired_counts["degraded"]
    net_gain_rate = float(net_gain_count / n_valid_paired) if n_valid_paired > 0 else None

    # 3. Budget-matched offline oracle upper bound (DIAGNOSTIC ONLY)
    oracle_info: Dict[str, Any] = {
        "warning": "DIAGNOSTIC_OFFLINE_ORACLE_ONLY_NOT_ONLINE_PERFORMANCE",
        "budget_avg_cost_sec": avg_cost_budget_sec,
        "max_request_cost_sec": max_request_cost_sec,
    }
    if n_valid_paired > 0 and paired_counts["unset"] == 0:
        n_total = len(paired_rows)
        base_pass = paired_counts["both_pass"] + paired_counts["degraded"]
        total_init_cost = float(sum(cost_init_list))
        correctable_costs: List[float] = []
        for init_r, alt_r in paired_rows:
            if (init_r.get("offline_passed") is False) and (alt_r.get("offline_passed") is True):
                c0 = float(init_r.get("total_real_cost_sec", 0.0))
                c1 = float(alt_r.get("total_real_cost_sec", 0.0))
                if c0 + c1 <= max_request_cost_sec:
                    correctable_costs.append(c1)
        correctable_costs.sort()

        if avg_cost_budget_sec is None:
            # Unconstrained by avg budget B (only per-request hard cap)
            oracle_escalations = len(correctable_costs)
            extra_cost = float(sum(correctable_costs))
        else:
            max_total_cost = float(avg_cost_budget_sec) * n_total
            rem_extra = max(0.0, max_total_cost - total_init_cost)
            oracle_escalations = 0
            extra_cost = 0.0
            for c_extra in correctable_costs:
                if extra_cost + c_extra <= rem_extra + 1e-12:
                    extra_cost += c_extra
                    oracle_escalations += 1
                else:
                    break
        oracle_G = base_pass + oracle_escalations
        oracle_info.update(
            {
                "N_paired": n_total,
                "initial_pass_count": base_pass,
                "oracle_escalated_corrections": oracle_escalations,
                "oracle_G": oracle_G,
                "oracle_S_upper_bound": float(oracle_G / n_total),
                "oracle_R": 0.0 if oracle_G > 0 else None,
                "oracle_mean_real_cost_sec": float((total_init_cost + extra_cost) / n_total),
            }
        )
    else:
        oracle_info["status"] = "unavailable_thresholds_unset_or_no_pairs"

    return {
        "N_paired": len(paired_rows),
        "task_acceptance_crosstab_initial": cross_counts,
        "two_model_paired_table": {
            **paired_counts,
            "net_gain_count": net_gain_count,
            "net_gain_rate": net_gain_rate,
        },
        "continuous_deltas_alt_minus_init": {
            "mean_delta_iou_fg": float(np.mean(iou_deltas)) if iou_deltas else None,
            "median_delta_iou_fg": float(np.median(iou_deltas)) if iou_deltas else None,
            "mean_delta_area_abs_error_m2": float(np.mean(area_err_deltas)) if area_err_deltas else None,
            "mean_initial_real_cost_sec": float(np.mean(cost_init_list)) if cost_init_list else None,
            "mean_alt_real_cost_sec": float(np.mean(cost_alt_list)) if cost_alt_list else None,
        },
        "offline_oracle_upper_bound": oracle_info,
    }


def load_gt_manifest(gt_manifest_path: Union[str, Path]) -> Dict[str, OfflineGroundTruthRecord]:
    """Load independent offline ground-truth manifest indexed by request_id or image_id."""
    path = Path(gt_manifest_path)
    records: Dict[str, OfflineGroundTruthRecord] = {}
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            d = json.loads(line)
            rec = OfflineGroundTruthRecord(
                request_id=d.get("request_id"),
                image_id=str(d["image_id"]),
                gt_mask_ref=str(d["gt_mask_ref"]),
                image_ref=str(d["image_ref"]),
                spatial_group_id=str(d["spatial_group_id"]),
                region_id=str(d.get("region_id", "unknown_region")),
                data_role=str(d.get("data_role", "unassigned")),
                valid_mask_ref=d.get("valid_mask_ref"),
                declared_resolution_m=d.get("declared_resolution_m"),
                resolution_source=d.get("resolution_source"),
                label_semantic=str(d.get("label_semantic", "unknown")),
            )
            key = rec.request_id if rec.request_id is not None else rec.image_id
            records[key] = rec
    return records


def evaluate_run_log(
    run_log_path: Union[str, Path],
    gt_manifest_path: Union[str, Path],
    protocol_cfg: Dict[str, Any],
    base_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Independent offline evaluation entry point joining run_log.jsonl with gt_manifest.jsonl."""
    gt_map = load_gt_manifest(gt_manifest_path)
    gt_base = Path(base_dir) if base_dir is not None else Path(gt_manifest_path).parent
    allow_fallback = bool(protocol_cfg.get("t_area", {}).get("allow_pixel_resolution_fallback", False))

    per_request_results: List[Dict[str, Any]] = []
    experiment_kinds = set()
    run_ids = set()

    with Path(run_log_path).open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            experiment_kinds.add(row.get("experiment_kind", "unknown"))
            run_ids.add(row.get("run_id", "unknown"))
            req_id = str(row["request_id"])
            img_id = str(row["image_id"])
            gt_rec = gt_map.get(req_id) or gt_map.get(img_id)

            base_entry = {
                "request_id": req_id,
                "image_id": img_id,
                "spatial_group_id": row["spatial_group_id"],
                "region_id": row["region_id"],
                "data_role": row["data_role"],
                "task_type": row["task_type"],
                "status": row["status"],
                "selected_artifact_id": row.get("selected_artifact_id"),
                "selected_model_id": row.get("selected_model_id"),
                "total_real_cost_sec": float(row.get("total_real_cost_sec", 0.0)),
                "total_replay_wall_sec": float(row.get("total_replay_wall_sec", 0.0)),
                "segmentation_calls_used": int(row.get("segmentation_calls_used", 0)),
                "actions_used": int(row.get("actions_used", 0)),
                "reason": row.get("reason", ""),
                "has_ground_truth": gt_rec is not None,
            }

            if gt_rec is None:
                base_entry["offline_passed"] = None
                base_entry["evaluation_note"] = "no_ground_truth_available_cannot_claim_quality"
                per_request_results.append(base_entry)
                continue

            sel_aid = row.get("selected_artifact_id")
            mask_ref_to_eval = row.get("delivered_mask_ref") or row.get("candidate_mask_ref")
            if mask_ref_to_eval and row["status"] != TerminalStatus.NEEDS_CLARIFICATION.value:
                _, valid_mask, spatial_meta = read_image_and_spatial_meta(
                    image_ref=gt_rec.image_ref,
                    base_dir=gt_base,
                    valid_mask_ref=gt_rec.valid_mask_ref,
                    declared_resolution_m=gt_rec.declared_resolution_m,
                    resolution_source=gt_rec.resolution_source,
                    allow_pixel_resolution_fallback=allow_fallback,
                    label_semantic=gt_rec.label_semantic,
                )
                gt_mask = read_2d_array(gt_rec.gt_mask_ref, base_dir=gt_base)
                pred_mask = read_2d_array(mask_ref_to_eval, base_dir=gt_base)
                chk_map = row.get("checks_by_artifact", {})
                checks_passed = bool(chk_map.get(sel_aid, {}).get("passed", True)) if sel_aid else True

                eval_detail = evaluate_artifact_against_gt(
                    task_type=row["task_type"],
                    pred_mask=pred_mask,
                    gt_mask=gt_mask,
                    valid_mask=valid_mask,
                    pixel_area_m2=spatial_meta.pixel_area_m2,
                    area_authority=spatial_meta.area_authority,
                    checks_passed=checks_passed,
                    protocol_cfg=protocol_cfg,
                )
                base_entry.update(
                    {
                        "has_evaluated_artifact": True,
                        "offline_passed": eval_detail["task_passed"],
                        "cross_category": eval_detail["cross_category"],
                        "is_empty_gt": eval_detail["is_empty_gt"],
                        "t_mask": eval_detail["t_mask"],
                        "t_area": eval_detail["t_area"],
                    }
                )
            else:
                base_entry.update(
                    {
                        "has_evaluated_artifact": False,
                        "offline_passed": False if row["status"] == TerminalStatus.ACCEPTED.value else None,
                        "cross_category": None,
                        "is_empty_gt": None,
                    }
                )

            # Attach selected online evidence scores for fixed-artifact ranking diagnostics
            ev_map = row.get("evidence_by_artifact", {})
            if sel_aid and sel_aid in ev_map:
                base_entry["selected_evidence"] = ev_map[sel_aid]
            per_request_results.append(base_entry)

    # Fixed-artifact risk ranking diagnostics (on all evaluated non-clarification artifacts)
    ranking_diagnostics: Dict[str, Any] = {}
    for score_key, extract_fn in (
        ("sdc_original", lambda ev: ev.get("sdc_original")),
        ("neg_mean_entropy", lambda ev: (1.0 - ev["mean_entropy"]) if ev.get("mean_entropy") is not None else None),
    ):
        for subset_name, subset_filter in (
            ("all_evaluated", lambda r: True),
            ("non_empty_gt", lambda r: r.get("is_empty_gt") is False),
        ):
            sc_list: List[float] = []
            loss_list: List[int] = []
            for r in per_request_results:
                if (
                    r["status"] != TerminalStatus.NEEDS_CLARIFICATION.value
                    and r.get("has_evaluated_artifact")
                    and r.get("offline_passed") is not None
                    and subset_filter(r)
                    and "selected_evidence" in r
                ):
                    val = extract_fn(r["selected_evidence"])
                    if val is not None:
                        sc_list.append(float(val))
                        loss_list.append(0 if r["offline_passed"] else 1)
            ranking_diagnostics[f"{score_key}__{subset_name}"] = compute_ranking_metrics(sc_list, loss_list)

    no_artifact_count = sum(
        1
        for r in per_request_results
        if r["status"] != TerminalStatus.NEEDS_CLARIFICATION.value and not r.get("has_evaluated_artifact")
    )

    # Stratifications: overall, by task_type, by region_id (with macro & worst), by empty vs non-empty
    overall = compute_delivery_metrics(per_request_results)
    by_task: Dict[str, Any] = {}
    for tt in sorted({r["task_type"] for r in per_request_results}):
        by_task[tt] = compute_delivery_metrics([r for r in per_request_results if r["task_type"] == tt])

    by_region: Dict[str, Any] = {}
    region_S_vals: List[float] = []
    region_R_vals: List[float] = []
    for reg in sorted({r["region_id"] for r in per_request_results}):
        m = compute_delivery_metrics([r for r in per_request_results if r["region_id"] == reg])
        by_region[reg] = m
        if m["S_auto_correct_rate"] is not None:
            region_S_vals.append(m["S_auto_correct_rate"])
        if m["R_accepted_error_rate"] is not None:
            region_R_vals.append(m["R_accepted_error_rate"])

    region_summary = {
        "region_count": len(by_region),
        "macro_avg_S": float(np.mean(region_S_vals)) if region_S_vals else None,
        "worst_region_S": float(np.min(region_S_vals)) if region_S_vals else None,
        "macro_avg_R": float(np.mean(region_R_vals)) if region_R_vals else None,
        "worst_region_R": float(np.max(region_R_vals)) if region_R_vals else None,
    }

    empty_subset = [r for r in per_request_results if r.get("is_empty_gt") is True]
    non_empty_subset = [r for r in per_request_results if r.get("is_empty_gt") is False]

    return {
        "evaluator_version": EVALUATOR_VERSION,
        "run_ids": sorted(run_ids),
        "experiment_kinds": sorted(experiment_kinds),
        "thresholds_frozen": bool(protocol_cfg.get("thresholds_frozen", False)),
        "overall": overall,
        "by_task": by_task,
        "by_region": by_region,
        "region_summary": region_summary,
        "empty_scene_summary": compute_delivery_metrics(empty_subset) if empty_subset else None,
        "non_empty_scene_summary": compute_delivery_metrics(non_empty_subset) if non_empty_subset else None,
        "no_artifact_count_in_main": no_artifact_count,
        "fixed_artifact_ranking": ranking_diagnostics,
        "per_request": per_request_results,
    }
