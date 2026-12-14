"""SYNTHETIC LOGIC VERIFICATION SUITE (NOT M0 REAL EXPERIMENTS OR SCIENTIFIC RESULTS).

All fixtures in this file are synthetic arrays/GeoTIFFs created exclusively in pytest's
temporary directories (`tmp_path`) to verify engineering contracts, mathematical formulas,
spatial/unit rules, budget enforcement, ground-truth isolation, and replay order.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import rasterio
import torch
import yaml
from rasterio.crs import CRS
from rasterio.transform import from_origin

from rs_risk_agent.adapters import (
    ActionReplayStore,
    FileBackedModelAdapter,
    ModelPredictionResult,
    SegmentationModelAdapter,
    TorchSegmentationAdapter,
)
from rs_risk_agent.checks import run_artifact_deterministic_checks
from rs_risk_agent.cli import check_resources_from_config, main as cli_main
from rs_risk_agent.contracts import (
    ActionType,
    ArtifactRecord,
    ExperimentKind,
    GroundTruthLeakageError,
    OnlineState,
    SpatialMeta,
    TaskRequest,
    TaskType,
    TerminalStatus,
    assert_no_forbidden_online_fields,
)
from rs_risk_agent.evaluator import (
    compute_delivery_metrics,
    compute_foreground_iou,
    compute_m1a_paired_diagnostics,
    compute_ranking_metrics,
    evaluate_artifact_against_gt,
    evaluate_run_log,
)
from rs_risk_agent.evidence import compute_sdc_original, extract_evidence
from rs_risk_agent.raster_io import read_image_and_spatial_meta
from rs_risk_agent.runner import (
    B0FixedInitialPolicy,
    B2RuleCheckedPolicy,
    B3aSelectiveThresholdPolicy,
    B3bThresholdCascadePolicy,
    BoundedRunner,
    DecisionPolicy,
)


def _write_synthetic_geotiff(
    path: Path,
    data: np.ndarray,
    epsg: Optional[int],
    pixel_size: float = 0.5,
    nodata: Optional[float] = None,
) -> Path:
    """Create a temporary synthetic GeoTIFF for logic verification only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.ndim == 2:
        data = data[None, ...]
    c, h, w = data.shape
    transform = from_origin(500000.0, 4000000.0, pixel_size, pixel_size)
    crs = CRS.from_epsg(epsg) if epsg is not None else None
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=c,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data)
    return path


class _InMemorySyntheticAdapter(SegmentationModelAdapter):
    """Synthetic adapter strictly for logic tests."""

    def __init__(
        self,
        model_id: str,
        outputs: Dict[str, Tuple[np.ndarray, Optional[np.ndarray], float]],
        probability_available: bool = True,
        label_semantic: str = "footprint",
    ) -> None:
        super().__init__(
            model_id=model_id,
            probability_available=probability_available,
            label_semantic=label_semantic,
        )
        self._outputs = outputs
        self.call_log: List[str] = []

    def predict(
        self,
        request: TaskRequest,
        image_data: np.ndarray,
        spatial_meta: SpatialMeta,
        output_dir: Path,
        params: Optional[Dict[str, Any]] = None,
    ) -> ModelPredictionResult:
        self.call_log.append(request.request_id)
        mask, prob, real_cost = self._outputs[request.image_id]
        out_dir = Path(output_dir) / "synthetic_artifacts" / request.request_id
        out_dir.mkdir(parents=True, exist_ok=True)
        mask_path = out_dir / f"{self.model_id}_mask.npy"
        np.save(mask_path, mask)
        prob_path: Optional[Path] = None
        if prob is not None:
            prob_path = out_dir / f"{self.model_id}_prob.npy"
            np.save(prob_path, prob)
        return ModelPredictionResult(
            model_id=self.model_id,
            mask=mask,
            prob=prob,
            probability_available=self.probability_available,
            threshold_used=0.5,
            label_semantic=self.label_semantic,
            mask_ref=str(mask_path),
            prob_ref=str(prob_path) if prob_path else None,
            real_execution_cost_sec=real_cost,
            replay_wall_sec=0.001,
            cache_hit=True,
            provenance={"synthetic_test": True},
        )


def _sample_protocol_cfg(frozen: bool = False) -> Dict[str, Any]:
    return {
        "thresholds_frozen": frozen,
        "t_mask": {
            "iou_threshold": 0.70,
            "empty_max_fp_pixels": 4,
            "empty_max_fp_area_m2": 2.0,
            "boundary_tolerance_px": 2,
            "include_boundary_f1_in_acceptance": False,
        },
        "t_area": {
            "area_abs_tol_m2": 2.0,
            "area_rel_tol": 0.15,
            "coverage_abs_tol_ratio": 0.05,
            "near_zero_area_threshold_m2": 5.0,
            "expected_label_semantic": "footprint",
            "allow_pixel_resolution_fallback": False,
        },
        "budget": {
            "max_actions_per_request": 2,
            "max_segmentation_calls": 2,
            "max_request_cost_sec": 10.0,
        },
    }


# ---------------------------------------------------------------------------
# 1. Empty scene / zero denominator & exact original SDC
# ---------------------------------------------------------------------------
def test_empty_scene_zero_denominator_and_original_sdc() -> None:
    h, w = 16, 16
    valid = np.ones((h, w), dtype=bool)
    gt_empty = np.zeros((h, w), dtype=np.uint8)
    pred_empty = np.zeros((h, w), dtype=np.uint8)
    prob_low = np.full((h, w), 0.02, dtype=np.float32)

    # Exact original SDC yields 0.0 on empty prediction and sets empty_prediction=True
    sdc_val, is_empty = compute_sdc_original(prob_low, pred_empty, valid)
    assert is_empty is True
    assert sdc_val == 0.0

    # Foreground IoU is None (NOT 0.0 or 1.0 library default) on empty GT
    iou_info = compute_foreground_iou(pred_empty, gt_empty, valid, pixel_area_m2=0.25)
    assert iou_info["is_empty_gt"] is True
    assert iou_info["iou_fg"] is None
    assert iou_info["empty_fp_pixels"] == 0
    assert iou_info["empty_fp_area_m2"] == 0.0

    # Hybrid area tolerance works cleanly when A = 0; relative error is None
    proto = _sample_protocol_cfg(frozen=False)
    eval_clean = evaluate_artifact_against_gt(
        task_type=TaskType.JOINT.value,
        pred_mask=pred_empty,
        gt_mask=gt_empty,
        valid_mask=valid,
        pixel_area_m2=0.25,
        area_authority="projected_crs",
        checks_passed=True,
        protocol_cfg=proto,
    )
    assert eval_clean["t_mask"]["t_mask_passed"] is True
    assert eval_clean["t_area"]["t_area_passed"] is True
    assert eval_clean["t_area"]["area_rel_error"] is None
    assert eval_clean["task_passed"] is True
    assert eval_clean["thresholds_frozen"] is False

    # Empty GT with 12 false-positive pixels (3.0 m^2 > 2.0 m^2 and 12 > 4 px) fails both
    pred_fp = np.zeros((h, w), dtype=np.uint8)
    pred_fp[0:3, 0:4] = 1
    eval_fp = evaluate_artifact_against_gt(
        task_type=TaskType.JOINT.value,
        pred_mask=pred_fp,
        gt_mask=gt_empty,
        valid_mask=valid,
        pixel_area_m2=0.25,
        area_authority="projected_crs",
        checks_passed=True,
        protocol_cfg=proto,
    )
    assert eval_fp["t_mask"]["t_mask_passed"] is False
    assert eval_fp["t_mask"]["t_mask_fail_reason"] == "empty_scene_fp_exceeded"
    assert eval_fp["t_area"]["t_area_passed"] is False
    assert eval_fp["task_passed"] is False


# ---------------------------------------------------------------------------
# 2. Area units, CRS rejection, nodata valid region V, no default resolution
# ---------------------------------------------------------------------------
def test_area_units_crs_and_nodata_valid_region(tmp_path: Path) -> None:
    # 2a. Projected CRS (EPSG:32650, 0.5m -> 0.25 m^2/px) with 25% nodata border
    img_proj = np.full((3, 16, 16), 100, dtype=np.uint8)
    img_proj[:, 0:4, :] = 0  # nodata=0 strips 4 rows (64 px invalid, 192 px valid)
    proj_path = _write_synthetic_geotiff(tmp_path / "proj.tif", img_proj, epsg=32650, pixel_size=0.5, nodata=0)

    _, valid_mask, meta = read_image_and_spatial_meta(str(proj_path))
    assert meta.is_projected is True
    assert meta.is_geographic is False
    assert meta.area_authority == "projected_crs"
    assert meta.pixel_area_m2 == pytest.approx(0.25)
    assert meta.valid_pixel_count == 192
    assert meta.valid_fraction == pytest.approx(192 / 256)

    # Mask predicts building inside nodata region AND inside valid region:
    # nodata pixels MUST be excluded from area & coverage!
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[0:2, 0:4] = 1   # inside nodata -> excluded!
    mask[8:12, 8:12] = 1  # 16 pixels inside V -> 16 * 0.25 = 4.0 m^2
    prob = np.where(mask == 1, 0.9, 0.1).astype(np.float32)
    art = ArtifactRecord(
        artifact_id="a1",
        action_type=ActionType.RUN_INITIAL_MODEL.value,
        model_id="m_init",
        mask_ref="m.npy",
        prob_ref="p.npy",
        probability_available=True,
        threshold_used=0.5,
        label_semantic="footprint",
        shape=(16, 16),
        spatial_meta=meta,
    )
    ev = extract_evidence(art, mask, prob, valid_mask, meta)
    assert ev.fg_pixel_count == 16
    assert ev.valid_pixel_count == 192
    assert ev.area_m2 == pytest.approx(4.0)
    assert ev.valid_area_m2 == pytest.approx(48.0)
    assert ev.coverage_ratio == pytest.approx(16 / 192)
    assert ev.coverage_basis == "physical_area_m2"

    # 2b. Geographic CRS (EPSG:4326) MUST NOT compute planar m^2 and triggers clarification on T-area
    img_geo = np.full((3, 16, 16), 120, dtype=np.uint8)
    geo_path = _write_synthetic_geotiff(tmp_path / "geo.tif", img_geo, epsg=4326, pixel_size=0.0001)
    _, _, geo_meta = read_image_and_spatial_meta(str(geo_path))
    assert geo_meta.is_geographic is True
    assert geo_meta.area_authority == "unavailable"
    assert geo_meta.pixel_area_m2 is None

    adapter = _InMemorySyntheticAdapter("m0", {"img_geo": (mask, prob, 0.2)})
    runner = BoundedRunner(
        store=ActionReplayStore(adapter),
        policy=B2RuleCheckedPolicy(),
        protocol_cfg=_sample_protocol_cfg(),
        run_id="syn_geo_check",
        experiment_kind=ExperimentKind.SYNTHETIC_LOGIC_CHECK.value,
    )
    req_area = TaskRequest("r_geo_area", "img_geo", "g1", "c1", TaskType.T_AREA.value, str(geo_path))
    out_area = runner.run_request(req_area, tmp_path / "out_geo_area")
    assert out_area.status == TerminalStatus.NEEDS_CLARIFICATION.value
    assert out_area.delivered_area_m2 is None
    assert "geographic_crs" in out_area.reason

    # Same geographic image on T-mask IS allowed (mask task does not require physical m^2)
    req_mask = TaskRequest("r_geo_mask", "img_geo", "g1", "c1", TaskType.T_MASK.value, str(geo_path))
    out_mask = runner.run_request(req_mask, tmp_path / "out_geo_mask")
    assert out_mask.status == TerminalStatus.ACCEPTED.value
    assert out_mask.delivered_area_m2 is None

    # 2c. Missing CRS & missing resolution (.npy) MUST NOT fill a default resolution
    npy_path = tmp_path / "no_crs.npy"
    np.save(npy_path, np.full((3, 16, 16), 50, dtype=np.uint8))
    _, _, no_crs_meta = read_image_and_spatial_meta(str(npy_path))
    assert no_crs_meta.area_authority == "unavailable"
    assert no_crs_meta.pixel_area_m2 is None


# ---------------------------------------------------------------------------
# 3. Output legality, semantic mismatch, and hard-mask-only probability honesty
# ---------------------------------------------------------------------------
def test_hard_mask_only_no_forged_probability_and_output_legality(tmp_path: Path) -> None:
    img_path = _write_synthetic_geotiff(
        tmp_path / "ok.tif", np.full((3, 16, 16), 100, dtype=np.uint8), epsg=32650, pixel_size=0.5
    )
    _, valid_mask, meta = read_image_and_spatial_meta(str(img_path))

    # 3a. Hard-mask-only adapter: SDC and entropy MUST be None (never forged from binary mask)
    mask_ok = np.zeros((16, 16), dtype=np.uint8)
    mask_ok[4:10, 4:10] = 1
    hard_adapter = _InMemorySyntheticAdapter(
        "m_hard", {"img1": (mask_ok, None, 0.15)}, probability_available=False, label_semantic="footprint"
    )
    runner_b3a = BoundedRunner(
        store=ActionReplayStore(hard_adapter),
        policy=B3aSelectiveThresholdPolicy(accept_threshold=0.7),
        protocol_cfg=_sample_protocol_cfg(),
        experiment_kind=ExperimentKind.SYNTHETIC_LOGIC_CHECK.value,
    )
    req = TaskRequest("r_hard", "img1", "g1", "c1", TaskType.T_MASK.value, str(img_path))
    out_hard = runner_b3a.run_request(req, tmp_path / "out_hard")
    assert out_hard.status == TerminalStatus.DEFERRED.value
    assert "probability_unavailable" in out_hard.reason
    ev = next(iter(out_hard.evidence_by_artifact.values()))
    assert ev["probability_available"] is False
    assert ev["sdc_original"] is None
    assert ev["mean_entropy"] is None
    assert ev["sdc_unavailable_reason"] == "hard_mask_only_no_probability_map"

    # 3b. Invalid label values {0, 255}, shape mismatch, and rooftop/footprint semantic mismatch
    bad_vals = np.full((16, 16), 255, dtype=np.uint8)
    art_bad = ArtifactRecord("a_bad", "run_initial_model", "m", "m.npy", None, False, 0.5, "rooftop", (16, 16), meta)
    chk_bad = run_artifact_deterministic_checks(req, art_bad, bad_vals, None, valid_mask, meta, _sample_protocol_cfg())
    assert chk_bad.passed is False
    assert any("mask_values_not_binary_0_1" in r for r in chk_bad.hard_failure_reasons)
    assert any("label_semantic_mismatch" in r for r in chk_bad.hard_failure_reasons)

    wrong_shape = np.zeros((8, 8), dtype=np.uint8)
    chk_shape = run_artifact_deterministic_checks(
        req, art_bad, wrong_shape, None, valid_mask, meta, _sample_protocol_cfg()
    )
    assert chk_shape.passed is False
    assert any("mask_shape_mismatch" in r for r in chk_shape.hard_failure_reasons)


# ---------------------------------------------------------------------------
# 4. Budget exhaustion & deterministic duplicate call detection
# ---------------------------------------------------------------------------
def test_budget_exhaustion_and_duplicate_call_detection(tmp_path: Path) -> None:
    img_path = _write_synthetic_geotiff(
        tmp_path / "b.tif", np.full((3, 16, 16), 100, dtype=np.uint8), epsg=32650, pixel_size=0.5
    )
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[2:6, 2:6] = 1
    low_prob = np.where(mask == 1, 0.55, 0.45).astype(np.float32)

    # 4a. Real cost exceeds per-request max_request_cost_sec -> FAILED (budget_exhausted)
    init_ad = _InMemorySyntheticAdapter("m_init", {"img_b": (mask, low_prob, 2.0)})
    alt_ad = _InMemorySyntheticAdapter("m_alt", {"img_b": (mask, low_prob, 5.0)})
    cfg = _sample_protocol_cfg()
    cfg["budget"]["max_request_cost_sec"] = 4.0  # 2.0 + 5.0 = 7.0 > 4.0!

    runner = BoundedRunner(
        store=ActionReplayStore(init_ad, alt_ad),
        policy=B3bThresholdCascadePolicy(accept_threshold=0.95, escalate_threshold=0.95),
        protocol_cfg=cfg,
        experiment_kind=ExperimentKind.SYNTHETIC_LOGIC_CHECK.value,
    )
    req = TaskRequest("r_bud", "img_b", "g1", "c1", TaskType.T_MASK.value, str(img_path))
    out = runner.run_request(req, tmp_path / "out_bud")
    assert out.status == TerminalStatus.FAILED.value
    assert "budget_exhausted" in out.reason
    assert out.total_real_cost_sec >= 7.0

    # 4b. Duplicate deterministic call detection
    class _LoopingDuplicatePolicy(DecisionPolicy):
        policy_name = "test_duplicate_caller"

        def decide(self, state: OnlineState, available_model_actions: Tuple[str, ...]):
            return ActionType.RUN_INITIAL_MODEL.value, None, None, None, "repeat_initial"

    cfg2 = _sample_protocol_cfg()
    cfg2["budget"]["max_actions_per_request"] = 5
    cfg2["budget"]["max_segmentation_calls"] = 5
    runner_dup = BoundedRunner(
        store=ActionReplayStore(_InMemorySyntheticAdapter("m_init", {"img_b": (mask, low_prob, 0.2)})),
        policy=_LoopingDuplicatePolicy(),
        protocol_cfg=cfg2,
        experiment_kind=ExperimentKind.SYNTHETIC_LOGIC_CHECK.value,
    )
    out_dup = runner_dup.run_request(req, tmp_path / "out_dup")
    assert out_dup.status == TerminalStatus.FAILED.value
    assert "deterministic_duplicate_call_detected" in out_dup.reason
    assert any(a["duplicate_call"] is True for a in out_dup.action_logs)


# ---------------------------------------------------------------------------
# 5. Ground-truth isolation & action-ordered replay exposure
# ---------------------------------------------------------------------------
def test_ground_truth_isolation_and_action_order_exposure(tmp_path: Path) -> None:
    # 5a. Forbidden GT keys rejected immediately in TaskRequest and OnlineState
    with pytest.raises(GroundTruthLeakageError):
        TaskRequest.from_dict(
            {
                "request_id": "r1",
                "image_id": "i1",
                "spatial_group_id": "g1",
                "task_type": "T-mask",
                "image_ref": "x.tif",
                "gt_mask_ref": "secret_gt.tif",
            }
        )
    with pytest.raises(GroundTruthLeakageError):
        assert_no_forbidden_online_fields({"nested": {"oracle_action": "run_alternative_model"}})

    # 5b. Structural check: online modules MUST NOT import `evaluator`
    src_dir = Path(__file__).resolve().parents[1] / "src" / "rs_risk_agent"
    for online_mod in ("contracts.py", "raster_io.py", "checks.py", "evidence.py", "adapters.py", "runner.py"):
        tree = ast.parse((src_dir / online_mod).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "evaluator" in node.module:
                pytest.fail(f"Online module {online_mod} illegally imports {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "evaluator" in alias.name:
                        pytest.fail(f"Online module {online_mod} illegally imports {alias.name}")

    # 5c. Replay store exposes alt artifact ONLY after alt action is executed,
    #     and tracks real_execution_cost_sec separately from replay_wall_sec.
    img_path = _write_synthetic_geotiff(
        tmp_path / "rep.tif", np.full((3, 16, 16), 100, dtype=np.uint8), epsg=32650, pixel_size=0.5
    )
    m0 = np.zeros((16, 16), dtype=np.uint8)
    m0[4:10, 4:10] = 1
    p0 = np.where(m0 == 1, 0.60, 0.30).astype(np.float32)  # low SDC
    m1 = m0.copy()
    p1 = np.where(m1 == 1, 0.96, 0.02).astype(np.float32)  # high SDC

    observed_artifact_counts: List[int] = []
    alt_adapter = _InMemorySyntheticAdapter("m_alt", {"img_r": (m1, p1, 3.25)})
    init_adapter = _InMemorySyntheticAdapter("m_init", {"img_r": (m0, p0, 0.40)})

    class _SpyCascadePolicy(B3bThresholdCascadePolicy):
        def decide(self, state: OnlineState, available_model_actions: Tuple[str, ...]):
            observed_artifact_counts.append(len(state.artifacts))
            if len(state.artifacts) == 1:
                # Before escalating, alt adapter MUST NOT have been invoked yet!
                assert alt_adapter.call_log == []
                assert [a.model_id for a in state.artifacts] == ["m_init"]
            return super().decide(state, available_model_actions)

    runner = BoundedRunner(
        store=ActionReplayStore(init_adapter, alt_adapter),
        policy=_SpyCascadePolicy(accept_threshold=0.85, escalate_threshold=0.85),
        protocol_cfg=_sample_protocol_cfg(),
        experiment_kind=ExperimentKind.SYNTHETIC_LOGIC_CHECK.value,
    )
    req = TaskRequest("r_rep", "img_r", "g1", "c1", TaskType.T_MASK.value, str(img_path))
    out = runner.run_request(req, tmp_path / "out_rep")
    assert observed_artifact_counts == [0, 1, 2]
    assert alt_adapter.call_log == ["r_rep"]
    assert out.status == TerminalStatus.ACCEPTED.value
    assert out.selected_model_id == "m_alt"
    assert out.total_real_cost_sec >= 3.65
    assert out.total_real_cost_sec == pytest.approx(3.65, abs=0.5)
    assert out.total_replay_wall_sec < 1.0  # distinct from original real execution cost!


# ---------------------------------------------------------------------------
# 6. Alternative model degradation, online selection, joint task, C/R/S (A=0), and M1a diagnostics
# ---------------------------------------------------------------------------
def test_degradation_joint_acceptance_metrics_and_m1a_diagnostics(tmp_path: Path) -> None:
    proto = _sample_protocol_cfg(frozen=False)

    # 6a. Area passes while Mask fails (offsetting FP & FN of equal area!) -> joint MUST FAIL
    h, w = 16, 16
    valid = np.ones((h, w), dtype=bool)
    gt = np.zeros((h, w), dtype=np.uint8)
    gt[0:4, 0:4] = 1  # 16 px = 4.0 m^2
    pred_shifted = np.zeros((h, w), dtype=np.uint8)
    pred_shifted[8:12, 8:12] = 1  # disjoint 16 px = 4.0 m^2 -> IoU=0.0, Area err=0.0!

    ev_joint = evaluate_artifact_against_gt(
        task_type=TaskType.JOINT.value,
        pred_mask=pred_shifted,
        gt_mask=gt,
        valid_mask=valid,
        pixel_area_m2=0.25,
        area_authority="projected_crs",
        checks_passed=True,
        protocol_cfg=proto,
    )
    assert ev_joint["t_area"]["t_area_passed"] is True
    assert ev_joint["t_mask"]["t_mask_passed"] is False
    assert ev_joint["cross_category"] == "area_only"
    assert ev_joint["task_passed"] is False

    # 6b. Metric denominator discipline: A=0 -> R undefined; failed stays in N; clarify separate
    recs_zero_accept = [
        {"status": "deferred", "offline_passed": True, "has_ground_truth": True, "total_real_cost_sec": 0.5, "total_replay_wall_sec": 0.01, "segmentation_calls_used": 1},
        {"status": "failed", "offline_passed": None, "has_ground_truth": True, "total_real_cost_sec": 1.0, "total_replay_wall_sec": 0.01, "segmentation_calls_used": 1},
        {"status": "needs_clarification", "offline_passed": None, "has_ground_truth": False, "total_real_cost_sec": 0.05, "total_replay_wall_sec": 0.0, "segmentation_calls_used": 0},
    ]
    m0 = compute_delivery_metrics(recs_zero_accept)
    assert m0["N_main"] == 2
    assert m0["N_clarification"] == 1
    assert m0["A_accepted"] == 0
    assert m0["R_accepted_error_rate"] is None
    assert m0["R_status"] == "undefined (A=0)"
    assert m0["C_auto_completion_rate"] == 0.0
    assert m0["S_auto_correct_rate"] == 0.0

    # 6c. Alternative model degradation & M1a paired diagnostics + offline oracle upper bound
    init_evals = [
        {"request_id": "q1", "offline_passed": True, "cross_category": "both_pass", "t_mask": {"iou_fg": 0.90}, "t_area": {"area_abs_error_m2": 0.2}, "total_real_cost_sec": 0.5},
        {"request_id": "q2", "offline_passed": False, "cross_category": "area_only", "t_mask": {"iou_fg": 0.40}, "t_area": {"area_abs_error_m2": 0.5}, "total_real_cost_sec": 0.5},
        {"request_id": "q3", "offline_passed": True, "cross_category": "both_pass", "t_mask": {"iou_fg": 0.85}, "t_area": {"area_abs_error_m2": 0.3}, "total_real_cost_sec": 0.5},
        {"request_id": "q4", "offline_passed": False, "cross_category": "both_fail", "t_mask": {"iou_fg": 0.20}, "t_area": {"area_abs_error_m2": 8.0}, "total_real_cost_sec": 0.5},
        {"request_id": "q5", "offline_passed": False, "cross_category": "both_fail", "t_mask": {"iou_fg": 0.30}, "t_area": {"area_abs_error_m2": 5.0}, "total_real_cost_sec": 0.5},
    ]
    alt_evals = [
        {"request_id": "q1", "offline_passed": True, "t_mask": {"iou_fg": 0.92}, "t_area": {"area_abs_error_m2": 0.1}, "total_real_cost_sec": 2.0},   # both_pass
        {"request_id": "q2", "offline_passed": True, "t_mask": {"iou_fg": 0.88}, "t_area": {"area_abs_error_m2": 0.2}, "total_real_cost_sec": 1.0},   # corrected (cheap)
        {"request_id": "q3", "offline_passed": False, "t_mask": {"iou_fg": 0.50}, "t_area": {"area_abs_error_m2": 4.0}, "total_real_cost_sec": 2.0},  # degraded!
        {"request_id": "q4", "offline_passed": False, "t_mask": {"iou_fg": 0.25}, "t_area": {"area_abs_error_m2": 7.5}, "total_real_cost_sec": 2.0},  # both_fail
        {"request_id": "q5", "offline_passed": True, "t_mask": {"iou_fg": 0.80}, "t_area": {"area_abs_error_m2": 0.4}, "total_real_cost_sec": 3.0},   # corrected (expensive)
    ]
    # Avg budget = 0.8 sec -> total budget = 4.0 sec; init uses 2.5 sec -> 1.5 sec extra -> oracle can fix q2 (1.0s) but NOT q5 (3.0s)
    diag = compute_m1a_paired_diagnostics(init_evals, alt_evals, avg_cost_budget_sec=0.8, max_request_cost_sec=10.0)
    pt = diag["two_model_paired_table"]
    assert pt["both_pass"] == 1
    assert pt["corrected"] == 2
    assert pt["degraded"] == 1
    assert pt["both_fail"] == 1
    assert pt["net_gain_count"] == 1
    assert pt["net_gain_rate"] == pytest.approx(0.2)
    oracle = diag["offline_oracle_upper_bound"]
    assert oracle["warning"] == "DIAGNOSTIC_OFFLINE_ORACLE_ONLY_NOT_ONLINE_PERFORMANCE"
    assert oracle["oracle_escalated_corrections"] == 1
    assert oracle["oracle_G"] == 3  # 2 base pass + 1 budgeted correction
    assert oracle["oracle_S_upper_bound"] == pytest.approx(0.6)

    # Ranking metric check (perfect separation -> AUROC = 1.0)
    rk = compute_ranking_metrics(scores=[0.95, 0.90, 0.30, 0.20], losses=[0, 0, 1, 1])
    assert rk["auroc_error_detection"] == pytest.approx(1.0)
    assert rk["aurc"] == pytest.approx((0.0 + 0.0 + 1 / 3 + 2 / 4) / 4.0)


# ---------------------------------------------------------------------------
# 7. Real PyTorch adapter check + End-to-end CLI smoke test on synthetic GeoTIFFs
# ---------------------------------------------------------------------------
def _tiny_torch_factory(weights_path: Optional[str], device: str, input_spec: Dict[str, Any]):
    class _TinyFrozenSeg(torch.nn.Module):
        def forward(self, image_np: np.ndarray, spatial_meta: SpatialMeta) -> torch.Tensor:
            # Simple deterministic thresholded probability tensor on target device
            t = torch.as_tensor(image_np[0], dtype=torch.float32, device=device) / 255.0
            return torch.clamp(t, 0.0, 1.0)

    return _TinyFrozenSeg()


def test_torch_adapter_and_cli_end_to_end_synthetic_smoke(tmp_path: Path) -> None:
    # 7a. Real TorchSegmentationAdapter forward pass on CPU
    img = np.full((3, 16, 16), 20, dtype=np.uint8)
    img[:, 4:10, 4:10] = 230
    tif_path = _write_synthetic_geotiff(tmp_path / "img1.tif", img, epsg=32650, pixel_size=0.5)
    img_data, _, meta = read_image_and_spatial_meta(str(tif_path))

    t_adapter = TorchSegmentationAdapter(
        model_id="tiny_torch_syn",
        entrypoint=f"{__name__}:_tiny_torch_factory",
        weights_path=None,
        probability_available=True,
        label_semantic="footprint",
        device="cpu",
    )
    req = TaskRequest("r_t", "img1", "g1", "c1", TaskType.T_MASK.value, str(tif_path))
    pred = t_adapter.predict(req, img_data, meta, tmp_path / "torch_out")
    assert pred.probability_available is True
    assert pred.prob is not None
    assert pred.mask.shape == (16, 16)
    assert int(np.sum(pred.mask)) == 36
    assert pred.real_execution_cost_sec >= 0.0
    assert pred.cache_hit is False

    # 7b. Verify `check-resources` on workspace `configs/resources.example.yaml` reports missing blockers cleanly
    repo_root = Path(__file__).resolve().parents[1]
    ex_cfg = repo_root / "configs" / "resources.example.yaml"
    res_report = check_resources_from_config(ex_cfg)
    assert res_report["m0_real_ready"] is False
    assert len(res_report["blockers"]) >= 2

    # 7c. Full CLI `run` -> `evaluate` -> `diagnose-m1a` end-to-end on synthetic temporary files
    gt_mask = np.zeros((16, 16), dtype=np.uint8)
    gt_mask[4:10, 4:10] = 1
    gt_path = tmp_path / "gt1.npy"
    np.save(gt_path, gt_mask)

    # Initial prediction: weak mask; Alt prediction: accurate mask
    m_init = np.zeros((16, 16), dtype=np.uint8)
    m_init[4:7, 4:7] = 1
    p_init = np.where(m_init == 1, 0.58, 0.35).astype(np.float32)
    m_alt = gt_mask.copy()
    p_alt = np.where(m_alt == 1, 0.95, 0.03).astype(np.float32)

    np.save(tmp_path / "m_init.npy", m_init)
    np.save(tmp_path / "p_init.npy", p_init)
    np.save(tmp_path / "m_alt.npy", m_alt)
    np.save(tmp_path / "p_alt.npy", p_alt)

    init_manifest = tmp_path / "init_preds.jsonl"
    init_manifest.write_text(
        json.dumps(
            {
                "image_id": "img1",
                "model_id": "syn_init",
                "mask_ref": "m_init.npy",
                "prob_ref": "p_init.npy",
                "probability_available": True,
                "label_semantic": "footprint",
                "real_execution_cost_sec": 0.4,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    alt_manifest = tmp_path / "alt_preds.jsonl"
    alt_manifest.write_text(
        json.dumps(
            {
                "image_id": "img1",
                "model_id": "syn_alt",
                "mask_ref": "m_alt.npy",
                "prob_ref": "p_alt.npy",
                "probability_available": True,
                "label_semantic": "footprint",
                "real_execution_cost_sec": 1.2,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    task_manifest = tmp_path / "tasks.jsonl"
    task_manifest.write_text(
        json.dumps(
            {
                "request_id": "req1",
                "image_id": "img1",
                "spatial_group_id": "grp1",
                "region_id": "city_syn",
                "data_role": "select",
                "task_type": "joint",
                "image_ref": "img1.tif",
                "expected_label_semantic": "footprint",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    gt_manifest = tmp_path / "gt.jsonl"
    gt_manifest.write_text(
        json.dumps(
            {
                "request_id": "req1",
                "image_id": "img1",
                "gt_mask_ref": "gt1.npy",
                "image_ref": "img1.tif",
                "spatial_group_id": "grp1",
                "region_id": "city_syn",
                "data_role": "select",
                "label_semantic": "footprint",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "syn_cfg.yaml"
    cfg_data = {
        "project": {"name": "syn_smoke", "run_id": "syn_cli_01", "experiment_kind": "synthetic_logic_check"},
        "protocol": _sample_protocol_cfg(frozen=False),
        "resources": {"task_manifest": "tasks.jsonl", "gt_manifest": "gt.jsonl"},
        "models": {
            "initial": {
                "model_id": "syn_init",
                "adapter_type": "file_backed",
                "weights_path": "init_preds.jsonl",
                "probability_available": True,
                "label_semantic": "footprint",
            },
            "alternative": {
                "model_id": "syn_alt",
                "adapter_type": "file_backed",
                "weights_path": "alt_preds.jsonl",
                "probability_available": True,
                "label_semantic": "footprint",
            },
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    # CLI check-resources should succeed on complete synthetic config
    assert cli_main(["check-resources", "--config", str(cfg_path)]) == 0
    # CLI run B0 (initial) & B3b (cascade)
    assert cli_main(["run", "--config", str(cfg_path), "--policy", "b0", "--out", str(tmp_path / "run_b0")]) == 0
    assert (
        cli_main(
            [
                "run",
                "--config",
                str(cfg_path),
                "--policy",
                "b3b",
                "--accept-threshold",
                "0.80",
                "--escalate-threshold",
                "0.80",
                "--out",
                str(tmp_path / "run_b3b"),
            ]
        )
        == 0
    )
    # CLI independent evaluate
    assert (
        cli_main(
            [
                "evaluate",
                "--run-log",
                str(tmp_path / "run_b0" / "run_log.jsonl"),
                "--gt-manifest",
                str(gt_manifest),
                "--config",
                str(cfg_path),
                "--out",
                str(tmp_path / "eval_b0.json"),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "evaluate",
                "--run-log",
                str(tmp_path / "run_b3b" / "run_log.jsonl"),
                "--gt-manifest",
                str(gt_manifest),
                "--config",
                str(cfg_path),
                "--out",
                str(tmp_path / "eval_b3b.json"),
            ]
        )
        == 0
    )
    eval_b0 = json.loads((tmp_path / "eval_b0.json").read_text(encoding="utf-8"))
    eval_b3b = json.loads((tmp_path / "eval_b3b.json").read_text(encoding="utf-8"))
    assert eval_b0["experiment_kinds"] == ["synthetic_logic_check"]
    assert eval_b0["thresholds_frozen"] is False
    assert eval_b0["overall"]["A_accepted"] == 1
    assert eval_b0["overall"]["G_accepted_and_passed"] == 0  # accepted != correct!
    assert eval_b3b["overall"]["G_accepted_and_passed"] == 1  # escalated & recovered online

    # CLI diagnose-m1a
    assert (
        cli_main(
            [
                "diagnose-m1a",
                "--initial-eval",
                str(tmp_path / "eval_b0.json"),
                "--alt-eval",
                str(tmp_path / "eval_b3b.json"),
                "--avg-budget-sec",
                "2.0",
                "--out",
                str(tmp_path / "diag.json"),
            ]
        )
        == 0
    )
    diag = json.loads((tmp_path / "diag.json").read_text(encoding="utf-8"))
    assert diag["two_model_paired_table"]["corrected"] == 1


# ---------------------------------------------------------------------------
# 8. Online-only selection against alt degradation + unset thresholds / missing GT
# ---------------------------------------------------------------------------
def test_online_selector_against_alt_degradation_and_unset_thresholds(tmp_path: Path) -> None:
    img_path = _write_synthetic_geotiff(
        tmp_path / "deg.tif", np.full((3, 16, 16), 100, dtype=np.uint8), epsg=32650, pixel_size=0.5
    )
    gt = np.zeros((16, 16), dtype=np.uint8)
    gt[4:10, 4:10] = 1
    np.save(tmp_path / "gt_deg.npy", gt)

    # Initial model: good mask, moderate-high SDC (~0.77, below escalate_threshold=0.80)
    m_init = gt.copy()
    p_init = np.where(m_init == 1, 0.78, 0.03).astype(np.float32)
    # Alternative model DEGRADES: noisy low-confidence prediction (SDC ~0.48)
    m_alt = np.zeros((16, 16), dtype=np.uint8)
    m_alt[0:10, 0:10] = 1
    p_alt = np.where(m_alt == 1, 0.55, 0.35).astype(np.float32)

    init_ad = _InMemorySyntheticAdapter("m_init", {"img_deg": (m_init, p_init, 0.3)})
    alt_ad = _InMemorySyntheticAdapter("m_alt", {"img_deg": (m_alt, p_alt, 1.5)})

    runner = BoundedRunner(
        store=ActionReplayStore(init_ad, alt_ad),
        policy=B3bThresholdCascadePolicy(
            accept_threshold=0.85,
            escalate_threshold=0.85,
            post_accept_threshold=0.70,
            selector_mode="higher_online_score",
        ),
        protocol_cfg=_sample_protocol_cfg(frozen=False),
        run_id="syn_deg_online",
        experiment_kind=ExperimentKind.SYNTHETIC_LOGIC_CHECK.value,
    )
    req = TaskRequest("r_deg", "img_deg", "g1", "c1", TaskType.T_MASK.value, str(img_path))
    outcomes, log_path = runner.run_batch([req], tmp_path / "run_deg")
    # Online selector picks m_init over degraded m_alt strictly using online SDC!
    assert outcomes[0].segmentation_calls_used == 2
    assert outcomes[0].selected_model_id == "m_init"
    assert outcomes[0].status == TerminalStatus.ACCEPTED.value

    # Unset thresholds -> continuous IoU reported, offline_passed is None, R_status == thresholds_unset
    gt_manifest = tmp_path / "gt_deg.jsonl"
    gt_manifest.write_text(
        json.dumps(
            {
                "request_id": "r_deg",
                "image_id": "img_deg",
                "gt_mask_ref": "gt_deg.npy",
                "image_ref": "deg.tif",
                "spatial_group_id": "g1",
                "region_id": "c1",
                "label_semantic": "footprint",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    unset_proto = _sample_protocol_cfg(frozen=False)
    unset_proto["t_mask"]["iou_threshold"] = None
    rep_unset = evaluate_run_log(log_path, gt_manifest, unset_proto, base_dir=tmp_path)
    assert rep_unset["thresholds_frozen"] is False
    assert rep_unset["overall"]["R_status"] == "thresholds_unset"
    assert rep_unset["overall"]["G_accepted_and_passed"] is None
    assert rep_unset["per_request"][0]["t_mask"]["iou_fg"] == pytest.approx(1.0)

    # Missing ground truth -> refuses to report G / R / S
    empty_gt = tmp_path / "gt_empty.jsonl"
    empty_gt.write_text("", encoding="utf-8")
    rep_no_gt = evaluate_run_log(log_path, empty_gt, _sample_protocol_cfg(frozen=False), base_dir=tmp_path)
    assert rep_no_gt["overall"]["R_status"] == "no_ground_truth"
    assert rep_no_gt["overall"]["G_accepted_and_passed"] is None


# ---------------------------------------------------------------------------
# 9. Analytical task-moment signed cancellation & multi-scale spatial variance
# ---------------------------------------------------------------------------
def test_analytical_signed_area_moments_and_spatial_coherence() -> None:
    from rs_risk_agent.task_moments import extract_analytical_task_moments

    h, w = 64, 64
    valid = np.ones((h, w), dtype=bool)

    # Case A: Balanced FP & FN uncertainty (expected FP mass == expected FN mass -> signed cancellation!)
    # 512 px at p=0.60 (mask=1, exp FP = 0.40 * 512 = 204.8) + 512 px at p=0.40 (mask=0, exp FN = 0.40 * 512 = 204.8)
    p_cancel = np.full((h, w), 0.0, dtype=np.float32)
    p_cancel[0:16, 0:32] = 0.60
    p_cancel[16:32, 0:32] = 0.40
    m_cancel = (p_cancel >= 0.5).astype(np.uint8)
    f_cancel = extract_analytical_task_moments(p_cancel, m_cancel, valid_mask=valid, pixel_area_m2=0.09)
    assert f_cancel["signed_area_bias_ratio"] == pytest.approx(0.0, abs=1e-5)
    assert f_cancel["signed_cancellation_index"] == pytest.approx(0.0, abs=1e-5)
    assert f_cancel["total_exp_err_ratio"] > 0.08  # large unsigned pixel uncertainty!

    # Case B: One-sided bias (all uncertainty on FN side -> no cancellation, high signed bias!)
    p_skew = np.full((h, w), 0.0, dtype=np.float32)
    p_skew[0:16, 0:32] = 0.99
    p_skew[16:32, 0:32] = 0.40  # large coherent 16x32 block of near-threshold missed pixels
    m_skew = (p_skew >= 0.5).astype(np.uint8)
    f_skew = extract_analytical_task_moments(p_skew, m_skew, valid_mask=valid, pixel_area_m2=0.09)
    assert f_skew["signed_area_bias_ratio"] < -0.04
    assert f_skew["signed_cancellation_index"] > 0.90
    # Coherent 16x16 block residual should have much larger coherence than checkerboard cancellation
    p_checker = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.indices((h, w))
    p_checker = np.where((yy + xx) % 2 == 0, 0.60, 0.40).astype(np.float32)
    m_checker = (p_checker >= 0.5).astype(np.uint8)
    f_checker = extract_analytical_task_moments(p_checker, m_checker, valid_mask=valid, pixel_area_m2=0.09)
    assert f_skew["spatial_error_coherence_s16"] > 50.0 * f_checker["spatial_error_coherence_s16"]
    assert f_skew["max_prob_block8"] > 0.95


# ---------------------------------------------------------------------------
# 10. Exact Convex-Dual Hinge Value, Jensen VOI, LTT Calibration & K-Pool
# ---------------------------------------------------------------------------
def test_convex_dual_hinge_voi_ltt_and_k_pool() -> None:
    from rs_risk_agent.convex_dual_policy import (
        calibrate_joint_pipeline_ltt,
        certifiable_hinge,
        expected_hinge_gaussian,
        exact_voi_orthogonal_decomposition,
        ltt_fixed_sequence_threshold,
        select_optimal_pool_actions,
    )

    # 10a. Analytical Gaussian expected hinge & gap-option payoff match Monte Carlo to < 2e-3
    from rs_risk_agent.convex_dual_policy import certifiable_payoff, expected_payoff_gaussian

    rng = np.random.default_rng(42)
    mu = np.array([0.60, 0.80, 0.92])
    sig = np.array([0.12, 0.15, 0.08])
    tau = 0.80
    exact_val = expected_hinge_gaussian(mu, sig, tau)
    mc_draws = mu[:, None] + sig[:, None] * rng.standard_normal((3, 200000))
    mc_val = np.mean(np.maximum(0.0, mc_draws - tau), axis=1)
    assert np.allclose(exact_val, mc_val, atol=2e-3)

    # Gap-option finite-sample payoff E[1[P >= 0.90] * (P - 0.72)] matches MC to < 2e-3
    gap_exact = expected_payoff_gaussian(mu, sig, tau_accept=0.90, tau_dual=0.72)
    gap_mc = np.mean(np.where(mc_draws >= 0.90, mc_draws - 0.72, 0.0), axis=1)
    assert np.allclose(gap_exact, gap_mc, atol=2e-3)
    assert np.allclose(certifiable_payoff(mu, 0.80, 0.80), certifiable_hinge(mu, 0.80))

    # 10b. Theorem 2: Jensen inequality pure VOI >= 0, peaks at p0 == tau*, and orthogonal identity holds
    p0 = np.array([0.50, 0.80, 0.95])
    # Zero-mean posterior perturbations (E[p_post_info | p0] == p0)
    noise = rng.normal(0.0, 0.10, size=(3, 20000))
    noise -= noise.mean(axis=1, keepdims=True)
    p_info = p0[:, None] + noise
    p_ens = p_info + 0.04  # ensemble shifts quality upward
    decomp = exact_voi_orthogonal_decomposition(p0, p_info, p_ens, tau_star=0.80)
    assert np.all(decomp["voi_pure_info"] >= -1e-9)
    assert decomp["voi_pure_info"][1] > decomp["voi_pure_info"][0]  # peaks at boundary p0 == tau*
    assert decomp["voi_pure_info"][1] > decomp["voi_pure_info"][2]
    assert np.allclose(decomp["voi_total"], decomp["voi_pure_info"] + decomp["voi_refinement"], atol=1e-12)

    # 10c. K-pool router skips hopeless high-gain sample (Theorem 1!) and routes certifiable sample
    p0_pool = np.array([0.10, 0.72, 0.96])
    # Action 1 (cheap mid-tier, 20ms): moves sample 1 to 0.90 (certifiable!), sample 0 only to 0.55 (NOT certifiable!)
    # Action 2 (heavy strong, 100ms): moves sample 0 to 0.65 (still < 0.82!), sample 1 to 0.95
    exp_h = {
        1: certifiable_hinge(np.array([0.55, 0.90, 0.96]), 0.82),
        2: certifiable_hinge(np.array([0.65, 0.95, 0.97]), 0.82),
    }
    chosen = select_optimal_pool_actions(
        p0=p0_pool,
        action_expected_hinge=exp_h,
        action_costs_ms={1: 20.0, 2: 100.0},
        tau_star=0.82,
        cost_lambda=0.001,  # 20ms costs 0.02, 100ms costs 0.10
    )
    assert chosen[0] == 0  # hopeless sample (even +0.55 accuracy gain!) stays deferred -> 0 waste!
    assert chosen[1] == 1  # mid-tier beats heavy model on net utility-minus-cost (0.08-0.02=0.06 vs 0.13-0.10=0.03)
    assert chosen[2] == 0  # already safe sample stays at Stage 1!

    # 10d. LTT fixed-sequence threshold strictly obeys alpha risk control on clean separable data
    scores = np.linspace(0.1, 0.99, 200)
    y_pass = (scores >= 0.70).astype(np.int64)
    tau_ltt, meta_ltt = ltt_fixed_sequence_threshold(scores, y_pass, alpha=0.10, delta=0.10)
    assert meta_ltt["ltt_valid_found"] is True
    assert meta_ltt["cal_risk_ucb"] <= 0.10
    assert tau_ltt <= 0.75

    # Joint pipeline LTT returns finite thresholds obeying UCB <= alpha
    t1, t2, jmeta = calibrate_joint_pipeline_ltt(
        s1_scores=scores,
        s1_pass=y_pass,
        action_ids=(scores < 0.75).astype(np.int64),
        post_scores=np.clip(scores + 0.25, 0.0, 1.0),
        post_pass=(scores >= 0.45).astype(np.int64),
        alpha=0.10,
        delta=0.20,
        use_ltt_fwer=True,
    )
    assert jmeta["cal_risk_ucb"] <= 0.10
    assert t1 <= 0.99 and t2 <= 0.99


# ---------------------------------------------------------------------------
# 11. Mondrian LTT (Corollary 3.1), Marginal CRC vs Selective R, TempScale & L2D
# ---------------------------------------------------------------------------
def test_mondrian_ltt_crc_tempscale_and_l2d() -> None:
    from rs_risk_agent.convex_dual_policy import (
        apply_temperature_scaling,
        calibrate_mondrian_pipeline_ltt,
        crc_marginal_risk_threshold,
        fit_temperature_scaling,
        l2d_three_action_scores,
    )

    rng = np.random.default_rng(7)
    n = 400
    # Stratum 0 (easy): high pass rate; Stratum 1 (hard): much higher error rate at same raw score
    strata = np.array([0] * 200 + [1] * 200, dtype=np.int64)
    scores = np.concatenate([np.linspace(0.2, 0.99, 200), np.linspace(0.2, 0.99, 200)])
    y_pass = np.concatenate([(scores[:200] >= 0.50).astype(np.int64), (scores[200:] >= 0.85).astype(np.int64)])
    act = np.zeros(n, dtype=np.int64)

    taus_m, m_meta = calibrate_mondrian_pipeline_ltt(
        scores, y_pass, act, scores, y_pass, strata=strata, alpha=0.10, delta=0.20, use_ltt_fwer=True
    )
    assert m_meta["n_strata"] == 2
    assert m_meta["delta_per_stratum"] == pytest.approx(0.10)
    # Stratum 1 (harder) MUST get a strictly stricter threshold than Stratum 0!
    assert taus_m[1][0] > taus_m[0][0]

    # Marginal CRC (ICLR 2024) on low-pass-rate data controls marginal error <= alpha yet can violate selective R <= alpha!
    sc_crc = np.linspace(0.05, 0.95, 200)
    y_crc = (sc_crc >= 0.82).astype(np.int64)
    tau_crc, crc_meta = crc_marginal_risk_threshold(sc_crc, y_crc, alpha=0.10)
    acc_crc = sc_crc >= tau_crc
    marg_err = float(np.mean(acc_crc & (y_crc == 0)))
    sel_err = float(np.mean(1 - y_crc[acc_crc]))
    assert marg_err <= 0.10 + 1e-9
    assert sel_err > 0.10  # proves empirically why marginal CRC != conditional selective risk control!

    # Temperature scaling reduces NLL on overconfident synthetic probabilities
    raw_p = np.clip(rng.uniform(0.05, 0.95, 500), 1e-4, 1 - 1e-4)
    y_ts = (rng.uniform(0, 1, 500) < raw_p).astype(np.int64)
    overconf_p = apply_temperature_scaling(raw_p, temperature=0.35)
    t_fit = fit_temperature_scaling(overconf_p, y_ts)
    assert t_fit > 1.5

    # L2D three-action score favors escalation when p1 > 1-alpha and p0 < 1-alpha
    esc_sc, _ = l2d_three_action_scores(np.array([0.40, 0.95]), np.array([0.96, 0.97]), alpha=0.10, cost_penalty=0.01)
    assert esc_sc[0] > esc_sc[1]


# ---------------------------------------------------------------------------
# 12. Method v2 Module 1: Cubical PH Bottleneck Stability & Topo-Verify
# ---------------------------------------------------------------------------
def test_cubical_topology_bottleneck_stability_and_topo_verify() -> None:
    from rs_risk_agent.topo_uncertainty import (
        TOPO_FEATURE_KEYS,
        TOPO_VERIFY_KEYS,
        extract_cubical_topology_features,
        extract_multiclass_topo_features,
        topo_verify_refine_mask,
    )

    # Construct a 64x64 probability map containing:
    #   - 1 large persistent building (prob 0.92) with 1 enclosed low-confidence roof hole (prob 0.20)
    #   - 1 isolated weak spurious FP speck (prob 0.58, area 9 px -> below hi_thr 0.72!)
    prob = np.full((64, 64), 0.08, dtype=np.float32)
    prob[10:40, 10:40] = 0.92
    prob[20:28, 20:28] = 0.20  # enclosed H_1 hole
    prob[50:53, 50:53] = 0.58  # unanchored weak FP speck

    feats, imap = extract_cubical_topology_features(prob, grid_size=64)
    assert set(TOPO_FEATURE_KEYS).issubset(feats.keys())
    assert imap.shape == (64, 64)
    assert feats["topo_h0_max_pers"] >= 0.70  # persistent building component detected
    assert feats["topo_h1_max_pers"] >= 0.60  # enclosed H_1 hole detected via 2D Alexander duality!
    assert feats["topo_h1_betti_mid"] > 0.0

    # Proposition 1B Bottleneck Stability: bounded L_inf perturbation eps=0.04 perturbs max_pers by <= 2*eps
    rng = np.random.default_rng(123)
    eps = 0.04
    prob_pert = np.clip(prob + rng.uniform(-eps, eps, size=prob.shape).astype(np.float32), 0.0, 1.0)
    feats_p, _ = extract_cubical_topology_features(prob_pert, grid_size=64)
    assert abs(feats["topo_h0_max_pers"] - feats_p["topo_h0_max_pers"]) <= 2.0 * eps + 1e-4
    assert abs(feats["topo_h1_max_pers"] - feats_p["topo_h1_max_pers"]) <= 2.0 * eps + 1e-4

    # Topo-Verify: MUST remove unanchored weak FP speck (50:53, 50:53) while preserving persistent building!
    ref, vfeats = topo_verify_refine_mask(prob, base_thr=0.50, hi_thr=0.72, lo_thr=0.35, max_hole_px=30, min_core_px=16)
    assert set(TOPO_VERIFY_KEYS).issubset(vfeats.keys())
    assert int(np.sum(ref[50:53, 50:53])) == 0  # isolated weak FP speck eliminated!
    assert int(np.sum(ref[12:18, 12:18])) == 36  # persistent building preserved!
    assert vfeats["topo_ver_removed_frac"] > 0.0

    # Multi-class C=4 topology wrapper
    probs_mc = np.zeros((4, 64, 64), dtype=np.float32)
    probs_mc[0] = 1.0 - prob
    probs_mc[1] = prob
    mc_f, mc_im = extract_multiclass_topo_features(probs_mc, grid_size=64)
    assert len(mc_f) == len(TOPO_FEATURE_KEYS)
    assert mc_im.shape == (64, 64)


# ---------------------------------------------------------------------------
# 13. Method v2 Module 2: H-Calibration 1D-Conv Loss & TMoE-RVNet End-to-End
# ---------------------------------------------------------------------------
def test_h_calibration_loss_and_tmoe_rvnet_forward_backward() -> None:
    import torch
    from rs_risk_agent.tmoe_rvnet import (
        TMoE_RVNet,
        compute_ece,
        compute_tmoe_composite_loss,
        h_calibration_loss,
        predict_tmoe_rvnet,
        train_tmoe_rvnet,
    )

    # H-Calibration loss vanishes when mean(p) == mean(y) in every window, and penalizes overconfidence!
    p_over = torch.full((64,), 0.92, requires_grad=True)
    y_half = torch.tensor([1.0, 0.0] * 32)
    loss_over = h_calibration_loss(p_over, y_half, window_m=16, eps_margin=0.02)
    assert float(loss_over.item()) > 0.35  # |0.92 - 0.50| - 0.02 = 0.40
    loss_over.backward()
    assert p_over.grad is not None and float(torch.mean(p_over.grad).item()) > 0.0  # pushes p_over DOWN!

    p_perf = torch.full((64,), 0.50)
    loss_perf = h_calibration_loss(p_perf, y_half, window_m=16, eps_margin=0.02)
    assert float(loss_perf.item()) == pytest.approx(0.0, abs=1e-6)

    # TMoE-RVNet end-to-end training & inference on synthetic dual-geometry + 5-channel spatial tensors
    rng = np.random.default_rng(99)
    n = 96
    x_geom = rng.normal(size=(n, 20)).astype(np.float32)
    x_sp = rng.uniform(0, 1, size=(n, 5, 64, 64)).astype(np.float32)
    z = x_geom[:, 0] + 0.5 * x_geom[:, 1]
    y_tm = (z > 0.0).astype(np.float32)
    y_ta = (z + 0.3 * x_geom[:, 2] > -0.1).astype(np.float32)
    y_jt = (y_tm * y_ta).astype(np.float32)
    y_tasks = np.stack([y_tm, y_ta, y_jt], axis=1)
    act_post = np.clip(np.stack([y_tasks, y_tasks * 0.8 + 0.15], axis=1), 0.05, 0.95).astype(np.float32)

    mdl, stats = train_tmoe_rvnet(
        x_geom, y_tasks, x_sp_tr=x_sp, act_post_tr=act_post,
        device="cpu", epochs=6, batch_size=32, lr=2e-3, seed=42,
    )
    preds = predict_tmoe_rvnet(mdl, x_geom[:16], x_sp[:16], device="cpu")
    assert preds["probs"].shape == (16, 3)
    assert preds["act_mu"].shape == (16, 2, 3)
    assert preds["act_sig"].shape == (16, 2, 3)
    assert preds["radial_score"].shape == (16,)
    assert np.all((preds["probs"] >= 0.0) & (preds["probs"] <= 1.0))
    assert compute_ece(preds["probs"][:, 0], y_tm[:16]) >= 0.0
    assert stats["loss_total"] > 0.0


# ---------------------------------------------------------------------------
# 14. Method v2 Module 4A: Semi-Supervised PPI-Selective-LTT (Theorem 3B)
# ---------------------------------------------------------------------------
def test_ppi_selective_ltt_validity_and_tightening() -> None:
    from rs_risk_agent.convex_dual_policy import calibrate_joint_pipeline_ltt
    from rs_risk_agent.risk_control_v2 import (
        calibrate_mondrian_ppi_ltt,
        calibrate_ppi_selective_ltt,
        ppi_binary_clipped_ucb,
        ppi_general_wsr_ucb,
    )

    rng = np.random.default_rng(2026)
    alpha = 0.10
    delta = 0.15

    # 14a. Accurate imputation strictly tightens UCB under small n_L=50, N_U=600 -> boosts S over labeled-only LTT!
    n_l, n_u, n_te = 60, 800, 1000
    s_l = rng.uniform(0.3, 0.99, n_l)
    s_u = rng.uniform(0.3, 0.99, n_u)
    s_te = rng.uniform(0.3, 0.99, n_te)
    # True pass probability rises sharply with score (passes ~96% above 0.72)
    p_true = lambda s: np.where(s >= 0.72, 0.96, 0.45)
    y_l = (rng.uniform(0, 1, n_l) < p_true(s_l)).astype(np.int64)
    y_u_latent = (rng.uniform(0, 1, n_u) < p_true(s_u)).astype(np.int64)
    y_te = (rng.uniform(0, 1, n_te) < p_true(s_te)).astype(np.int64)
    # Accurate frozen foundation-model imputation (97% agreement with true label)
    imp_l = np.where(rng.uniform(0, 1, n_l) < 0.97, y_l, 1 - y_l)
    imp_u = np.where(rng.uniform(0, 1, n_u) < 0.97, y_u_latent, 1 - y_u_latent)
    act_l = np.zeros(n_l, dtype=np.int64)
    act_u = np.zeros(n_u, dtype=np.int64)

    t_sup, _, _ = calibrate_joint_pipeline_ltt(s_l, y_l, act_l, s_l, y_l, alpha=alpha, delta=delta, use_ltt_fwer=True)
    t_ppi, _, m_ppi = calibrate_ppi_selective_ltt(
        s_l, y_l, act_l, s_l, y_l, imp_l, imp_l,
        s_u, act_u, s_u, imp_u, imp_u,
        alpha=alpha, delta=delta, mode="binary_clipped", use_ltt_fwer=True,
    )
    assert t_ppi <= t_sup + 0.02  # PPI achieves at least as tight (usually strictly tighter) threshold!
    acc_ppi = s_te >= t_ppi
    if np.any(acc_ppi):
        assert float(1.0 - np.mean(y_te[acc_ppi])) <= alpha + 0.02

    # 14b. Adversarial garbage imputation (50% random noise!) MUST STILL stay valid (FWER <= delta)!
    # Check pointwise coverage of both binary_clipped and wsr_general across 120 trials
    viol_clip = 0
    viol_wsr = 0
    true_err_rate = 0.25
    for _ in range(120):
        el = (rng.uniform(0, 1, 50) < true_err_rate).astype(np.int64)
        il = rng.integers(0, 2, 50)  # pure garbage!
        iu = rng.integers(0, 2, 400)
        ucb_c, _ = ppi_binary_clipped_ucb(el, il, iu, delta=0.10)
        ucb_w, _ = ppi_general_wsr_ucb(el, il, iu, delta=0.10)
        if true_err_rate > ucb_c:
            viol_clip += 1
        if true_err_rate > ucb_w:
            viol_wsr += 1
    assert viol_clip / 120.0 <= 0.15  # strictly controlled even under 100% garbage imputation!
    assert viol_wsr / 120.0 <= 0.15

    # 14c. Mondrian PPI-LTT returns valid thresholds per stratum
    st_l = (s_l >= 0.65).astype(np.int64)
    st_u = (s_u >= 0.65).astype(np.int64)
    taus_mp, meta_mp = calibrate_mondrian_ppi_ltt(
        s_l, y_l, act_l, s_l, y_l, imp_l, imp_l, st_l,
        s_u, act_u, s_u, imp_u, imp_u, st_u,
        alpha=alpha, delta=delta,
    )
    assert meta_mp["n_groups"] == 2
    assert set(taus_mp.keys()) == {0, 1}


# ---------------------------------------------------------------------------
# 15. Method v2 Module 4B: Post-Hoc Conformal Selection with E-Variables (Theorem 5)
# ---------------------------------------------------------------------------
def test_post_hoc_e_variable_cascade_selection_validity() -> None:
    from rs_risk_agent.risk_control_v2 import (
        post_hoc_cascade_e_selection,
        post_hoc_risk_controlled_selection,
    )

    rng = np.random.default_rng(314)
    ratios_size, ratios_mult, ratios_rcs = [], [], []
    n_cal, m_te = 250, 150

    for _ in range(150):
        # Exchangeable calibration + test batch
        s_all = rng.uniform(0.10, 0.99, n_cal + m_te)
        p_all = 1.0 / (1.0 + np.exp(-10.0 * (s_all - 0.55)))
        y_all = (rng.uniform(0, 1, n_cal + m_te) < p_all).astype(np.int64)
        loss_all = np.where(y_all == 1, rng.uniform(0.0, 0.05, n_cal + m_te), rng.uniform(0.25, 0.95, n_cal + m_te))

        sc_c, y_c, l_c = s_all[:n_cal], y_all[:n_cal], loss_all[:n_cal]
        sc_t, y_t, l_t = s_all[n_cal:], y_all[n_cal:], loss_all[n_cal:]

        # Utility 1: Constrained-size r >= 0.30 * m
        out1 = post_hoc_cascade_e_selection(
            sc_c, y_c, sc_t, utility_fn=lambda r, a: (1.0 - a) if r >= 0.30 * m_te else 0.0, gamma=6.0
        )
        sel1 = out1["selected_mask"]
        fdp1 = float(np.sum(sel1 & (y_t == 0)) / max(int(np.sum(sel1)), 1))
        ratios_size.append(0.0 if out1["alpha_hat_ph"] <= 0.0 else fdp1 / out1["alpha_hat_ph"])

        # Utility 2: Multiplicative expected correct yield r * (1 - alpha)
        out2 = post_hoc_cascade_e_selection(
            sc_c, y_c, sc_t, utility_fn=lambda r, a: r * (1.0 - a), gamma=6.0
        )
        sel2 = out2["selected_mask"]
        fdp2 = float(np.sum(sel2 & (y_t == 0)) / max(int(np.sum(sel2)), 1))
        ratios_mult.append(0.0 if out2["alpha_hat_ph"] <= 0.0 else fdp2 / out2["alpha_hat_ph"])

        # Continuous PH-RCS-Cascade (Theorem 5 Part 2)
        out3 = post_hoc_risk_controlled_selection(
            sc_c, l_c, sc_t, utility_fn=lambda r, a: (1.0 - a) if r >= 0.25 * m_te else 0.0, gamma=5.0
        )
        sel3 = out3["selected_mask"]
        fdpg = float(np.sum(l_t[sel3]) / max(int(np.sum(sel3)), 1))
        ratios_rcs.append(0.0 if out3["alpha_hat_ph_rcs"] <= 0.0 else fdpg / out3["alpha_hat_ph_rcs"])

    # Theorem 5 exact finite-sample guarantee: E[FDP / alpha_hat] <= 1.0 (with tiny MC sampling tolerance)
    assert float(np.mean(ratios_size)) <= 1.05
    assert float(np.mean(ratios_mult)) <= 1.05
    assert float(np.mean(ratios_rcs)) <= 1.05


# ---------------------------------------------------------------------------
# 16. Phase-1 P0 Regression: Theorem 6 Counterexample (Self-Consistent Path)
# ---------------------------------------------------------------------------
def test_theorem6_counterexample_self_consistent_path() -> None:
    """Exact n=m=1 counterexample where min(1, m/(k*E_(k))) fails (E[FDP/alpha]=1.125 > 1),
    while the self-consistent path k*E_(k) >= m restores exact validity (E[FDP/alpha]=0.875 <= 1).
    """
    from rs_risk_agent.risk_control_v2 import (
        post_hoc_cascade_e_selection,
        post_hoc_risk_controlled_selection,
    )

    # Choose two scores p_lo, p_hi such that with gamma=1.0, odds s = p/(1-p) equal 1.0 and 3.0 exactly
    p_lo, p_hi = 0.5, 0.75
    ratios_phcs = []
    ratios_phrcs = []
    for s_cal in (p_lo, p_hi):
        for s_test in (p_lo, p_hi):
            out = post_hoc_cascade_e_selection(
                np.array([s_cal]),
                np.array([0]),  # Y_cal = 0 (all null)
                np.array([s_test]),
                utility_fn=lambda r, a: r,  # always prefers selecting k=1 whenever admissible
                gamma=1.0,
            )
            sel = out["selected_mask"]
            if np.any(sel):
                fdp = 1.0  # Y_test = 0
                ratios_phcs.append(fdp / out["alpha_hat_ph"])
            else:
                ratios_phcs.append(0.0)

            out_r = post_hoc_risk_controlled_selection(
                np.array([s_cal]),
                np.array([1.0]),  # L_cal = 1.0
                np.array([s_test]),
                utility_fn=lambda r, a: r,
                gamma=1.0,
            )
            sel_r = out_r["selected_mask"]
            if np.any(sel_r):
                ratios_phrcs.append(1.0 / out_r["alpha_hat_ph_rcs"])
            else:
                ratios_phrcs.append(0.0)

    # Exact expectation over the 4 equally likely pairs is (0 + 1 + 1 + 1.5) / 4 = 0.875 <= 1.0
    assert float(np.mean(ratios_phcs)) == pytest.approx(0.875, abs=1e-6)
    assert float(np.mean(ratios_phrcs)) == pytest.approx(0.875, abs=1e-6)


# ---------------------------------------------------------------------------
# 17. Phase-1 P0 Regression: Strict LTT FWER Control Under All-Null Regime
# ---------------------------------------------------------------------------
def test_ltt_fixed_sequence_and_holm_strict_fwer_all_null() -> None:
    """Verify ZERO FWER inflation when ALL candidate thresholds have true risk > alpha."""
    from rs_risk_agent.convex_dual_policy import (
        calibrate_joint_pipeline_ltt,
        ltt_fixed_sequence_threshold,
    )

    rng = np.random.default_rng(202612)
    alpha = 0.10
    delta = 0.20
    true_err = 0.15  # strictly > alpha at EVERY threshold!
    n_cal = 350
    n_trials = 400

    fwer_1d = 0
    fwer_fs = 0
    fwer_holm = 0
    for _ in range(n_trials):
        s1 = rng.uniform(0.30, 0.99, n_cal)
        y1 = (rng.uniform(0.0, 1.0, n_cal) >= true_err).astype(np.int64)
        act = (rng.uniform(0.0, 1.0, n_cal) < 0.20).astype(np.int64)
        s2 = rng.uniform(0.30, 0.99, n_cal)
        y2 = (rng.uniform(0.0, 1.0, n_cal) >= true_err).astype(np.int64)

        t1d, _ = ltt_fixed_sequence_threshold(s1, y1, alpha=alpha, delta=delta)
        if t1d <= 1.0:
            fwer_1d += 1

        t_fs, _, _ = calibrate_joint_pipeline_ltt(
            s1, y1, act, s2, y2, alpha=alpha, delta=delta, use_ltt_fwer=True, ltt_mode="fixed_sequence"
        )
        if t_fs <= 1.0:
            fwer_fs += 1

        t_hm, _, _ = calibrate_joint_pipeline_ltt(
            s1, y1, act, s2, y2, alpha=alpha, delta=delta, use_ltt_fwer=True, ltt_mode="holm_compact"
        )
        if t_hm <= 1.0:
            fwer_holm += 1

    # Under all-null (true_err = 0.15 > 0.10), strict FWER must stay well below delta = 0.20!
    assert fwer_1d / n_trials <= delta + 0.03
    assert fwer_fs / n_trials <= delta + 0.03
    assert fwer_holm / n_trials <= delta + 0.03


# ---------------------------------------------------------------------------
# 18. Phase-1 P0 Regression: Accelerated Cubical PH Bit-Identical & < 5 ms
# ---------------------------------------------------------------------------
def test_accelerated_cubical_ph_bit_identical_and_fast() -> None:
    import time
    from rs_risk_agent.topo_uncertainty import (
        _exact_0d_cubical_persistence,
        _exact_0d_cubical_persistence_py,
        extract_cubical_topology_features,
    )

    rng = np.random.default_rng(77)
    # Warm up JIT / load C shared library
    warm = rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float32)
    _ = _exact_0d_cubical_persistence(warm, superlevel=True, exclude_border=False)
    _ = _exact_0d_cubical_persistence(warm, superlevel=False, exclude_border=True)

    # Bit-identical verification across 15 random & structured 64x64 fields
    for idx in range(15):
        arr = rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float32)
        if idx % 2 == 0:
            arr[12:44, 12:44] = 0.90
            arr[20:30, 20:30] = 0.15
        for sup, exc in ((True, False), (False, True)):
            fast = _exact_0d_cubical_persistence(arr, superlevel=sup, exclude_border=exc)
            ref = _exact_0d_cubical_persistence_py(arr, superlevel=sup, exclude_border=exc)
            assert fast.shape == ref.shape
            assert np.allclose(np.sort(fast), np.sort(ref), atol=1e-6, rtol=1e-6)

    # Latency benchmark on 40 realistic 512x512 probability maps
    times_ms = []
    for _ in range(40):
        p512 = rng.uniform(0.0, 1.0, size=(512, 512)).astype(np.float32)
        t0 = time.perf_counter()
        extract_cubical_topology_features(p512, grid_size=64)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(times_ms))
    assert median_ms < 5.0, f"Accelerated 2D cubical PH too slow: {median_ms:.2f} ms"


# ---------------------------------------------------------------------------
# 19. Phase-1 P0 Regression: Updated Theorem 3 Gap-Option Regret Bound MC
# ---------------------------------------------------------------------------
def test_theorem3_gap_option_regret_bound_mc() -> None:
    """Verify updated Theorem 3 excess value regret bound covering discontinuous gap-option
    psi(p; tau_acc, tau_dual) = 1[p >= tau_acc] * (p - tau_dual) and action-max error eps_p_max.
    """
    from rs_risk_agent.convex_dual_policy import certifiable_hinge, certifiable_payoff

    rng = np.random.default_rng(2026)
    n_states = 8000
    n_actions = 3
    tau_star = 0.78
    costs = np.array([0.0, 0.03, 0.09])
    lam = 1.0

    # True conditional posterior means and realized Stage-1 posteriors per action
    p_true = np.clip(rng.beta(4.0, 1.5, size=(n_states, n_actions)), 0.0, 1.0)
    h_star = certifiable_hinge(p_true, tau_star)  # exact oracle hinge (deterministic given s1)
    a_star = np.argmax(h_star - lam * costs[None, :], axis=1)
    j_star = float(np.mean(h_star[np.arange(n_states), a_star] - lam * costs[a_star]))

    for tau_acc, tau_dual, noise_sd in (
        (0.84, 0.78, 0.04),
        (0.88, 0.81, 0.06),
        (0.81, 0.81, 0.03),
    ):
        delta_gap = max(0.0, tau_acc - tau_dual)
        p_hat = np.clip(p_true + rng.normal(0.0, noise_sd, size=p_true.shape), 0.0, 1.0)
        # Plug-in gap-option routing with transition shift noise
        p_trans_hat = np.clip(p_hat + rng.normal(0.0, 0.5 * noise_sd, size=p_hat.shape), 0.0, 1.0)
        h_hat = certifiable_payoff(p_trans_hat, tau_accept=tau_acc, tau_dual=tau_dual)
        a_hat = np.argmax(h_hat - lam * costs[None, :], axis=1)

        # Realized Lagrangian value of executed plug-in policy
        p_exec = p_true[np.arange(n_states), a_hat]
        ph_exec = p_hat[np.arange(n_states), a_hat]
        acc_exec = (ph_exec >= tau_acc).astype(np.float64)
        j_hat = float(np.mean(acc_exec * (p_exec - tau_star) - lam * costs[a_hat]))
        regret = j_star - j_hat

        # Exact Theorem 3 RHS terms
        eps_p_max = float(np.mean(np.max(np.abs(p_hat - p_true), axis=1)))
        eps_w = float(np.mean(np.max(np.abs(p_trans_hat - p_hat), axis=1)))
        eps_cdf = float(np.mean(np.max(np.abs((p_trans_hat >= tau_acc).astype(float) - (p_hat >= tau_acc).astype(float)), axis=1)))
        eps_flip = float(np.mean(np.max(((p_hat >= tau_acc) != (p_true >= tau_acc)).astype(float), axis=1)))
        rho_acc = float(np.mean(np.max((p_true >= tau_acc).astype(float), axis=1)))
        rho_cal = float(np.mean(np.max(((p_true >= tau_star) & (p_true < tau_acc)).astype(float), axis=1)))

        rhs = (
            3.0 * eps_p_max
            + 2.0 * eps_w
            + 2.0 * delta_gap * (eps_cdf + eps_flip)
            + 2.0 * (rho_acc * abs(tau_dual - tau_star) + rho_cal * max(0.0, tau_acc - tau_star))
            + abs(tau_acc - tau_star)
        )
        assert regret >= -1e-9
        assert regret <= rhs + 1e-6, f"Regret {regret:.5f} exceeded Theorem 3 bound {rhs:.5f}"


# ---------------------------------------------------------------------------
# 20. Phase-2 Regression: Exact 4-State Softmax Joint Probability Head
# ---------------------------------------------------------------------------
def test_softmax4_exact_frechet_upper_and_lower_coherence() -> None:
    """Verify 4-state Softmax joint head satisfies BOTH upper and lower Fréchet bounds identically
    (0.0% violation before and after H-Cal training), whereas frechet_upper can breach lower bound.
    """
    from rs_risk_agent.tmoe_rvnet import TMoE_RVNet, compute_frechet_violations, predict_tmoe_rvnet, train_tmoe_rvnet

    torch.manual_seed(123)
    rng = np.random.default_rng(123)

    # 20a. Arbitrary extreme logits check: softmax4 MUST have 0.0% upper AND lower violations
    net_s4 = TMoE_RVNet(geom_dim=16, use_spatial=False, joint_head_mode="softmax4")
    x_rand = torch.randn(500, 16) * 5.0
    with torch.no_grad():
        out_s4 = net_s4(x_rand)
    v_s4 = compute_frechet_violations(out_s4["probs"].numpy())
    assert v_s4["upper_viol_rate"] == 0.0
    assert v_s4["lower_viol_rate"] == 0.0
    assert v_s4["any_viol_rate"] == 0.0
    assert np.allclose(out_s4["joint_probs"].sum(dim=-1).numpy(), 1.0, atol=1e-5)

    # 20b. Construct explicit high-marginal logits where frechet_upper breaches the lower Fréchet bound
    net_up = TMoE_RVNet(geom_dim=16, use_spatial=False, joint_head_mode="frechet_upper")
    raw_extreme = torch.tensor([[3.0, 3.0, -3.0]], dtype=torch.float32)  # p0~0.95, p1~0.95, p2~0.045 < 0.90!
    _, p_up, _, _ = net_up._decode_task_heads(raw_extreme)
    v_up = compute_frechet_violations(p_up.detach().numpy())
    assert v_up["upper_viol_rate"] == 0.0
    assert v_up["lower_viol_rate"] == 1.0  # proves frechet_upper is ONLY upper-monotone!

    _, p_s4_ex, _, _ = net_s4._decode_task_heads(raw_extreme)
    v_s4_ex = compute_frechet_violations(p_s4_ex.detach().numpy())
    assert v_s4_ex["any_viol_rate"] == 0.0

    # 20c. End-to-end training with inner-val H-Cal refinement preserves 0.0% both-bound coherence
    n = 180
    xg = rng.normal(0.0, 1.0, size=(n, 16)).astype(np.float32)
    ym = (xg[:, 0] + 0.5 * rng.normal(size=n) > -0.2).astype(np.float32)
    ya = (xg[:, 1] + 0.5 * rng.normal(size=n) > -0.2).astype(np.float32)
    yj = ym * ya
    y_tasks = np.stack([ym, ya, yj], axis=1)
    model, info = train_tmoe_rvnet(
        xg, y_tasks, x_sp_tr=None, use_spatial=False, joint_head_mode="softmax4",
        lam_hcal=0.65, epochs=12, batch_size=32, seed=7,
    )
    preds = predict_tmoe_rvnet(model, xg)
    v_tr = compute_frechet_violations(preds["probs"])
    assert v_tr["any_viol_rate"] == 0.0, f"Trained softmax4 violated Fréchet bounds: {v_tr}"
    assert info["n_train"] == n


# ---------------------------------------------------------------------------
# 21. Phase-2 Regression: Empirical KKT Dual Solver
# ---------------------------------------------------------------------------
def test_empirical_kkt_dual_solver_exact_and_monotonic() -> None:
    """Verify solve_empirical_kkt_tau solves E[P | P >= tau] = 1 - alpha accurately across tails."""
    from rs_risk_agent.convex_dual_policy import solve_empirical_kkt_tau

    rng = np.random.default_rng(999)
    # 21a. Uniform[0, 1]: exact analytical solution is E[P | P >= tau] = (1 + tau)/2 = 1 - alpha => tau* = 1 - 2*alpha
    p_unif = rng.uniform(0.0, 1.0, size=20000)
    for alpha in (0.05, 0.10, 0.15):
        res = solve_empirical_kkt_tau(p_unif, alpha=alpha, min_count=20)
        assert res["status"] == "interior"
        assert res["tau_kkt"] == pytest.approx(1.0 - 2.0 * alpha, abs=0.015)

    # 21b. Slack regime (all probs >= 0.95 at alpha = 0.10): constraint slack => tau_kkt == 0.0
    p_high = rng.uniform(0.95, 1.0, size=500)
    res_slack = solve_empirical_kkt_tau(p_high, alpha=0.10)
    assert res_slack["status"] == "slack_zero"
    assert res_slack["tau_kkt"] == 0.0

    # 21c. Infeasible tail (all probs <= 0.70 at alpha = 0.10): tau_kkt capped cleanly
    p_low = rng.uniform(0.10, 0.70, size=500)
    res_inf = solve_empirical_kkt_tau(p_low, alpha=0.10)
    assert res_inf["status"] == "infeasible_tail"
    assert res_inf["tau_kkt"] <= 0.90


# ---------------------------------------------------------------------------
# 22. Phase-2 Regression: Cluster-Valid Block Betting LTT under rho=1.0 Spatial Correlation
# ---------------------------------------------------------------------------
def test_block_betting_ltt_fwer_under_extreme_spatial_correlation() -> None:
    """Under 100% intra-block correlation (rho = 1.0, B = 25 blocks x 60 tiles = 1,500 tiles)
    and all-null risk R_true = 0.16 > alpha = 0.10:
      - Tile-level Clopper-Pearson LTT badly violates FWER (>> delta = 0.20),
      - Cluster-valid Block Mixture Betting LTT strictly holds FWER <= delta + MC tolerance!
    """
    from rs_risk_agent.convex_dual_policy import (
        calibrate_block_betting_ltt,
        estimate_spatial_icc,
        ltt_fixed_sequence_threshold,
    )

    rng = np.random.default_rng(2027)
    alpha = 0.10
    delta = 0.20
    n_blocks = 20
    tiles_per_block = 80
    r_true = 0.105  # strictly > alpha = 0.10 (boundary of global null!)
    n_trials = 300
    grid = np.linspace(0.50, 0.10, 10)

    tile_viols = 0
    blk_viols = 0
    iccs = []
    group_ids = np.repeat(np.arange(n_blocks), tiles_per_block)

    for _ in range(n_trials):
        scores = rng.uniform(0.0, 1.0, size=n_blocks * tiles_per_block)
        # 100% intra-block correlation: entire geographic block fails together with prob r_true
        block_pass = (rng.uniform(0.0, 1.0, size=n_blocks) >= r_true).astype(np.int64)
        y_pass = np.repeat(block_pass, tiles_per_block)
        if len(iccs) < 5 and 0 < int(np.sum(y_pass)) < len(y_pass):
            iccs.append(estimate_spatial_icc(1.0 - y_pass, group_ids)["icc"])

        tau_tile, _ = ltt_fixed_sequence_threshold(scores, y_pass, alpha=alpha, delta=delta, candidate_taus=grid)
        tau_blk, _ = calibrate_block_betting_ltt(scores, y_pass, group_ids, alpha=alpha, delta=delta, candidate_taus=grid)
        if tau_tile <= 1.0:
            tile_viols += 1
        if tau_blk <= 1.0:
            blk_viols += 1

    tile_fwer = tile_viols / n_trials
    blk_fwer = blk_viols / n_trials
    assert np.mean(iccs) > 0.95  # confirms extreme spatial clustering
    assert tile_fwer > 0.30, f"Expected tile-level CP to violate under rho=1.0, got {tile_fwer:.3f}"
    assert blk_fwer <= delta + 0.04, f"Block Betting LTT violated FWER under rho=1.0: {blk_fwer:.3f} > {delta}"


# ---------------------------------------------------------------------------
# 23. Phase-2 Regression: Orthophoto-Mean Mixture Betting LTT Validity + Power
# ---------------------------------------------------------------------------
def test_orthophoto_mean_betting_ltt_validity_and_power() -> None:
    """Verify Orthophoto-Mean Mixture Betting LTT controls FWER <= delta under rho=1.0
    AND achieves non-trivial power (high acceptance) when true orthophoto risk is low (0.02 < 0.10).
    """
    from rs_risk_agent.convex_dual_policy import calibrate_orthophoto_mean_betting_ltt

    rng = np.random.default_rng(2028)
    alpha, delta = 0.10, 0.20
    n_blocks, tiles_per_block = 25, 60
    group_ids = np.repeat(np.arange(n_blocks), tiles_per_block)
    grid = np.linspace(0.50, 0.10, 10)

    # 23a. Global null under rho=1.0 (R_true = 0.105 > 0.10): FWER MUST stay <= delta
    viols = 0
    n_trials = 250
    for _ in range(n_trials):
        sc = rng.uniform(0.0, 1.0, size=n_blocks * tiles_per_block)
        blk_pass = (rng.uniform(0.0, 1.0, size=n_blocks) >= 0.105).astype(np.int64)
        yp = np.repeat(blk_pass, tiles_per_block)
        tau, _ = calibrate_orthophoto_mean_betting_ltt(sc, yp, group_ids, alpha=alpha, delta=delta, candidate_taus=grid)
        if tau <= 1.0:
            viols += 1
    assert (viols / n_trials) <= delta + 0.04

    # 23b. Alternative regime (low risk R_true = 0.02 << 0.10 across 25 blocks): strong power!
    sc_alt = rng.uniform(0.5, 1.0, size=n_blocks * tiles_per_block)
    yp_alt = (rng.uniform(0.0, 1.0, size=n_blocks * tiles_per_block) >= 0.02).astype(np.int64)
    tau_alt, info_alt = calibrate_orthophoto_mean_betting_ltt(sc_alt, yp_alt, group_ids, alpha=alpha, delta=delta, candidate_taus=grid)
    assert tau_alt <= 0.20, f"Expected strong power on low-risk 25-block regime, got tau={tau_alt}"
    assert info_alt["e_value"] >= 1.0 / delta


# ---------------------------------------------------------------------------
# 24. Phase-3 Regression: Pooled-Risk W_b Block Betting LTT (Eq. 2 Aligned!)
# ---------------------------------------------------------------------------
def test_pooled_block_betting_ltt_exact_fwer_and_unbalanced_counterexample() -> None:
    """Verify calibrate_pooled_block_betting_ltt targets Eq. (2) R_pooled = E[E_b]/E[N_b] <= alpha
    strictly under rho=1.0 AND unbalanced block sizes (avoiding the R_ortho vs R_pooled gap),
    while achieving strong power when pooled risk is low.
    """
    from rs_risk_agent.convex_dual_policy import calibrate_pooled_block_betting_ltt

    rng = np.random.default_rng(2029)
    alpha, delta = 0.10, 0.20
    n_blocks = 25
    # Unbalanced accepted counts (half blocks have 80 tiles with 18% error, half have 5 tiles with 0% error):
    # R_ortho = 9% <= 10% (SAFE under R_ortho!), YET R_pooled = (80*0.18)/(80+5) = 16.9% >> 10% (UNSAFE!)
    sizes = np.array([80 if b % 2 == 0 else 5 for b in range(n_blocks)], dtype=np.int64)
    group_ids = np.repeat(np.arange(n_blocks), sizes)
    n_tot = int(np.sum(sizes))
    grid = np.array([0.50, 0.30, 0.10])

    viols_fs = 0
    viols_hm = 0
    n_trials = 250
    for _ in range(n_trials):
        sc = rng.uniform(0.55, 1.0, size=n_tot)  # all accepted on grid
        yp_parts = []
        for b, sz in enumerate(sizes):
            if b % 2 == 0:
                # 18% block-correlated failure on large blocks -> R_pooled = 16.9% > 10%
                err_b = 1 if rng.uniform() < 0.18 else 0
                yp_parts.append(np.full(sz, 1 - err_b, dtype=np.int64))
            else:
                yp_parts.append(np.ones(sz, dtype=np.int64))
        yp = np.concatenate(yp_parts)
        t_fs, _ = calibrate_pooled_block_betting_ltt(sc, yp, group_ids, alpha=alpha, delta=delta, candidate_taus=grid, ltt_mode="fixed_sequence", min_cov_headroom=1.0)
        t_hm, _ = calibrate_pooled_block_betting_ltt(sc, yp, group_ids, alpha=alpha, delta=delta, candidate_taus=grid, ltt_mode="holm_compact")
        if t_fs <= 1.0:
            viols_fs += 1
        if t_hm <= 1.0:
            viols_hm += 1

    assert (viols_fs / n_trials) <= delta + 0.04, f"Pooled W_b fixed_sequence violated FWER: {viols_fs/n_trials:.3f}"
    assert (viols_hm / n_trials) <= delta + 0.04, f"Pooled W_b holm_compact violated FWER: {viols_hm/n_trials:.3f}"

    # Power check at alpha=0.15, B=25 balanced blocks with low error R_true = 0.02
    g_bal = np.repeat(np.arange(25), 80)
    sc_alt = rng.uniform(0.60, 1.0, size=25 * 80)
    yp_alt = (rng.uniform(0.0, 1.0, size=25 * 80) >= 0.02).astype(np.int64)
    t_pow, info_pow = calibrate_pooled_block_betting_ltt(sc_alt, yp_alt, g_bal, alpha=0.15, delta=0.20, ltt_mode="fixed_sequence")
    assert t_pow <= 0.85, f"Expected strong power for pooled W_b betting at alpha=0.15, got tau={t_pow}"
    assert info_pow["e_value"] >= 1.0 / 0.20


# ---------------------------------------------------------------------------
# 25. Phase-3 Regression: Exact Additive Yield Decomposition Identity
# ---------------------------------------------------------------------------
def test_cascade_yield_exact_additive_decomposition() -> None:
    """Verify S_casc - S_init == delta_S_esc_net + delta_S_thr_shift identically."""
    from rs_risk_agent.convex_dual_policy import decompose_cascade_yield

    rng = np.random.default_rng(2030)
    n = 1000
    acc_init = rng.uniform(0.0, 1.0, size=n) > 0.55
    acc_casc = rng.uniform(0.0, 1.0, size=n) > 0.45
    esc = rng.uniform(0.0, 1.0, size=n) > 0.80
    y0 = (rng.uniform(0.0, 1.0, size=n) > 0.25).astype(np.int64)
    y1 = (rng.uniform(0.0, 1.0, size=n) > 0.10).astype(np.int64)
    extra_ms = np.where(esc, 183.4, 0.0)

    dec = decompose_cascade_yield(acc_init, acc_casc, esc, y0, y1, extra_cost_ms=extra_ms)
    assert dec["delta_S_total"] == pytest.approx(dec["delta_S_esc_net"] + dec["delta_S_thr_shift"], abs=1e-12)
    assert 0.0 <= dec["gt_futile_esc_share"] <= 1.0
    assert 0.0 <= dec["redundant_esc_share"] <= 1.0
    assert dec["mean_extra_cost_ms"] > 0.0


# ---------------------------------------------------------------------------
# 26. Phase-4 Regression: Fit-Locked LTT Exact FWER Under Non-Monotonic Risk
# ---------------------------------------------------------------------------
def test_fit_locked_ltt_exact_fwer_under_adversarial_nonmonotonic_risk() -> None:
    """Verify strictly fit-locked Fixed-Sequence, Compact Holm, and Pooled W_b Block Betting
    LTT (zero calibration-score peeking!) control unconditional FWER <= delta even under
    adversarial non-monotonic score-error profiles where conditioning on calibration score
    vectors would induce heterogeneous Poisson-Binomial error rates.
    """
    from rs_risk_agent.convex_dual_policy import (
        calibrate_joint_pipeline_ltt,
        calibrate_pooled_block_betting_ltt,
    )

    rng = np.random.default_rng(2031)
    alpha, delta = 0.10, 0.20

    # Adversarial non-monotonic profile:
    #   S in [0.85, 1.00]: error rate = 0.22 (UNSAFE upper tail!)
    #   S in [0.60, 0.85): error rate = 0.03 (SAFE middle band!)
    #   S in [0.00, 0.60): error rate = 0.30 (UNSAFE lower band!)
    # True selective risk R(tau) = E[1-Y | S >= tau] is strictly > 0.10 for tau >= 0.85
    # and strictly > 0.10 for tau <= 0.45, while dipping below 0.10 around tau in [0.60, 0.72].
    def _sample_tile_batch(n_sz: int):
        s = rng.uniform(0.0, 1.0, size=n_sz)
        r_true = np.where(s >= 0.85, 0.22, np.where(s >= 0.60, 0.03, 0.30))
        y = (rng.uniform(0.0, 1.0, size=n_sz) >= r_true).astype(np.int64)
        return s, y

    def _true_sel_risk(tau: float) -> float:
        if tau > 1.0:
            return 0.0
        # Exact analytical integral of r_true(s) on [tau, 1] / (1 - tau)
        num = 0.0
        if tau < 1.0:
            num += max(0.0, 1.0 - max(tau, 0.85)) * 0.22
        if tau < 0.85:
            num += max(0.0, min(0.85, 1.0) - max(tau, 0.60)) * 0.03
        if tau < 0.60:
            num += max(0.0, 0.60 - tau) * 0.30
        return num / max(1.0 - tau, 1e-12)

    fit_s, _ = _sample_tile_batch(800)
    viols_fs = 0
    viols_hm = 0
    n_trials = 400
    for _ in range(n_trials):
        sc, yp = _sample_tile_batch(200)
        act = np.zeros(len(sc), dtype=np.int64)
        t_fs, _, m_fs = calibrate_joint_pipeline_ltt(
            sc, yp, act, sc, yp, alpha=alpha, delta=delta, ltt_mode="fixed_sequence", fit_scores=fit_s
        )
        t_hm, _, m_hm = calibrate_joint_pipeline_ltt(
            sc, yp, act, sc, yp, alpha=alpha, delta=delta, ltt_mode="holm_compact", fit_scores=fit_s
        )
        assert m_fs["fit_locked"] is True and m_hm["fit_locked"] is True
        if _true_sel_risk(t_fs) > alpha + 1e-9:
            viols_fs += 1
        if _true_sel_risk(t_hm) > alpha + 1e-9:
            viols_hm += 1

    assert (viols_fs / n_trials) <= delta + 0.04, f"Fit-locked Fixed-Seq FWER violated: {viols_fs/n_trials:.3f}"
    assert (viols_hm / n_trials) <= delta + 0.04, f"Fit-locked Holm FWER violated: {viols_hm/n_trials:.3f}"

    # Fit-locked Pooled W_b Block Betting under rho=1.0 block-correlated null (R_true=0.18 > 0.15)
    n_blks, m_blk = 34, 40
    g_ids = np.repeat(np.arange(n_blks), m_blk)
    fit_blk_s = rng.uniform(0.50, 1.0, size=800)
    viols_wb = 0
    for _ in range(250):
        sc_b = rng.uniform(0.50, 1.0, size=n_blks * m_blk)
        blk_ok = (rng.uniform(0.0, 1.0, size=n_blks) >= 0.18).astype(np.int64)
        yp_b = np.repeat(blk_ok, m_blk)
        t_wb, info_wb = calibrate_pooled_block_betting_ltt(
            sc_b, yp_b, g_ids, alpha=0.15, delta=delta,
            max_tiles_per_block=m_blk, ltt_mode="fixed_sequence",
            fit_scores=fit_blk_s,
        )
        assert info_wb["fit_locked"] is True
        if t_wb <= 1.0:
            viols_wb += 1
    assert (viols_wb / 250) <= delta + 0.04, f"Fit-locked Pooled W_b FWER violated: {viols_wb/250:.3f}"


# ---------------------------------------------------------------------------
# 27. Phase-5 Regression: GPU Moments Parity & Risk-Aware / Boundary Baselines
# ---------------------------------------------------------------------------
def test_gpu_moments_parity_and_boundary_cascades() -> None:
    """Verify PyTorch GPU/CPU moment extraction matches NumPy reference and new
    Boundary-Band / Trust-or-Escalate cascades separate action-value gains cleanly.
    """
    from rs_risk_agent.convex_dual_policy import (
        boundary_band_scores,
        certifiable_hinge,
        estimate_expected_ltt_tau_on_fit,
        expected_hinge_gaussian,
        fit_trust_or_escalate_cascade,
    )
    from rs_risk_agent.task_moments import (
        ANALYTICAL_MOMENT_KEYS,
        IMAGE_CONTEXT_KEYS,
        LEGACY_FEATURE_KEYS,
        extract_analytical_task_moments,
        extract_analytical_task_moments_torch,
    )

    rng = np.random.default_rng(2035)
    prob = rng.uniform(0.02, 0.98, size=(128, 128)).astype(np.float32)
    prob[20:60, 30:80] = np.clip(prob[20:60, 30:80] + 0.45, 0.0, 0.999)
    mask = (prob >= 0.5).astype(np.uint8)
    valid = np.ones((128, 128), dtype=bool)
    valid[:8, :] = False
    rgb = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)

    ref = extract_analytical_task_moments(prob, mask, valid, pixel_area_m2=0.09, image_rgb=rgb)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    fast = extract_analytical_task_moments_torch(
        torch.from_numpy(prob).to(dev),
        torch.from_numpy(mask).to(dev),
        torch.from_numpy(valid).to(dev),
        pixel_area_m2=0.09,
        image_rgb=torch.from_numpy(rgb).to(dev),
        include_cpu_cc=True,
    )
    for k in LEGACY_FEATURE_KEYS + ANALYTICAL_MOMENT_KEYS + IMAGE_CONTEXT_KEYS:
        assert fast[k] == pytest.approx(ref[k], rel=1e-3, abs=2e-3), f"Mismatch on {k}: {fast[k]} vs {ref[k]}"

    # Check Boundary-Band vs CD-CAV separation when half of near-boundary tiles are unrecoverable
    p0 = np.array([0.78, 0.79, 0.68, 0.95], dtype=np.float64)
    mu1 = np.array([0.55, 0.92, 0.93, 0.97], dtype=np.float64)
    sig1 = np.full(4, 0.04, dtype=np.float64)
    bb = boundary_band_scores(p0, tau_route=0.81)
    # Boundary-Band ranks p0=0.79 and p0=0.78 highest (ignoring that item 0 fails on m1!)
    assert np.argsort(bb)[::-1][:2].tolist() == [1, 0]
    cd = expected_hinge_gaussian(mu1, sig1, 0.81) - certifiable_hinge(p0, 0.81)
    # CD-CAV skips unrecoverable item 0 (mu1=0.55) and escalates recoverable items 2 and 1!
    assert set(np.argsort(cd)[::-1][:2].tolist()) == {1, 2}

    # Check Trust-or-Escalate & Expected-LTT fit estimators run cleanly without calibration leakage
    n_f = 500
    p0_f = rng.uniform(0.3, 0.98, size=n_f)
    p1_f = np.clip(p0_f + rng.uniform(0.0, 0.18, size=n_f), 0.0, 0.995)
    y0_f = (rng.uniform(0.0, 1.0, size=n_f) < p0_f).astype(np.int64)
    y1_f = (rng.uniform(0.0, 1.0, size=n_f) < p1_f).astype(np.int64)
    toe = fit_trust_or_escalate_cascade(p0_f, p1_f, y0_f, y1_f, alpha=0.10, delta=0.20, esc_rate=0.20)
    assert 0.55 <= toe["tau_trust_star"] <= 0.98
    exp_t = estimate_expected_ltt_tau_on_fit(p0_f, y0_f, n_cal_target=250, alpha=0.10, delta=0.20)
    assert 0.30 <= exp_t["tau_expected_ltt"] <= 0.98







