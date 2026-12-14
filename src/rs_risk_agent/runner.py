"""Bounded online execution engine, online-only artifact selection, and minimal baselines.

Enforces:
- Strict ground-truth isolation before every policy step (`assert_no_forbidden_online_fields`).
- Per-request hard caps (`max_actions`, `max_segmentation_calls`, `max_request_cost_sec`).
- Separate tracking of `real_execution_cost_sec` vs `replay_wall_sec`.
- Shared online-only artifact selection across methods and baselines.
- Explicit terminal states: `accepted`, `deferred`, `needs_clarification`, `failed`.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .adapters import ActionReplayStore
from .checks import check_request_prerequisites, run_artifact_deterministic_checks
from .contracts import (
    ActionLog,
    ActionType,
    ArtifactReadError,
    ArtifactRecord,
    DecisionRecord,
    ExperimentKind,
    OnlineState,
    TaskRequest,
    TerminalOutcome,
    TerminalStatus,
    assert_no_forbidden_online_fields,
)
from .evidence import extract_evidence
from .raster_io import read_image_and_spatial_meta


def compute_online_confidence_score(
    evidence_rec: Any,
    score_name: str = "sdc_original",
    empty_prediction_policy: str = "bg_confidence",
) -> Optional[float]:
    """Compute a scalar higher-is-better online confidence score strictly from online evidence.

    - For `sdc_original`: returns original SDC on non-empty predictions; on empty predictions,
      `empty_prediction_policy == 'original_zero'` preserves exact 0.0, whereas
      `empty_prediction_policy == 'bg_confidence'` uses `mean_bg_confidence_on_empty`
      (explicitly separated so the original SDC field itself is never mutated).
    - For `neg_mean_entropy`: returns `1.0 - mean_entropy` in `[0, 1]`.
    - Returns `None` if probability signals are unavailable.
    """
    if not evidence_rec.probability_available:
        return None
    if score_name == "sdc_original":
        if evidence_rec.empty_prediction:
            if empty_prediction_policy == "original_zero":
                return evidence_rec.sdc_original
            return evidence_rec.mean_bg_confidence_on_empty
        return evidence_rec.sdc_original
    if score_name == "neg_mean_entropy":
        if evidence_rec.mean_entropy is None:
            return None
        return float(1.0 - evidence_rec.mean_entropy)
    raise ValueError(f"Unknown online score_name '{score_name}'")


class OnlineArtifactSelector:
    """Selects among already-generated valid artifacts using strictly online evidence."""

    def __init__(
        self,
        mode: str = "higher_online_score",
        score_name: str = "sdc_original",
        empty_prediction_policy: str = "bg_confidence",
    ) -> None:
        if mode not in {"latest", "higher_online_score"}:
            raise ValueError(f"Unsupported selector mode '{mode}'")
        self.mode = mode
        self.score_name = score_name
        self.empty_prediction_policy = empty_prediction_policy

    def select(self, state: OnlineState) -> Tuple[Optional[str], Optional[float], str]:
        valid_ids = [
            art.artifact_id
            for art in state.artifacts
            if art.artifact_id in state.checks and state.checks[art.artifact_id].passed
        ]
        if not valid_ids:
            return None, None, "no_valid_artifact_available"
        if self.mode == "latest" or len(valid_ids) == 1:
            chosen = valid_ids[-1]
            sc = compute_online_confidence_score(
                state.evidence[chosen],
                score_name=self.score_name,
                empty_prediction_policy=self.empty_prediction_policy,
            )
            return chosen, sc, f"selector_{self.mode}"

        best_id: Optional[str] = None
        best_score: float = -1e18
        any_scored = False
        for aid in valid_ids:
            sc = compute_online_confidence_score(
                state.evidence[aid],
                score_name=self.score_name,
                empty_prediction_policy=self.empty_prediction_policy,
            )
            if sc is not None:
                any_scored = True
                if sc > best_score:
                    best_score = sc
                    best_id = aid
        if not any_scored or best_id is None:
            chosen = valid_ids[-1]
            return chosen, None, "selector_fallback_latest_no_prob_score"
        return best_id, float(best_score), f"selector_higher_{self.score_name}"


class DecisionPolicy(ABC):
    """Per-request fixed policy acting strictly on `OnlineState`."""

    policy_name: str = "base_policy"
    policy_version: str = "0.1.0"

    @abstractmethod
    def decide(
        self,
        state: OnlineState,
        available_model_actions: Tuple[str, ...],
    ) -> Tuple[str, Optional[str], Optional[float], Optional[float], str]:
        """Return `(action, selected_artifact_id, risk_score, estimated_net_gain, reason)`."""


class B0FixedInitialPolicy(DecisionPolicy):
    """B0: Always run initial model and accept its artifact (no rule or risk gating)."""

    policy_name = "B0_fixed_initial"
    policy_version = "0.1.0"

    def decide(
        self,
        state: OnlineState,
        available_model_actions: Tuple[str, ...],
    ) -> Tuple[str, Optional[str], Optional[float], Optional[float], str]:
        if not state.artifacts:
            return ActionType.RUN_INITIAL_MODEL.value, None, None, None, "run_initial_model"
        return ActionType.ACCEPT.value, state.artifacts[0].artifact_id, None, None, "b0_fixed_accept_initial"


class B2RuleCheckedPolicy(DecisionPolicy):
    """B2: Initial model + deterministic geospatial/contract checks."""

    policy_name = "B2_rule_checked"
    policy_version = "0.1.0"

    def decide(
        self,
        state: OnlineState,
        available_model_actions: Tuple[str, ...],
    ) -> Tuple[str, Optional[str], Optional[float], Optional[float], str]:
        if not state.artifacts:
            return ActionType.RUN_INITIAL_MODEL.value, None, None, None, "run_initial_model"
        art = state.artifacts[0]
        chk = state.checks[art.artifact_id]
        if chk.clarification_required:
            return (
                ActionType.CLARIFY.value,
                None,
                None,
                None,
                "; ".join(chk.clarification_reasons),
            )
        if not chk.passed:
            return (
                ActionType.FAIL.value,
                None,
                None,
                None,
                "deterministic_check_failed: " + "; ".join(chk.hard_failure_reasons),
            )
        return ActionType.ACCEPT.value, art.artifact_id, None, None, "b2_deterministic_checks_passed"


class B3aSelectiveThresholdPolicy(DecisionPolicy):
    """B3a: Initial model + deterministic checks + single online confidence/SDC threshold."""

    policy_name = "B3a_selective_threshold"
    policy_version = "0.1.0"

    def __init__(
        self,
        accept_threshold: float = 0.80,
        score_name: str = "sdc_original",
        empty_prediction_policy: str = "bg_confidence",
    ) -> None:
        self.accept_threshold = float(accept_threshold)
        self.score_name = score_name
        self.empty_prediction_policy = empty_prediction_policy

    def decide(
        self,
        state: OnlineState,
        available_model_actions: Tuple[str, ...],
    ) -> Tuple[str, Optional[str], Optional[float], Optional[float], str]:
        if not state.artifacts:
            return ActionType.RUN_INITIAL_MODEL.value, None, None, None, "run_initial_model"
        art = state.artifacts[0]
        chk = state.checks[art.artifact_id]
        if chk.clarification_required:
            return ActionType.CLARIFY.value, None, None, None, "; ".join(chk.clarification_reasons)
        if not chk.passed:
            return ActionType.FAIL.value, None, None, None, "; ".join(chk.hard_failure_reasons)

        ev = state.evidence[art.artifact_id]
        score = compute_online_confidence_score(
            ev,
            score_name=self.score_name,
            empty_prediction_policy=self.empty_prediction_policy,
        )
        if score is None:
            return (
                ActionType.DEFER.value,
                art.artifact_id,
                None,
                None,
                f"probability_unavailable_for_{self.score_name}",
            )
        risk = float(1.0 - score)
        if score >= self.accept_threshold:
            return (
                ActionType.ACCEPT.value,
                art.artifact_id,
                risk,
                None,
                f"{self.score_name}={score:.4f} >= accept_threshold={self.accept_threshold:.4f}",
            )
        return (
            ActionType.DEFER.value,
            art.artifact_id,
            risk,
            None,
            f"{self.score_name}={score:.4f} < accept_threshold={self.accept_threshold:.4f}",
        )


class B3bThresholdCascadePolicy(DecisionPolicy):
    """B3b: Initial -> deterministic check -> optional escalation to alt model -> online selection -> accept/defer."""

    policy_name = "B3b_threshold_cascade"
    policy_version = "0.1.0"

    def __init__(
        self,
        accept_threshold: float = 0.80,
        escalate_threshold: float = 0.80,
        post_accept_threshold: Optional[float] = None,
        score_name: str = "sdc_original",
        empty_prediction_policy: str = "bg_confidence",
        selector_mode: str = "higher_online_score",
        fail_on_budget_block: bool = False,
    ) -> None:
        self.accept_threshold = float(accept_threshold)
        self.escalate_threshold = float(escalate_threshold)
        self.post_accept_threshold = (
            float(post_accept_threshold) if post_accept_threshold is not None else float(accept_threshold)
        )
        self.score_name = score_name
        self.empty_prediction_policy = empty_prediction_policy
        self.selector = OnlineArtifactSelector(
            mode=selector_mode,
            score_name=score_name,
            empty_prediction_policy=empty_prediction_policy,
        )
        self.fail_on_budget_block = bool(fail_on_budget_block)

    def decide(
        self,
        state: OnlineState,
        available_model_actions: Tuple[str, ...],
    ) -> Tuple[str, Optional[str], Optional[float], Optional[float], str]:
        if not state.artifacts:
            return ActionType.RUN_INITIAL_MODEL.value, None, None, None, "run_initial_model"

        # Stage 1: only initial artifact exists
        if len(state.artifacts) == 1:
            art0 = state.artifacts[0]
            chk0 = state.checks[art0.artifact_id]
            if chk0.clarification_required:
                return ActionType.CLARIFY.value, None, None, None, "; ".join(chk0.clarification_reasons)
            if not chk0.passed:
                # Deterministic artifact failure -> try alt model if available & budgeted
                if ActionType.RUN_ALTERNATIVE_MODEL.value in available_model_actions:
                    if (
                        self.fail_on_budget_block
                        or (
                            state.remaining_actions > 0
                            and state.remaining_segmentation_calls > 0
                            and state.remaining_cost_budget_sec > 0
                        )
                    ):
                        return (
                            ActionType.RUN_ALTERNATIVE_MODEL.value,
                            None,
                            1.0,
                            None,
                            "initial_deterministic_failure_escalate_alt",
                        )
                return ActionType.FAIL.value, None, 1.0, None, "; ".join(chk0.hard_failure_reasons)

            score0 = compute_online_confidence_score(
                state.evidence[art0.artifact_id],
                score_name=self.score_name,
                empty_prediction_policy=self.empty_prediction_policy,
            )
            if score0 is None:
                return ActionType.DEFER.value, art0.artifact_id, None, None, "probability_unavailable"
            risk0 = float(1.0 - score0)
            if score0 >= self.accept_threshold:
                return (
                    ActionType.ACCEPT.value,
                    art0.artifact_id,
                    risk0,
                    None,
                    f"stage1_accept:{self.score_name}={score0:.4f}",
                )
            if score0 < self.escalate_threshold and ActionType.RUN_ALTERNATIVE_MODEL.value in available_model_actions:
                can_escalate = (
                    state.remaining_actions > 0
                    and state.remaining_segmentation_calls > 0
                    and state.remaining_cost_budget_sec > 0
                )
                if can_escalate or self.fail_on_budget_block:
                    return (
                        ActionType.RUN_ALTERNATIVE_MODEL.value,
                        None,
                        risk0,
                        None,
                        f"stage1_escalate:{self.score_name}={score0:.4f} < {self.escalate_threshold:.4f}",
                    )
                return (
                    ActionType.DEFER.value,
                    art0.artifact_id,
                    risk0,
                    None,
                    "escalation_skipped_budget_or_action_limit_reached",
                )
            return ActionType.DEFER.value, art0.artifact_id, risk0, None, f"stage1_defer:{self.score_name}={score0:.4f}"

        # Stage 2: both initial and alternative artifacts exist -> strictly online selection
        chosen_id, chosen_score, sel_reason = self.selector.select(state)
        if chosen_id is None:
            return ActionType.FAIL.value, None, 1.0, None, "all_artifacts_failed_deterministic_checks"
        if chosen_score is None:
            return ActionType.DEFER.value, chosen_id, None, None, f"{sel_reason}; probability_unavailable"
        risk_post = float(1.0 - chosen_score)
        if chosen_score >= self.post_accept_threshold:
            return (
                ActionType.ACCEPT.value,
                chosen_id,
                risk_post,
                None,
                f"stage2_accept:{sel_reason};{self.score_name}={chosen_score:.4f}",
            )
        return (
            ActionType.DEFER.value,
            chosen_id,
            risk_post,
            None,
            f"stage2_defer:{sel_reason};{self.score_name}={chosen_score:.4f} < {self.post_accept_threshold:.4f}",
        )


class BoundedRunner:
    """Executes structured tasks under strict GT isolation, budget caps, and full cost logging."""

    def __init__(
        self,
        store: ActionReplayStore,
        policy: DecisionPolicy,
        protocol_cfg: Optional[Dict[str, Any]] = None,
        base_dir: Optional[Union[str, Path]] = None,
        run_id: str = "unnamed_run",
        experiment_kind: str = ExperimentKind.REAL.value,
        precheck_clarification: bool = True,
    ) -> None:
        self.store = store
        self.policy = policy
        self.protocol_cfg = dict(protocol_cfg or {})
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.run_id = run_id
        self.experiment_kind = experiment_kind
        self.precheck_clarification = bool(precheck_clarification)

        budget_cfg = self.protocol_cfg.get("budget", {})
        self.max_actions = int(budget_cfg.get("max_actions_per_request", 2))
        self.max_segmentation_calls = int(budget_cfg.get("max_segmentation_calls", 2))
        self.max_request_cost_sec = float(budget_cfg.get("max_request_cost_sec", 30.0))

    def run_request(self, request: TaskRequest, output_dir: Union[str, Path]) -> TerminalOutcome:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        assert_no_forbidden_online_fields(request, path=f"request({request.request_id})")

        state = OnlineState(
            request=request,
            max_actions=self.max_actions,
            max_segmentation_calls=self.max_segmentation_calls,
            max_request_cost_sec=self.max_request_cost_sec,
        )

        # Step 0: Read image & trustworthy spatial metadata
        t_io = time.perf_counter()
        allow_fallback = bool(
            self.protocol_cfg.get("t_area", {}).get("allow_pixel_resolution_fallback", False)
        )
        try:
            image_data, valid_mask, spatial_meta = read_image_and_spatial_meta(
                image_ref=request.image_ref,
                base_dir=self.base_dir,
                valid_mask_ref=request.valid_mask_ref,
                declared_resolution_m=request.declared_resolution_m,
                resolution_source=request.resolution_source,
                allow_pixel_resolution_fallback=allow_fallback,
                label_semantic=request.expected_label_semantic or "unknown",
            )
        except ArtifactReadError as exc:
            io_sec = float(time.perf_counter() - t_io)
            state.spent_real_cost_sec += io_sec
            return self._finalize(
                state,
                status=TerminalStatus.FAILED.value,
                selected_artifact_id=None,
                reason=f"image_read_failed: {exc}",
            )

        io_sec = float(time.perf_counter() - t_io)
        state.spent_real_cost_sec += io_sec
        state.image_spatial_meta = spatial_meta

        # Optional pre-execution clarification gate (never runs on B0 so B0 vs B2 remains distinguishable)
        if self.precheck_clarification and self.policy.policy_name != B0FixedInitialPolicy.policy_name:
            pre_chk = check_request_prerequisites(request, spatial_meta, protocol_cfg=self.protocol_cfg)
            if pre_chk.clarification_required and not pre_chk.hard_failure_reasons:
                return self._finalize(
                    state,
                    status=TerminalStatus.NEEDS_CLARIFICATION.value,
                    selected_artifact_id=None,
                    reason="; ".join(pre_chk.clarification_reasons),
                )
            if pre_chk.hard_failure_reasons:
                return self._finalize(
                    state,
                    status=TerminalStatus.FAILED.value,
                    selected_artifact_id=None,
                    reason="; ".join(pre_chk.hard_failure_reasons),
                )

        # Bounded policy execution loop
        max_loop_steps = self.max_actions + 4
        for step_idx in range(max_loop_steps):
            # Strict runtime ground-truth isolation check before every decision
            assert_no_forbidden_online_fields(state, path=f"OnlineState({request.request_id})@step{step_idx}")

            avail_actions = self.store.available_model_actions()
            cand_actions = list(avail_actions) + [
                ActionType.ACCEPT.value,
                ActionType.DEFER.value,
                ActionType.CLARIFY.value,
                ActionType.FAIL.value,
            ]
            action, sel_aid, risk_score, net_gain, reason = self.policy.decide(state, avail_actions)

            state.decisions.append(
                DecisionRecord(
                    step_index=step_idx,
                    policy_name=self.policy.policy_name,
                    policy_version=self.policy.policy_version,
                    visible_artifact_ids=[a.artifact_id for a in state.artifacts],
                    risk_score=risk_score,
                    estimated_net_gain=net_gain,
                    candidate_actions=cand_actions,
                    selected_action=action,
                    selected_artifact_id=sel_aid,
                    reason=reason,
                    spent_real_cost_sec=state.spent_real_cost_sec,
                    remaining_cost_budget_sec=state.remaining_cost_budget_sec,
                    remaining_actions=state.remaining_actions,
                )
            )

            # Terminal decision branches
            if action == ActionType.ACCEPT.value:
                if sel_aid is None or state.get_artifact(sel_aid) is None:
                    return self._finalize(
                        state,
                        status=TerminalStatus.FAILED.value,
                        selected_artifact_id=None,
                        reason="policy_attempted_accept_without_artifact",
                    )
                return self._finalize(
                    state,
                    status=TerminalStatus.ACCEPTED.value,
                    selected_artifact_id=sel_aid,
                    reason=reason,
                )
            if action == ActionType.DEFER.value:
                return self._finalize(
                    state,
                    status=TerminalStatus.DEFERRED.value,
                    selected_artifact_id=sel_aid,
                    reason=reason,
                )
            if action == ActionType.CLARIFY.value:
                return self._finalize(
                    state,
                    status=TerminalStatus.NEEDS_CLARIFICATION.value,
                    selected_artifact_id=None,
                    reason=reason,
                )
            if action == ActionType.FAIL.value:
                return self._finalize(
                    state,
                    status=TerminalStatus.FAILED.value,
                    selected_artifact_id=None,
                    reason=reason,
                )

            # Model execution actions (paid actions)
            if action in {ActionType.RUN_INITIAL_MODEL.value, ActionType.RUN_ALTERNATIVE_MODEL.value}:
                # Enforce per-request hard action / segmentation / budget caps
                if state.remaining_actions <= 0 or state.remaining_segmentation_calls <= 0:
                    state.action_logs.append(
                        ActionLog(
                            step_index=step_idx,
                            action_type=action,
                            model_id=self.store.get_model_id(action),
                            input_ref=request.image_ref,
                            params={},
                            status="budget_blocked",
                            cache_hit=False,
                            duplicate_call=False,
                            real_execution_cost_sec=0.0,
                            replay_wall_sec=0.0,
                            error_message="max_actions_or_segmentation_calls_exhausted",
                        )
                    )
                    return self._finalize(
                        state,
                        status=TerminalStatus.FAILED.value,
                        selected_artifact_id=None,
                        reason="budget_exhausted: max_actions_or_segmentation_calls_reached",
                    )
                if state.spent_real_cost_sec >= state.max_request_cost_sec:
                    state.action_logs.append(
                        ActionLog(
                            step_index=step_idx,
                            action_type=action,
                            model_id=self.store.get_model_id(action),
                            input_ref=request.image_ref,
                            params={},
                            status="budget_blocked",
                            cache_hit=False,
                            duplicate_call=False,
                            real_execution_cost_sec=0.0,
                            replay_wall_sec=0.0,
                            error_message="max_request_cost_sec_exhausted",
                        )
                    )
                    return self._finalize(
                        state,
                        status=TerminalStatus.FAILED.value,
                        selected_artifact_id=None,
                        reason="budget_exhausted: max_request_cost_sec_reached",
                    )

                try:
                    pred, is_dup = self.store.execute(
                        request=request,
                        action_type=action,
                        image_data=image_data,
                        spatial_meta=spatial_meta,
                        output_dir=out_dir,
                    )
                except Exception as exc:
                    state.actions_used += 1
                    state.segmentation_calls_used += 1
                    state.action_logs.append(
                        ActionLog(
                            step_index=step_idx,
                            action_type=action,
                            model_id=self.store.get_model_id(action),
                            input_ref=request.image_ref,
                            params={},
                            status="error",
                            cache_hit=False,
                            duplicate_call=False,
                            real_execution_cost_sec=0.0,
                            replay_wall_sec=0.0,
                            error_message=str(exc),
                        )
                    )
                    return self._finalize(
                        state,
                        status=TerminalStatus.FAILED.value,
                        selected_artifact_id=None,
                        reason=f"model_execution_error({action}): {exc}",
                    )

                if is_dup:
                    state.actions_used += 1
                    state.action_logs.append(
                        ActionLog(
                            step_index=step_idx,
                            action_type=action,
                            model_id=pred.model_id,
                            input_ref=request.image_ref,
                            params={},
                            status="duplicate_detected",
                            cache_hit=True,
                            duplicate_call=True,
                            real_execution_cost_sec=0.0,
                            replay_wall_sec=0.0,
                            error_message="deterministic_duplicate_call_blocked",
                        )
                    )
                    return self._finalize(
                        state,
                        status=TerminalStatus.FAILED.value,
                        selected_artifact_id=None,
                        reason=f"deterministic_duplicate_call_detected:{action}",
                    )

                artifact_id = f"{request.request_id}_step{step_idx}_{pred.model_id}"
                art_record = ArtifactRecord(
                    artifact_id=artifact_id,
                    action_type=action,
                    model_id=pred.model_id,
                    mask_ref=pred.mask_ref,
                    prob_ref=pred.prob_ref,
                    probability_available=pred.probability_available,
                    threshold_used=pred.threshold_used,
                    label_semantic=pred.label_semantic,
                    shape=(int(pred.mask.shape[0]), int(pred.mask.shape[1])) if pred.mask.ndim == 2 else (-1, -1),
                    spatial_meta=spatial_meta,
                    provenance=pred.provenance,
                )
                chk_res = run_artifact_deterministic_checks(
                    request=request,
                    artifact=art_record,
                    mask=pred.mask,
                    prob=pred.prob,
                    valid_mask=valid_mask,
                    spatial_meta=spatial_meta,
                    protocol_cfg=self.protocol_cfg,
                )
                # Extract evidence only if mask shape matches valid_mask
                if pred.mask.ndim == 2 and pred.mask.shape == valid_mask.shape:
                    ev_res = extract_evidence(
                        artifact=art_record,
                        mask=pred.mask,
                        prob=pred.prob,
                        valid_mask=valid_mask,
                        spatial_meta=spatial_meta,
                    )
                else:
                    ev_res = extract_evidence(
                        artifact=art_record,
                        mask=np.zeros(valid_mask.shape, dtype=np.uint8),
                        prob=None,
                        valid_mask=np.zeros(valid_mask.shape, dtype=bool),
                        spatial_meta=spatial_meta,
                    )

                state.actions_used += 1
                state.segmentation_calls_used += 1
                state.spent_real_cost_sec += float(pred.real_execution_cost_sec) + float(ev_res.extraction_cost_sec)
                state.spent_replay_wall_sec += float(pred.replay_wall_sec) + float(ev_res.extraction_cost_sec)

                state.artifacts.append(art_record)
                state.checks[artifact_id] = chk_res
                state.evidence[artifact_id] = ev_res
                state.action_logs.append(
                    ActionLog(
                        step_index=step_idx,
                        action_type=action,
                        model_id=pred.model_id,
                        input_ref=request.image_ref,
                        params={},
                        status="ok",
                        cache_hit=pred.cache_hit,
                        duplicate_call=False,
                        real_execution_cost_sec=float(pred.real_execution_cost_sec),
                        replay_wall_sec=float(pred.replay_wall_sec),
                        artifact_id=artifact_id,
                    )
                )

                # Hard cost cap check after action completion
                if state.spent_real_cost_sec > state.max_request_cost_sec:
                    return self._finalize(
                        state,
                        status=TerminalStatus.FAILED.value,
                        selected_artifact_id=None,
                        reason=(
                            f"budget_exhausted: spent_real_cost_sec={state.spent_real_cost_sec:.4f} "
                            f"> max_request_cost_sec={state.max_request_cost_sec:.4f}"
                        ),
                    )
                continue

            return self._finalize(
                state,
                status=TerminalStatus.FAILED.value,
                selected_artifact_id=None,
                reason=f"unknown_policy_action:{action}",
            )

        return self._finalize(
            state,
            status=TerminalStatus.FAILED.value,
            selected_artifact_id=None,
            reason="budget_exhausted: max_loop_steps_reached",
        )

    def run_batch(
        self,
        requests: List[TaskRequest],
        output_dir: Union[str, Path],
    ) -> Tuple[List[TerminalOutcome], Path]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        outcomes: List[TerminalOutcome] = []
        log_path = out_dir / "run_log.jsonl"
        with log_path.open("w", encoding="utf-8") as f:
            for req in requests:
                outcome = self.run_request(req, output_dir=out_dir)
                outcomes.append(outcome)
                f.write(json.dumps(outcome.to_dict(), ensure_ascii=False) + "\n")
        return outcomes, log_path

    def _finalize(
        self,
        state: OnlineState,
        status: str,
        selected_artifact_id: Optional[str],
        reason: str,
    ) -> TerminalOutcome:
        art = state.get_artifact(selected_artifact_id)
        ev = state.evidence.get(selected_artifact_id) if selected_artifact_id else None
        meta = art.spatial_meta if art is not None else state.image_spatial_meta

        # Only populate delivered_* when status == accepted AND physical area authority is valid.
        # `candidate_mask_ref` preserves traceability for deferred artifacts without counting as delivered.
        candidate_mask_ref: Optional[str] = art.mask_ref if art is not None else None
        delivered_area: Optional[float] = None
        delivered_cov: Optional[float] = None
        delivered_cov_basis: Optional[str] = None
        delivered_mask_ref: Optional[str] = None
        if status == TerminalStatus.ACCEPTED.value and art is not None and ev is not None:
            delivered_mask_ref = art.mask_ref
            delivered_area = ev.area_m2  # strictly None if area_authority == unavailable
            delivered_cov = ev.coverage_ratio
            delivered_cov_basis = ev.coverage_basis

        return TerminalOutcome(
            run_id=self.run_id,
            experiment_kind=self.experiment_kind,
            request_id=state.request.request_id,
            image_id=state.request.image_id,
            spatial_group_id=state.request.spatial_group_id,
            region_id=state.request.region_id,
            data_role=state.request.data_role,
            task_type=state.request.task_type,
            status=status,
            selected_artifact_id=selected_artifact_id,
            selected_model_id=art.model_id if art is not None else None,
            candidate_mask_ref=candidate_mask_ref,
            delivered_mask_ref=delivered_mask_ref,
            delivered_area_m2=delivered_area,
            delivered_coverage_ratio=delivered_cov,
            delivered_coverage_basis=delivered_cov_basis,
            valid_fraction=meta.valid_fraction if meta is not None else None,
            pixel_area_m2=meta.pixel_area_m2 if meta is not None else None,
            area_authority=meta.area_authority if meta is not None else None,
            label_semantic=art.label_semantic if art is not None else None,
            reason=reason,
            policy_name=self.policy.policy_name,
            policy_version=self.policy.policy_version,
            total_real_cost_sec=float(state.spent_real_cost_sec),
            total_replay_wall_sec=float(state.spent_replay_wall_sec),
            segmentation_calls_used=int(state.segmentation_calls_used),
            actions_used=int(state.actions_used),
            action_logs=[asdict(x) for x in state.action_logs],
            decisions=[asdict(x) for x in state.decisions],
            evidence_by_artifact={k: asdict(v) for k, v in state.evidence.items()},
            checks_by_artifact={k: asdict(v) for k, v in state.checks.items()},
        )
