"""Online data contracts and strict ground-truth isolation guards.

IMPORTANT:
- This module defines ONLY online-visible contracts and resource specs.
- Ground-truth structures live exclusively in `evaluator.py` so online execution
  paths structurally and dynamically exclude labels, true metrics, and oracle choices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class GroundTruthLeakageError(RuntimeError):
    """Raised when forbidden ground-truth, true-metric, or oracle data enters online state."""


class ArtifactReadError(RuntimeError):
    """Raised when an image, mask, or probability artifact cannot be read."""


class TaskType(str, Enum):
    T_MASK = "T-mask"
    T_AREA = "T-area"
    JOINT = "joint"


class TerminalStatus(str, Enum):
    ACCEPTED = "accepted"
    DEFERRED = "deferred"
    NEEDS_CLARIFICATION = "needs_clarification"
    FAILED = "failed"


class DataRole(str, Enum):
    FIT = "fit"
    SELECT = "select"
    CALIBRATE = "calibrate"
    TEST = "test"
    UNASSIGNED = "unassigned"


class ExperimentKind(str, Enum):
    REAL = "real"
    SYNTHETIC_LOGIC_CHECK = "synthetic_logic_check"


class ActionType(str, Enum):
    RUN_INITIAL_MODEL = "run_initial_model"
    RUN_ALTERNATIVE_MODEL = "run_alternative_model"
    ACCEPT = "accept"
    DEFER = "defer"
    CLARIFY = "clarify"
    FAIL = "fail"


FORBIDDEN_ONLINE_KEYS = frozenset(
    {
        "gt_path",
        "gt_ref",
        "gt_mask_path",
        "gt_mask_ref",
        "ground_truth",
        "ground_truth_mask",
        "label_path",
        "label_ref",
        "true_iou",
        "true_iou_fg",
        "true_area_m2",
        "true_coverage",
        "true_coverage_ratio",
        "area_error_m2",
        "coverage_error_ratio",
        "offline_passed",
        "is_correct",
        "oracle_action",
        "oracle_model",
        "oracle_choice",
        "unexecuted_cache",
        "cached_alt_artifact",
    }
)


def assert_no_forbidden_online_fields(obj: Any, path: str = "online_state") -> None:
    """Recursively verify that no ground-truth, true-metric, or oracle fields exist."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return
    if isinstance(obj, Enum):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k).strip().lower()
            if key_str in FORBIDDEN_ONLINE_KEYS:
                raise GroundTruthLeakageError(
                    f"Forbidden online field '{k}' detected at '{path}.{k}'"
                )
            assert_no_forbidden_online_fields(v, f"{path}.{k}")
        return
    if is_dataclass(obj):
        for f_name in obj.__dataclass_fields__:
            if f_name.lower() in FORBIDDEN_ONLINE_KEYS:
                raise GroundTruthLeakageError(
                    f"Forbidden dataclass field '{f_name}' detected at '{path}.{f_name}'"
                )
            assert_no_forbidden_online_fields(getattr(obj, f_name), f"{path}.{f_name}")
        return
    if isinstance(obj, (list, tuple, set)):
        for idx, item in enumerate(obj):
            assert_no_forbidden_online_fields(item, f"{path}[{idx}]")
        return


@dataclass
class SpatialMeta:
    height: int
    width: int
    crs_wkt: Optional[str] = None
    crs_epsg: Optional[int] = None
    is_projected: bool = False
    is_geographic: bool = False
    linear_units: Optional[str] = None
    unit_to_meter_factor: Optional[float] = None
    pixel_width_m: Optional[float] = None
    pixel_height_m: Optional[float] = None
    pixel_area_m2: Optional[float] = None
    area_authority: str = "unavailable"  # projected_crs | verified_resolution_metadata | unavailable
    area_authority_note: str = ""
    nodata_value: Optional[float] = None
    valid_pixel_count: int = 0
    total_pixel_count: int = 0
    valid_fraction: float = 0.0
    label_semantic: str = "unknown"  # rooftop | footprint | unknown


@dataclass
class TaskRequest:
    request_id: str
    image_id: str
    spatial_group_id: str
    region_id: str
    task_type: str
    image_ref: str
    data_role: str = DataRole.UNASSIGNED.value
    valid_mask_ref: Optional[str] = None
    declared_resolution_m: Optional[float] = None
    resolution_source: Optional[str] = None
    expected_label_semantic: Optional[str] = None
    require_physical_area: bool = True
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_types = {t.value for t in TaskType}
        if self.task_type not in valid_types:
            raise ValueError(f"Invalid task_type '{self.task_type}'. Must be one of {sorted(valid_types)}")
        valid_roles = {r.value for r in DataRole}
        if self.data_role not in valid_roles:
            raise ValueError(f"Invalid data_role '{self.data_role}'. Must be one of {sorted(valid_roles)}")
        assert_no_forbidden_online_fields(self.extra_metadata, path=f"TaskRequest({self.request_id}).extra_metadata")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskRequest":
        assert_no_forbidden_online_fields(data, path="TaskRequest.from_dict")
        return cls(
            request_id=str(data["request_id"]),
            image_id=str(data["image_id"]),
            spatial_group_id=str(data["spatial_group_id"]),
            region_id=str(data.get("region_id", "unknown_region")),
            task_type=str(data["task_type"]),
            image_ref=str(data["image_ref"]),
            data_role=str(data.get("data_role", DataRole.UNASSIGNED.value)),
            valid_mask_ref=data.get("valid_mask_ref"),
            declared_resolution_m=data.get("declared_resolution_m"),
            resolution_source=data.get("resolution_source"),
            expected_label_semantic=data.get("expected_label_semantic"),
            require_physical_area=bool(data.get("require_physical_area", True)),
            extra_metadata=dict(data.get("extra_metadata", {})),
        )


@dataclass
class ArtifactRecord:
    artifact_id: str
    action_type: str
    model_id: str
    mask_ref: str
    prob_ref: Optional[str]
    probability_available: bool
    threshold_used: Optional[float]
    label_semantic: str
    shape: Tuple[int, int]
    spatial_meta: SpatialMeta
    provenance: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DeterministicCheckResult:
    passed: bool
    clarification_required: bool
    hard_failure_reasons: List[str] = field(default_factory=list)
    clarification_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checks_detail: Dict[str, bool] = field(default_factory=dict)


@dataclass
class EvidenceRecord:
    artifact_id: str
    model_id: str
    probability_available: bool
    empty_prediction: bool
    fg_pixel_count: int
    valid_pixel_count: int
    fg_ratio: float
    valid_fraction: float
    area_m2: Optional[float]
    valid_area_m2: Optional[float]
    coverage_ratio: Optional[float]
    coverage_basis: str  # physical_area_m2 | pixel_ratio_only
    sdc_original: Optional[float]
    sdc_unavailable_reason: Optional[str]
    mean_prob_fg: Optional[float]
    mean_prob_all: Optional[float]
    max_prob: Optional[float]
    mean_bg_confidence_on_empty: Optional[float]
    mean_entropy: Optional[float]
    boundary_uncertainty: Optional[float]
    extraction_cost_sec: float


@dataclass
class ActionLog:
    step_index: int
    action_type: str
    model_id: Optional[str]
    input_ref: str
    params: Dict[str, Any]
    status: str  # ok | error | duplicate_detected | budget_blocked
    cache_hit: bool
    duplicate_call: bool
    real_execution_cost_sec: float
    replay_wall_sec: float
    artifact_id: Optional[str] = None
    error_message: Optional[str] = None


@dataclass
class DecisionRecord:
    step_index: int
    policy_name: str
    policy_version: str
    visible_artifact_ids: List[str]
    risk_score: Optional[float]
    estimated_net_gain: Optional[float]
    candidate_actions: List[str]
    selected_action: str
    selected_artifact_id: Optional[str]
    reason: str
    spent_real_cost_sec: float
    remaining_cost_budget_sec: float
    remaining_actions: int


@dataclass
class OnlineState:
    request: TaskRequest
    image_spatial_meta: Optional[SpatialMeta] = None
    artifacts: List[ArtifactRecord] = field(default_factory=list)
    checks: Dict[str, DeterministicCheckResult] = field(default_factory=dict)
    evidence: Dict[str, EvidenceRecord] = field(default_factory=dict)
    action_logs: List[ActionLog] = field(default_factory=list)
    decisions: List[DecisionRecord] = field(default_factory=list)
    spent_real_cost_sec: float = 0.0
    spent_replay_wall_sec: float = 0.0
    segmentation_calls_used: int = 0
    actions_used: int = 0
    max_actions: int = 2
    max_segmentation_calls: int = 2
    max_request_cost_sec: float = 30.0
    selected_artifact_id: Optional[str] = None

    @property
    def remaining_cost_budget_sec(self) -> float:
        return max(0.0, self.max_request_cost_sec - self.spent_real_cost_sec)

    @property
    def remaining_actions(self) -> int:
        return max(0, self.max_actions - self.actions_used)

    @property
    def remaining_segmentation_calls(self) -> int:
        return max(0, self.max_segmentation_calls - self.segmentation_calls_used)

    def get_artifact(self, artifact_id: Optional[str]) -> Optional[ArtifactRecord]:
        if artifact_id is None:
            return None
        for art in self.artifacts:
            if art.artifact_id == artifact_id:
                return art
        return None


@dataclass
class TerminalOutcome:
    run_id: str
    experiment_kind: str
    request_id: str
    image_id: str
    spatial_group_id: str
    region_id: str
    data_role: str
    task_type: str
    status: str
    selected_artifact_id: Optional[str]
    selected_model_id: Optional[str]
    candidate_mask_ref: Optional[str]
    delivered_mask_ref: Optional[str]
    delivered_area_m2: Optional[float]
    delivered_coverage_ratio: Optional[float]
    delivered_coverage_basis: Optional[str]
    valid_fraction: Optional[float]
    pixel_area_m2: Optional[float]
    area_authority: Optional[str]
    label_semantic: Optional[str]
    reason: str
    policy_name: str
    policy_version: str
    total_real_cost_sec: float
    total_replay_wall_sec: float
    segmentation_calls_used: int
    actions_used: int
    action_logs: List[Dict[str, Any]]
    decisions: List[Dict[str, Any]]
    evidence_by_artifact: Dict[str, Dict[str, Any]]
    checks_by_artifact: Dict[str, Dict[str, Any]]
    extra_provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        assert_no_forbidden_online_fields(payload, path=f"TerminalOutcome({self.request_id})")
        return payload
