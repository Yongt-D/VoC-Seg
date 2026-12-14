"""Real segmentation model adapters and action-ordered replay cache.

Strict discipline:
- `ActionReplayStore` NEVER exposes unexecuted action artifacts to `OnlineState`
  or policies. An artifact is exposed ONLY when `execute(...)` is explicitly invoked.
- Replay logs record BOTH original `real_execution_cost_sec` and `replay_wall_sec`.
- Hard-mask-only adapters (`probability_available=False`) strictly return `prob=None`.
"""

from __future__ import annotations

import importlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

from .contracts import ActionType, ArtifactReadError, SpatialMeta, TaskRequest
from .raster_io import read_2d_array, resolve_ref, write_mask_geotiff_or_npy


@dataclass
class ModelPredictionResult:
    model_id: str
    mask: np.ndarray
    prob: Optional[np.ndarray]
    probability_available: bool
    threshold_used: Optional[float]
    label_semantic: str
    mask_ref: str
    prob_ref: Optional[str]
    real_execution_cost_sec: float
    replay_wall_sec: float
    cache_hit: bool
    provenance: Dict[str, Any] = field(default_factory=dict)


class SegmentationModelAdapter(ABC):
    """Abstract interface for a frozen real building segmentation model."""

    def __init__(
        self,
        model_id: str,
        probability_available: bool,
        label_semantic: str = "unknown",
        threshold: float = 0.5,
    ) -> None:
        self.model_id = model_id
        self.probability_available = bool(probability_available)
        self.label_semantic = label_semantic
        self.threshold = float(threshold)

    @abstractmethod
    def predict(
        self,
        request: TaskRequest,
        image_data: np.ndarray,
        spatial_meta: SpatialMeta,
        output_dir: Path,
        params: Optional[Dict[str, Any]] = None,
    ) -> ModelPredictionResult:
        """Execute inference and return readable mask (+ optional real foreground probability)."""


class FileBackedModelAdapter(SegmentationModelAdapter):
    """Adapter serving real pre-exported model outputs with recorded real inference cost.

    Each manifest entry (JSONL) maps `image_id` (and optionally `model_id`) to:
    - `mask_ref`: path to saved binary mask (.tif / .npy)
    - `prob_ref`: optional path to saved float foreground probability map (.tif / .npy)
    - `probability_available`: bool (must match adapter contract)
    - `real_execution_cost_sec`: measured real inference time on target hardware
    - `provenance`: dict recording model version, checkpoint, device, preprocessing
    """

    def __init__(
        self,
        model_id: str,
        manifest_path: Union[str, Path],
        probability_available: bool,
        label_semantic: str = "unknown",
        threshold: float = 0.5,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__(
            model_id=model_id,
            probability_available=probability_available,
            label_semantic=label_semantic,
            threshold=threshold,
        )
        self.manifest_path = Path(manifest_path)
        self.base_dir = Path(base_dir) if base_dir is not None else self.manifest_path.parent
        self._records: Dict[str, Dict[str, Any]] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            raise ArtifactReadError(f"Model output manifest not found: {self.manifest_path}")
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec_model = rec.get("model_id")
                if rec_model is not None and str(rec_model) != self.model_id:
                    continue
                img_id = str(rec["image_id"])
                self._records[img_id] = rec

    def predict(
        self,
        request: TaskRequest,
        image_data: np.ndarray,
        spatial_meta: SpatialMeta,
        output_dir: Path,
        params: Optional[Dict[str, Any]] = None,
    ) -> ModelPredictionResult:
        t0 = time.perf_counter()
        rec = self._records.get(request.image_id)
        if rec is None:
            raise ArtifactReadError(
                f"No pre-exported prediction found for image_id='{request.image_id}' "
                f"and model_id='{self.model_id}' in {self.manifest_path}"
            )
        mask_ref = str(rec["mask_ref"])
        mask = read_2d_array(mask_ref, base_dir=self.base_dir)

        rec_prob_avail = bool(rec.get("probability_available", self.probability_available))
        if rec_prob_avail != self.probability_available:
            raise ArtifactReadError(
                f"Probability contract mismatch for model '{self.model_id}' on '{request.image_id}': "
                f"adapter={self.probability_available}, manifest={rec_prob_avail}"
            )

        prob: Optional[np.ndarray] = None
        prob_ref: Optional[str] = None
        if self.probability_available:
            if not rec.get("prob_ref"):
                raise ArtifactReadError(
                    f"Model '{self.model_id}' declares probability_available=True but prob_ref is missing "
                    f"for image_id='{request.image_id}'."
                )
            prob_ref = str(rec["prob_ref"])
            prob = read_2d_array(prob_ref, base_dir=self.base_dir).astype(np.float32)

        if "real_execution_cost_sec" not in rec or rec["real_execution_cost_sec"] is None:
            raise ArtifactReadError(
                f"Missing measured 'real_execution_cost_sec' for model '{self.model_id}', "
                f"image_id='{request.image_id}'."
            )
        real_cost = float(rec["real_execution_cost_sec"])
        replay_wall = float(time.perf_counter() - t0)
        return ModelPredictionResult(
            model_id=self.model_id,
            mask=mask,
            prob=prob,
            probability_available=self.probability_available,
            threshold_used=rec.get("threshold_used", self.threshold),
            label_semantic=str(rec.get("label_semantic", self.label_semantic)),
            mask_ref=str(resolve_ref(mask_ref, base_dir=self.base_dir)),
            prob_ref=str(resolve_ref(prob_ref, base_dir=self.base_dir)) if prob_ref else None,
            real_execution_cost_sec=real_cost,
            replay_wall_sec=replay_wall,
            cache_hit=True,
            provenance=dict(rec.get("provenance", {})),
        )


class TorchSegmentationAdapter(SegmentationModelAdapter):
    """Frozen PyTorch segmentation adapter measuring real wall-clock inference latency.

    Users supply a callable entrypoint `module.path:factory_fn` (returning a frozen
    `torch.nn.Module` or callable accepting `(image_np, spatial_meta)` and returning either
    a 2D foreground probability tensor/array or a 2D binary hard mask depending on
    `probability_available`).
    """

    def __init__(
        self,
        model_id: str,
        entrypoint: str,
        weights_path: Optional[Union[str, Path]],
        probability_available: bool,
        label_semantic: str = "unknown",
        threshold: float = 0.5,
        device: str = "auto",
        input_spec: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            model_id=model_id,
            probability_available=probability_available,
            label_semantic=label_semantic,
            threshold=threshold,
        )
        self.entrypoint = entrypoint
        self.weights_path = str(weights_path) if weights_path is not None else None
        self.device_spec = device
        self.input_spec = dict(input_spec or {})
        self._callable: Optional[Callable[..., Any]] = None
        self._resolved_device: Optional[str] = None

    def _ensure_loaded(self) -> Tuple[Callable[..., Any], str]:
        if self._callable is not None and self._resolved_device is not None:
            return self._callable, self._resolved_device
        import torch

        if self.device_spec == "auto":
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            dev = self.device_spec
        if ":" not in self.entrypoint:
            raise ValueError(f"Invalid entrypoint '{self.entrypoint}'. Expected 'module.path:factory_fn'.")
        mod_name, fn_name = self.entrypoint.split(":", 1)
        module = importlib.import_module(mod_name)
        factory = getattr(module, fn_name)
        model_obj = factory(
            weights_path=self.weights_path,
            device=dev,
            input_spec=self.input_spec,
        )
        if hasattr(model_obj, "eval"):
            model_obj.eval()
        self._callable = model_obj
        self._resolved_device = dev
        return model_obj, dev

    def predict(
        self,
        request: TaskRequest,
        image_data: np.ndarray,
        spatial_meta: SpatialMeta,
        output_dir: Path,
        params: Optional[Dict[str, Any]] = None,
    ) -> ModelPredictionResult:
        import torch

        model_fn, dev = self._ensure_loaded()
        if dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            raw_out = model_fn(image_data, spatial_meta)
        if dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        real_cost = float(time.perf_counter() - t0)

        if hasattr(raw_out, "detach"):
            arr = raw_out.detach().cpu().numpy()
        else:
            arr = np.asarray(raw_out)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]

        if self.probability_available:
            prob = arr.astype(np.float32)
            mask = (prob >= self.threshold).astype(np.uint8)
        else:
            prob = None
            mask = arr.astype(np.uint8)

        out_dir = Path(output_dir) / "artifacts" / request.request_id
        out_dir.mkdir(parents=True, exist_ok=True)
        mask_path = write_mask_geotiff_or_npy(mask, out_dir / f"{self.model_id}_mask.npy")
        prob_path: Optional[Path] = None
        if prob is not None:
            prob_path = out_dir / f"{self.model_id}_prob.npy"
            np.save(prob_path, prob)

        return ModelPredictionResult(
            model_id=self.model_id,
            mask=mask,
            prob=prob,
            probability_available=self.probability_available,
            threshold_used=self.threshold,
            label_semantic=self.label_semantic,
            mask_ref=str(mask_path),
            prob_ref=str(prob_path) if prob_path is not None else None,
            real_execution_cost_sec=real_cost,
            replay_wall_sec=0.0,
            cache_hit=False,
            provenance={
                "entrypoint": self.entrypoint,
                "weights_path": self.weights_path,
                "device": dev,
                "input_spec": self.input_spec,
            },
        )


class ActionReplayStore:
    """Action-gated execution/replay router with strict chronological evidence exposure.

    - Maps `ActionType.RUN_INITIAL_MODEL` and `ActionType.RUN_ALTERNATIVE_MODEL` to their
      respective `SegmentationModelAdapter` instances.
    - Guarantees that an unexecuted action's outputs are NEVER placed in `OnlineState`.
    - Tracks executed deterministic `(request_id, action_type, canonical_params)` calls to
      flag duplicate calls without fabricating new evidence.
    """

    def __init__(
        self,
        initial_adapter: SegmentationModelAdapter,
        alternative_adapter: Optional[SegmentationModelAdapter] = None,
    ) -> None:
        self._adapters: Dict[str, SegmentationModelAdapter] = {
            ActionType.RUN_INITIAL_MODEL.value: initial_adapter,
        }
        if alternative_adapter is not None:
            self._adapters[ActionType.RUN_ALTERNATIVE_MODEL.value] = alternative_adapter
        self._executed_cache: Dict[Tuple[str, str, str], ModelPredictionResult] = {}

    def has_action(self, action_type: str) -> bool:
        return action_type in self._adapters

    def get_model_id(self, action_type: str) -> Optional[str]:
        adapter = self._adapters.get(action_type)
        return adapter.model_id if adapter is not None else None

    def available_model_actions(self) -> Tuple[str, ...]:
        return tuple(self._adapters.keys())

    def execute(
        self,
        request: TaskRequest,
        action_type: str,
        image_data: np.ndarray,
        spatial_meta: SpatialMeta,
        output_dir: Path,
        params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[ModelPredictionResult, bool]:
        """Execute an action and return `(result, is_duplicate_call)`.

        If the exact deterministic `(request_id, action_type, params)` was already
        executed in this session, returns the previously produced result with
        `is_duplicate_call=True` and zero fabricated extra information.
        """
        if action_type not in self._adapters:
            raise ValueError(f"Action '{action_type}' is not available in this ActionReplayStore.")
        norm_params = json.dumps(params or {}, sort_keys=True)
        call_key = (request.request_id, action_type, norm_params)
        if call_key in self._executed_cache:
            prev = self._executed_cache[call_key]
            return prev, True
        adapter = self._adapters[action_type]
        result = adapter.predict(
            request=request,
            image_data=image_data,
            spatial_meta=spatial_meta,
            output_dir=output_dir,
            params=params,
        )
        self._executed_cache[call_key] = result
        return result, False
