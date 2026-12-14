"""Command-line interface for resource checking, bounded execution, and independent offline evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .adapters import ActionReplayStore, FileBackedModelAdapter, SegmentationModelAdapter, TorchSegmentationAdapter
from .contracts import ExperimentKind, TaskRequest
from .evaluator import compute_m1a_paired_diagnostics, evaluate_run_log
from .raster_io import resolve_ref
from .runner import (
    B0FixedInitialPolicy,
    B2RuleCheckedPolicy,
    B3aSelectiveThresholdPolicy,
    B3bThresholdCascadePolicy,
    BoundedRunner,
    DecisionPolicy,
)


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def check_resources_from_config(config_path: Path, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Inspect config & verify real resource availability without fabricating missing paths."""
    cfg = _load_yaml(config_path)
    resolved_base = base_dir.resolve() if base_dir is not None else config_path.parent.resolve()

    res_cfg = cfg.get("resources", {})
    models_cfg = cfg.get("models", {})
    proto_cfg = cfg.get("protocol", {})

    items: List[Dict[str, Any]] = []
    blockers: List[str] = []

    for key in ("task_manifest", "gt_manifest", "spatial_split_manifest", "replay_cache_manifest"):
        val = res_cfg.get(key)
        if not val:
            status = "MISSING"
            resolved = None
            if key in {"task_manifest"}:
                blockers.append(f"resources.{key} is unset (required for M0)")
        else:
            p = resolve_ref(str(val), base_dir=resolved_base)
            resolved = str(p)
            if p.exists():
                status = "VERIFIED"
            else:
                status = "MISSING_ON_DISK"
                blockers.append(f"resources.{key} does not exist at {p}")
        items.append({"name": f"resources.{key}", "configured": val, "resolved": resolved, "status": status})

    for mkey in ("initial", "alternative"):
        m = models_cfg.get(mkey, {}) or {}
        mid = m.get("model_id")
        atype = m.get("adapter_type")
        wpath = m.get("weights_path")
        prob_avail = m.get("probability_available")
        if not mid or not atype:
            status = "MISSING"
            if mkey == "initial":
                blockers.append("models.initial is unset (required for M0 real loop)")
        else:
            if wpath:
                wp = resolve_ref(str(wpath), base_dir=resolved_base)
                status = "VERIFIED" if wp.exists() else "MISSING_ON_DISK"
                if not wp.exists() and mkey == "initial":
                    blockers.append(f"models.initial.weights_path not found at {wp}")
            else:
                status = "CONFIGURED_NO_WEIGHTS_PATH"
        items.append(
            {
                "name": f"models.{mkey}",
                "model_id": mid,
                "adapter_type": atype,
                "probability_available": prob_avail,
                "status": status,
            }
        )

    env_info: Dict[str, Any] = {"python": sys.version.split()[0]}
    try:
        import torch

        env_info["torch"] = torch.__version__
        env_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env_info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        env_info["torch_error"] = str(exc)

    return {
        "config_path": str(config_path.resolve()),
        "base_dir": str(resolved_base),
        "experiment_kind": cfg.get("project", {}).get("experiment_kind", "real"),
        "thresholds_frozen": bool(proto_cfg.get("thresholds_frozen", False)),
        "m0_real_ready": len(blockers) == 0,
        "blockers": blockers,
        "items": items,
        "environment": env_info,
    }


def _build_adapter(model_cfg: Dict[str, Any], base_dir: Path) -> SegmentationModelAdapter:
    atype = model_cfg.get("adapter_type")
    if atype == "file_backed":
        manifest = resolve_ref(str(model_cfg["weights_path"]), base_dir=base_dir)
        return FileBackedModelAdapter(
            model_id=str(model_cfg["model_id"]),
            manifest_path=manifest,
            probability_available=bool(model_cfg["probability_available"]),
            label_semantic=str(model_cfg.get("label_semantic") or "unknown"),
            threshold=float(model_cfg.get("threshold", 0.5)),
            base_dir=base_dir,
        )
    if atype == "torch_callable":
        wp = resolve_ref(str(model_cfg["weights_path"]), base_dir=base_dir) if model_cfg.get("weights_path") else None
        return TorchSegmentationAdapter(
            model_id=str(model_cfg["model_id"]),
            entrypoint=str(model_cfg["entrypoint"]),
            weights_path=wp,
            probability_available=bool(model_cfg["probability_available"]),
            label_semantic=str(model_cfg.get("label_semantic") or "unknown"),
            threshold=float(model_cfg.get("threshold", 0.5)),
            device=str(model_cfg.get("device", "auto")),
            input_spec=model_cfg.get("input_spec") or {},
        )
    raise ValueError(f"Unsupported adapter_type '{atype}'. Expected 'file_backed' or 'torch_callable'.")


def _build_policy(args: argparse.Namespace) -> DecisionPolicy:
    p = args.policy.lower()
    if p == "b0":
        return B0FixedInitialPolicy()
    if p == "b2":
        return B2RuleCheckedPolicy()
    if p == "b3a":
        return B3aSelectiveThresholdPolicy(
            accept_threshold=args.accept_threshold,
            score_name=args.score_name,
            empty_prediction_policy=args.empty_prediction_policy,
        )
    if p == "b3b":
        return B3bThresholdCascadePolicy(
            accept_threshold=args.accept_threshold,
            escalate_threshold=args.escalate_threshold,
            post_accept_threshold=args.post_accept_threshold,
            score_name=args.score_name,
            empty_prediction_policy=args.empty_prediction_policy,
            selector_mode=args.selector_mode,
        )
    raise ValueError(f"Unknown policy '{args.policy}'. Choose from: b0, b2, b3a, b3b.")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rs_risk_agent",
        description="Task-conditional risk & budget-constrained decision runtime for remote sensing building interpretation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. check-resources
    p_chk = sub.add_parser("check-resources", help="Verify config paths, model specs, and environment readiness.")
    p_chk.add_argument("--config", required=True, help="Path to YAML config file.")
    p_chk.add_argument("--base-dir", default=None, help="Optional explicit base directory for resolving relative paths.")

    # 2. run
    p_run = sub.add_parser("run", help="Run bounded online decision loop (strictly GT-isolated).")
    p_run.add_argument("--config", required=True, help="Path to YAML config file.")
    p_run.add_argument("--policy", required=True, choices=["b0", "b2", "b3a", "b3b"], help="Decision policy.")
    p_run.add_argument("--out", required=True, help="Output directory for run_log.jsonl and generated artifacts.")
    p_run.add_argument("--base-dir", default=None, help="Optional base directory for relative refs.")
    p_run.add_argument("--run-id", default=None, help="Explicit run identifier.")
    p_run.add_argument("--accept-threshold", type=float, default=0.80)
    p_run.add_argument("--escalate-threshold", type=float, default=0.80)
    p_run.add_argument("--post-accept-threshold", type=float, default=None)
    p_run.add_argument("--score-name", default="sdc_original", choices=["sdc_original", "neg_mean_entropy"])
    p_run.add_argument("--empty-prediction-policy", default="bg_confidence", choices=["bg_confidence", "original_zero"])
    p_run.add_argument("--selector-mode", default="higher_online_score", choices=["higher_online_score", "latest"])

    # 3. evaluate
    p_eval = sub.add_parser("evaluate", help="Independent offline evaluator joining run_log.jsonl with gt_manifest.jsonl.")
    p_eval.add_argument("--run-log", required=True, help="Path to run_log.jsonl produced by `run`.")
    p_eval.add_argument("--gt-manifest", required=True, help="Independent ground-truth manifest JSONL.")
    p_eval.add_argument("--config", required=True, help="Protocol YAML config.")
    p_eval.add_argument("--out", required=True, help="Output JSON path for evaluation report.")
    p_eval.add_argument("--base-dir", default=None, help="Optional base directory for resolving GT/image refs.")

    # 4. diagnose-m1a
    p_diag = sub.add_parser("diagnose-m1a", help="Generate M1a two-task & two-model paired diagnostics.")
    p_diag.add_argument("--initial-eval", required=True, help="Offline evaluation JSON for initial model (B0/B2).")
    p_diag.add_argument("--alt-eval", required=True, help="Offline evaluation JSON for alternative model.")
    p_diag.add_argument("--avg-budget-sec", type=float, default=None, help="Average cost budget B for offline oracle.")
    p_diag.add_argument("--max-request-cost-sec", type=float, default=30.0)
    p_diag.add_argument("--out", required=True, help="Output JSON path for M1a diagnostics.")

    args = parser.parse_args(argv)

    if args.command == "check-resources":
        report = check_resources_from_config(
            Path(args.config),
            base_dir=Path(args.base_dir) if args.base_dir else None,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["m0_real_ready"] else 2

    if args.command == "run":
        cfg_path = Path(args.config)
        cfg = _load_yaml(cfg_path)
        base_dir = Path(args.base_dir).resolve() if args.base_dir else cfg_path.parent.resolve()
        task_manifest = resolve_ref(str(cfg["resources"]["task_manifest"]), base_dir=base_dir)

        requests: List[TaskRequest] = []
        with task_manifest.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if line:
                    requests.append(TaskRequest.from_dict(json.loads(line)))

        init_adapter = _build_adapter(cfg["models"]["initial"], base_dir=base_dir)
        alt_cfg = cfg.get("models", {}).get("alternative") or {}
        alt_adapter = _build_adapter(alt_cfg, base_dir=base_dir) if alt_cfg.get("model_id") else None
        store = ActionReplayStore(initial_adapter=init_adapter, alternative_adapter=alt_adapter)

        policy = _build_policy(args)
        run_id = args.run_id or cfg.get("project", {}).get("run_id") or f"{policy.policy_name}_run"
        exp_kind = cfg.get("project", {}).get("experiment_kind", ExperimentKind.REAL.value)

        runner = BoundedRunner(
            store=store,
            policy=policy,
            protocol_cfg=cfg.get("protocol", {}),
            base_dir=base_dir,
            run_id=run_id,
            experiment_kind=exp_kind,
        )
        outcomes, log_path = runner.run_batch(requests, output_dir=Path(args.out))
        status_counts: Dict[str, int] = {}
        for o in outcomes:
            status_counts[o.status] = status_counts.get(o.status, 0) + 1
        summary = {
            "run_id": run_id,
            "experiment_kind": exp_kind,
            "policy": policy.policy_name,
            "requests_processed": len(outcomes),
            "status_counts": status_counts,
            "run_log_path": str(log_path),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "evaluate":
        cfg_path = Path(args.config)
        cfg = _load_yaml(cfg_path)
        base_dir = Path(args.base_dir).resolve() if args.base_dir else cfg_path.parent.resolve()
        report = evaluate_run_log(
            run_log_path=Path(args.run_log),
            gt_manifest_path=Path(args.gt_manifest),
            protocol_cfg=cfg.get("protocol", {}),
            base_dir=base_dir,
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            json.dumps(
                {
                    "evaluator_version": report["evaluator_version"],
                    "thresholds_frozen": report["thresholds_frozen"],
                    "experiment_kinds": report["experiment_kinds"],
                    "overall": report["overall"],
                    "report_path": str(out_path),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "diagnose-m1a":
        init_doc = json.loads(Path(args.initial_eval).read_text(encoding="utf-8"))
        alt_doc = json.loads(Path(args.alt_eval).read_text(encoding="utf-8"))
        diag = compute_m1a_paired_diagnostics(
            initial_evals=init_doc["per_request"],
            alt_evals=alt_doc["per_request"],
            avg_cost_budget_sec=args.avg_budget_sec,
            max_request_cost_sec=args.max_request_cost_sec,
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(diag, indent=2, ensure_ascii=False))
        return 0

    return 1
