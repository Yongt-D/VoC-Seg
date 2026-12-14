"""VoC-Seg: Value-of-Computation Cascade for Risk-Controlled Image Segmentation.

Official reference implementation for:
    "The Value of Computation for Risk-Controlled Image Segmentation"
    (Submitted to IEEE Transactions on Pattern Analysis and Machine Intelligence)
"""
from __future__ import annotations

from voc_seg.certification import (
    META_MISSING_ABSTENTION,
    BlockBettingResult,
    TileLTTResult,
    VocCascadeDecision,
    VocCascadePipeline,
    block_betting_ltt,
    continuous_loss_block_betting_ltt,
    tile_ltt,
)
from voc_seg.controller import (
    FourStateExtraTrees,
    S4MLP,
    compute_frechet_violations,
    h_calibration_loss,
)
from voc_seg.moments import (
    extract_multiclass_moments,
    extract_signed_measure_moments,
    extract_signed_measure_moments_torch,
)
from voc_seg.routing import (
    cd_cav_expected_hinge,
    fit_locked_fp_ltt_threshold,
    solve_multi_action_dual_bisection,
)

__all__ = [
    "META_MISSING_ABSTENTION",
    "BlockBettingResult",
    "TileLTTResult",
    "VocCascadeDecision",
    "VocCascadePipeline",
    "FourStateExtraTrees",
    "S4MLP",
    "compute_frechet_violations",
    "h_calibration_loss",
    "extract_multiclass_moments",
    "extract_signed_measure_moments",
    "extract_signed_measure_moments_torch",
    "cd_cav_expected_hinge",
    "fit_locked_fp_ltt_threshold",
    "solve_multi_action_dual_bisection",
    "block_betting_ltt",
    "continuous_loss_block_betting_ltt",
    "tile_ltt",
]
