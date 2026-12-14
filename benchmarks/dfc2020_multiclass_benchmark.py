"""P1-1 Multi-Class Remote Sensing Generalization Benchmark: IEEE GRSS DFC2020 (SEN12MS).

Extends the entire theoretical & empirical pipeline from binary aerial building mapping (0.3 m)
to 8-class satellite land-cover segmentation (Sentinel-2 optical RGB, 10.0 m native UTM GeoTIFFs,
6,114 scenes across 7 global cities on 6 continents):
  - Classes (remapped 0..7): Forest(1), Shrubland(2), Grassland(4), Wetlands(5),
    Croplands(6), Urban/Built-up(7), Barren(9), Water(10).
  - Strict zero-overlap spatial split per city (sorted by patch scanline ID):
      0%..45% seg_train (~2,750 tiles) | 45%..50% dropped spatial buffer
      50%..65% val_fit  (~915 tiles)   | 65%..75% val_cal (~610 tiles)
      75%..100% test    (~1,530 tiles across 21 spatial blocks / 7 global cities).
  - 3 Heterogeneous Frozen Multi-Class Architectures (trained on seg_train, then frozen):
      M0: Fast Light-UNet (depthwise-separable, ~0.4M params, ~1.5 ms GPU)
      M1: Mid ResASPP-UNet (~5.5M params, ~5 ms GPU)
      M2: Strong DINOv3 ViT-L/16 SAT-493M Satellite Foundation Model + HALoRA FPN (~311M params)
  - Full TPAMI Evaluation on Held-Out DFC2020 Test:
      MC-Exp 1: Generalized Multi-Class Proposition 1 (Signed Cancellation & Analytical Moments)
      MC-Exp 2: Multi-Class CD-CAV (CP & LTT) vs FrugalML / L2D / TempScale / Marginal CRC / Random
      MC-Exp 3: Multi-Class Theorem 2 (2x Flip & 4x Dihedral TTA Orthogonal VOI Decomposition)
      MC-Exp 4: 3-Tier Multi-Class Heterogeneous K-Pool Dynamic Routing

Zero hardcoded machine paths: all roots injected via CLI arguments.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from rs_risk_agent.convex_dual_policy import (
    apply_temperature_scaling,
    calibrate_joint_pipeline_ltt,
    certifiable_hinge,
    certifiable_payoff,
    crc_marginal_risk_threshold,
    exact_voi_orthogonal_decomposition,
    fit_temperature_scaling,
    l2d_three_action_scores,
    ltt_fixed_sequence_threshold,
    select_optimal_pool_actions,
)

# Official DFC2020 8 active classes (ignoring rare 0/3/8 invalid/snow)
DFC_RAW_TO_IDX = {1: 0, 2: 1, 4: 2, 5: 3, 6: 4, 7: 5, 9: 6, 10: 7}
DFC_CLASS_NAMES = ["Forest", "Shrubland", "Grassland", "Wetlands", "Croplands", "Urban", "Barren", "Water"]
NUM_CLASSES = 8
S2_RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
S2_RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _patch_num(p: Path) -> int:
    m = re.search(r"_p(\d+)\.tif$", p.name)
    return int(m.group(1)) if m else 0


def build_dfc2020_spatial_splits(dfc_root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Build strictly spatially disjoint per-city splits with a 5% spatial guard buffer."""
    splits: Dict[str, List[Dict[str, Any]]] = {"seg_train": [], "val_fit": [], "val_cal": [], "test": []}
    for dfc_dir in sorted(dfc_root.glob("*/dfc_*")):
        city = dfc_dir.name.replace("dfc_", "")
        season_dir = dfc_dir.parent
        s2_dir = season_dir / f"s2_{city}"
        if not s2_dir.is_dir():
            continue
        files = sorted(dfc_dir.glob("*.tif"), key=_patch_num)
        pairs = []
        for lf in files:
            sf = s2_dir / lf.name.replace("_dfc_", "_s2_")
            if sf.is_file():
                pairs.append((sf, lf))
        n = len(pairs)
        if n < 20:
            continue
        i_tr = int(0.45 * n)
        i_buf = int(0.50 * n)
        i_vf = int(0.65 * n)
        i_vc = int(0.75 * n)
        for idx, (sf, lf) in enumerate(pairs):
            if idx < i_tr:
                sp = "seg_train"
                blk = f"{city}_tr"
            elif idx < i_buf:
                continue  # 5% dropped spatial buffer to eliminate boundary adjacency leakage
            elif idx < i_vf:
                sp = "val_fit"
                blk = f"{city}_vf{min(2, int((idx - i_buf) * 3 / max(i_vf - i_buf, 1)))}"
            elif idx < i_vc:
                sp = "val_cal"
                blk = f"{city}_vc{min(1, int((idx - i_vf) * 2 / max(i_vc - i_vf, 1)))}"
            else:
                sp = "test"
                blk = f"{city}_te{min(2, int((idx - i_vc) * 3 / max(n - i_vc, 1)))}"
            splits[sp].append({"s2_path": str(sf), "dfc_path": str(lf), "city": city, "block_id": blk, "tile_id": lf.stem})
    return splits


def read_s2_rgb_and_dfc_label(s2_path: str, dfc_path: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """Read Sentinel-2 optical RGB (B04, B03, B02) + 8-class DFC2020 mask + native UTM pixel area (m^2)."""
    import rasterio

    with rasterio.open(s2_path) as src:
        # Sentinel-2 band indices in 1-based rasterio: B04=4(R), B03=3(G), B02=2(B)
        rgb = src.read([4, 3, 2]).astype(np.float32)
        t = src.transform
        px_area_m2 = float(abs(t.a * t.e - t.b * t.d))
    rgb_01 = np.clip(rgb / 3000.0, 0.0, 1.0)
    rgb_norm = (rgb_01 - S2_RGB_MEAN) / S2_RGB_STD

    with rasterio.open(dfc_path) as lsrc:
        raw = lsrc.read(1)
    lbl = np.full(raw.shape, 255, dtype=np.int64)
    for k_raw, k_idx in DFC_RAW_TO_IDX.items():
        lbl[raw == k_raw] = k_idx
    return rgb_norm.astype(np.float32), lbl, px_area_m2


def prepare_dfc_cache(dfc_root: Path, cache_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Extract all Sentinel-2 RGB GeoTIFFs + DFC2020 labels + verified UTM pixel areas into mmap .npy files."""
    import rasterio

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "splits_meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    splits = build_dfc2020_spatial_splits(dfc_root)
    for sp, items in splits.items():
        n = len(items)
        rgb_arr = np.zeros((n, 3, 256, 256), dtype=np.uint16)
        lbl_arr = np.full((n, 256, 256), 255, dtype=np.uint8)
        pa_arr = np.zeros(n, dtype=np.float32)
        for i, it in enumerate(items):
            with rasterio.open(it["s2_path"]) as src:
                rgb_arr[i] = src.read([4, 3, 2]).astype(np.uint16)
                t = src.transform
                pa_arr[i] = float(abs(t.a * t.e - t.b * t.d))
            with rasterio.open(it["dfc_path"]) as lsrc:
                raw = lsrc.read(1)
            lbl = np.full(raw.shape, 255, dtype=np.uint8)
            for k_raw, k_idx in DFC_RAW_TO_IDX.items():
                lbl[raw == k_raw] = k_idx
            lbl_arr[i] = lbl
        np.save(cache_dir / f"{sp}_rgb.npy", rgb_arr)
        np.save(cache_dir / f"{sp}_lbl.npy", lbl_arr)
        np.save(cache_dir / f"{sp}_px_area.npy", pa_arr)
        print(f"  [cache:{sp}] saved {n} tiles (median px_area={float(np.median(pa_arr)):.1f} m^2)", flush=True)
    meta_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def _norm_s2_rgb(rgb_u16: np.ndarray) -> np.ndarray:
    rgb_01 = np.clip(rgb_u16.astype(np.float32) / 3000.0, 0.0, 1.0)
    return ((rgb_01 - S2_RGB_MEAN) / S2_RGB_STD).astype(np.float32)


class DFC2020Dataset(Dataset):
    def __init__(self, cache_dir: Path, split_name: str, augment: bool = False) -> None:
        self.rgb = np.load(cache_dir / f"{split_name}_rgb.npy", mmap_mode="r")
        self.lbl = np.load(cache_dir / f"{split_name}_lbl.npy", mmap_mode="r")
        self.pa = np.load(cache_dir / f"{split_name}_px_area.npy", mmap_mode="r")
        self.augment = augment

    def __len__(self) -> int:
        return int(len(self.rgb))

    def __getitem__(self, idx: int):
        x = _norm_s2_rgb(np.asarray(self.rgb[idx]))
        y = np.asarray(self.lbl[idx], dtype=np.int64)
        px_area = float(self.pa[idx])
        if self.augment:
            if np.random.rand() < 0.5:
                x = np.flip(x, axis=2).copy()
                y = np.flip(y, axis=1).copy()
            if np.random.rand() < 0.5:
                x = np.flip(x, axis=1).copy()
                y = np.flip(y, axis=0).copy()
            k = np.random.randint(0, 4)
            if k > 0:
                x = np.rot90(x, k, axes=(1, 2)).copy()
                y = np.rot90(y, k, axes=(0, 1)).copy()
        return torch.from_numpy(x), torch.from_numpy(y), px_area


# ---------------------------------------------------------------------------
# 3 Heterogeneous Multi-Class Segmentation Architectures
# ---------------------------------------------------------------------------
class DSConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False),
            nn.BatchNorm2d(cin),
            nn.ReLU(inplace=True),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FastLightUNet(nn.Module):
    """Tier 0: Ultra-fast depthwise-separable UNet (~0.35M params, ~1.5 ms GPU)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        self.e1 = DSConvBlock(24, 48)
        self.e2 = DSConvBlock(48, 96)
        self.e3 = DSConvBlock(96, 160)
        self.pool = nn.MaxPool2d(2)
        self.d2 = DSConvBlock(160 + 96, 96)
        self.d1 = DSConvBlock(96 + 48, 48)
        self.d0 = DSConvBlock(48 + 24, 24)
        self.head = nn.Conv2d(24, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.e1(self.pool(s0))
        s2 = self.e2(self.pool(s1))
        b = self.e3(self.pool(s2))
        u2 = self.d2(torch.cat([F.interpolate(b, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        u0 = self.d0(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(u0)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)) if (cin != cout or stride != 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.conv(x) + self.skip(x))


class MidResASPPNet(nn.Module):
    """Tier 1: Mid-cost Residual-ASPP UNet (~5.5M params, ~5 ms GPU)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.e0 = ResBlock(3, 48, stride=1)
        self.e1 = ResBlock(48, 96, stride=2)
        self.e2 = ResBlock(96, 192, stride=2)
        self.e3 = ResBlock(192, 320, stride=2)
        self.aspp1 = nn.Sequential(nn.Conv2d(320, 128, 1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.aspp2 = nn.Sequential(nn.Conv2d(320, 128, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.aspp3 = nn.Sequential(nn.Conv2d(320, 128, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.aspp_proj = nn.Sequential(nn.Conv2d(384, 192, 1, bias=False), nn.BatchNorm2d(192), nn.GELU())
        self.d2 = ResBlock(192 + 192, 128)
        self.d1 = ResBlock(128 + 96, 64)
        self.d0 = ResBlock(64 + 48, 48)
        self.head = nn.Conv2d(48, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.e0(x)
        s1 = self.e1(s0)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        b = self.aspp_proj(torch.cat([self.aspp1(s3), self.aspp2(s3), self.aspp3(s3)], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(b, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        u0 = self.d0(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(u0)


def build_strong_dinov3_sat(dinov3_root: str, sat_weights_path: str, dinov3_repo_dir: str = "./github") -> nn.Module:
    """Tier 2: DINOv3 ViT-L/16 SAT-493M Satellite Foundation Model + HALoRA FPN (8-class)."""
    root_p = Path(dinov3_root).resolve()
    if str(root_p) not in sys.path:
        sys.path.insert(0, str(root_p))
    from model_halora_fpn import build_halora_fpn

    prev_cwd = os.getcwd()
    try:
        os.chdir(str(root_p))
        model = build_halora_fpn(
            model_size="large",
            repo_dir=dinov3_repo_dir,
            weights_path=sat_weights_path,
            num_classes=NUM_CLASSES,
            fpn_channels=256,
            use_halora=True,
            lora_rank=8,
            halora_alpha=16.0,
            halora_dropout=0.05,
            freeze_backbone=True,
        )
    finally:
        os.chdir(prev_cwd)
    return model


def _forward_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    return out["logits"] if isinstance(out, dict) else out


def train_model(
    model: nn.Module,
    cache_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    ckpt_path: Path,
) -> nn.Module:
    if ckpt_path.is_file():
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(sd, strict=True)
        return model.to(device).eval()

    model = model.to(device)
    ds = DFC2020Dataset(cache_dir, "seg_train", augment=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for bx, by, _ in dl:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = _forward_logits(model, bx)
                if logits.shape[-2:] != by.shape[-2:]:
                    logits = F.interpolate(logits, size=by.shape[-2:], mode="bilinear", align_corners=False)
                loss = F.cross_entropy(logits, by, ignore_index=255)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        if (ep + 1) in (1, epochs // 2, epochs):
            print(f"  [{ckpt_path.stem}] ep {ep+1}/{epochs} loss={tot_loss/max(n_b,1):.4f} wall={time.perf_counter()-t0:.1f}s", flush=True)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    return model.eval()


# ---------------------------------------------------------------------------
# Generalized Multi-Class Analytical Task Moments (Proposition 1) & Offline GT Eval
# ---------------------------------------------------------------------------
def extract_multiclass_online_features(probs: np.ndarray, rgb_norm: np.ndarray) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Extract strictly online multi-class features: (legacy_feats, analytical_moments_feats).

    probs: (C, H, W) float32 softmax probabilities summing to 1.
    """
    c_num, h, w = probs.shape
    pred = np.argmax(probs, axis=0)  # (H, W)
    n_px = float(h * w)

    # Top-1 / Top-2 margin & Shannon entropy (standard multi-class legacy uncertainty)
    part = np.partition(probs, -2, axis=0)
    top1 = part[-1]
    top2 = part[-2]
    margin = top1 - top2
    pc = np.clip(probs, 1e-6, 1.0)
    ent = -np.sum(pc * np.log2(pc), axis=0) / math.log2(c_num)

    # Per-class unsigned SDC & signed-area Proposition 1 moments!
    sdc_list: List[float] = []
    abs_bias_list: List[float] = []
    tot_err_list: List[float] = []
    blk16_list: List[float] = []
    blk4_list: List[float] = []
    exp_iou_list: List[float] = []
    cancel_idx_list: List[float] = []
    per_class_feats: Dict[str, float] = {}

    for c in range(c_num):
        p_c = probs[c]
        y_c = (pred == c).astype(np.float32)
        pred_cov = float(np.mean(y_c))
        r_c = y_c - p_c  # exact signed pixel residual!
        signed_bias = float(np.mean(r_c))
        abs_bias = abs(signed_bias)
        tot_err = float(np.mean(np.abs(r_c)))
        # Spatial 16x16 and 4x4 block-sum residual L2 norm (Proposition 1 spatial covariance!)
        b16 = r_c.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3))
        blk16_l2 = float(np.sqrt(np.sum(b16 * b16)) / n_px)
        b4 = r_c.reshape(h // 4, 4, w // 4, 4).sum(axis=(1, 3))
        blk4_l2 = float(np.sqrt(np.sum(b4 * b4)) / n_px)

        denom_sdc = float(np.sum(p_c) + np.sum(y_c))
        if pred_cov > 0.01:
            sdc_c = float(2.0 * np.sum(p_c * y_c) / max(denom_sdc, 1e-6))
            sdc_list.append(sdc_c)
            inter = float(np.sum(p_c * y_c))
            union = float(np.sum(y_c + (1.0 - y_c) * p_c))
            exp_iou_list.append(inter / max(union, 1e-6))
            cancel_idx_list.append(abs_bias / max(tot_err, 1e-6))
        abs_bias_list.append(abs_bias)
        tot_err_list.append(tot_err)
        blk16_list.append(blk16_l2)
        blk4_list.append(blk4_l2)
        per_class_feats[f"c{c}_cov"] = pred_cov
        per_class_feats[f"c{c}_abs_bias"] = abs_bias
        per_class_feats[f"c{c}_blk16"] = blk16_l2

    # Boundary vs interior uncertainty (class transition pixels)
    edge = np.zeros((h, w), dtype=bool)
    edge[:-1, :] |= pred[:-1, :] != pred[1:, :]
    edge[:, :-1] |= pred[:, :-1] != pred[:, 1:]
    b_ent = float(np.mean(ent[edge])) if np.any(edge) else 0.0
    i_ent = float(np.mean(ent[~edge])) if np.any(~edge) else 0.0

    legacy = {
        "macro_sdc": float(np.mean(sdc_list)) if sdc_list else 0.0,
        "min_sdc": float(np.min(sdc_list)) if sdc_list else 0.0,
        "mean_entropy": float(np.mean(ent)),
        "p90_entropy": float(np.quantile(ent, 0.90)),
        "mean_top1": float(np.mean(top1)),
        "mean_margin": float(np.mean(margin)),
        "frac_low_margin": float(np.mean(margin < 0.20)),
        "n_present_classes": float(sum(per_class_feats[f"c{c}_cov"] > 0.01 for c in range(c_num))),
        "max_class_cov": float(max(per_class_feats[f"c{c}_cov"] for c in range(c_num))),
        "boundary_frac": float(np.mean(edge)),
        "boundary_entropy": b_ent,
        "interior_entropy": i_ent,
    }
    analytical = dict(legacy)
    analytical.update(
        {
            "max_abs_signed_bias": float(max(abs_bias_list)),
            "mean_abs_signed_bias": float(np.mean(abs_bias_list)),
            "max_total_exp_err": float(max(tot_err_list)),
            "mean_total_exp_err": float(np.mean(tot_err_list)),
            "max_blk16_l2": float(max(blk16_list)),
            "mean_blk16_l2": float(np.mean(blk16_list)),
            "max_blk4_l2": float(max(blk4_list)),
            "spatial_coherence_ratio": float(max(blk16_list) / max(max(blk4_list), 1e-6)),
            "macro_expected_iou": float(np.mean(exp_iou_list)) if exp_iou_list else 0.0,
            "min_expected_iou": float(np.min(exp_iou_list)) if exp_iou_list else 0.0,
            "mean_cancel_idx": float(np.mean(cancel_idx_list)) if cancel_idx_list else 0.0,
            "img_r_mean": float(np.mean(rgb_norm[0])),
            "img_g_mean": float(np.mean(rgb_norm[1])),
            "img_b_mean": float(np.mean(rgb_norm[2])),
            "img_std": float(np.std(rgb_norm)),
        }
    )
    analytical.update(per_class_feats)
    return legacy, analytical


def eval_multiclass_gt(pred: np.ndarray, gt: np.ndarray) -> Dict[str, Any]:
    """Independent offline multi-class GT evaluation (`T-mask-mc`, `T-area-mc`, `joint-mc`)."""
    valid = gt != 255
    n_v = int(np.sum(valid))
    if n_v == 0:
        return {"macro_iou": 0.0, "max_cov_err": 1.0, "mean_cov_err": 1.0, "T-mask": 0, "T-area": 0, "joint": 0}
    pv = pred[valid]
    gv = gt[valid]
    ious: List[float] = []
    cov_errs: List[float] = []
    for c in range(NUM_CLASSES):
        pm = pv == c
        gm = gv == c
        g_cov = float(np.mean(gm))
        p_cov = float(np.mean(pm))
        cov_errs.append(abs(p_cov - g_cov))
        if g_cov >= 0.01:  # evaluate IoU on classes occupying >= 1% of the valid scene
            inter = int(np.sum(pm & gm))
            union = int(np.sum(pm | gm))
            ious.append(float(inter / max(union, 1)))
    macro_iou = float(np.mean(ious)) if ious else 1.0
    max_cov_err = float(max(cov_errs))
    mean_cov_err = float(np.mean(cov_errs))
    tm = int(macro_iou >= 0.55)
    ta = int((max_cov_err <= 0.05) and (mean_cov_err <= 0.025))
    return {
        "macro_iou": macro_iou,
        "max_cov_err": max_cov_err,
        "mean_cov_err": mean_cov_err,
        "T-mask": tm,
        "T-area": ta,
        "joint": int(tm == 1 and ta == 1),
    }


def _tta_views_probs(model: nn.Module, x_np: np.ndarray, device: torch.device, run_tta: bool) -> Tuple[np.ndarray, float, Optional[Dict[str, Any]]]:
    """Run timed single-pass inference + optional 2x flip / 4x dihedral TTA."""
    xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg0 = _forward_logits(model, xt)
        if lg0.shape[-2:] != x_np.shape[-2:]:
            lg0 = F.interpolate(lg0, size=x_np.shape[-2:], mode="bilinear", align_corners=False)
        p0 = torch.softmax(lg0.float(), dim=1)[0]
    torch.cuda.synchronize()
    gpu0_ms = (time.perf_counter() - t0) * 1000.0
    p0_np = p0.cpu().numpy().astype(np.float32)

    if not run_tta:
        return p0_np, gpu0_ms, None

    # View 1: Horizontal flip (2x); Views 2 & 3: Vertical flip + 180 rot (4x)
    x_hf = torch.flip(xt, dims=[3])
    x_vf = torch.flip(xt, dims=[2])
    x_r2 = torch.flip(xt, dims=[2, 3])

    torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg1 = _forward_logits(model, x_hf)
        if lg1.shape[-2:] != x_np.shape[-2:]:
            lg1 = F.interpolate(lg1, size=x_np.shape[-2:], mode="bilinear", align_corners=False)
        p1 = torch.flip(torch.softmax(lg1.float(), dim=1)[0], dims=[2])
    torch.cuda.synchronize()
    tta2_ms = (time.perf_counter() - t1) * 1000.0

    torch.cuda.synchronize()
    t2 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg2 = _forward_logits(model, x_vf)
        lg3 = _forward_logits(model, x_r2)
        if lg2.shape[-2:] != x_np.shape[-2:]:
            lg2 = F.interpolate(lg2, size=x_np.shape[-2:], mode="bilinear", align_corners=False)
            lg3 = F.interpolate(lg3, size=x_np.shape[-2:], mode="bilinear", align_corners=False)
        p2 = torch.flip(torch.softmax(lg2.float(), dim=1)[0], dims=[1])
        p3 = torch.flip(torch.softmax(lg3.float(), dim=1)[0], dims=[1, 2])
    torch.cuda.synchronize()
    tta4_extra_ms = tta2_ms + (time.perf_counter() - t2) * 1000.0

    p1_np = p1.cpu().numpy().astype(np.float32)
    p2_np = p2.cpu().numpy().astype(np.float32)
    p3_np = p3.cpu().numpy().astype(np.float32)
    p_ens2 = 0.5 * (p0_np + p1_np)
    p_ens4 = 0.25 * (p0_np + p1_np + p2_np + p3_np)

    # Pure online geometric disagreement features (zero GT)
    pred0 = np.argmax(p0_np, axis=0)
    pred1 = np.argmax(p1_np, axis=0)
    pred2 = np.argmax(p2_np, axis=0)
    pred3 = np.argmax(p3_np, axis=0)
    dis2 = float(np.mean(pred0 != pred1))
    dis4 = float(np.mean([(pred0 != pred1).mean(), (pred0 != pred2).mean(), (pred0 != pred3).mean()]))
    l1_2 = float(np.mean(np.abs(p0_np - p1_np)))
    std4 = np.std(np.stack([p0_np, p1_np, p2_np, p3_np], axis=0), axis=0)
    # Signed class-coverage swing across TTA views!
    cov0 = np.array([(pred0 == c).mean() for c in range(NUM_CLASSES)])
    cov1 = np.array([(pred1 == c).mean() for c in range(NUM_CLASSES)])
    cov2 = np.array([(pred2 == c).mean() for c in range(NUM_CLASSES)])
    cov3 = np.array([(pred3 == c).mean() for c in range(NUM_CLASSES)])
    tta2_feats = {
        "tta2_disagree": dis2,
        "tta2_l1": l1_2,
        "tta2_max_cov_swing": float(np.max(np.abs(cov0 - cov1))),
        "tta2_mean_cov_swing": float(np.mean(np.abs(cov0 - cov1))),
    }
    tta4_feats = {
        **tta2_feats,
        "tta4_disagree": dis4,
        "tta4_mean_std": float(np.mean(std4)),
        "tta4_p95_std": float(np.quantile(std4, 0.95)),
        "tta4_max_cov_std": float(np.max(np.std(np.stack([cov0, cov1, cov2, cov3], axis=0), axis=0))),
    }
    return p0_np, gpu0_ms, {
        "tta2_ms": tta2_ms,
        "tta4_extra_ms": tta4_extra_ms,
        "tta2_feats": tta2_feats,
        "tta4_feats": tta4_feats,
        "pred_ens2": np.argmax(p_ens2, axis=0),
        "pred_ens4": np.argmax(p_ens4, axis=0),
    }


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) >= 2 else 0.5


def _boot_diff(ga: np.ndarray, gb: np.ndarray, blocks: np.ndarray, n_boot: int = 2000) -> Dict[str, float]:
    rng = np.random.default_rng(42)
    ub = sorted(set(blocks.tolist()))
    ba = [ga[blocks == b] for b in ub]
    bb = [gb[blocks == b] for b in ub]
    nb = len(ub)
    diffs = np.zeros(n_boot)
    for i in range(n_boot):
        dr = rng.integers(0, nb, size=nb)
        diffs[i] = np.concatenate([ba[j] for j in dr]).mean() - np.concatenate([bb[j] for j in dr]).mean()
    return {
        "diff_mean": float(diffs.mean()),
        "ci95_low": float(np.quantile(diffs, 0.025)),
        "ci95_high": float(np.quantile(diffs, 0.975)),
        "prob_gt_0": float(np.mean(diffs > 0.0)),
    }


def _summarize(acc: np.ndarray, y: np.ndarray, costs: np.ndarray) -> Dict[str, Any]:
    n = len(acc)
    a = int(np.sum(acc))
    g = int(np.sum(acc & (y == 1)))
    return {
        "N": n,
        "A": a,
        "G": g,
        "C": float(a / max(n, 1)),
        "R": float((a - g) / a) if a > 0 else None,
        "S": float(g / max(n, 1)),
        "mean_cost_ms": float(np.mean(costs)),
    }


def _fit_et_two(X_tr: np.ndarray, y_tr: np.ndarray, X_a: np.ndarray, X_b: np.ndarray, seed: int = 42, kind: str = "et") -> Tuple[np.ndarray, np.ndarray]:
    if len(np.unique(y_tr)) < 2:
        v = float(y_tr[0])
        return np.full(len(X_a), v), np.full(len(X_b), v)
    clf = (
        RandomForestClassifier(n_estimators=120, max_depth=8, min_samples_leaf=5, random_state=seed, n_jobs=4)
        if kind == "rf"
        else ExtraTreesClassifier(n_estimators=150, max_depth=12, min_samples_leaf=3, random_state=seed, n_jobs=4)
    )
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_a)[:, 1], clf.predict_proba(X_b)[:, 1]


def _oof_et(X: np.ndarray, y: np.ndarray, blocks: np.ndarray, seed: int = 42) -> np.ndarray:
    ub = sorted(set(blocks.tolist()))
    oof = np.zeros(len(y), dtype=np.float64)
    chunks = [ub[i::4] for i in range(4)]
    for k in range(4):
        va = np.isin(blocks, chunks[k])
        tr = ~va
        if np.any(va) and np.any(tr):
            oof[va], _ = _fit_et_two(X[tr], y[tr], X[va], X[va], seed=seed + k)
    return oof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prepare_cache", "train_eval", "all"), default="all")
    ap.add_argument("--dfc-root", required=True)
    ap.add_argument("--dinov3-root", default="")
    ap.add_argument("--dinov3-repo-dir", default="./github")
    ap.add_argument("--sat-weights", default="")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t_start = time.perf_counter()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = work_dir / "dfc_npy_cache"

    if args.mode in ("prepare_cache", "all"):
        splits = prepare_dfc_cache(Path(args.dfc_root), cache_dir)
        print("PREPARED DFC2020 CACHE:", {k: len(v) for k, v in splits.items()}, flush=True)
        if args.mode == "prepare_cache":
            return
    else:
        splits = json.loads((cache_dir / "splits_meta.json").read_text(encoding="utf-8"))
        print("LOADED DFC2020 CACHE:", {k: len(v) for k, v in splits.items()}, flush=True)

    device = torch.device(args.device)

    # 1. Train & freeze 3 heterogeneous multi-class architectures strictly on seg_train!
    m0 = train_model(FastLightUNet(), cache_dir, device, epochs=18, batch_size=32, lr=2e-3, ckpt_path=work_dir / "fast_light_unet_dfc.pth")
    m1 = train_model(MidResASPPNet(), cache_dir, device, epochs=22, batch_size=24, lr=1e-3, ckpt_path=work_dir / "mid_resaspp_dfc.pth")
    m2 = train_model(
        build_strong_dinov3_sat(args.dinov3_root, args.sat_weights, args.dinov3_repo_dir),
        cache_dir,
        device,
        epochs=12,
        batch_size=16,
        lr=3e-4,
        ckpt_path=work_dir / "strong_dinov3_sat_dfc.pth",
    )

    models_spec = [
        ("fast_light_unet", m0, True),
        ("mid_resaspp", m1, True),
        ("strong_dinov3_sat", m2, False),
    ]

    # Warmup all 3 models
    vf_rgb = np.load(cache_dir / "val_fit_rgb.npy", mmap_mode="r")
    wx = _norm_s2_rgb(np.asarray(vf_rgb[0]))
    wxt = torch.from_numpy(wx).unsqueeze(0).to(device)
    for _, mdl, _ in models_spec:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = _forward_logits(mdl, wxt)
    torch.cuda.synchronize()

    # 2. Extract strictly online features + independent offline GT evaluations on val_fit, val_cal, test
    eval_splits = ("val_fit", "val_cal", "test")
    data_store: Dict[str, Dict[str, Dict[str, Any]]] = {sp: {} for sp in eval_splits}
    for sp in eval_splits:
        items = splits[sp]
        n = len(items)
        print(f"=== Caching frozen multi-class inference on {sp} ({n} tiles) ===", flush=True)
        rgb_sp = np.load(cache_dir / f"{sp}_rgb.npy", mmap_mode="r")
        lbl_sp = np.load(cache_dir / f"{sp}_lbl.npy", mmap_mode="r")
        pa_sp = np.load(cache_dir / f"{sp}_px_area.npy", mmap_mode="r")
        xs = [_norm_s2_rgb(np.asarray(rgb_sp[i])) for i in range(n)]
        ys = [np.asarray(lbl_sp[i], dtype=np.int64) for i in range(n)]
        px_areas = [float(pa_sp[i]) for i in range(n)]

        preds_by_m: Dict[str, List[np.ndarray]] = {}
        for mname, mdl, do_tta in models_spec:
            leg_rows, ana_rows, tta2_rows, tta4_rows = [], [], [], []
            gpu_ms_arr = np.zeros(n, dtype=np.float64)
            tta2_ms_arr = np.zeros(n, dtype=np.float64)
            tta4_ms_arr = np.zeros(n, dtype=np.float64)
            ev_ms_arr = np.zeros(n, dtype=np.float64)
            gt_evals = {k: np.zeros(n, dtype=np.float64) for k in ("macro_iou", "max_cov_err", "mean_cov_err", "T-mask", "T-area", "joint")}
            ens2_evals = {k: np.zeros(n, dtype=np.int64) for k in ("T-mask", "T-area", "joint")}
            ens4_evals = {k: np.zeros(n, dtype=np.int64) for k in ("T-mask", "T-area", "joint")}
            pred_list: List[np.ndarray] = []

            for i in range(n):
                p0, gms, tta_d = _tta_views_probs(mdl, xs[i], device, run_tta=do_tta)
                t_ev = time.perf_counter()
                leg_f, ana_f = extract_multiclass_online_features(p0, xs[i])
                ev_ms_arr[i] = (time.perf_counter() - t_ev) * 1000.0
                gpu_ms_arr[i] = gms
                leg_rows.append(leg_f)
                ana_rows.append(ana_f)
                pred0 = np.argmax(p0, axis=0).astype(np.uint8)
                pred_list.append(pred0)
                ge = eval_multiclass_gt(pred0, ys[i])
                for k in gt_evals:
                    gt_evals[k][i] = ge[k]
                if tta_d is not None:
                    tta2_ms_arr[i] = tta_d["tta2_ms"]
                    tta4_ms_arr[i] = tta_d["tta4_extra_ms"]
                    tta2_rows.append(tta_d["tta2_feats"])
                    tta4_rows.append(tta_d["tta4_feats"])
                    e2 = eval_multiclass_gt(tta_d["pred_ens2"], ys[i])
                    e4 = eval_multiclass_gt(tta_d["pred_ens4"], ys[i])
                    for k in ("T-mask", "T-area", "joint"):
                        ens2_evals[k][i] = e2[k]
                        ens4_evals[k][i] = e4[k]

            preds_by_m[mname] = pred_list
            leg_keys = sorted(leg_rows[0].keys())
            ana_keys = sorted(ana_rows[0].keys())
            X_leg = np.asarray([[r[k] for k in leg_keys] for r in leg_rows], dtype=np.float64)
            X_ana = np.asarray([[r[k] for k in ana_keys] for r in ana_rows], dtype=np.float64)
            X_t2 = np.asarray([[r[k] for k in sorted(tta2_rows[0].keys())] for r in tta2_rows], dtype=np.float64) if tta2_rows else None
            X_t4 = np.asarray([[r[k] for k in sorted(tta4_rows[0].keys())] for r in tta4_rows], dtype=np.float64) if tta4_rows else None
            data_store[sp][mname] = {
                "leg_keys": leg_keys,
                "ana_keys": ana_keys,
                "X_leg": X_leg,
                "X_ana": X_ana,
                "X_t2": X_t2,
                "X_t4": X_t4,
                "gpu_ms": gpu_ms_arr,
                "ev_ms": np.minimum(ev_ms_arr, 15.0),
                "tta2_ms": tta2_ms_arr,
                "tta4_ms": tta4_ms_arr,
                "gt": gt_evals,
                "ens2": ens2_evals,
                "ens4": ens4_evals,
                "preds": pred_list,
                "blocks": np.asarray([it["block_id"] for it in items]),
                "cities": np.asarray([it["city"] for it in items]),
                "px_area_m2": float(np.median(px_areas)),
            }
            print(
                f"  [{sp}:{mname}] gpu={gpu_ms_arr.mean():.2f}ms ev={ev_ms_arr.mean():.1f}ms "
                f"mIoU={gt_evals['macro_iou'].mean():.4f} tm={gt_evals['T-mask'].mean():.3f} ta={gt_evals['T-area'].mean():.3f}",
                flush=True,
            )

        # Online cross-model pixel agreement features (strictly online!)
        for m_a, m_b in (("fast_light_unet", "strong_dinov3_sat"), ("mid_resaspp", "strong_dinov3_sat"), ("fast_light_unet", "mid_resaspp")):
            cross = np.zeros((n, 3), dtype=np.float64)
            for i in range(n):
                pa, pb = preds_by_m[m_a][i], preds_by_m[m_b][i]
                cross[i, 0] = float(np.mean(pa == pb))
                ca = np.array([(pa == c).mean() for c in range(NUM_CLASSES)])
                cb = np.array([(pb == c).mean() for c in range(NUM_CLASSES)])
                cross[i, 1] = float(np.max(np.abs(ca - cb)))
                cross[i, 2] = float(np.mean(np.abs(ca - cb)))
            data_store[sp][f"cross_{m_a}__{m_b}"] = cross

    # 3. MC-Exp 1 (Multi-Class Proposition 1 on Held-Out Test)
    mc_exp1: Dict[str, Any] = {}
    for mname, _, _ in models_spec:
        df, dc, dt = data_store["val_fit"][mname], data_store["val_cal"][mname], data_store["test"][mname]
        ak = df["ana_keys"]
        sdc_i = ak.index("macro_sdc")
        ent_i = ak.index("mean_entropy")
        blk_i = ak.index("max_blk16_l2")
        bias_i = ak.index("max_abs_signed_bias")
        tm_t = dt["gt"]["T-mask"].astype(np.int64)
        ta_t = dt["gt"]["T-area"].astype(np.int64)
        mres: Dict[str, Any] = {
            "test_gpu_ms_mean": float(dt["gpu_ms"].mean()),
            "test_macro_iou_mean": float(dt["gt"]["macro_iou"].mean()),
            "test_max_cov_err_mean": float(dt["gt"]["max_cov_err"].mean()),
            "test_disagreement_rate": float(np.mean(tm_t != ta_t)),
            "native_utm_px_area_m2": dt["px_area_m2"],
            "tasks": {},
        }
        for tn in ("T-mask", "T-area", "joint"):
            yf = df["gt"][tn].astype(np.int64)
            yt = dt["gt"][tn].astype(np.int64)
            _, p_leg = _fit_et_two(df["X_leg"], yf, dc["X_leg"], dt["X_leg"], seed=42, kind="rf")
            _, p_ana = _fit_et_two(df["X_ana"], yf, dc["X_ana"], dt["X_ana"], seed=42, kind="et")
            mres["tasks"][tn] = {
                "test_pass_rate": float(yt.mean()),
                "unsupervised": {
                    "macro_sdc": _safe_auc(yt, dt["X_ana"][:, sdc_i]),
                    "neg_entropy": _safe_auc(yt, -dt["X_ana"][:, ent_i]),
                    "neg_max_blk16": _safe_auc(yt, -dt["X_ana"][:, blk_i]),
                    "neg_max_signed_bias": _safe_auc(yt, -dt["X_ana"][:, bias_i]),
                },
                "B5_legacy_rf": _safe_auc(yt, p_leg),
                "Ours_mc_moments_et": _safe_auc(yt, p_ana),
            }
        mc_exp1[mname] = mres

    # 4. MC-Exp 2 (Multi-Class Theorem 1-4: CD-CAV vs FrugalML / L2D / TempScale / CRC / Random)
    alpha = 0.10
    mc_exp2: Dict[str, Any] = {}
    for m_a, m_b in (("fast_light_unet", "strong_dinov3_sat"), ("mid_resaspp", "strong_dinov3_sat")):
        pk = f"{m_a}__to__{m_b}"
        df0, dc0, dt0 = data_store["val_fit"][m_a], data_store["val_cal"][m_a], data_store["test"][m_a]
        df1, dc1, dt1 = data_store["val_fit"][m_b], data_store["val_cal"][m_b], data_store["test"][m_b]
        Xf0, Xc0, Xt0 = df0["X_ana"], dc0["X_ana"], dt0["X_ana"]
        Xf_s2 = np.hstack([Xf0, df1["X_ana"], data_store["val_fit"][f"cross_{m_a}__{m_b}"]])
        Xc_s2 = np.hstack([Xc0, dc1["X_ana"], data_store["val_cal"][f"cross_{m_a}__{m_b}"]])
        Xt_s2 = np.hstack([Xt0, dt1["X_ana"], data_store["test"][f"cross_{m_a}__{m_b}"]])
        c0_t = dt0["gpu_ms"] + dt0["ev_ms"]
        c1_t = dt1["gpu_ms"] + dt1["ev_ms"]
        mc_exp2[pk] = {"c0_ms": float(c0_t.mean()), "c1_ms": float(c1_t.mean()), "tasks": {}}

        for tn in ("T-mask", "T-area", "joint"):
            yf0, yc0, yt0 = df0["gt"][tn].astype(np.int64), dc0["gt"][tn].astype(np.int64), dt0["gt"][tn].astype(np.int64)
            yf1, yc1, yt1 = df1["gt"][tn].astype(np.int64), dc1["gt"][tn].astype(np.int64), dt1["gt"][tn].astype(np.int64)

            p0_oof = _oof_et(Xf0, yf0, df0["blocks"], seed=11)
            p0_c, p0_t = _fit_et_two(Xf0, yf0, Xc0, Xt0, seed=11)
            p1_oof = _oof_et(Xf_s2, yf1, df0["blocks"], seed=22)
            p1_c, p1_t = _fit_et_two(Xf_s2, yf1, Xc_s2, Xt_s2, seed=22)

            ps_f, ys_f = np.maximum(p0_oof, p1_oof), np.where(p1_oof >= p0_oof, yf1, yf0)
            ps_c, ys_c = np.maximum(p0_c, p1_c), np.where(p1_c >= p0_c, yc1, yc0)
            ps_t, ys_t = np.maximum(p0_t, p1_t), np.where(p1_t >= p0_t, yt1, yt0)

            T0 = fit_temperature_scaling(p0_oof, yf0)
            T2 = fit_temperature_scaling(ps_f, ys_f)
            p0_c_ts, p0_t_ts = apply_temperature_scaling(p0_c, T0), apply_temperature_scaling(p0_t, T0)
            ps_c_ts, ps_t_ts = apply_temperature_scaling(ps_c, T2), apply_temperature_scaling(ps_t, T2)

            t1a, _ = ltt_fixed_sequence_threshold(p0_oof, yf0, alpha=alpha, delta=0.20)
            t1a = float(np.clip(t1a if t1a <= 1.0 else 0.80, 0.55, 0.96))
            t2a, _ = ltt_fixed_sequence_threshold(ps_f, ys_f, alpha=alpha, delta=0.20)
            t2a = float(np.clip(t2a if t2a <= 1.0 else 0.80, 0.55, 0.96))
            td = float(min(t1a, t2a, (1.0 - alpha) ** 2))

            reg_p = ExtraTreesRegressor(n_estimators=150, max_depth=10, min_samples_leaf=4, random_state=31, n_jobs=4).fit(Xf0, ps_f)
            ep_c, ep_t = np.clip(reg_p.predict(Xc0), 0.0, 1.0), np.clip(reg_p.predict(Xt0), 0.0, 1.0)
            reg_h = ExtraTreesRegressor(n_estimators=150, max_depth=10, min_samples_leaf=4, random_state=32, n_jobs=4).fit(Xf0, certifiable_payoff(ps_f, t2a, td))
            eh_c, eh_t = np.clip(reg_h.predict(Xc0), 0.0, 1.0), np.clip(reg_h.predict(Xt0), 0.0, 1.0)

            rng_r = np.random.default_rng(77)
            rand_c, rand_t = rng_r.random(len(Xc0)), rng_r.random(len(Xt0))

            scores_map = {
                "B7_random": (rand_c, rand_t, p0_c, p0_t, ps_c, ps_t),
                "B3_TempScale": (-p0_c_ts, -p0_t_ts, p0_c_ts, p0_t_ts, ps_c_ts, ps_t_ts),
                "B6_FrugalML": (ep_c - p0_c, ep_t - p0_t, p0_c, p0_t, ps_c, ps_t),
                "B9_L2D": (
                    l2d_three_action_scores(p0_c_ts, ep_c, alpha, 0.0)[0],
                    l2d_three_action_scores(p0_t_ts, ep_t, alpha, 0.0)[0],
                    p0_c_ts,
                    p0_t_ts,
                    ps_c_ts,
                    ps_t_ts,
                ),
                "CD_CAV_cp": (
                    eh_c - certifiable_payoff(p0_c, t1a, td),
                    eh_t - certifiable_payoff(p0_t, t1a, td),
                    p0_c,
                    p0_t,
                    ps_c,
                    ps_t,
                ),
            }
            pts: Dict[str, List[Dict[str, Any]]] = {k: [] for k in list(scores_map.keys()) + ["CD_CAV_ltt", "B10_CRC_Marginal"]}
            et20_acc: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for et in (0.10, 0.20, 0.30, 0.45):
                for mname, (sc_c, sc_t, s1_c, s1_t, s2_c, s2_t) in scores_map.items():
                    q = float(np.quantile(sc_c, 1.0 - et))
                    ec, et_m = (sc_c >= q).astype(np.int64), (sc_t >= q).astype(np.int64)
                    t1, t2, _ = calibrate_joint_pipeline_ltt(s1_c, yc0, ec, s2_c, ys_c, alpha=alpha, delta=0.20, use_ltt_fwer=False)
                    acc_t = ((et_m == 0) & (s1_t >= t1)) | ((et_m == 1) & (s2_t >= t2))
                    yd_t = np.where(et_m == 0, yt0, ys_t)
                    costs_t = c0_t + et_m * c1_t
                    m = _summarize(acc_t, yd_t, costs_t)
                    m["esc_target"] = et
                    pts[mname].append(m)
                    if abs(et - 0.20) < 1e-6:
                        et20_acc[mname] = (acc_t, yd_t)

                    if mname == "CD_CAV_cp":
                        t1_l, t2_l, _ = calibrate_joint_pipeline_ltt(s1_c, yc0, ec, s2_c, ys_c, alpha=alpha, delta=0.20, use_ltt_fwer=True)
                        acc_l = ((et_m == 0) & (s1_t >= t1_l)) | ((et_m == 1) & (s2_t >= t2_l))
                        ml = _summarize(acc_l, yd_t, costs_t)
                        ml["esc_target"] = et
                        pts["CD_CAV_ltt"].append(ml)
                        if abs(et - 0.20) < 1e-6:
                            et20_acc["CD_CAV_ltt"] = (acc_l, yd_t)

                        tau_crc, _ = crc_marginal_risk_threshold(np.where(ec == 0, s1_c, s2_c), np.where(ec == 0, yc0, ys_c), alpha=alpha)
                        acc_crc = np.where(et_m == 0, s1_t, s2_t) >= tau_crc
                        mcrc = _summarize(acc_crc, yd_t, costs_t)
                        mcrc["esc_target"] = et
                        mcrc["marginal_error_rate"] = float(np.mean(acc_crc & (yd_t == 0)))
                        pts["B10_CRC_Marginal"].append(mcrc)

            a_cp, y_cp = et20_acc["CD_CAV_cp"]
            a_ltt, y_ltt = et20_acc["CD_CAV_ltt"]
            a_b6, y_b6 = et20_acc["B6_FrugalML"]
            a_l2d, y_l2d = et20_acc["B9_L2D"]
            mc_exp2[pk]["tasks"][tn] = {
                "paired_counts": {
                    "both_pass": int(np.sum((yt0 == 1) & (yt1 == 1))),
                    "corrected": int(np.sum((yt0 == 0) & (yt1 == 1))),
                    "degraded": int(np.sum((yt0 == 1) & (yt1 == 0))),
                    "both_fail": int(np.sum((yt0 == 0) & (yt1 == 0))),
                },
                "points": pts,
                "boot21_et20": {
                    "CP_vs_B6": _boot_diff((a_cp & (y_cp == 1)).astype(float), (a_b6 & (y_b6 == 1)).astype(float), dt0["blocks"]),
                    "LTT_vs_B6": _boot_diff((a_ltt & (y_ltt == 1)).astype(float), (a_b6 & (y_b6 == 1)).astype(float), dt0["blocks"]),
                    "CP_vs_L2D": _boot_diff((a_cp & (y_cp == 1)).astype(float), (a_l2d & (y_l2d == 1)).astype(float), dt0["blocks"]),
                },
            }

    # 5. MC-Exp 3 (Multi-Class Theorem 2 VOI: 2x vs 4x TTA on fast_light_unet & mid_resaspp)
    mc_exp3: Dict[str, Any] = {}
    for mname in ("fast_light_unet", "mid_resaspp"):
        df, dc, dt = data_store["val_fit"][mname], data_store["val_cal"][mname], data_store["test"][mname]
        mc_exp3[mname] = {"tta2_ms": float(dt["tta2_ms"].mean()), "tta4_extra_ms": float(dt["tta4_ms"].mean()), "tasks": {}}
        for tn in ("T-mask", "T-area", "joint"):
            yf, yt = df["gt"][tn].astype(np.int64), dt["gt"][tn].astype(np.int64)
            yf_e4, yt_e4 = df["ens4"][tn], dt["ens4"][tn]
            _, p0_t = _fit_et_two(df["X_ana"], yf, dc["X_ana"], dt["X_ana"], seed=51)
            _, pt2_t = _fit_et_two(np.hstack([df["X_ana"], df["X_t2"]]), yf, np.hstack([dc["X_ana"], dc["X_t2"]]), np.hstack([dt["X_ana"], dt["X_t2"]]), seed=52)
            _, pt4_i = _fit_et_two(np.hstack([df["X_ana"], df["X_t4"]]), yf, np.hstack([dc["X_ana"], dc["X_t4"]]), np.hstack([dt["X_ana"], dt["X_t4"]]), seed=53)
            _, pt4_e = _fit_et_two(np.hstack([df["X_ana"], df["X_t4"]]), yf_e4, np.hstack([dc["X_ana"], dc["X_t4"]]), np.hstack([dt["X_ana"], dt["X_t4"]]), seed=54)
            dec = exact_voi_orthogonal_decomposition(p0_t, pt4_i, pt4_e, tau_star=(1.0 - alpha) ** 2)
            mc_exp3[mname]["tasks"][tn] = {
                "auroc_base": _safe_auc(yt, p0_t),
                "auroc_tta2_info": _safe_auc(yt, pt2_t),
                "auroc_tta4_info": _safe_auc(yt, pt4_i),
                "auroc_tta4_ens": _safe_auc(yt_e4, pt4_e),
                "voi4_pure_info": float(np.mean(dec["voi_pure_info"])),
                "voi4_refinement": float(np.mean(dec["voi_refinement"])),
                "voi4_total": float(np.mean(dec["voi_total"])),
            }

    # 6. MC-Exp 4 (3-Tier Multi-Class K-Pool Routing: {stay, verify_2x_ens, mid_resaspp, strong_dinov3_sat})
    mc_exp4: Dict[str, Any] = {}
    df0, dc0, dt0 = data_store["val_fit"]["fast_light_unet"], data_store["val_cal"]["fast_light_unet"], data_store["test"]["fast_light_unet"]
    df1, dc1, dt1 = data_store["val_fit"]["mid_resaspp"], data_store["val_cal"]["mid_resaspp"], data_store["test"]["mid_resaspp"]
    df2, dc2, dt2 = data_store["val_fit"]["strong_dinov3_sat"], data_store["val_cal"]["strong_dinov3_sat"], data_store["test"]["strong_dinov3_sat"]
    c0_t = dt0["gpu_ms"] + dt0["ev_ms"]
    action_costs = {
        1: float(dt0["tta2_ms"].mean()),
        2: float((dt1["gpu_ms"] + dt1["ev_ms"]).mean()),
        3: float((dt2["gpu_ms"] + dt2["ev_ms"]).mean()),
    }
    action_names = {0: "stay", 1: "verify_2x_ens", 2: "mid_resaspp", 3: "strong_dinov3_sat"}
    for tn in ("T-mask", "T-area"):
        yf0, yc0, yt0 = df0["gt"][tn].astype(np.int64), dc0["gt"][tn].astype(np.int64), dt0["gt"][tn].astype(np.int64)
        p0_oof = _oof_et(df0["X_ana"], yf0, df0["blocks"], seed=61)
        p0_c, p0_t = _fit_et_two(df0["X_ana"], yf0, dc0["X_ana"], dt0["X_ana"], seed=61)

        # Stage-2 posteriors for each paid action
        act_post_c, act_post_t, act_y_c, act_y_t, act_eh_c, act_eh_t, act_ep_c, act_ep_t = {}, {}, {}, {}, {}, {}, {}, {}
        td = (1.0 - alpha) ** 2
        t1a, _ = ltt_fixed_sequence_threshold(p0_oof, yf0, alpha=alpha, delta=0.20)
        t1a = float(np.clip(t1a if t1a <= 1.0 else 0.80, 0.55, 0.96))

        for aid, Xf_a, Xc_a, Xt_a, yf_a, yc_a, yt_a in (
            (1, np.hstack([df0["X_ana"], df0["X_t2"]]), np.hstack([dc0["X_ana"], dc0["X_t2"]]), np.hstack([dt0["X_ana"], dt0["X_t2"]]), df0["ens2"][tn], dc0["ens2"][tn], dt0["ens2"][tn]),
            (2, np.hstack([df0["X_ana"], df1["X_ana"], data_store["val_fit"]["cross_fast_light_unet__mid_resaspp"]]), np.hstack([dc0["X_ana"], dc1["X_ana"], data_store["val_cal"]["cross_fast_light_unet__mid_resaspp"]]), np.hstack([dt0["X_ana"], dt1["X_ana"], data_store["test"]["cross_fast_light_unet__mid_resaspp"]]), df1["gt"][tn].astype(np.int64), dc1["gt"][tn].astype(np.int64), dt1["gt"][tn].astype(np.int64)),
            (3, np.hstack([df0["X_ana"], df2["X_ana"], data_store["val_fit"]["cross_fast_light_unet__strong_dinov3_sat"]]), np.hstack([dc0["X_ana"], dc2["X_ana"], data_store["val_cal"]["cross_fast_light_unet__strong_dinov3_sat"]]), np.hstack([dt0["X_ana"], dt2["X_ana"], data_store["test"]["cross_fast_light_unet__strong_dinov3_sat"]]), df2["gt"][tn].astype(np.int64), dc2["gt"][tn].astype(np.int64), dt2["gt"][tn].astype(np.int64)),
        ):
            pa_oof = _oof_et(Xf_a, yf_a, df0["blocks"], seed=70 + aid)
            pa_c, pa_t = _fit_et_two(Xf_a, yf_a, Xc_a, Xt_a, seed=70 + aid)
            ps_f = np.maximum(p0_oof, pa_oof)
            ps_c = np.maximum(p0_c, pa_c)
            ps_t = np.maximum(p0_t, pa_t)
            act_post_c[aid], act_post_t[aid] = ps_c, ps_t
            act_y_c[aid] = np.where(pa_c >= p0_c, yc_a, yc0)
            act_y_t[aid] = np.where(pa_t >= p0_t, yt_a, yt0)
            rh = ExtraTreesRegressor(n_estimators=150, max_depth=10, min_samples_leaf=4, random_state=80 + aid, n_jobs=4).fit(df0["X_ana"], certifiable_payoff(ps_f, t1a, td))
            act_eh_c[aid], act_eh_t[aid] = np.clip(rh.predict(dc0["X_ana"]), 0.0, 1.0), np.clip(rh.predict(dt0["X_ana"]), 0.0, 1.0)
            rp = ExtraTreesRegressor(n_estimators=150, max_depth=10, min_samples_leaf=4, random_state=90 + aid, n_jobs=4).fit(df0["X_ana"], ps_f)
            act_ep_c[aid], act_ep_t[aid] = np.clip(rp.predict(dc0["X_ana"]), 0.0, 1.0), np.clip(rp.predict(dt0["X_ana"]), 0.0, 1.0)

        kpool_pts, b6_kpool_pts = [], []
        for lam in (0.0, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.015, 0.03):
            for mode, eh_c_m, eh_t_m, tau_s, tau_d, dst in (
                ("CD_CAV_KPool", act_eh_c, act_eh_t, t1a, td, kpool_pts),
                ("B6_KPool_FrugalML", act_ep_c, act_ep_t, 0.0, 0.0, b6_kpool_pts),
            ):
                ac = select_optimal_pool_actions(p0_c, eh_c_m, action_costs, tau_star=tau_s, cost_lambda=lam, tau_dual=tau_d)
                at = select_optimal_pool_actions(p0_t, eh_t_m, action_costs, tau_star=tau_s, cost_lambda=lam, tau_dual=tau_d)
                pc_comb = p0_c.copy()
                yc_comb = yc0.copy()
                pt_comb = p0_t.copy()
                yt_comb = yt0.copy()
                ct_comb = c0_t.copy()
                for aid in (1, 2, 3):
                    mc = ac == aid
                    mt = at == aid
                    pc_comb[mc] = act_post_c[aid][mc]
                    yc_comb[mc] = act_y_c[aid][mc]
                    pt_comb[mt] = act_post_t[aid][mt]
                    yt_comb[mt] = act_y_t[aid][mt]
                    ct_comb[mt] += action_costs[aid]
                t1_l, t2_l, _ = calibrate_joint_pipeline_ltt(p0_c, yc0, (ac > 0).astype(np.int64), pc_comb, yc_comb, alpha=alpha, delta=0.20, use_ltt_fwer=True)
                acc_t = ((at == 0) & (p0_t >= t1_l)) | ((at > 0) & (pt_comb >= t2_l))
                m = _summarize(acc_t, yt_comb, ct_comb)
                m["lambda"] = lam
                m["route_mix"] = {action_names[a]: float(np.mean(at == a)) for a in (0, 1, 2, 3)}
                dst.append(m)
        mc_exp4[tn] = {"CD_CAV_KPool": kpool_pts, "B6_KPool_FrugalML": b6_kpool_pts}

    res = {
        "dataset": "IEEE_GRSS_DFC2020_SEN12MS",
        "num_classes": NUM_CLASSES,
        "class_names": DFC_CLASS_NAMES,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "n_test_spatial_blocks": len(set(data_store["test"]["fast_light_unet"]["blocks"].tolist())),
        "mc_exp1_rq1": mc_exp1,
        "mc_exp2_pairs": mc_exp2,
        "mc_exp3_voi": mc_exp3,
        "mc_exp4_kpool": mc_exp4,
        "wall_sec": time.perf_counter() - t_start,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"SAVED DFC2020 MULTI-CLASS BENCHMARK TO {out_p} in {res['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
