"""Step 1A: Zero-Leakage Cityscapes (19-Class Urban Autonomous Driving) Multi-Tier Model Pool & Cache.

Prepares a strictly city- and street-sequence-disjoint 4-way split across all 21 labeled
Cityscapes cities (3,475 scenes at 256x512, 1:2 native aspect ratio):
  - `seg_train`: 12 official `train` cities (1,956 scenes) — trains all 5 segmentation models
  - `val_fit`  : 2 disjoint `train` cities (`strasbourg`, `weimar`, 507 scenes / 63 blocks)
  - `val_cal`  : 4 disjoint `train` cities (`darmstadt`, `erfurt`, `stuttgart`, `zurich`, 512 scenes / 64 blocks)
  - `test`     : 3 untouched official `val` benchmark cities (`frankfurt`, `lindau`, `munster`, 500 scenes / 63 blocks)

Trains and freezes 5 heterogeneous 19-class architectures spanning 4 model families:
  1. `cs_fast_light_unet`    (~0.35M params, depthwise-separable edge UNet)
  2. `cs_segnet_lite`        (~3.1M params, symmetric conv encoder-decoder)
  3. `cs_mid_resaspp`        (~5.5M params, residual multi-scale dilated ASPP UNet)
  4. `cs_dinov3_vits`        (~23M params, frozen DINOv3 ViT-S/16 LVD-1689M + FPN)
  5. `cs_dinov3_vitl_halora` (~311M params, frozen DINOv3 ViT-L/16 LVD-1689M + HALoRA FPN)

Extracts and caches strictly online features (Legacy-14, Multi-Class Prop. 1 Signed-Area Moments,
Simple Threshold-0.5 CC/Euler baseline, 18d Native-C 2D Cubical Persistent Homology, 5x64x64
Spatial-Topological Tensors, and 2x/4x TTA dispersion) plus offline GT metrics & measured GPU/CPU ms.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rs_risk_agent.topo_uncertainty import (  # noqa: E402
    TOPO_FEATURE_KEYS,
    extract_multiclass_topo_features,
)

NUM_CLASSES = 19
CS_CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic_light",
    "traffic_sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
]
SAFETY_CLASSES = [11, 12, 13, 14, 15, 16, 17, 18]  # VRUs + vehicles
DRIVABLE_CLASSES = [0, 1]  # road + sidewalk

IMG_H, IMG_W = 256, 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

TRAIN_CITIES_12 = {
    "aachen", "bochum", "bremen", "cologne", "dusseldorf", "hamburg",
    "hanover", "jena", "krefeld", "monchengladbach", "tubingen", "ulm",
}
FIT_CITIES_2 = {"strasbourg", "weimar"}
CAL_CITIES_4 = {"darmstadt", "erfurt", "stuttgart", "zurich"}
TEST_CITIES_3 = {"frankfurt", "lindau", "munster"}  # Official val benchmark


def prepare_cityscapes_cache(cs_root: Path, cache_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "splits_meta.json"
    if meta_path.is_file() and (cache_dir / "test_rgb.npy").is_file():
        print("  [cache] Loading existing Cityscapes mmap cache...", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    splits: Dict[str, List[Dict[str, Any]]] = {"seg_train": [], "val_fit": [], "val_cal": [], "test": []}

    for raw_sp in ["train", "val"]:
        img_root = cs_root / "leftImg8bit" / raw_sp
        lbl_root = cs_root / "gtFine" / raw_sp
        for city_dir in sorted(img_root.iterdir()):
            if not city_dir.is_dir():
                continue
            city = city_dir.name
            if raw_sp == "train":
                if city in TRAIN_CITIES_12:
                    target_sp = "seg_train"
                elif city in FIT_CITIES_2:
                    target_sp = "val_fit"
                elif city in CAL_CITIES_4:
                    target_sp = "val_cal"
                else:
                    raise ValueError(f"Unassigned train city: {city}")
            else:
                assert city in TEST_CITIES_3, f"Unexpected val city: {city}"
                target_sp = "test"

            imgs = sorted(city_dir.glob("*_leftImg8bit.png"))
            for idx, ip in enumerate(imgs):
                stem_base = ip.name.replace("_leftImg8bit.png", "")
                lp = lbl_root / city / f"{stem_base}_gtFine_labelTrainIds.png"
                assert lp.is_file(), f"Missing label: {lp}"
                blk_idx = idx // 8
                in_blk = idx % 8
                splits[target_sp].append(
                    {
                        "img_path": str(ip),
                        "lbl_path": str(lp),
                        "city": city,
                        "tile_id": stem_base,
                        "block_id": f"{city}_b{blk_idx:03d}",
                        "buffered_keep": bool(in_blk < 7),  # 1-frame buffer between 8-frame drive blocks
                    }
                )

    for sp, recs in splits.items():
        n = len(recs)
        rgb_arr = np.zeros((n, IMG_H, IMG_W, 3), dtype=np.uint8)
        lbl_arr = np.full((n, IMG_H, IMG_W), 255, dtype=np.uint8)
        t0 = time.perf_counter()
        for i, r in enumerate(recs):
            im = Image.open(r["img_path"]).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
            lb = Image.open(r["lbl_path"]).resize((IMG_W, IMG_H), Image.NEAREST)
            rgb_arr[i] = np.asarray(im, dtype=np.uint8)
            lbl_arr[i] = np.asarray(lb, dtype=np.uint8)
        np.save(cache_dir / f"{sp}_rgb.npy", rgb_arr)
        np.save(cache_dir / f"{sp}_lbl.npy", lbl_arr)
        n_blks = len({r["block_id"] for r in recs})
        print(f"  [cache:{sp}] saved {n} scenes across {n_blks} street blocks in {time.perf_counter()-t0:.1f}s", flush=True)

    meta_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


class CityscapesMmapDataset(Dataset):
    def __init__(self, cache_dir: Path, split_name: str, augment: bool = False) -> None:
        self.rgb = np.load(cache_dir / f"{split_name}_rgb.npy", mmap_mode="r")
        self.lbl = np.load(cache_dir / f"{split_name}_lbl.npy", mmap_mode="r")
        self.augment = augment

    def __len__(self) -> int:
        return int(len(self.rgb))

    def __getitem__(self, idx: int):
        rgb = np.asarray(self.rgb[idx], dtype=np.float32) / 255.0  # (H, W, 3)
        y = np.asarray(self.lbl[idx], dtype=np.int64)
        if self.augment:
            if np.random.rand() < 0.5:
                rgb = np.flip(rgb, axis=1).copy()
                y = np.flip(y, axis=1).copy()
            if np.random.rand() < 0.4:
                gain = float(np.random.uniform(0.85, 1.15))
                bias = float(np.random.uniform(-0.05, 0.05))
                rgb = np.clip(rgb * gain + bias, 0.0, 1.0)
        x = ((rgb.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


# ==============================================================================
# 5 Heterogeneous 19-Class Segmentation Architectures
# ==============================================================================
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
    """Tier 0: ~0.35M params ultra-fast depthwise-separable edge UNet."""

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


class SegNetLite(nn.Module):
    """Tier 1: ~3.1M params symmetric VGG-style encoder-decoder with pooling indices."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        def cblk(ci: int, co: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
            )
        self.enc1 = cblk(3, 32)
        self.enc2 = cblk(32, 64)
        self.enc3 = cblk(64, 128)
        self.enc4 = cblk(128, 256)
        self.dec4 = cblk(256, 128)
        self.dec3 = cblk(128, 64)
        self.dec2 = cblk(64, 32)
        self.dec1 = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, 1),
        )

    @staticmethod
    def _unpool(t: torch.Tensor, idx: torch.Tensor, out_size: torch.Size) -> torch.Tensor:
        if t.dtype == torch.bfloat16:
            return F.max_unpool2d(t.float(), idx, 2, 2, output_size=out_size).to(t.dtype)
        return F.max_unpool2d(t, idx, 2, 2, output_size=out_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, i1 = F.max_pool2d(self.enc1(x), 2, 2, return_indices=True)
        x2, i2 = F.max_pool2d(self.enc2(x1), 2, 2, return_indices=True)
        x3, i3 = F.max_pool2d(self.enc3(x2), 2, 2, return_indices=True)
        x4, i4 = F.max_pool2d(self.enc4(x3), 2, 2, return_indices=True)
        d4 = self.dec4(self._unpool(x4, i4, x3.size()))
        d3 = self.dec3(self._unpool(d4, i3, x2.size()))
        d2 = self.dec2(self._unpool(d3, i2, x1.size()))
        return self.dec1(self._unpool(d2, i1, x.size()))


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
        self.skip = (
            nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
            if (cin != cout or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.conv(x) + self.skip(x))


class MidResASPPNet(nn.Module):
    """Tier 2: ~5.5M params Residual-ASPP multi-scale CNN."""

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


class DINOv3HighResSkipWrapper(nn.Module):
    """Spatial-prior residual refiner fusing 1/1, 1/2, 1/4 detail features with 1/16 DINOv3-HALoRA logits."""

    def __init__(self, vfm_fpn: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.vfm_fpn = vfm_fpn
        self.sp_s1 = ResBlock(3, 32, stride=1)
        self.sp_s2 = ResBlock(32, 64, stride=2)
        self.sp_s4 = ResBlock(64, 96, stride=2)
        self.fuse4 = ResBlock(96 + num_classes, 64, stride=1)
        self.fuse2 = ResBlock(64 + 64, 48, stride=1)
        self.fuse1 = ResBlock(48 + 32, 32, stride=1)
        self.out_head = nn.Conv2d(32, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.vfm_fpn(x)
        vfm_logits = out["logits"] if isinstance(out, dict) else out
        f1 = self.sp_s1(x)
        f2 = self.sp_s2(f1)
        f4 = self.sp_s4(f2)
        v4 = F.interpolate(vfm_logits, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        u4 = self.fuse4(torch.cat([f4, v4], dim=1))
        u2 = self.fuse2(torch.cat([F.interpolate(u4, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        u1 = self.fuse1(torch.cat([F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        v1 = F.interpolate(vfm_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return v1 + self.out_head(u1)


def build_dinov3_seg(dinov3_root: str, size: str, weights_file: str, use_halora: bool) -> nn.Module:
    root_p = Path(dinov3_root).resolve()
    if str(root_p) not in sys.path:
        sys.path.insert(0, str(root_p))
    from model_halora_fpn import build_halora_fpn

    prev_cwd = os.getcwd()
    try:
        os.chdir(str(root_p))
        model = build_halora_fpn(
            model_size=size,
            repo_dir="./github",
            weights_path=f"./weights/{weights_file}",
            num_classes=NUM_CLASSES,
            fpn_channels=192 if size == "small" else 256,
            use_halora=use_halora,
            lora_rank=8 if size == "small" else 16,
            shallow_rank=8,
            middle_rank=16 if size == "small" else 32,
            deep_rank=8 if size == "small" else 16,
            halora_alpha=16.0,
            halora_dropout=0.05,
            freeze_backbone=True,
            norm_type="gn",
        )
    finally:
        os.chdir(prev_cwd)
    if use_halora:
        return DINOv3HighResSkipWrapper(model, NUM_CLASSES)
    return model


def _forward_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    logits = out["logits"] if isinstance(out, dict) else out
    if logits.shape[-2:] != x.shape[-2:]:
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return logits


def multiclass_soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    probs = F.softmax(logits.float(), dim=1)
    valid = (target != ignore_index).unsqueeze(1).float()
    tgt_clean = torch.where(target == ignore_index, torch.zeros_like(target), target)
    onehot = F.one_hot(tgt_clean, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float() * valid
    probs = probs * valid
    inter = (probs * onehot).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    present = onehot.sum(dim=(0, 2, 3)) > 10.0
    if not torch.any(present):
        return logits.sum() * 0.0
    dice = (2.0 * inter[present] + 1.0) / (denom[present] + 1.0)
    return 1.0 - dice.mean()


def train_or_load_model(
    model: nn.Module,
    name: str,
    cache_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    grad_accum: int = 1,
) -> nn.Module:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    if ckpt_path.is_file():
        print(f"  [load] {name} already trained -> {ckpt_path.name}", flush=True)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(sd, strict=True)
        return model.to(device).eval()

    model = model.to(device)
    ds = CityscapesMmapDataset(cache_dir, "seg_train", augment=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    params = [p for p in model.parameters() if p.requires_grad]
    n_tot = sum(p.numel() for p in model.parameters()) / 1e6
    n_tr = sum(p.numel() for p in params) / 1e6
    print(f"  [train] {name}: total={n_tot:.2f}M, trainable={n_tr:.2f}M, epochs={epochs}, bs={batch_size}x{grad_accum}", flush=True)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        tot_loss = 0.0
        nb = 0
        opt.zero_grad(set_to_none=True)
        for step_idx, (bx, by) in enumerate(dl):
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = _forward_logits(model, bx)
                ce = F.cross_entropy(logits, by, ignore_index=255)
                dc = multiclass_soft_dice_loss(logits, by, ignore_index=255)
                loss = (0.65 * ce + 0.35 * dc) / grad_accum
            scaler.scale(loss).backward()
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(dl):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tot_loss += float(loss.item()) * grad_accum
            nb += 1
        sched.step()
        if (ep + 1) in (1, max(1, epochs // 2), epochs):
            mem_gb = torch.cuda.max_memory_allocated(device) / 1024**3
            print(f"    [{name}] ep {ep+1:2d}/{epochs} loss={tot_loss/max(nb,1):.4f} mem={mem_gb:.2f}GiB wall={time.perf_counter()-t0:.1f}s", flush=True)

    torch.save(model.state_dict(), ckpt_path)
    torch.cuda.empty_cache()
    return model.eval()


def benchmark_single_scene_gpu_ms(model: nn.Module, device: torch.device, n_warmup: int = 20, n_rep: int = 80) -> Tuple[float, float]:
    x = torch.randn(1, 3, IMG_H, IMG_W, device=device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        for _ in range(n_warmup):
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = _forward_logits(model, x)
        torch.cuda.synchronize(device)
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = _forward_logits(model, x)
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times, dtype=np.float64)
    return float(np.median(arr)), float(np.mean(arr))


# ==============================================================================
# Online Feature Extractors & Offline Ground-Truth Evaluators
# ==============================================================================
def extract_online_features_single(
    probs: np.ndarray,
    rgb_u8: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Extract strictly online features for one (19, H, W) softmax map:
      - legacy14: (14,) float32
      - moments : (36,) float32 (multi-class + safety/drivable group Prop. 1 moments)
      - cc8     : (8,)  float32 (simple threshold-0.5 connected-components / Euler baseline)
      - topo18  : (18,) float32 (native-C 2D cubical persistent homology)
      - sp5     : (5, 64, 64) float16
    """
    c_num, h, w = probs.shape
    n_px = float(h * w)
    pred = np.argmax(probs, axis=0)

    # 1. Legacy multi-class uncertainty proxies
    t_s = time.perf_counter()
    part = np.partition(probs, -2, axis=0)
    top1 = part[-1]
    top2 = part[-2]
    margin = top1 - top2
    pc = np.clip(probs, 1e-6, 1.0)
    ent = -np.sum(pc * np.log2(pc), axis=0) / math.log2(c_num)

    sdc_active = []
    sdc_all = []
    abs_bias_all = []
    tot_err_all = []
    blk4_all = []
    blk16_all = []
    blk64_all = []
    exp_iou_all = []
    cancel_all = []

    for c in range(c_num):
        p_c = probs[c]
        y_c = (pred == c).astype(np.float32)
        cov_c = float(np.mean(y_c))
        r_c = y_c - p_c
        ab = abs(float(np.mean(r_c)))
        te = float(np.mean(np.abs(r_c)))
        b4 = r_c.reshape(h // 4, 4, w // 4, 4).sum(axis=(1, 3))
        b16 = r_c.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3))
        b64 = r_c.reshape(h // 64, 64, w // 64, 64).sum(axis=(1, 3))
        blk4_all.append(float(np.sqrt(np.sum(b4 * b4)) / n_px))
        blk16_all.append(float(np.sqrt(np.sum(b16 * b16)) / n_px))
        blk64_all.append(float(np.sqrt(np.sum(b64 * b64)) / n_px))
        abs_bias_all.append(ab)
        tot_err_all.append(te)
        cancel_all.append(float(ab / (te + 1e-5)))

        denom = float(np.sum(p_c) + np.sum(y_c))
        sdc_c = float(2.0 * np.sum(p_c * y_c) / max(denom, 1.0)) if denom > 1.0 else 1.0
        sdc_all.append(sdc_c)
        if cov_c >= 0.005:
            sdc_active.append(sdc_c)
            inter_e = float(np.sum(p_c * y_c))
            union_e = float(np.sum(y_c) + np.sum(p_c * (1.0 - y_c)))
            exp_iou_all.append(inter_e / max(union_e, 1.0))

    macro_sdc = float(np.mean(sdc_active)) if sdc_active else 0.5
    min_sdc = float(np.min(sdc_active)) if sdc_active else 0.5

    # Safety & drivable super-group moments
    p_saf = np.sum(probs[SAFETY_CLASSES], axis=0)
    y_saf = np.isin(pred, SAFETY_CLASSES).astype(np.float32)
    r_saf = y_saf - p_saf
    b16_saf = float(np.sqrt(np.sum(r_saf.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) / n_px)
    sdc_saf = float(2.0 * np.sum(p_saf * y_saf) / max(float(np.sum(p_saf) + np.sum(y_saf)), 1.0)) if (np.sum(y_saf) > 20) else 1.0

    p_drv = np.sum(probs[DRIVABLE_CLASSES], axis=0)
    y_drv = np.isin(pred, DRIVABLE_CLASSES).astype(np.float32)
    r_drv = y_drv - p_drv
    b16_drv = float(np.sqrt(np.sum(r_drv.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) / n_px)

    # Boundary mask via local prediction changes
    bnd = np.zeros_like(pred, dtype=bool)
    bnd[:, 1:] |= pred[:, 1:] != pred[:, :-1]
    bnd[1:, :] |= pred[1:, :] != pred[:-1, :]
    bnd_frac = float(np.mean(bnd))
    bnd_ent = float(np.mean(ent[bnd])) if np.any(bnd) else 0.0
    int_ent = float(np.mean(ent[~bnd])) if np.any(~bnd) else 0.0

    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    legacy14 = np.array(
        [
            float(np.mean(top1)),
            float(np.std(top1)),
            float(np.percentile(top1, 10)),
            float(np.mean(margin)),
            float(np.std(margin)),
            float(np.percentile(margin, 10)),
            float(1.0 - np.mean(ent)),
            float(np.std(ent)),
            float(np.percentile(ent, 90)),
            macro_sdc,
            min_sdc,
            float(len(sdc_active) / c_num),
            bnd_frac,
            sdc_saf,
        ],
        dtype=np.float32,
    )

    moments = np.concatenate(
        [
            legacy14,
            np.array(
                [
                    float(np.max(abs_bias_all)),
                    float(np.mean(abs_bias_all)),
                    float(np.max(tot_err_all)),
                    float(np.mean(tot_err_all)),
                    float(np.max(blk4_all)),
                    float(np.mean(blk4_all)),
                    float(np.max(blk16_all)),
                    float(np.mean(blk16_all)),
                    float(np.max(blk64_all)),
                    float(np.mean(blk64_all)),
                    float(np.mean(exp_iou_all)) if exp_iou_all else 0.5,
                    float(np.min(exp_iou_all)) if exp_iou_all else 0.5,
                    float(np.max(cancel_all)),
                    float(np.mean(cancel_all)),
                    abs(float(np.mean(r_saf))),
                    float(np.mean(np.abs(r_saf))),
                    b16_saf,
                    float(np.mean(y_saf)),
                    abs(float(np.mean(r_drv))),
                    b16_drv,
                    bnd_ent - int_ent,
                    float(np.mean(gmag)),
                ],
                dtype=np.float32,
            ),
        ]
    )
    mom_ms = (time.perf_counter() - t_s) * 1000.0

    # 2. Simple threshold-0.5 connected-component / Euler baseline (P1-4)
    t_cc = time.perf_counter()
    saf_m = (y_saf > 0.5).astype(np.uint8)
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(saf_m, connectivity=4)
    areas_cc = stats_cc[1:, cv2.CC_STAT_AREA] if n_cc > 1 else np.zeros((0,), dtype=np.int32)
    n_specks = int(np.sum(areas_cc <= 16))
    inv_saf = np.pad(1 - saf_m, 1, mode="constant", constant_values=1).astype(np.uint8)
    n_holes = max(int(cv2.connectedComponents(inv_saf, connectivity=8)[0]) - 2, 0)
    drv_m = (y_drv > 0.5).astype(np.uint8)
    n_drv_cc = max(int(cv2.connectedComponents(drv_m, connectivity=4)[0]) - 1, 0)
    cc8 = np.array(
        [
            math.log1p(max(n_cc - 1, 0)),
            math.log1p(n_specks),
            float(n_specks / max(n_cc - 1, 1)),
            math.log1p(n_holes),
            float((max(n_cc - 1, 0) - n_holes) / 50.0),
            math.log1p(n_drv_cc),
            float(np.max(areas_cc) / n_px) if len(areas_cc) > 0 else 0.0,
            bnd_frac,
        ],
        dtype=np.float32,
    )
    cc_ms = (time.perf_counter() - t_cc) * 1000.0

    # 3. 18d Multi-Class 2D Cubical Persistent Homology + 5x64x64 Spatial-Topo Tensor
    t_ph = time.perf_counter()
    # Combine top-2 dominant classes + safety union channel for topological filtration
    dom2 = np.argsort(-probs.mean(axis=(1, 2)))[:2]
    stack_ph = np.stack([probs[int(dom2[0])], probs[int(dom2[1])], np.clip(p_saf, 0.0, 1.0)], axis=0)
    topo_dict, instab64 = extract_multiclass_topo_features(stack_ph, grid_size=64, top_k_classes=3)
    topo18 = np.array([topo_dict[k] for k in TOPO_FEATURE_KEYS], dtype=np.float32)

    p_top64 = cv2.resize(top1.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    ent64 = cv2.resize(ent.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    res_saf64 = cv2.resize(r_saf.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    grad64 = np.clip(cv2.resize(gmag, (64, 64), interpolation=cv2.INTER_AREA), 0.0, 1.6) / 1.6
    sp5 = np.stack([p_top64, ent64, res_saf64, grad64, instab64.astype(np.float32)], axis=0).astype(np.float16)
    ph_ms = (time.perf_counter() - t_ph) * 1000.0

    return legacy14, moments, cc8, topo18, sp5, {"mom_ms": mom_ms, "cc_ms": cc_ms, "ph_ms": ph_ms}


def eval_cityscapes_gt_single(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    valid = gt != 255
    n_val = int(np.sum(valid))
    if n_val == 0:
        return {"macro_iou": 1.0, "safety_iou": 1.0, "safety_present": 0.0,
                "mean_cov_err": 0.0, "max_cov_err": 0.0, "drivable_cov_err": 0.0,
                "Y_mask": 1, "Y_area": 1, "Y_joint": 1}

    p_v = pred[valid]
    g_v = gt[valid]

    ious = []
    cov_errs = []
    for c in range(NUM_CLASSES):
        pm = p_v == c
        gm = g_v == c
        g_cnt = int(np.sum(gm))
        p_cnt = int(np.sum(pm))
        cov_errs.append(abs(p_cnt - g_cnt) / float(n_val))
        if g_cnt >= int(0.005 * n_val):
            inter = int(np.sum(pm & gm))
            union = int(np.sum(pm | gm))
            ious.append(inter / max(union, 1))

    macro_iou = float(np.mean(ious)) if ious else 1.0

    # Safety union IoU (pedestrians, riders, vehicles)
    gm_saf = np.isin(g_v, SAFETY_CLASSES)
    pm_saf = np.isin(p_v, SAFETY_CLASSES)
    saf_gt_frac = float(np.mean(gm_saf))
    if saf_gt_frac >= 0.002:
        saf_iou = float(np.sum(pm_saf & gm_saf) / max(int(np.sum(pm_saf | gm_saf)), 1))
        saf_present = 1.0
    else:
        saf_iou = 1.0
        saf_present = 0.0

    # Drivable occupancy error
    drv_err = abs(float(np.mean(np.isin(p_v, DRIVABLE_CLASSES))) - float(np.mean(np.isin(g_v, DRIVABLE_CLASSES))))
    mean_ce = float(np.mean(cov_errs))
    max_ce = float(np.max(cov_errs))

    # Calibrated non-degenerate task pass criteria
    y_mask = int((macro_iou >= 0.56) and (saf_iou >= 0.65))
    y_area = int((mean_ce <= 0.012) and (max_ce <= 0.050) and (drv_err <= 0.035))
    return {
        "macro_iou": macro_iou,
        "safety_iou": saf_iou,
        "safety_present": saf_present,
        "mean_cov_err": mean_ce,
        "max_cov_err": max_ce,
        "drivable_cov_err": drv_err,
        "Y_mask": y_mask,
        "Y_area": y_area,
        "Y_joint": int(y_mask and y_area),
    }


def extract_and_cache_model_split(
    model: nn.Module,
    model_name: str,
    split_name: str,
    cache_dir: Path,
    out_dir: Path,
    device: torch.device,
    run_tta: bool = False,
) -> Dict[str, Any]:
    out_npz = out_dir / f"feats_{split_name}_{model_name}.npz"
    out_sp5 = out_dir / f"sp5_{split_name}_{model_name}.npy"
    if out_npz.is_file() and out_sp5.is_file():
        d = np.load(out_npz)
        return {
            "n": int(len(d["Y_mask"])),
            "macro_iou_mean": float(np.mean(d["macro_iou"])),
            "pass_mask": float(np.mean(d["Y_mask"])),
            "pass_area": float(np.mean(d["Y_area"])),
            "pass_joint": float(np.mean(d["Y_joint"])),
            "disagree_rate": float(np.mean(d["Y_mask"] != d["Y_area"])),
        }

    rgb_mmap = np.load(cache_dir / f"{split_name}_rgb.npy", mmap_mode="r")
    lbl_mmap = np.load(cache_dir / f"{split_name}_lbl.npy", mmap_mode="r")
    n = len(rgb_mmap)

    leg_arr = np.zeros((n, 14), dtype=np.float32)
    mom_arr = np.zeros((n, 36), dtype=np.float32)
    cc_arr = np.zeros((n, 8), dtype=np.float32)
    topo_arr = np.zeros((n, 18), dtype=np.float32)
    sp5_arr = np.zeros((n, 5, 64, 64), dtype=np.float16)

    gt_keys = ["macro_iou", "safety_iou", "safety_present", "mean_cov_err", "max_cov_err", "drivable_cov_err", "Y_mask", "Y_area", "Y_joint"]
    gt_vecs: Dict[str, List[float]] = {k: [] for k in gt_keys}
    ms_vecs: Dict[str, List[float]] = {"mom_ms": [], "cc_ms": [], "ph_ms": []}

    tta2_feats = np.zeros((n, 4), dtype=np.float32) if run_tta else None
    tta4_feats = np.zeros((n, 4), dtype=np.float32) if run_tta else None
    tta2_gt: Dict[str, List[float]] = {k: [] for k in ["Y_mask", "Y_area", "Y_joint", "macro_iou"]} if run_tta else {}
    tta4_gt: Dict[str, List[float]] = {k: [] for k in ["Y_mask", "Y_area", "Y_joint", "macro_iou"]} if run_tta else {}

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model.eval()

    for i in range(n):
        rgb_u8 = np.asarray(rgb_mmap[i], dtype=np.uint8)
        gt = np.asarray(lbl_mmap[i], dtype=np.uint8)
        x_np = ((rgb_u8.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        xt = torch.from_numpy(x_np).unsqueeze(0).to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            logits0 = _forward_logits(model, xt)
            p0_t = F.softmax(logits0.float(), dim=1)[0]
        p0 = p0_t.cpu().numpy().astype(np.float32)
        pred0 = np.argmax(p0, axis=0)

        l14, mom, cc8, tp18, sp5, ms_d = extract_online_features_single(p0, rgb_u8)
        leg_arr[i] = l14
        mom_arr[i] = mom
        cc_arr[i] = cc8
        topo_arr[i] = tp18
        sp5_arr[i] = sp5
        for mk, mv in ms_d.items():
            ms_vecs[mk].append(mv)

        gm = eval_cityscapes_gt_single(pred0, gt)
        for gk in gt_keys:
            gt_vecs[gk].append(gm[gk])

        if run_tta:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                # View 2: horizontal flip
                xt_hf = torch.flip(xt, dims=[3])
                p_hf = torch.flip(F.softmax(_forward_logits(model, xt_hf).float(), dim=1)[0], dims=[2])
                # View 3 & 4: 0.875x scale & flipped 0.875x scale
                hs, ws = int(IMG_H * 0.875), int(IMG_W * 0.875)
                xt_s = F.interpolate(xt, size=(hs, ws), mode="bilinear", align_corners=False)
                p_s = F.interpolate(F.softmax(_forward_logits(model, xt_s).float(), dim=1), size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)[0]
                p_shf = torch.flip(
                    F.interpolate(F.softmax(_forward_logits(model, torch.flip(xt_s, dims=[3])).float(), dim=1), size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)[0],
                    dims=[2],
                )

            p2_ens = (0.5 * (p0_t + p_hf)).cpu().numpy()
            std2 = (0.5 * torch.abs(p0_t - p_hf)).max(dim=0).values.cpu().numpy()
            agree2 = float((torch.argmax(p0_t, dim=0) == torch.argmax(p_hf, dim=0)).float().mean().item())
            tta2_feats[i] = np.array([float(np.mean(std2)), float(np.percentile(std2, 95)), agree2, float(np.max(p2_ens, axis=0).mean())], dtype=np.float32)
            gm2 = eval_cityscapes_gt_single(np.argmax(p2_ens, axis=0), gt)
            for gk in tta2_gt:
                tta2_gt[gk].append(gm2[gk])

            v4 = torch.stack([p0_t, p_hf, p_s, p_shf], dim=0)
            p4_ens = v4.mean(dim=0).cpu().numpy()
            std4 = v4.std(dim=0).max(dim=0).values.cpu().numpy()
            agree4 = float((torch.argmax(v4[0], dim=0) == torch.argmax(v4.mean(dim=0), dim=0)).float().mean().item())
            tta4_feats[i] = np.array([float(np.mean(std4)), float(np.percentile(std4, 95)), agree4, float(np.max(p4_ens, axis=0).mean())], dtype=np.float32)
            gm4 = eval_cityscapes_gt_single(np.argmax(p4_ens, axis=0), gt)
            for gk in tta4_gt:
                tta4_gt[gk].append(gm4[gk])

    save_dict: Dict[str, Any] = {
        "legacy14": leg_arr,
        "moments36": mom_arr,
        "cc8": cc_arr,
        "topo18": topo_arr,
        "mom_ms": np.array(ms_vecs["mom_ms"], dtype=np.float32),
        "cc_ms": np.array(ms_vecs["cc_ms"], dtype=np.float32),
        "ph_ms": np.array(ms_vecs["ph_ms"], dtype=np.float32),
    }
    for gk, gv in gt_vecs.items():
        save_dict[gk] = np.array(gv, dtype=np.int32 if gk.startswith("Y_") else np.float32)

    if run_tta:
        save_dict["tta2_feats"] = tta2_feats
        save_dict["tta4_feats"] = tta4_feats
        for gk, gv in tta2_gt.items():
            save_dict[f"tta2_{gk}"] = np.array(gv, dtype=np.int32 if gk.startswith("Y_") else np.float32)
        for gk, gv in tta4_gt.items():
            save_dict[f"tta4_{gk}"] = np.array(gv, dtype=np.int32 if gk.startswith("Y_") else np.float32)

    np.savez_compressed(out_npz, **save_dict)
    np.save(out_sp5, sp5_arr)
    return {
        "n": n,
        "macro_iou_mean": float(np.mean(save_dict["macro_iou"])),
        "pass_mask": float(np.mean(save_dict["Y_mask"])),
        "pass_area": float(np.mean(save_dict["Y_area"])),
        "pass_joint": float(np.mean(save_dict["Y_joint"])),
        "disagree_rate": float(np.mean(save_dict["Y_mask"] != save_dict["Y_area"])),
        "mom_ms_median": float(np.median(save_dict["mom_ms"])),
        "cc_ms_median": float(np.median(save_dict["cc_ms"])),
        "ph_ms_median": float(np.median(save_dict["ph_ms"])),
    }


def save_qualitative_thumbnails(
    fast_m: nn.Module,
    strong_m: nn.Module,
    cache_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    rgb_mmap = np.load(cache_dir / "test_rgb.npy", mmap_mode="r")
    lbl_mmap = np.load(cache_dir / "test_lbl.npy", mmap_mode="r")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    best_idx = 0
    best_gain = -1.0
    for i in range(0, len(rgb_mmap), 6):
        rgb = np.asarray(rgb_mmap[i], dtype=np.uint8)
        gt = np.asarray(lbl_mmap[i], dtype=np.uint8)
        x_np = ((rgb.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            pf = F.softmax(_forward_logits(fast_m, xt).float(), dim=1)[0].cpu().numpy()
            ps = F.softmax(_forward_logits(strong_m, xt).float(), dim=1)[0].cpu().numpy()
        gf = eval_cityscapes_gt_single(np.argmax(pf, axis=0), gt)
        gs = eval_cityscapes_gt_single(np.argmax(ps, axis=0), gt)
        gain = gs["macro_iou"] - gf["macro_iou"]
        if gs["Y_mask"] == 1 and gf["Y_mask"] == 0 and gain > best_gain:
            best_gain = gain
            best_idx = i

    rgb = np.asarray(rgb_mmap[best_idx], dtype=np.uint8)
    gt = np.asarray(lbl_mmap[best_idx], dtype=np.uint8)
    x_np = ((rgb.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
    xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        pf = F.softmax(_forward_logits(fast_m, xt).float(), dim=1)[0].cpu().numpy()
        ps = F.softmax(_forward_logits(strong_m, xt).float(), dim=1)[0].cpu().numpy()
    np.savez_compressed(
        out_dir / "cityscapes_qualitative_case.npz",
        rgb=rgb,
        gt=gt,
        pred_fast=np.argmax(pf, axis=0).astype(np.uint8),
        pred_strong=np.argmax(ps, axis=0).astype(np.uint8),
        maxp_fast=np.max(pf, axis=0).astype(np.float16),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cs-root", default=str(ROOT.parent / "BEDINO" / "cityscapes"))
    ap.add_argument("--dinov3-root", default=str(ROOT.parent / "BEDINO"))
    ap.add_argument("--work-dir", default=str(ROOT / "runs" / "cityscapes_general"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mem-fraction", type=float, default=0.0, help="Optional CUDA memory fraction cap (0 = full 24GB 4090).")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(args.device)

    if device.type == "cuda" and 0.0 < args.mem_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction, device)

    work_dir = Path(args.work_dir)
    cache_dir = work_dir / "mmap_256x512"
    ckpt_dir = work_dir / "checkpoints"
    feat_dir = work_dir / "feature_cache"
    feat_dir.mkdir(parents=True, exist_ok=True)

    splits = prepare_cityscapes_cache(Path(args.cs_root), cache_dir)

    model_specs = [
        ("cs_fast_light_unet", lambda: FastLightUNet(NUM_CLASSES), 24, 24, 1, 2.0e-3, True),
        ("cs_segnet_lite", lambda: SegNetLite(NUM_CLASSES), 26, 16, 1, 1.5e-3, True),
        ("cs_mid_resaspp", lambda: MidResASPPNet(NUM_CLASSES), 28, 16, 1, 1.2e-3, True),
        ("cs_dinov3_vits", lambda: build_dinov3_seg(args.dinov3_root, "small", "dinov3_vits16_pretrain_lvd1689m-08c60483.pth", False), 18, 16, 1, 1.0e-3, False),
        ("cs_dinov3_vitl_halora", lambda: build_dinov3_seg(args.dinov3_root, "large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", True), 16, 12, 1, 8.0e-4, False),
    ]

    summary: Dict[str, Any] = {
        "dataset": "Cityscapes_19Class",
        "resolution": [IMG_H, IMG_W],
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_blocks": {k: len({r["block_id"] for r in v}) for k, v in splits.items()},
        "models": {},
    }

    trained_models: Dict[str, nn.Module] = {}
    for mname, builder, epochs, bs, gacc, lr, do_tta in model_specs:
        m = builder()
        n_params_m = sum(p.numel() for p in m.parameters()) / 1e6
        m = train_or_load_model(m, mname, cache_dir, ckpt_dir, device, epochs=epochs, batch_size=bs, lr=lr, grad_accum=gacc)
        med_ms, mean_ms = benchmark_single_scene_gpu_ms(m, device)
        print(f"  [bench] {mname}: params={n_params_m:.2f}M, gpu_median={med_ms:.2f}ms, gpu_mean={mean_ms:.2f}ms", flush=True)

        sp_stats = {}
        for sp in ["val_fit", "val_cal", "test"]:
            st = extract_and_cache_model_split(m, mname, sp, cache_dir, feat_dir, device, run_tta=(do_tta and sp != "val_fit" or do_tta))
            sp_stats[sp] = st
            print(f"    [{mname}:{sp}] mIoU={st['macro_iou_mean']:.3f} pass(M/A/J)={st['pass_mask']:.3f}/{st['pass_area']:.3f}/{st['pass_joint']:.3f} disagr={st['disagree_rate']:.3f}", flush=True)

        summary["models"][mname] = {
            "params_M": n_params_m,
            "gpu_ms_median": med_ms,
            "gpu_ms_mean": mean_ms,
            "splits": sp_stats,
        }
        if mname in ("cs_fast_light_unet", "cs_dinov3_vitl_halora"):
            trained_models[mname] = m
        else:
            del m
            torch.cuda.empty_cache()

    if "cs_fast_light_unet" in trained_models and "cs_dinov3_vitl_halora" in trained_models:
        save_qualitative_thumbnails(
            trained_models["cs_fast_light_unet"],
            trained_models["cs_dinov3_vitl_halora"],
            cache_dir,
            feat_dir,
            device,
        )

    summary["wall_sec"] = time.perf_counter() - t_all
    (work_dir / "cityscapes_pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"COMPLETED CITYSCAPES POOL & CACHE IN {summary['wall_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
