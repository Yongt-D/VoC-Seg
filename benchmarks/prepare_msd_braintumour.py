"""Step 1B: Zero-Leakage MSD Task01_BrainTumour (484-Patient 3D Multi-Modal MRI) Pool & Cache.

Features a self-contained, zero-dependency IEEE NIfTI-1 `.nii.gz` reader (extracting exact
3D/4D Fortran-ordered voxel arrays AND header millimeter spacing `pixdim[1..3]`).

Strict Patient-Level Split across all 484 labeled subjects (ZERO patient leakage):
  - `seg_train`: 204 patients — trains all 5 segmentation models
  - `val_fit`  :  80 patients — controller & H-Calibration fitting + fit-locked LTT grids
  - `val_cal`  : 100 patients — 100 genuinely independent patient blocks for Prop. 4 LTT
  - `test`     : 100 patients — 100 genuinely independent held-out test patient blocks
  (Plus `val_cal + test` = 200 unseen patient blocks for without-replacement B_cal scaling!)

Trains and freezes 5 heterogeneous 4-class glioma sub-region architectures (`256x256` axial
slices with exact zero-padding preserving native `dx * dy` mm^2 physical pixel area, using
standardized 3-modality diagnostic composite `[FLAIR, T1gd, T2w]`):
  1. `msd_fast_light_unet`    (~0.35M params, depthwise-separable screening UNet)
  2. `msd_segnet_lite`        (~3.1M params, symmetric conv encoder-decoder)
  3. `msd_mid_resaspp`        (~5.5M params, residual multi-scale ASPP UNet)
  4. `msd_dinov3_vits`        (~23M params, frozen DINOv3 ViT-S/16 + FPN)
  5. `msd_dinov3_vitl_halora` (~311M params, frozen DINOv3 ViT-L/16 + HALoRA FPN)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import struct
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rs_risk_agent.topo_uncertainty import (  # noqa: E402
    TOPO_FEATURE_KEYS,
    extract_cubical_topology_features,
    extract_multiclass_topo_features,
)

NUM_CLASSES = 4  # 0: BG, 1: Edema, 2: Non-Enhancing Core, 3: Enhancing Tumor
PAD_SIZE = 256

_NIFTI_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


def read_nifti_gz(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Standard-compliant IEEE NIfTI-1 `.nii` / `.nii.gz` reader with voxel spacing (mm)."""
    raw = gzip.decompress(path.read_bytes()) if path.name.endswith(".gz") else path.read_bytes()
    sizeof_hdr_le = struct.unpack("<i", raw[:4])[0]
    endian = "<" if sizeof_hdr_le == 348 else ">"
    hdr_sz = struct.unpack(f"{endian}i", raw[:4])[0]
    if hdr_sz != 348:
        raise ValueError(f"Invalid NIfTI-1 header size {hdr_sz} in {path}")

    dims = struct.unpack(f"{endian}8h", raw[40:56])
    ndim = int(dims[0])
    shape = tuple(int(dims[i]) for i in range(1, ndim + 1))
    datatype = struct.unpack(f"{endian}h", raw[70:72])[0]
    if datatype not in _NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype code {datatype} in {path}")

    pixdim = struct.unpack(f"{endian}8f", raw[76:108])
    dx, dy, dz = abs(float(pixdim[1])), abs(float(pixdim[2])), abs(float(pixdim[3]))
    if dx <= 0:
        dx = 1.0
    if dy <= 0:
        dy = 1.0
    if dz <= 0:
        dz = 1.0

    vox_offset = int(round(struct.unpack(f"{endian}f", raw[108:112])[0]))
    if vox_offset < 348:
        vox_offset = 352
    scl_slope, scl_inter = struct.unpack(f"{endian}2f", raw[112:120])

    dt = np.dtype(_NIFTI_DTYPES[datatype]).newbyteorder(endian)
    count = int(np.prod(shape))
    arr = np.frombuffer(raw, dtype=dt, count=count, offset=vox_offset).reshape(shape, order="F")
    arr = arr.astype(np.float32, copy=True)
    if scl_slope != 0.0 and not math.isnan(scl_slope) and not math.isinf(scl_slope):
        inter = 0.0 if (math.isnan(scl_inter) or math.isinf(scl_inter)) else float(scl_inter)
        arr = arr * float(scl_slope) + inter
    return arr, (dx, dy, dz)


def _pad_center_256(arr_hw_or_hwc: np.ndarray) -> np.ndarray:
    h, w = arr_hw_or_hwc.shape[:2]
    if h == PAD_SIZE and w == PAD_SIZE:
        return arr_hw_or_hwc
    # Center crop if > 256, zero-pad if < 256 (preserving exact native mm^2 pixel area!)
    if h > PAD_SIZE:
        y0 = (h - PAD_SIZE) // 2
        arr_hw_or_hwc = arr_hw_or_hwc[y0 : y0 + PAD_SIZE]
        h = PAD_SIZE
    if w > PAD_SIZE:
        x0 = (w - PAD_SIZE) // 2
        arr_hw_or_hwc = arr_hw_or_hwc[:, x0 : x0 + PAD_SIZE]
        w = PAD_SIZE
    py0 = (PAD_SIZE - h) // 2
    py1 = PAD_SIZE - h - py0
    px0 = (PAD_SIZE - w) // 2
    px1 = PAD_SIZE - w - px0
    if arr_hw_or_hwc.ndim == 2:
        return np.pad(arr_hw_or_hwc, ((py0, py1), (px0, px1)), mode="constant", constant_values=0)
    return np.pad(arr_hw_or_hwc, ((py0, py1), (px0, px1), (0, 0)), mode="constant", constant_values=0)


def prepare_msd_cache(tar_or_dir: Path, cache_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "splits_meta.json"
    if meta_path.is_file() and (cache_dir / "test_img.npy").is_file():
        print("  [cache] Loading existing MSD BrainTumour mmap cache...", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    extract_root = cache_dir.parent / "raw_extracted"
    if tar_or_dir.is_file():
        task_dir = extract_root / "Task01_BrainTumour"
        if not (task_dir / "imagesTr").is_dir():
            print(f"  [extract] Unpacking {tar_or_dir.name} -> {extract_root}...", flush=True)
            extract_root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_or_dir, "r:*") as tf:
                for m in tf:
                    if not Path(m.name).name.startswith("._"):
                        if m.name.endswith("dataset.json") or "/imagesTr/" in m.name or "/labelsTr/" in m.name:
                            tf.extract(m, path=extract_root)
    else:
        task_dir = tar_or_dir

    img_files = sorted([p for p in (task_dir / "imagesTr").glob("BRATS_*.nii.gz") if not p.name.startswith("._")])
    assert len(img_files) >= 480, f"Expected 484 BRATS subjects, found {len(img_files)}"

    # Deterministic shuffled patient split: 204 seg_train | 80 val_fit | 100 val_cal | 100 test
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(img_files))
    n_tot = len(img_files)
    n_cal, n_test, n_fit = 100, 100, 80
    n_tr = n_tot - (n_cal + n_test + n_fit)

    patient_splits = {
        "seg_train": [img_files[i] for i in sorted(perm[:n_tr])],
        "val_fit": [img_files[i] for i in sorted(perm[n_tr : n_tr + n_fit])],
        "val_cal": [img_files[i] for i in sorted(perm[n_tr + n_fit : n_tr + n_fit + n_cal])],
        "test": [img_files[i] for i in sorted(perm[n_tr + n_fit + n_cal :])],
    }

    splits_meta: Dict[str, List[Dict[str, Any]]] = {}
    for sp, p_list in patient_splits.items():
        t0 = time.perf_counter()
        imgs_list: List[np.ndarray] = []
        lbls_list: List[np.ndarray] = []
        pa_list: List[float] = []
        recs: List[Dict[str, Any]] = []

        for ip in p_list:
            subj_id = ip.name.replace(".nii.gz", "")
            lp = task_dir / "labelsTr" / ip.name
            vol4d, (dx, dy, dz) = read_nifti_gz(ip)   # (H, W, Z, 4): [FLAIR, T1w, T1gd, T2w]
            lbl3d, _ = read_nifti_gz(lp)              # (H, W, Z) in {0, 1, 2, 3}
            px_area_mm2 = float(dx * dy)

            # Diagnostic 3-channel composite [FLAIR (0), T1gd (2), T2w (3)], normalized per subject brain mask
            comp3 = vol4d[..., [0, 2, 3]]  # (H, W, Z, 3)
            brain_mask = np.any(vol4d > 0, axis=-1)   # (H, W, Z)

            # Robust 0.5-99.5 percentile scaling to uint8 [0, 255] within brain mask per modality
            comp_u8 = np.zeros_like(comp3, dtype=np.uint8)
            for m_idx in range(3):
                ch = comp3[..., m_idx]
                vals = ch[brain_mask]
                if len(vals) > 50:
                    lo, hi = np.percentile(vals, 0.5), np.percentile(vals, 99.5)
                    scaled = np.clip((ch - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
                    scaled[~brain_mask] = 0.0
                    comp_u8[..., m_idx] = (scaled * 255.0).astype(np.uint8)

            # Select axial slices within intracranial brain z-range (stride 5 -> ~22-26 slices/patient)
            brain_z = np.where(brain_mask.sum(axis=(0, 1)) >= 1200)[0]
            if len(brain_z) == 0:
                continue
            z_indices = brain_z[2:-2:5] if len(brain_z) > 10 else brain_z[::3]

            for z in z_indices:
                sl_img = _pad_center_256(comp_u8[:, :, int(z), :])
                sl_lbl = _pad_center_256(np.round(lbl3d[:, :, int(z)]).astype(np.uint8))
                sl_lbl = np.clip(sl_lbl, 0, 3)
                imgs_list.append(sl_img)
                lbls_list.append(sl_lbl)
                pa_list.append(px_area_mm2)
                recs.append(
                    {
                        "patient_id": subj_id,
                        "block_id": subj_id,  # Patient is the natural independent cluster unit!
                        "slice_z": int(z),
                        "px_area_mm2": px_area_mm2,
                        "voxel_vol_mm3": float(dx * dy * dz),
                        "has_tumor": bool(np.any(sl_lbl > 0)),
                    }
                )

        img_arr = np.stack(imgs_list, axis=0)
        lbl_arr = np.stack(lbls_list, axis=0)
        pa_arr = np.array(pa_list, dtype=np.float32)
        np.save(cache_dir / f"{sp}_img.npy", img_arr)
        np.save(cache_dir / f"{sp}_lbl.npy", lbl_arr)
        np.save(cache_dir / f"{sp}_px_area.npy", pa_arr)
        splits_meta[sp] = recs
        pos_frac = float(np.mean([r["has_tumor"] for r in recs]))
        print(
            f"  [cache:{sp}] {len(p_list)} patients -> {len(recs)} slices "
            f"(tumor_pos={pos_frac:.1%}, px_area={float(np.median(pa_arr)):.2f} mm^2) in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    meta_path.write_text(json.dumps(splits_meta, indent=2), encoding="utf-8")
    return splits_meta


# Reuse identical architectural blocks from Cityscapes script for clean cross-domain parity!
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class MSDMmapDataset(Dataset):
    def __init__(self, cache_dir: Path, split_name: str, augment: bool = False) -> None:
        self.img = np.load(cache_dir / f"{split_name}_img.npy", mmap_mode="r")
        self.lbl = np.load(cache_dir / f"{split_name}_lbl.npy", mmap_mode="r")
        self.augment = augment

    def __len__(self) -> int:
        return int(len(self.img))

    def __getitem__(self, idx: int):
        im = np.asarray(self.img[idx], dtype=np.float32) / 255.0
        y = np.asarray(self.lbl[idx], dtype=np.int64)
        if self.augment:
            if np.random.rand() < 0.5:
                im = np.flip(im, axis=1).copy()
                y = np.flip(y, axis=1).copy()
            if np.random.rand() < 0.5:
                im = np.flip(im, axis=0).copy()
                y = np.flip(y, axis=0).copy()
            k = np.random.randint(0, 4)
            if k > 0:
                im = np.rot90(im, k, axes=(0, 1)).copy()
                y = np.rot90(y, k, axes=(0, 1)).copy()
        x = ((im.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_and_cache_cityscapes import (  # noqa: E402
    DINOv3HighResSkipWrapper,
    FastLightUNet,
    MidResASPPNet,
    SegNetLite,
    _forward_logits,
    multiclass_soft_dice_loss,
)


def build_dinov3_msd(dinov3_root: str, size: str, weights_file: str, use_halora: bool) -> nn.Module:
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


def train_or_load_msd_model(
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
        print(f"  [load] {name} -> {ckpt_path.name}", flush=True)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(sd, strict=True)
        return model.to(device).eval()

    model = model.to(device)
    ds = MSDMmapDataset(cache_dir, "seg_train", augment=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    params = [p for p in model.parameters() if p.requires_grad]
    cls_w = torch.tensor([0.25, 1.2, 1.8, 2.0], device=device)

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
                ce = F.cross_entropy(logits, by, weight=cls_w)
                dc = multiclass_soft_dice_loss(logits, by, ignore_index=255)
                loss = (0.50 * ce + 0.50 * dc) / grad_accum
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


def benchmark_msd_gpu_ms(model: nn.Module, device: torch.device) -> Tuple[float, float]:
    x = torch.randn(1, 3, PAD_SIZE, PAD_SIZE, device=device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        for _ in range(20):
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = _forward_logits(model, x)
        torch.cuda.synchronize(device)
        ts = []
        for _ in range(80):
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = _forward_logits(model, x)
            torch.cuda.synchronize(device)
            ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), float(np.mean(ts))


def extract_msd_online_features(
    probs: np.ndarray,
    img_u8: np.ndarray,
    px_area_mm2: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Extract strictly online clinical uncertainty features on (4, 256, 256) glioma posteriors:
      - Whole Tumor (WT = cls 1+2+3), Tumor Core (TC = cls 2+3), Enhancing Tumor (ET = cls 3)
      - legacy14, moments36 (physical mm^2 signed area bias & multi-scale block energies),
        cc8 (simple threshold-0.5 connected-components / Euler), topo18, sp5 (5x64x64)
    """
    _, h, w = probs.shape
    n_px = float(h * w)
    pred = np.argmax(probs, axis=0)

    t_s = time.perf_counter()
    p_wt = np.clip(1.0 - probs[0], 0.0, 1.0)
    y_wt = (pred > 0).astype(np.float32)
    p_tc = np.clip(probs[2] + probs[3], 0.0, 1.0)
    y_tc = (pred >= 2).astype(np.float32)
    p_et = probs[3]
    y_et = (pred == 3).astype(np.float32)

    pc = np.clip(probs, 1e-6, 1.0)
    ent = -np.sum(pc * np.log2(pc), axis=0) / 2.0  # log2(4) = 2
    part = np.partition(probs, -2, axis=0)
    top1, margin = part[-1], part[-1] - part[-2]

    def _sdc(p_bin: np.ndarray, y_bin: np.ndarray) -> float:
        den = float(np.sum(p_bin) + np.sum(y_bin))
        return float(2.0 * np.sum(p_bin * y_bin) / den) if den > 1.0 else 0.0

    sdc_wt = _sdc(p_wt, y_wt)
    sdc_tc = _sdc(p_tc, y_tc)
    sdc_et = _sdc(p_et, y_et)

    # Physical mm^2 signed residuals for WT and TC!
    r_wt = y_wt - p_wt
    r_tc = y_tc - p_tc
    r_et = y_et - p_et

    wt_area_mm2 = float(np.sum(y_wt) * px_area_mm2)
    tc_area_mm2 = float(np.sum(y_tc) * px_area_mm2)
    tol_wt = 35.0 + 0.12 * wt_area_mm2
    tol_tc = 25.0 + 0.15 * tc_area_mm2

    bias_wt_mm2 = float(np.sum(r_wt) * px_area_mm2)
    tot_wt_mm2 = float(np.sum(np.abs(r_wt)) * px_area_mm2)
    b4_wt = float(np.sqrt(np.sum(r_wt.reshape(h // 4, 4, w // 4, 4).sum(axis=(1, 3)) ** 2)) * px_area_mm2)
    b16_wt = float(np.sqrt(np.sum(r_wt.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) * px_area_mm2)
    b64_wt = float(np.sqrt(np.sum(r_wt.reshape(h // 64, 64, w // 64, 64).sum(axis=(1, 3)) ** 2)) * px_area_mm2)

    bias_tc_mm2 = float(np.sum(r_tc) * px_area_mm2)
    tot_tc_mm2 = float(np.sum(np.abs(r_tc)) * px_area_mm2)
    b16_tc = float(np.sqrt(np.sum(r_tc.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) * px_area_mm2)
    b16_et = float(np.sqrt(np.sum(r_et.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) * px_area_mm2)

    bnd = np.zeros_like(pred, dtype=bool)
    bnd[:, 1:] |= pred[:, 1:] != pred[:, :-1]
    bnd[1:, :] |= pred[1:, :] != pred[:-1, :]
    bnd_frac = float(np.mean(bnd))
    bnd_ent = float(np.mean(ent[bnd])) if np.any(bnd) else 0.0

    gray = img_u8.mean(axis=-1).astype(np.float32) / 255.0
    brain_cov = float(np.mean(gray > 0.02))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    legacy14 = np.array(
        [
            sdc_wt, sdc_tc, sdc_et,
            float(np.mean(top1)), float(np.std(top1)), float(np.percentile(top1, 10)),
            float(np.mean(margin)), float(np.percentile(margin, 10)),
            float(1.0 - np.mean(ent)), float(np.percentile(ent, 90)),
            float(np.mean(y_wt)), float(np.mean(y_tc)), float(np.mean(y_et)),
            bnd_frac,
        ],
        dtype=np.float32,
    )

    inter_wt = float(np.sum(p_wt * y_wt))
    union_wt = float(np.sum(y_wt) + np.sum(p_wt * (1.0 - y_wt)))
    exp_iou_wt = inter_wt / max(union_wt, 1.0) if np.sum(y_wt) >= 5 else float(1.0 - np.clip(np.sum(p_wt) / 20.0, 0.0, 1.0))

    moments = np.concatenate(
        [
            legacy14,
            np.array(
                [
                    bias_wt_mm2 / tol_wt,
                    abs(bias_wt_mm2) / tol_wt,
                    tot_wt_mm2 / tol_wt,
                    b4_wt / tol_wt,
                    b16_wt / tol_wt,
                    b64_wt / tol_wt,
                    abs(bias_wt_mm2) / (tot_wt_mm2 + 1e-4),
                    bias_tc_mm2 / tol_tc,
                    abs(bias_tc_mm2) / tol_tc,
                    tot_tc_mm2 / tol_tc,
                    b16_tc / tol_tc,
                    b16_et / 25.0,
                    exp_iou_wt,
                    float(np.max(p_wt)),
                    float(np.max(p_tc)),
                    float(np.max(p_et)),
                    float(np.sum(p_wt >= 0.25) * px_area_mm2 / tol_wt),
                    float(np.sum((p_wt >= 0.25) & (p_wt < 0.75)) / max(np.sum(p_wt >= 0.15), 1.0)),
                    bnd_ent,
                    brain_cov,
                    float(np.mean(gmag)),
                    math.log1p(wt_area_mm2),
                ],
                dtype=np.float32,
            ),
        ]
    )
    mom_ms = (time.perf_counter() - t_s) * 1000.0

    # 2. Simple threshold-0.5 connected-component / necrotic hole baseline (P1-4)
    t_cc = time.perf_counter()
    wt_m = (y_wt > 0.5).astype(np.uint8)
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(wt_m, connectivity=4)
    areas_cc = stats_cc[1:, cv2.CC_STAT_AREA] if n_cc > 1 else np.zeros((0,), dtype=np.int32)
    n_foci = max(n_cc - 1, 0)
    n_tiny = int(np.sum(areas_cc <= 12))
    inv_wt = np.pad(1 - wt_m, 1, mode="constant", constant_values=1).astype(np.uint8)
    n_holes = max(int(cv2.connectedComponents(inv_wt, connectivity=8)[0]) - 2, 0)
    tc_m = (y_tc > 0.5).astype(np.uint8)
    n_tc = max(int(cv2.connectedComponents(tc_m, connectivity=4)[0]) - 1, 0)
    cc8 = np.array(
        [
            math.log1p(n_foci),
            math.log1p(n_tiny),
            float(n_tiny / max(n_foci, 1)),
            math.log1p(n_holes),
            float(n_foci - n_holes),
            math.log1p(n_tc),
            float(np.max(areas_cc) / n_px) if len(areas_cc) > 0 else 0.0,
            bnd_frac,
        ],
        dtype=np.float32,
    )
    cc_ms = (time.perf_counter() - t_cc) * 1000.0

    # 3. 18d 2D Cubical Persistent Homology on [WT, TC, ET] + 5x64x64 Spatial-Topo Tensor
    t_ph = time.perf_counter()
    fc_wt, instab_wt = extract_cubical_topology_features(p_wt, grid_size=64, n_levels=15)
    fc_tc, instab_tc = extract_cubical_topology_features(p_tc, grid_size=64, n_levels=11)
    topo18 = np.array([0.7 * fc_wt[k] + 0.3 * fc_tc[k] for k in TOPO_FEATURE_KEYS], dtype=np.float32)
    instab64 = np.maximum(instab_wt, instab_tc)

    p_wt64 = cv2.resize(p_wt, (64, 64), interpolation=cv2.INTER_AREA)
    ent64 = cv2.resize(ent.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    res64 = cv2.resize(r_wt.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    grad64 = np.clip(cv2.resize(gmag, (64, 64), interpolation=cv2.INTER_AREA), 0.0, 1.6) / 1.6
    sp5 = np.stack([p_wt64, ent64, res64, grad64, instab64.astype(np.float32)], axis=0).astype(np.float16)
    ph_ms = (time.perf_counter() - t_ph) * 1000.0

    return legacy14, moments, cc8, topo18, sp5, {"mom_ms": mom_ms, "cc_ms": cc_ms, "ph_ms": ph_ms}


def eval_msd_gt_single(pred: np.ndarray, gt: np.ndarray, px_area_mm2: float) -> Dict[str, float]:
    wt_p, wt_g = pred > 0, gt > 0
    tc_p, tc_g = pred >= 2, gt >= 2

    a_wt_g = float(np.sum(wt_g) * px_area_mm2)
    a_wt_p = float(np.sum(wt_p) * px_area_mm2)
    a_tc_g = float(np.sum(tc_g) * px_area_mm2)
    a_tc_p = float(np.sum(tc_p) * px_area_mm2)

    wt_err_mm2 = abs(a_wt_p - a_wt_g)
    tc_err_mm2 = abs(a_tc_p - a_tc_g)

    if a_wt_g >= 10.0:
        wt_iou = float(np.sum(wt_p & wt_g) / max(int(np.sum(wt_p | wt_g)), 1))
        tc_iou = float(np.sum(tc_p & tc_g) / max(int(np.sum(tc_p | tc_g)), 1)) if a_tc_g >= 25.0 else 1.0
        y_mask = int((wt_iou >= 0.70) and (tc_iou >= 0.55))
    else:
        wt_iou = 1.0 if a_wt_p <= 15.0 else 0.0
        tc_iou = 1.0 if a_tc_p <= 15.0 else 0.0
        y_mask = int(a_wt_p <= 15.0)

    tol_wt = 35.0 + 0.12 * a_wt_g
    tol_tc = 25.0 + 0.15 * a_tc_g
    y_area = int((wt_err_mm2 <= tol_wt) and (tc_err_mm2 <= tol_tc))

    return {
        "wt_iou": wt_iou,
        "tc_iou": tc_iou,
        "wt_gt_mm2": a_wt_g,
        "wt_err_mm2": wt_err_mm2,
        "tc_err_mm2": tc_err_mm2,
        "Y_mask": y_mask,
        "Y_area": y_area,
        "Y_joint": int(y_mask and y_area),
    }


def extract_and_cache_msd_split(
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
        pos = d["wt_gt_mm2"] >= 10.0
        return {
            "n": int(len(d["Y_mask"])),
            "wt_iou_nonempty": float(np.mean(d["wt_iou"][pos])) if np.any(pos) else 0.0,
            "pass_mask": float(np.mean(d["Y_mask"])),
            "pass_area": float(np.mean(d["Y_area"])),
            "pass_joint": float(np.mean(d["Y_joint"])),
            "disagree_rate": float(np.mean(d["Y_mask"] != d["Y_area"])),
        }

    img_mmap = np.load(cache_dir / f"{split_name}_img.npy", mmap_mode="r")
    lbl_mmap = np.load(cache_dir / f"{split_name}_lbl.npy", mmap_mode="r")
    pa_mmap = np.load(cache_dir / f"{split_name}_px_area.npy", mmap_mode="r")
    n = len(img_mmap)

    leg_arr = np.zeros((n, 14), dtype=np.float32)
    mom_arr = np.zeros((n, 36), dtype=np.float32)
    cc_arr = np.zeros((n, 8), dtype=np.float32)
    topo_arr = np.zeros((n, 18), dtype=np.float32)
    sp5_arr = np.zeros((n, 5, 64, 64), dtype=np.float16)

    gt_keys = ["wt_iou", "tc_iou", "wt_gt_mm2", "wt_err_mm2", "tc_err_mm2", "Y_mask", "Y_area", "Y_joint"]
    gt_vecs: Dict[str, List[float]] = {k: [] for k in gt_keys}
    ms_vecs: Dict[str, List[float]] = {"mom_ms": [], "cc_ms": [], "ph_ms": []}

    tta2_feats = np.zeros((n, 4), dtype=np.float32) if run_tta else None
    tta4_feats = np.zeros((n, 4), dtype=np.float32) if run_tta else None
    tta2_gt: Dict[str, List[float]] = {k: [] for k in ["Y_mask", "Y_area", "Y_joint", "wt_iou"]} if run_tta else {}
    tta4_gt: Dict[str, List[float]] = {k: [] for k in ["Y_mask", "Y_area", "Y_joint", "wt_iou"]} if run_tta else {}

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model.eval()

    for i in range(n):
        im_u8 = np.asarray(img_mmap[i], dtype=np.uint8)
        gt = np.asarray(lbl_mmap[i], dtype=np.uint8)
        pa = float(pa_mmap[i])
        x_np = ((im_u8.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        xt = torch.from_numpy(x_np).unsqueeze(0).to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            p0_t = F.softmax(_forward_logits(model, xt).float(), dim=1)[0]
        p0 = p0_t.cpu().numpy().astype(np.float32)
        pred0 = np.argmax(p0, axis=0)

        l14, mom, cc8, tp18, sp5, ms_d = extract_msd_online_features(p0, im_u8, pa)
        leg_arr[i] = l14
        mom_arr[i] = mom
        cc_arr[i] = cc8
        topo_arr[i] = tp18
        sp5_arr[i] = sp5
        for mk, mv in ms_d.items():
            ms_vecs[mk].append(mv)

        gm = eval_msd_gt_single(pred0, gt, pa)
        for gk in gt_keys:
            gt_vecs[gk].append(gm[gk])

        if run_tta:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                p_hf = torch.flip(F.softmax(_forward_logits(model, torch.flip(xt, dims=[3])).float(), dim=1)[0], dims=[2])
                p_vf = torch.flip(F.softmax(_forward_logits(model, torch.flip(xt, dims=[2])).float(), dim=1)[0], dims=[1])
                p_rot = torch.rot90(F.softmax(_forward_logits(model, torch.rot90(xt, 1, dims=[2, 3])).float(), dim=1)[0], -1, dims=[1, 2])

            p2_ens = (0.5 * (p0_t + p_hf)).cpu().numpy()
            std2 = (0.5 * torch.abs((1.0 - p0_t[0]) - (1.0 - p_hf[0]))).cpu().numpy()
            agree2 = float((torch.argmax(p0_t, dim=0) == torch.argmax(p_hf, dim=0)).float().mean().item())
            tta2_feats[i] = np.array([float(np.mean(std2)), float(np.percentile(std2, 95)), agree2, float((1.0 - p2_ens[0]).max())], dtype=np.float32)
            gm2 = eval_msd_gt_single(np.argmax(p2_ens, axis=0), gt, pa)
            for gk in tta2_gt:
                tta2_gt[gk].append(gm2[gk])

            v4 = torch.stack([p0_t, p_hf, p_vf, p_rot], dim=0)
            p4_ens = v4.mean(dim=0).cpu().numpy()
            std4 = (1.0 - v4[:, 0]).std(dim=0).cpu().numpy()
            agree4 = float((torch.argmax(v4[0], dim=0) == torch.argmax(v4.mean(dim=0), dim=0)).float().mean().item())
            tta4_feats[i] = np.array([float(np.mean(std4)), float(np.percentile(std4, 95)), agree4, float((1.0 - p4_ens[0]).max())], dtype=np.float32)
            gm4 = eval_msd_gt_single(np.argmax(p4_ens, axis=0), gt, pa)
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
    pos = save_dict["wt_gt_mm2"] >= 10.0
    return {
        "n": n,
        "wt_iou_nonempty": float(np.mean(save_dict["wt_iou"][pos])) if np.any(pos) else 0.0,
        "pass_mask": float(np.mean(save_dict["Y_mask"])),
        "pass_area": float(np.mean(save_dict["Y_area"])),
        "pass_joint": float(np.mean(save_dict["Y_joint"])),
        "disagree_rate": float(np.mean(save_dict["Y_mask"] != save_dict["Y_area"])),
        "mom_ms_median": float(np.median(save_dict["mom_ms"])),
        "cc_ms_median": float(np.median(save_dict["cc_ms"])),
        "ph_ms_median": float(np.median(save_dict["ph_ms"])),
    }


def save_msd_qualitative_case(fast_m: nn.Module, strong_m: nn.Module, cache_dir: Path, out_dir: Path, device: torch.device) -> None:
    img_mmap = np.load(cache_dir / "test_img.npy", mmap_mode="r")
    lbl_mmap = np.load(cache_dir / "test_lbl.npy", mmap_mode="r")
    pa_mmap = np.load(cache_dir / "test_px_area.npy", mmap_mode="r")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    best_idx = 0
    best_gain = -1.0
    for i in range(0, len(img_mmap), 4):
        gt = np.asarray(lbl_mmap[i], dtype=np.uint8)
        if np.sum(gt > 0) < 400:
            continue
        im = np.asarray(img_mmap[i], dtype=np.uint8)
        pa = float(pa_mmap[i])
        x_np = ((im.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            pf = F.softmax(_forward_logits(fast_m, xt).float(), dim=1)[0].cpu().numpy()
            ps = F.softmax(_forward_logits(strong_m, xt).float(), dim=1)[0].cpu().numpy()
        gf = eval_msd_gt_single(np.argmax(pf, axis=0), gt, pa)
        gs = eval_msd_gt_single(np.argmax(ps, axis=0), gt, pa)
        gain = gs["wt_iou"] - gf["wt_iou"]
        if gs["Y_mask"] == 1 and gf["Y_mask"] == 0 and gain > best_gain:
            best_gain = gain
            best_idx = i

    im = np.asarray(img_mmap[best_idx], dtype=np.uint8)
    gt = np.asarray(lbl_mmap[best_idx], dtype=np.uint8)
    x_np = ((im.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
    xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        pf = F.softmax(_forward_logits(fast_m, xt).float(), dim=1)[0].cpu().numpy()
        ps = F.softmax(_forward_logits(strong_m, xt).float(), dim=1)[0].cpu().numpy()
    np.savez_compressed(
        out_dir / "msd_qualitative_case.npz",
        img=im,
        gt=gt,
        pred_fast=np.argmax(pf, axis=0).astype(np.uint8),
        pred_strong=np.argmax(ps, axis=0).astype(np.uint8),
        p_wt_fast=(1.0 - pf[0]).astype(np.float16),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--msd-source", default=str(ROOT / ".cache_msd" / "Task01_BrainTumour_Labeled484.tar"))
    ap.add_argument("--dinov3-root", default=str(ROOT.parent / "BEDINO"))
    ap.add_argument("--work-dir", default=str(ROOT / "runs" / "msd_braintumour_general"))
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
    cache_dir = work_dir / "mmap_256x256"
    ckpt_dir = work_dir / "checkpoints"
    feat_dir = work_dir / "feature_cache"
    feat_dir.mkdir(parents=True, exist_ok=True)

    splits = prepare_msd_cache(Path(args.msd_source), cache_dir)

    model_specs = [
        ("msd_fast_light_unet", lambda: FastLightUNet(NUM_CLASSES), 16, 32, 1, 2.0e-3, True),
        ("msd_segnet_lite", lambda: SegNetLite(NUM_CLASSES), 18, 24, 1, 1.5e-3, True),
        ("msd_mid_resaspp", lambda: MidResASPPNet(NUM_CLASSES), 20, 24, 1, 1.2e-3, True),
        ("msd_dinov3_vits", lambda: build_dinov3_msd(args.dinov3_root, "small", "dinov3_vits16_pretrain_lvd1689m-08c60483.pth", False), 14, 24, 1, 1.0e-3, False),
        ("msd_dinov3_vitl_halora", lambda: build_dinov3_msd(args.dinov3_root, "large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", True), 16, 12, 2, 1.1e-3, False),
    ]

    summary: Dict[str, Any] = {
        "dataset": "MSD_Task01_BrainTumour_484Patients",
        "resolution": [PAD_SIZE, PAD_SIZE],
        "split_slice_counts": {k: len(v) for k, v in splits.items()},
        "split_patient_blocks": {k: len({r["patient_id"] for r in v}) for k, v in splits.items()},
        "models": {},
    }

    trained_models: Dict[str, nn.Module] = {}
    for mname, builder, epochs, bs, gacc, lr, do_tta in model_specs:
        m = builder()
        n_params_m = sum(p.numel() for p in m.parameters()) / 1e6
        m = train_or_load_msd_model(m, mname, cache_dir, ckpt_dir, device, epochs=epochs, batch_size=bs, lr=lr, grad_accum=gacc)
        med_ms, mean_ms = benchmark_msd_gpu_ms(m, device)
        print(f"  [bench] {mname}: params={n_params_m:.2f}M, gpu_median={med_ms:.2f}ms", flush=True)

        sp_stats = {}
        for sp in ["val_fit", "val_cal", "test"]:
            st = extract_and_cache_msd_split(m, mname, sp, cache_dir, feat_dir, device, run_tta=do_tta)
            sp_stats[sp] = st
            print(
                f"    [{mname}:{sp}] WT_IoU={st['wt_iou_nonempty']:.3f} "
                f"pass(M/A/J)={st['pass_mask']:.3f}/{st['pass_area']:.3f}/{st['pass_joint']:.3f} "
                f"disagr={st['disagree_rate']:.3f}",
                flush=True,
            )

        summary["models"][mname] = {
            "params_M": n_params_m,
            "gpu_ms_median": med_ms,
            "gpu_ms_mean": mean_ms,
            "splits": sp_stats,
        }
        if mname in ("msd_fast_light_unet", "msd_dinov3_vitl_halora"):
            trained_models[mname] = m
        else:
            del m
            torch.cuda.empty_cache()

    if "msd_fast_light_unet" in trained_models and "msd_dinov3_vitl_halora" in trained_models:
        save_msd_qualitative_case(
            trained_models["msd_fast_light_unet"],
            trained_models["msd_dinov3_vitl_halora"],
            cache_dir,
            feat_dir,
            device,
        )

    summary["wall_sec"] = time.perf_counter() - t_all
    (work_dir / "msd_pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"COMPLETED MSD BRAINTUMOUR POOL & CACHE IN {summary['wall_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
