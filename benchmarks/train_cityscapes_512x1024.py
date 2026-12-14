"""Round-6 GPU Audit: High-Resolution Cityscapes 512x1024 Pair Certification.

Trains (warm-started from 256x512 checkpoints on the exact same 12 seg_train cities, 1,956 scenes)
and caches two tiers natively at 512x1024 (4x pixels of 256x512):
  - Fast tier : SegNetLite (1.76M params)
  - Strong VFM: DINOv3-ViT-L/16-HALoRA + HighResSkipWrapper (309.5M params)

Strictly preserves the city-disjoint 4-way split (12 train / 2 fit / 4 cal / 3 test = 1956/507/512/500),
extracts online Legacy-14 and 36d Signed-Measure Moments (incl. Safety & Drivable super-groups),
records exact RTX 3090 single-scene latencies, and caches all continuous + binary GT metrics
into ${VOC_SEG_DATA_ROOT:-./data}/runs/cityscapes_512x1024/ for zero-leakage LTT certification.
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

sys.path.insert(0, "${VOC_SEG_DATA_ROOT:-./data}/scripts")
import prepare_and_cache_cityscapes as cs

IMG_H, IMG_W = 512, 1024
NUM_CLASSES = 19


def _fix_path(p: str, cs_root: str) -> str:
    if os.path.isfile(p):
        return p
    for old_prefix in ("~/BEDINO/cityscapes", "/data/datasets/cityscapes"):
        if p.startswith(old_prefix):
            cand = cs_root.rstrip("/") + p[len(old_prefix):]
            if os.path.isfile(cand):
                return cand
    return p


class Cityscapes512Dataset(Dataset):
    def __init__(self, recs: List[Dict[str, Any]], cs_root: str, augment: bool = False) -> None:
        self.recs = recs
        self.cs_root = cs_root
        self.augment = augment

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        ip = _fix_path(r["img_path"], self.cs_root)
        lp = _fix_path(r["lbl_path"], self.cs_root)
        im = Image.open(ip).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
        lb = Image.open(lp).resize((IMG_W, IMG_H), Image.NEAREST)
        rgb = np.asarray(im, dtype=np.float32) / 255.0
        y = np.asarray(lb, dtype=np.int64)
        if self.augment:
            if np.random.rand() < 0.5:
                rgb = np.flip(rgb, axis=1).copy()
                y = np.flip(y, axis=1).copy()
            if np.random.rand() < 0.4:
                gain = float(np.random.uniform(0.85, 1.15))
                bias = float(np.random.uniform(-0.05, 0.05))
                rgb = np.clip(rgb * gain + bias, 0.0, 1.0)
        x = ((rgb.transpose(2, 0, 1) - cs.IMAGENET_MEAN) / cs.IMAGENET_STD).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def extract_moments36_fast(probs: np.ndarray, rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact same 14d legacy + 36d multi-class signed-measure moments as prepare_and_cache_cityscapes.py,
    without slow CPU cubical PH (not used in default moments-only pipeline)."""
    t_s = time.perf_counter()
    c_num, h, w = probs.shape
    n_px = float(h * w)
    pred = np.argmax(probs, axis=0)

    part = np.partition(probs, -2, axis=0)
    top1 = part[-1]
    top2 = part[-2]
    margin = top1 - top2
    pc = np.clip(probs, 1e-6, 1.0)
    ent = -np.sum(pc * np.log2(pc), axis=0) / math.log2(c_num)

    sdc_active = []
    abs_bias_all, tot_err_all = [], []
    blk4_all, blk16_all, blk64_all = [], [], []
    exp_iou_all, cancel_all = [], []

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
        if cov_c >= 0.005:
            sdc_active.append(sdc_c)
            inter_e = float(np.sum(p_c * y_c))
            union_e = float(np.sum(y_c) + np.sum(p_c * (1.0 - y_c)))
            exp_iou_all.append(inter_e / max(union_e, 1.0))

    macro_sdc = float(np.mean(sdc_active)) if sdc_active else 0.5
    min_sdc = float(np.min(sdc_active)) if sdc_active else 0.5

    p_saf = np.sum(probs[cs.SAFETY_CLASSES], axis=0)
    y_saf = np.isin(pred, cs.SAFETY_CLASSES).astype(np.float32)
    r_saf = y_saf - p_saf
    b16_saf = float(np.sqrt(np.sum(r_saf.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) / n_px)
    sdc_saf = float(2.0 * np.sum(p_saf * y_saf) / max(float(np.sum(p_saf) + np.sum(y_saf)), 1.0)) if (np.sum(y_saf) > 20) else 1.0

    p_drv = np.sum(probs[cs.DRIVABLE_CLASSES], axis=0)
    y_drv = np.isin(pred, cs.DRIVABLE_CLASSES).astype(np.float32)
    r_drv = y_drv - p_drv
    b16_drv = float(np.sqrt(np.sum(r_drv.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3)) ** 2)) / n_px)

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

    legacy14 = np.array([
        float(np.mean(top1)), float(np.std(top1)), float(np.percentile(top1, 10)),
        float(np.mean(margin)), float(np.std(margin)), float(np.percentile(margin, 10)),
        float(1.0 - np.mean(ent)), float(np.std(ent)), float(np.percentile(ent, 90)),
        macro_sdc, min_sdc, float(len(sdc_active) / c_num), bnd_frac, sdc_saf,
    ], dtype=np.float32)

    moments = np.concatenate([
        legacy14,
        np.array([
            float(np.max(abs_bias_all)), float(np.mean(abs_bias_all)),
            float(np.max(tot_err_all)), float(np.mean(tot_err_all)),
            float(np.max(blk4_all)), float(np.mean(blk4_all)),
            float(np.max(blk16_all)), float(np.mean(blk16_all)),
            float(np.max(blk64_all)), float(np.mean(blk64_all)),
            float(np.mean(exp_iou_all)) if exp_iou_all else 0.5,
            float(np.min(exp_iou_all)) if exp_iou_all else 0.5,
            float(np.max(cancel_all)), float(np.mean(cancel_all)),
            abs(float(np.mean(r_saf))), float(np.mean(np.abs(r_saf))),
            b16_saf, float(np.mean(y_saf)),
            abs(float(np.mean(r_drv))), b16_drv,
            bnd_ent - int_ent, float(np.mean(gmag)),
        ], dtype=np.float32),
    ])
    return legacy14, moments, (time.perf_counter() - t_s) * 1000.0


def eval_gt_extended(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Extends eval_cityscapes_gt_single with fine-grained pedestrian/rider IoU diagnostics."""
    d = cs.eval_cityscapes_gt_single(pred, gt)
    valid = gt != 255
    p_v, g_v = pred[valid], gt[valid]
    # Small safety objects: person (11), rider (12), motorcycle (17), bicycle (18)
    gm_vru = np.isin(g_v, [11, 12, 17, 18])
    pm_vru = np.isin(p_v, [11, 12, 17, 18])
    if int(np.sum(gm_vru)) >= 100:
        d["vru_iou"] = float(np.sum(pm_vru & gm_vru) / max(int(np.sum(pm_vru | gm_vru)), 1))
        d["vru_present"] = 1.0
    else:
        d["vru_iou"] = 1.0
        d["vru_present"] = 0.0
    return d


def finetune_512(
    model: nn.Module,
    name: str,
    init_ckpt: Path,
    out_ckpt: Path,
    train_recs: List[Dict[str, Any]],
    cs_root: str,
    device: torch.device,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
) -> nn.Module:
    if out_ckpt.is_file():
        print(f"[load] {name} already fine-tuned -> {out_ckpt}", flush=True)
        model.load_state_dict(torch.load(out_ckpt, map_location="cpu", weights_only=False), strict=True)
        return model.to(device).eval()

    print(f"[warm-start] Loading 256x512 weights from {init_ckpt}", flush=True)
    model.load_state_dict(torch.load(init_ckpt, map_location="cpu", weights_only=False), strict=True)
    model = model.to(device)

    ds = Cityscapes512Dataset(train_recs, cs_root, augment=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    t0 = time.perf_counter()

    print(f"[train-512] {name}: epochs={epochs}, bs={batch_size}x{grad_accum}, lr={lr}, n_train={len(ds)}", flush=True)
    for ep in range(epochs):
        model.train()
        tot_loss, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step_idx, (bx, by) in enumerate(dl):
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = cs._forward_logits(model, bx)
                ce = F.cross_entropy(logits, by, ignore_index=255)
                dc = cs.multiclass_soft_dice_loss(logits, by, ignore_index=255)
                loss = (0.65 * ce + 0.35 * dc) / grad_accum
            scaler.scale(loss).backward()
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(dl):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tot_loss += float(loss.item()) * grad_accum
            nb += 1
        sched.step()
        mem_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        print(f"  [{name}] ep {ep+1:2d}/{epochs} loss={tot_loss/max(nb,1):.4f} peak_mem={mem_gb:.2f}GiB wall={time.perf_counter()-t0:.1f}s", flush=True)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)
    torch.cuda.empty_cache()
    return model.eval()


def bench_512_ms(model: nn.Module, device: torch.device, n_warmup: int = 15, n_rep: int = 50) -> Tuple[float, float]:
    x = torch.randn(1, 3, IMG_H, IMG_W, device=device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        for _ in range(n_warmup):
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = cs._forward_logits(model, x)
        torch.cuda.synchronize(device)
        ts = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = cs._forward_logits(model, x)
            torch.cuda.synchronize(device)
            ts.append((time.perf_counter() - t0) * 1000.0)
    a = np.array(ts, dtype=np.float64)
    return float(np.median(a)), float(np.mean(a))


def cache_split_512(
    model: nn.Module,
    name: str,
    split_name: str,
    recs: List[Dict[str, Any]],
    cs_root: str,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    out_npz = out_dir / f"feats_{split_name}_{name}.npz"
    if out_npz.is_file():
        d = np.load(out_npz)
        return {
            "n": int(len(d["Y_mask"])),
            "macro_iou": float(np.mean(d["macro_iou"])),
            "safety_iou": float(np.mean(d["safety_iou"])),
            "vru_iou": float(np.mean(d["vru_iou"][d["vru_present"] > 0.5])) if np.any(d["vru_present"] > 0.5) else 1.0,
            "pass_mask": float(np.mean(d["Y_mask"])),
            "pass_area": float(np.mean(d["Y_area"])),
            "pass_joint": float(np.mean(d["Y_joint"])),
        }

    n = len(recs)
    leg_arr = np.zeros((n, 14), dtype=np.float32)
    mom_arr = np.zeros((n, 36), dtype=np.float32)
    mom_ms_arr = np.zeros(n, dtype=np.float32)
    gt_keys = [
        "macro_iou", "safety_iou", "safety_present", "vru_iou", "vru_present",
        "mean_cov_err", "max_cov_err", "drivable_cov_err", "Y_mask", "Y_area", "Y_joint",
    ]
    gt_vecs: Dict[str, List[float]] = {k: [] for k in gt_keys}

    # Dataset mIoU accumulators (pixel-level confusion across split)
    inter_tot = np.zeros(NUM_CLASSES, dtype=np.int64)
    union_tot = np.zeros(NUM_CLASSES, dtype=np.int64)

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model.eval()
    t0 = time.perf_counter()

    for i, r in enumerate(recs):
        ip = _fix_path(r["img_path"], cs_root)
        lp = _fix_path(r["lbl_path"], cs_root)
        rgb_u8 = np.asarray(Image.open(ip).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.uint8)
        gt = np.asarray(Image.open(lp).resize((IMG_W, IMG_H), Image.NEAREST), dtype=np.uint8)
        x_np = ((rgb_u8.astype(np.float32).transpose(2, 0, 1) / 255.0 - cs.IMAGENET_MEAN) / cs.IMAGENET_STD).astype(np.float32)
        xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = cs._forward_logits(model, xt)
            p0 = F.softmax(logits.float(), dim=1)[0].cpu().numpy().astype(np.float32)
        pred = np.argmax(p0, axis=0)

        l14, m36, mms = extract_moments36_fast(p0, rgb_u8)
        leg_arr[i] = l14
        mom_arr[i] = m36
        mom_ms_arr[i] = mms

        gm = eval_gt_extended(pred, gt)
        for gk in gt_keys:
            gt_vecs[gk].append(gm[gk])

        valid = gt != 255
        pv, gv = pred[valid], gt[valid]
        for c in range(NUM_CLASSES):
            pm_c = pv == c
            gm_c = gv == c
            inter_tot[c] += int(np.sum(pm_c & gm_c))
            union_tot[c] += int(np.sum(pm_c | gm_c))

        if (i + 1) % 200 == 0 or (i + 1) == n:
            print(f"  [cache-512 {name}:{split_name}] {i+1}/{n} ({time.perf_counter()-t0:.1f}s)", flush=True)

    save_d: Dict[str, Any] = {
        "legacy14": leg_arr,
        "moments36": mom_arr,
        "mom_ms": mom_ms_arr,
        "class_inter": inter_tot,
        "class_union": union_tot,
    }
    for gk, gv in gt_vecs.items():
        save_d[gk] = np.array(gv, dtype=np.int32 if gk.startswith("Y_") else np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **save_d)

    c_iou = inter_tot / np.maximum(union_tot, 1)
    return {
        "n": n,
        "dataset_mIoU_19": float(np.mean(c_iou)),
        "person_iou": float(c_iou[11]),
        "rider_iou": float(c_iou[12]),
        "macro_iou": float(np.mean(save_d["macro_iou"])),
        "safety_iou": float(np.mean(save_d["safety_iou"])),
        "vru_iou": float(np.mean(save_d["vru_iou"][save_d["vru_present"] > 0.5])),
        "pass_mask": float(np.mean(save_d["Y_mask"])),
        "pass_area": float(np.mean(save_d["Y_area"])),
        "pass_joint": float(np.mean(save_d["Y_joint"])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cs-root", default="/data/datasets/cityscapes")
    ap.add_argument("--dinov3-root", default="~/BEDINO")
    ap.add_argument("--meta-json", default="${VOC_SEG_DATA_ROOT:-./data}/runs/cityscapes_general/mmap_256x512/splits_meta.json")
    ap.add_argument("--init-ckpt-dir", default="${VOC_SEG_DATA_ROOT:-./data}/runs/cityscapes_general/checkpoints")
    ap.add_argument("--work-dir", default="${VOC_SEG_DATA_ROOT:-./data}/runs/cityscapes_512x1024")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mem-fraction", type=float, default=0.35)
    ap.add_argument("--segnet-epochs", type=int, default=10)
    ap.add_argument("--vfm-epochs", type=int, default=4)
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(args.device)
    if device.type == "cuda" and 0.0 < args.mem_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction, device)

    splits = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    work_dir = Path(args.work_dir)
    ckpt_dir = work_dir / "checkpoints"
    feat_dir = work_dir / "feature_cache"
    init_dir = Path(args.init_ckpt_dir)

    specs = [
        ("cs512_segnet_lite", lambda: cs.SegNetLite(NUM_CLASSES), init_dir / "cs_segnet_lite.pt", args.segnet_epochs, 4, 2, 8e-4),
        ("cs512_dinov3_vitl_halora", lambda: cs.build_dinov3_seg(args.dinov3_root, "large", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", True), init_dir / "cs_dinov3_vitl_halora.pt", args.vfm_epochs, 1, 8, 3e-4),
    ]

    summary: Dict[str, Any] = {"dataset": "Cityscapes_512x1024", "resolution": [IMG_H, IMG_W], "models": {}}
    for mname, builder, init_p, ep, bs, gacc, lr in specs:
        m = builder()
        n_params_m = sum(p.numel() for p in m.parameters()) / 1e6
        m = finetune_512(m, mname, init_p, ckpt_dir / f"{mname}.pt", splits["seg_train"], args.cs_root, device, ep, bs, gacc, lr)
        med_ms, mean_ms = bench_512_ms(m, device)
        print(f"[bench-512] {mname}: params={n_params_m:.2f}M, gpu_med={med_ms:.2f}ms, gpu_mean={mean_ms:.2f}ms", flush=True)
        sp_stats = {}
        for sp in ("val_fit", "val_cal", "test"):
            st = cache_split_512(m, mname, sp, splits[sp], args.cs_root, feat_dir, device)
            sp_stats[sp] = st
            print(f"  [{mname}:{sp}] mIoU19={st.get('dataset_mIoU_19',0):.3f} macro={st['macro_iou']:.3f} saf={st['safety_iou']:.3f} vru={st['vru_iou']:.3f} pass(M/A/J)={st['pass_mask']:.3f}/{st['pass_area']:.3f}/{st['pass_joint']:.3f}", flush=True)
        summary["models"][mname] = {"params_M": n_params_m, "gpu_ms_median": med_ms, "gpu_ms_mean": mean_ms, "splits": sp_stats}
        del m
        torch.cuda.empty_cache()

    summary["wall_sec"] = time.perf_counter() - t_all
    (work_dir / "cs512_pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"COMPLETED CITYSCAPES 512x1024 PAIR CACHE IN {summary['wall_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
