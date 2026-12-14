# VoC-Seg: The Value of Computation for Risk-Controlled Image Segmentation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)

Official reference implementation for the manuscript:

> **The Value of Computation for Risk-Controlled Image Segmentation**  
> Yongtao Deng, Dajiang Lei, Liping Zhang\*, Jiaxin Li (*Member, IEEE*), and Weisheng Li (*Member, IEEE*)  
> *School of Computer Science and Technology & Chongqing Key Laboratory of Image Cognition, Chongqing University of Posts and Telecommunications*  
> (*Submitted to IEEE Transactions on Pattern Analysis and Machine Intelligence*)

---

## Overview

Vision foundation models (VFMs) such as 311M-parameter DINOv3 ViT-L/16 backbones deliver strong dense segmentation accuracy, yet their inference latency precludes exhaustive deployment while compact networks fail silently under shift. **VoC-Seg** wraps any frozen pool of fast segmenters, verification routines (e.g., TTA), and foundation backbones in a four-step **Value-of-Computation (VoC)** cascade with finite-sample selective risk guarantees:

1. **Signed-Measure Error Geometry (Prop. 1, Eq. (7))**: Multi-scale signed block-bias moments $M_{s,c}$ ($s \in \{4, 16, 64\}$) distinguish balanced FP/FN boundary cancellation from coherent single-sign measure bias across binary (`47d`) and multi-class (`36d`) scenes.
2. **Fréchet-Coherent 4-State Controller**: Maps signed-measure moments onto the 4-state outcome simplex $\Delta^3$ (via lean neural `S4-MLP` with windowed H-Calibration or nonparametric unweighted `4-State ExtraTrees`), guaranteeing **0.0% cross-task Fréchet violations by construction**.
3. **Convex-Dual Expected-Hinge Routing (`CD-CAV` & `FP-LTT`, Theorem 1)**: Replaces linear accuracy gain with closed-form Gaussian call-option expected-hinge routing under selective abstention threshold $\tau_{\mathrm{r}}$ (estimated strictly on $\mathcal{D}_{\text{fit}}$ via zero-parameter Self-Consistent Fixed-Point LTT or $\tau_0 = (1-\alpha)^2$, with dual bisection for $|\mathcal{A}| > 2$).
4. **Cluster-Valid Pooled-Risk LTT Betting (Props. 4–5)**: Linearized cluster excess-risk betting ($W_b = E_b - \alpha N_b$) with a locked order-invariant 2-point WSR mixture certifies strict independent-unit risk (3D MRI patients, disjoint aerial orthophotos), fixed-block empirical audits (driving/aerial), and continuous bounded losses $\mathbb{E}[\ell_\pi \mid \mathrm{Acc}] \le \alpha_{\text{cont}}$.

<p align="center">
  <img src="assets/fig1_teaser.png" width="96%" alt="Motivation and VoC-Seg System Overview"/>
</p>

<p align="center">
  <img src="assets/fig2_architecture.png" width="96%" alt="VoC-Seg Cascade Architecture"/>
</p>

---

## Key Headline Results

| Benchmark / Audit | Protocol | Key Outcome |
| :--- | :--- | :--- |
| **Error Detection (26 Frozen Models, 5 Benchmarks)** | Multi-scale Signed-Measure Moments vs. Legacy-14 | **22/26 wins** (`+2.25 pp` mean, `+2.35 pp` median `T-area` AUROC) |
| **Fréchet Coherence (`T-mask` / `T-area` / `joint`)** | 4-State Simplex Head (`S4-MLP` / `4-State ET`) | **0.0% violations** by construction (vs. `24%–72%` independent heads) |
| **Strict Patient-Disjoint 3D MRI Certification** | MSD BrainTumour ($B_{\text{cal}}=125$, $\alpha=.10, \delta=.05$) | `CD-CAV` leads every deferral baseline (`+2.8 pp` mean over best); **2.10× faster** than exhaustive VFM at higher certified yield |
| **High-Resolution Cityscapes ($512 \times 1024$)** | `SegNetLite -> DINOv3-L-HALoRA` ($19$-class val) | **2.87×** Full-36d speedup (`+39.5 pp` above chord); strict 4-city $(\alpha,\delta)=(.10,.10)$ certified $S = 0.666\,(R = 0.032)$ |
| **Live Uncached $bs=1$ GPU Streaming** | Eager L40S / RTX 3090 & `torch.compile` RTX 2080 Ti | **1.87×–3.39×** eager (`70%–89%` VFM yield); up to **3.55×** lossless Full-36d compiled (**3.49×** native $1024 \times 2048$ HD) |
| **Continuous Bounded-Loss Control** | $\mathbb{E}[\ell_\pi \mid \mathrm{Acc}] \le \alpha_{\text{cont}}$ (MSD & Inria) | Exact conditional loss control (`0/250` MSD violations; `+4.5–8.6 pp` yield gain over baselines) |

---

## Installation

```bash
git clone https://github.com/Yongt-D/VoC-Seg.git
cd VoC-Seg
pip install -e ".[dev]"
```

> Optional geospatial I/O support (`rasterio` for GeoTIFF / projected CRS validation): `pip install -e ".[geo,dev]"`.

---

## Quickstart (Zero External Data Required)

Run the end-to-end 4-step cascade demo (signed-measure moments → `S4-MLP` & `4-State ExtraTrees` → `FP-LTT` & multi-action `CD-CAV` bisection → binary & continuous-loss Block-Betting LTT + $\perp_{\mathrm{meta}}$ metadata safeguard):

```bash
python examples/quickstart_voc_cascade.py
```

Run the full unit test suite (Fréchet coherence, ground-truth isolation, VOI decomposition, LTT validity, PPI-Selective-LTT, PH-CS-Cascade, and public `voc_seg` API):

```bash
pytest -q
```

### Minimal Python API Example

```python
import numpy as np
from voc_seg import (
    extract_multiclass_moments,
    FourStateExtraTrees,
    cd_cav_expected_hinge,
    fit_locked_fp_ltt_threshold,
    block_betting_ltt,
    VocCascadePipeline,
)

# 1. Extract signed-measure moments from frozen m_0 probabilities (C, H, W)
moments = extract_multiclass_moments(probs_m0, scales=(4, 16, 64))

# 2. Fit unweighted Fréchet-coherent 4-state controller strictly on D_fit
ctrl = FourStateExtraTrees(n_estimators=300, class_weight=None)
ctrl.fit(X_fit, y_mask_fit, y_area_fit, p_action_oof=p1_oof_fit)

# 3. Lock FP-LTT routing threshold strictly on D_fit OOF clusters
tau_fp, self_cert = fit_locked_fp_ltt_threshold(
    p0_oof, y0_fit, p1_oof, y1_fit, mu1_oof, sig1_oof, cluster_ids_fit,
    b_cal=125, q_esc=0.30, alpha=0.10, delta=0.05,
)

# 4. Certify terminal threshold via Proposition 5 pooled-risk Block-Betting LTT
cert = block_betting_ltt(scores_cal, labels_cal, cluster_ids_cal, alpha=0.10, delta=0.05)
```

---

## Repository Structure

```text
VoC-Seg/
├── assets/                   # High-resolution paper overview & architecture diagrams
├── configs/                  # Frozen protocol specs (v1/v2) & resource templates
├── examples/
│   └── quickstart_voc_cascade.py   # Runnable end-to-end 4-step VoC-Seg demo
├── src/
│   ├── voc_seg/              # Public TPAMI API: moments, S4-MLP/ET, CD-CAV/FP-LTT, LTT betting
│   └── rs_risk_agent/        # Full internal library (including C 2D cubical PH, PPI-LTT, PH-CS, adapters)
├── benchmarks/               # Curated multi-domain reproduction & GPU streaming audit scripts
│   ├── prepare_cityscapes.py
│   ├── prepare_msd_braintumour.py
│   ├── cross_domain_benchmark.py
│   ├── compiled_stage1_microbench_and_hd.py
│   ├── live_e2e_gpu_streams.py
│   ├── train_cityscapes_512x1024.py
│   ├── certify_cityscapes_512x1024.py
│   ├── audit_strong_cnn_tree_scale_and_cont_loss.py
│   ├── audit_inria_continuous_loss.py
│   ├── prop5_block_betting_sensitivity.py
│   ├── s4mlp_vs_spatial_ablation.py
│   ├── cross_resolution_shift_guardrail.py
│   └── dfc2020_multiclass_benchmark.py
├── tests/                    # Automated verification & mathematical rigor tests
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Datasets & Checkpoints

All experiments evaluate standard public benchmarks (configure dataset paths via environment variables `VOC_SEG_DATA_ROOT` / `VOC_SEG_WORK_DIR` or `configs/resources.example.yaml`):
- **Autonomous Driving**: [Cityscapes](https://www.cityscapes-dataset.com/) ($256 \times 512$, $512 \times 1024$, and native $1024 \times 2048$ HD)
- **Volumetric Medical MRI**: [Medical Segmentation Decathlon — Task01 BrainTumour](http://medicaldecathlon.com/)
- **Earth Observation**: [Inria Aerial Image Labeling](https://project.inria.fr/aerialimagelabeling/), [WHU Building](http://gpcv.whu.edu.cn/data/building_dataset.html), [Massachusetts Buildings](https://www.cs.toronto.edu/~vmnih/data/), and [IEEE GRSS DFC2020](https://ieee-dataport.org/competitions/2020-ieee-grss-data-fusion-contest)

Pretrained controller checkpoints and exact split manifests will be published alongside the final camera-ready release.

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@article{deng2026vocseg,
  title   = {The Value of Computation for Risk-Controlled Image Segmentation},
  author  = {Deng, Yongtao and Lei, Dajiang and Zhang, Liping and Li, Jiaxin and Li, Weisheng},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (Submitted)},
  year    = {2026},
  url     = {https://github.com/Yongt-D/VoC-Seg}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
