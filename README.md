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

Heavy vision foundation models and specialized 3D segmenters achieve strong accuracy but remain costly for exhaustive deployment, whereas lightweight networks fail unpredictably. **VoC-Seg** wraps arbitrary frozen fast, distilled, and heavy segmentation pools—without retraining backbone weights—in a four-step **Value-of-Computation (VoC)** cascade with finite-sample selective risk guarantees:

1. **Step 1 — Signed-Measure Error Geometry (Prop. 1)**: Multi-scale 2D/3D ($4^3/8^3/16^3$) and per-class vulnerable-road-user signed block-bias moments $M_{s,c}$ distinguish opposite-sign boundary cancellation from coherent area or volume bias.
2. **Step 2 — Fréchet-Coherent 4-State Controller**: Maps signed moments onto the 4-state outcome simplex $\Delta^3$ (`4-State MLP` with windowed tail calibration or nonparametric unweighted `4-State ExtraTrees`), enforcing **0.0% cross-task Fréchet contradictions by construction** alongside aligned Stage-2 terminal scoring.
3. **Step 3 — Unified Nonparametric Expected-Hinge Routing (Theorem 1)**: Derived via Lagrangian duality under selective abstention, prices post-escalation option surplus above the $\mathcal{D}_{\text{fit}}$-locked cutoff $\tau_{\text{route}}$ (with closed-form Gaussian integration as a special case), extending seamlessly to right-skewed continuous losses via WSR log-wealth scoring and causal online primal-dual + token-bucket burst control.
4. **Step 4 — Cluster-Valid Pooled-Risk LTT Betting (Propositions 2–3)**: Linearized cluster excess-risk betting ($W_b = E_b - \alpha N_b$) certifies finite-sample binary and continuous risk across independent 3D MRI patients, correlated 2D scan slices, city-disjoint drive blocks, and aerial orthophotos/spatial blocks.

<p align="center">
  <img src="assets/fig1_teaser.png" width="96%" alt="Motivation and VoC-Seg System Overview"/>
</p>

<p align="center">
  <img src="assets/fig2_architecture.png" width="96%" alt="VoC-Seg Cascade Architecture"/>
</p>

---

## Key Headline Results

| Benchmark | Protocol | Key Outcome |
| :--- | :--- | :--- |
| **Error Detection (26 2D + 4 Native 3D Models)** | Multi-scale 2D/3D & per-VRU Signed Moments vs. Unsigned-14 | **22/26 2D wins** (`+2.25 pp` mean), **15/16 native-3D wins** (`+1.3–4.7 pp` 3D vol.), **`+11.4–20.6 pp`** on VRU |
| **Fréchet Coherence (`mask` / `area` / `joint`)** | 4-State Simplex Head (`4-State MLP` / `4-State ET`) | **0.0% violations** by construction (vs. `24.0%–52.4%` independent heads) |
| **Cluster-Valid L2D & Spatial Scaling** | Native 3D MRI (`B=125`) & WHU 164-Block (strict $\delta=0.10$) | Outperforms `MS-2020`, `RS-L2D`, `Asym-L2D`, and shared-head routers across **6/6 native 3D** & **4/4 WHU** settings |
| **Distilled & BF16 Single-Model Complementarity** | Cityscapes Full-HD strict safety $T_{\text{mask}}^*$ (RTX 3090 BF16) | Lifts `R50-KD` / `ViT-S-KD` certified yield by **`+7.4–16.6 pp`** at **`2.12×–4.99×`** BF16 speedup |
| **Live Uncached $bs=1$ GPU Streaming** | RTX 2080 Ti (compiled), L40S (Inria), RTX 3090 (512/HD/3D MRI) | **`2.30×–4.59×`** mean speedup (`12.7×–32.3×` median on native 3D MRI; **`1.80×–2.29×`** burst reduction via Online-PD+TB) |
| **Continuous Bounded-Loss Control** | $\mathbb{E}[\ell_\pi \mid d_\pi=1] \le \alpha_{\text{cont}}$ (Aerial, 3D MRI, Full-HD) | Distributional WSR routing lifts skewed continuous-loss yield by **`+7.6–49.1 pp`** with valid risk control |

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

Run the end-to-end 4-step cascade demo (signed-measure moments → `4-State MLP` & `4-State ExtraTrees` → expected-hinge routing & multi-action dual bisection → binary & continuous-loss Block-Betting LTT + metadata safeguard):

```bash
python examples/quickstart_voc_cascade.py
```

Run the full unit test suite (Fréchet coherence, ground-truth isolation, VOI decomposition, LTT validity, and public `voc_seg` API):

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

# 3. Estimate fit-set routing cutoff strictly on D_fit OOF clusters
tau_route, self_cert = fit_locked_fp_ltt_threshold(
    p0_oof, y0_fit, p1_oof, y1_fit, mu1_oof, sig1_oof, cluster_ids_fit,
    b_cal=125, q_esc=0.30, alpha=0.10, delta=0.05,
)

# 4. Certify terminal threshold via Proposition 3 pooled-risk Block-Betting LTT
cert = block_betting_ltt(scores_cal, labels_cal, cluster_ids_cal, alpha=0.10, delta=0.05)
```

---

## Repository Structure

```text
VoC-Seg/
├── assets/                   # High-resolution paper overview & architecture diagrams
├── configs/                  # Frozen protocol specs & resource templates
├── examples/
│   └── quickstart_voc_cascade.py   # Runnable end-to-end 4-step VoC-Seg demo
├── src/
│   ├── voc_seg/              # Public API: moments, 4-state heads, expected-hinge routing, LTT betting
│   └── rs_risk_agent/        # Core library & domain adapters
├── benchmarks/               # Curated multi-domain reproduction & GPU streaming scripts
├── tests/                    # Automated unit tests for core properties and risk-control routines
├── CITATION.cff              # Machine-readable citation metadata
├── .zenodo.json              # Zenodo DOI archival metadata
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Datasets & Checkpoints

All experiments evaluate standard public benchmarks (configure dataset paths via environment variables `VOC_SEG_DATA_ROOT` / `VOC_SEG_WORK_DIR` or `configs/resources.example.yaml`):
- **Autonomous Driving**: [Cityscapes](https://www.cityscapes-dataset.com/) ($256 \times 512$, $512 \times 1024$, and native Full-HD $1024 \times 2048$)
- **Volumetric Medical MRI**: [Medical Segmentation Decathlon — Task01 BrainTumour](http://medicaldecathlon.com/) (2D slices and native 4-modality 3D volumes)
- **Earth Observation**: [Inria Aerial Image Labeling](https://project.inria.fr/aerialimagelabeling/), [WHU Building](http://gpcv.whu.edu.cn/data/building_dataset.html), [Massachusetts Buildings](https://www.cs.toronto.edu/~vmnih/data/), and [IEEE GRSS DFC2020](https://ieee-dataport.org/competitions/2020-ieee-grss-data-fusion-contest)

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
