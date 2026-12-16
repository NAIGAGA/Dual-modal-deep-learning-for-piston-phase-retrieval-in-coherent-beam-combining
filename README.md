# Dual-Modal Deep Learning for Piston Phase Retrieval in Coherent Beam Combining

**Authors:** Riga Nai, Xia Hou\*  
**Affiliations:**  
1. Wangzhijiang Innovation Center for Laser, Aerospace Laser Technology and System Department, Shanghai Institute of Optics and Fine Mechanics, Chinese Academy of Sciences, Shanghai 201800, China  
2. Center of Materials Science and Optoelectronics Engineering, University of Chinese Academy of Sciences, Beijing 100049, China  
\*Corresponding author: `hou_xia@siom.ac.cn`

---

## Overview

This repository provides the clean PyTorch implementations, training/inference pipelines, and a representative dataset subset for the three **dual-modal** piston phase retrieval models evaluated in our manuscript *"Dual-modal deep learning for piston phase retrieval in coherent beam combining"*:

| Model | Config | Coupling Mechanism | Parameters |
|---|---|---|---:|
| **BCA-ViT** (Proposed) | `configs/bca_vit.yaml` | ViT + PhaseMLP + Bidirectional Stacked Cross-Attention + Phase Decoder | 2,487,554 (~2.49M) |
| **DM-ViT** | `configs/dm_vit.yaml` | ViT + PhaseMLP + Late Concatenation MLP | 999,326 (~1.00M) |
| **DM-ResNet** | `configs/dm_resnet.yaml` | ResNet + PhaseMLP + Late Concatenation MLP | 7,167,646 (~7.17M) |

All three models take a single $128 \times 128$ focal-plane intensity image together with the 15-element known relative phase command $\Phi_{\mathrm{cmd}}$ (element 0 fixed as reference in the $4 \times 4$ array) and predict the 30-channel interleaved $[\sin\phi, \cos\phi]$ representation of the receive-equivalent relative piston phases $\Phi_{\mathrm{eq}}$.

## Repository Structure

```text
.
├── checkpoints/
│   ├── bca_vit.pt           # Pretrained BCA-ViT weights (9.54 MiB)
│   └── dm_vit.pt            # Pretrained DM-ViT weights (3.83 MiB)
├── configs/
│   ├── bca_vit.yaml         # BCA-ViT hyperparameters
│   ├── dm_vit.yaml          # DM-ViT hyperparameters
│   └── dm_resnet.yaml       # DM-ResNet hyperparameters
├── data/
│   └── dataset/             # Representative lossless float32 dataset subset
│       ├── train/           # 16 shards (4,096 samples)
│       ├── val/             # 4 shards (1,024 samples)
│       ├── test/            # 4 shards (1,024 samples)
│       ├── manifest.json
│       └── README.md
├── models/
│   ├── __init__.py          # Model registry & build_model()
│   ├── base.py              # PhaseRegressor base class
│   ├── layers.py            # Shared ResNet/ViT/Fusion/Cross-Attention layers
│   ├── bca_vit.py           # BCA-ViT architecture
│   ├── dm_vit.py            # DM-ViT architecture
│   └── dm_resnet.py         # DM-ResNet architecture
├── utils/
│   ├── dataset.py           # Sharded .npz PyTorch Dataset
│   ├── losses.py            # Twin-aware sin/cos MSE & standard sin/cos MSE
│   └── metrics.py           # Circular RMSE/MAE, twin-aware RMSE, twin-mode fraction
├── train.py                 # Training & validation/test evaluation entrypoint
├── infer.py                 # Checkpoint evaluation, prediction export & latency benchmark
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

A representative lossless `float32` subset is included under `data/dataset/` (`4,096` training / `1,024` validation / `1,024` test samples), preserving the mixture across all five turbulence levels $D/r_0 \in \{0.0, 0.5, 1.0, 1.5, 2.0\}$ with weights $\{1, 2, 3, 3, 3\}$. See [data/dataset/README.md](data/dataset/README.md) for the exact `.npz` schema.

Because the full-scale corpus (262,144 training / 16,384 validation / 32,768 test samples; ~15.1 GB compressed) exceeds GitHub's repository size limit, it will be hosted externally (Hugging Face Datasets / Zenodo) in the identical sharded `.npz` format and can be plugged directly into `--data-dir`.

## Pretrained Checkpoints

Pretrained weights trained on the full 262,144-sample corpus are provided under `checkpoints/` for immediate evaluation and inference. Below are their verified metrics on the included 1,024-sample `data/dataset/test` subset:

| Model | Checkpoint | Size | Mean Sample Circ. RMSE (rad) | Pooled Circ. RMSE (rad) | Twin-Aware RMSE (rad) | Twin-Mode Fraction | Phase Coherence | SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **BCA-ViT** | `checkpoints/bca_vit.pt` | 9.54 MiB | 0.2283 | 0.2666 | 0.2274 | 0.0059 | 0.9796 | `a9482eb6e78a384c7b225976fcc4bfed74ac5fb3479315fdfa0ef582eeac5eed` |
| **DM-ViT** | `checkpoints/dm_vit.pt` | 3.83 MiB | 0.2972 | 0.3506 | 0.2937 | 0.0176 | 0.9652 | `895ed271e537cec1cbce9f6585c51f38ad7ebaba31b892df9fc1396529a15f81` |

> **Note:** Pretrained weights for **DM-ResNet** are not currently included; you can train DM-ResNet from scratch using `configs/dm_resnet.yaml`.

## Usage

### Training

Train any of the three dual-modal models on `data/dataset`:

```bash
# Proposed BCA-ViT
python train.py --config configs/bca_vit.yaml --data-dir data/dataset --output-dir outputs/bca_vit

# Dual-modal ViT baseline (late concatenation)
python train.py --config configs/dm_vit.yaml --data-dir data/dataset --output-dir outputs/dm_vit

# Dual-modal ResNet baseline (late concatenation)
python train.py --config configs/dm_resnet.yaml --data-dir data/dataset --output-dir outputs/dm_resnet
```

Optional overrides include `--epochs`, `--batch-size`, `--lr`, `--amp {none,bf16,fp16}`, `--seed`, and `--device`. Checkpoints (`best.pt`), resolved configs (`config_resolved.yaml`), and metrics (`metrics.json`) are saved under `--output-dir`.

### Inference & Evaluation

Evaluate a pretrained or newly trained checkpoint on the `test` split (or any custom `.npz` file via `--input-npz`) and optionally export predictions and benchmark single-frame latency:

```bash
python infer.py \
  --checkpoint checkpoints/bca_vit.pt \
  --data-dir data/dataset \
  --split test \
  --save-preds outputs/bca_vit/test_preds.npz \
  --output-json outputs/bca_vit/test_metrics.json \
  --benchmark-latency
```

## Citation

If you find this work helpful, please cite our paper:

```bibtex
@article{Nai2026BCAViT,
  author  = {Riga Nai and Xia Hou},
  title   = {Dual-modal deep learning for piston phase retrieval in coherent beam combining},
  journal = {Applied Optics},
  year    = {2026},
  note    = {Under review}
}
```
