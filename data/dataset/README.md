# Representative Dual-Modal Dataset Subset

This directory contains a lossless `float32` compressed subset of the 16-element ($4 \times 4$) coherent beam combining (CBC) piston phase retrieval dataset described in *"Dual-modal deep learning for piston phase retrieval in coherent beam combining"*.

## Splits

| Split | Shards | Samples | $D/r_0 = 0.0$ | $0.5$ | $1.0$ | $1.5$ | $2.0$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train/` | 16 (`0000.npz`–`0015.npz`) | 4,096 | 342 | 684 | 1,026 | 1,024 | 1,020 |
| `val/` | 4 (`0000.npz`–`0003.npz`) | 1,024 | 86 | 172 | 254 | 254 | 258 |
| `test/` | 4 (`0000.npz`–`0003.npz`) | 1,024 | 86 | 172 | 258 | 256 | 252 |

## Shard Schema

Each `.npz` file contains 256 paired samples with the following arrays:

- `sample_id`: `(256,)` `int64` — unique global sample identifier
- `image`: `(256, 128, 128)` `float32` — power-normalized focal-plane intensity image ($128 \times 128$)
- `cmd`: `(256, 15)` `float32` — known relative emitter piston commands in $[-\pi, \pi)$ rad (element 0 is fixed as reference)
- `phase`: `(256, 15)` `float32` — ground-truth receive-equivalent relative piston phases in $[-\pi, \pi)$ rad
- `D_over_r0`: `(256,)` `float32` — turbulence strength $D/r_0 \in \{0.0, 0.5, 1.0, 1.5, 2.0\}$

File checksums and per-shard metadata are recorded in `manifest.json`.

> **Note on Full Corpus:** The full-scale training/validation/test corpus (262,144 / 16,384 / 32,768 samples; ~15.1 GB compressed) exceeds GitHub repository size limits and will be hosted externally (e.g., Hugging Face Datasets / Zenodo) using the exact same shard schema so `train.py` and `infer.py` work without code changes.
