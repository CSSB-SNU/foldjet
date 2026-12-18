# FoldJet Design Models — Unified Benchmark Status

> Updated: 2026-12-17 | FoldJet `design`: native unified generation + zero upstream (`rfproteina`/`hydra`/`lightning`/`pxdesign`/`protenix`/`boltzgen`/`boltz`/`esm`) | Engine: `50948aa2f` (`origin/design`) | Zero `biotite` / `atomworks` / `gemmi` | 100% Engine Kernels Connected

## Unified Benchmark Table (Speedup vs Upstream @ `L = 256 / 384 / 512`)

| Model | Mode | GPU | L = 256 | L = 384 | L = 512 | Steady Util | Whole Util | Note |
|---|---|---|---:|---:|---:|---:|---:|---|
| **PXDesign** | Infer | H100 | **1.8x** | **9.45x** | **10.99x** | **99.6%** | 93.2% | N=48: 172.3→18.2 s (384), 233.1→21.2 s (512) |
| **PXDesign** | Train | H100 | no upstream | no upstream | no upstream | **100.0%** | **93.9%** | PXDesign-d Stage 2 PDB (26 s flat 100%, 0.278 s/step) |
| **RFD4-Proteina** | Infer | H100 | **1.85x** | **2.80x** | **1.80x** | **99.9%** | **91.1%** | Native FoldJet (`128`-bucket, 1 trunk graph, 0 upstream): N=16 150.2→53.6 s (384, 99.6%), 152.0→84.7 s (512, 99.9%) |
| **RFD4-Proteina** | Train (Flow) | H100 | **4.00x** | **4.08x** | **4.20x** | **99.5%** | **90.0%** | steady step: 52.5 / 79.2 / 70.5 ms (36s flat 100%, 0% zero) |
| **RFD4-Proteina** | Train (AE) | H100 | **4.55x** | **4.89x** | **4.31x** | **93.2%** | **91.7%** | steady step: 28.8 / 31.4 / 37.0 ms (nw=12: 96.2% excl. 1 capture) |
| **BoltzGen** | Infer | H100 | **1.4x** | **2.01x** | **>1.34x*** | **98.4%** | 80.8% | Native FoldJet (`batch_size=64`, 0 upstream): N=64 (200 steps) in 19.0 s (98–99% flat); legacy 5-step N=8: 115.4→57.3 s (384) |
| **BoltzGen** | Train | H100 | **2.34x** | **3.28x** | **up OOM (fj ok)** | **95.5%** | **87.3%** | steady ms/mb: 192.5 / 225.1 / 362.3 ms (cap=16, norm-skip, 0 evictions; L512 gpu/wall 99.1%) |
| **BoltzDesign1** | Infer | H100 | **2.3x** | OOM (80G) | OOM (80G) | **100.0%** | 91.9% | Native FoldJet (`0` boltz pkg, `CapturedStep`): 56 s flat 100% (L=192: 2.34x bf16, L=256 up OOM) |
| **ef2inv** | Infer | H100 | **1.19x** | **2.59x** | **2.86x** | **97.1%** | 90.9% | trunk vs cueq; wall: 128.6 / 121.5 / 182.9 s |
| **BindCraft** | Infer | H100 | **4.83x** | **5.65x** | **12.92x** | **100.0%** | 90.5% | vs JAX: 229.6→47.6 s (256), 373.5→66.2 s (384), 1294.3→100.2 s (512); 55 s flat 100% |
| **ProteinMPNN** | Sample | A5000 | **10.68x** | **15.18x** | **15.34x** | **99.8%** | **99.8%** | N=256×256: 40.1 / 61.3 / 82.3 s; L=2048: **36.6x** (479.5 s) |
| **ProteinMPNN** | Score | A5000 | **22.1x** | **14.9x** | **12.4x** | — | — | 10k tok: 19.5 / 19.6 / 20.1 ms (5090: 13.2–19.7x) |
| **ProteinMPNN** | Train | A5000 | **3.69x** | **3.73x** | **3.77x** | **100.0%** | — | steady step (10k tok): 70.9 / 71.2 / 73.5 ms |
| **LigandMPNN** | Sample | A5000 | **5.33x** | **5.32x** | **9.18x** | **99.5%** | **99.5%** | N=256×256: 37.0 / 56.6 / 75.8 s; L=2048: **22.8x** (470.0 s) |
| **LigandMPNN** | Score | A5000 | **13.7x** | **13.4x** | **13.1x** | — | — | 3k tok: 16.4 / 16.3 / 16.3 ms (5090: 12.6–13.3x) |
| **LigandMPNN** | Train | A5000 | **2.75x** | **2.76x** | **2.76x** | **100.0%** | — | steady step (3k tok): 71.1 / 71.4 / 71.8 ms |

> **Benchmark Measurement Rules**
> - **Speedup Columns (`L = 256 / 384 / 512`)**: Strictly **speedup vs official upstream (`Nx`)** only (raw ms/s go in `Note`).
> - **Training Speedup & GPU Util Rule (All Models)**: ALWAYS exclude Python startup, model/ckpt loading, and epoch-end checkpoint saving.
>   - **Speedup**: steady-state per-step time (`ms/step` or `ms/microbatch`) after warmup/capture.
>   - **Train `Whole Util`**: full training loop (`step 0 ~ last_step`, including initial warmup/graph capture, excluding startup & ckpt save).
>   - **Train `Steady Util`**: post-warmup/capture steady-state training steps.
>   - **Infer `Whole Util`**: full E2E CLI execution (startup through output write).
> - **MPNN**: Measured natively on **NVIDIA RTX A5000** (`cssb` `gpu02`, multi-backbone `N=256 × seq=256` = 65,536 seqs/run) — steady GPU util **99.5–100.0%**.
> - `*` BoltzGen Infer `L=512` upstream crashes at 38% of Step 4 (`design_folding`) after `95.3 s` due to upstream PyTorch `pin_memory` + stream-capture race, while FoldJet completes all 4 steps cleanly in `71.4 s` (`>1.34x` lower bound).
