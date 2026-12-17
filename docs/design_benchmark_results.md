# FoldJet Design Models — Unified Benchmark Results

> Updated: 2026-12-17 | FoldJet `design`: `07ab44a` | Engine: `50948aa2f` | Zero `biotite` / `atomworks` / `gemmi` in `src/foldjet/` | 100% Engine Kernels Connected

## Unified Benchmark Table (Speedup vs Official Upstream @ `L = 256 / 384 / 512`)

All structure generation (`Infer`) lengths `L = 256 / 384 / 512` are **total `target + binder` residue counts** under conditional binder design.
All training (`Train`) speedups and GPU utilization exclude Python startup, model/ckpt loading, and epoch-end checkpoint saving: **Speedup** is steady-state per-step time (`ms/step` or `ms/microbatch`) after warmup/capture, **Train Whole Util** covers the full training loop (`step 0 ~ last_step`, including initial warmup/graph capture), and **Train Steady Util** covers post-warmup steady-state steps. (**Infer Whole Util** remains full E2E CLI execution.)
MPNN rows are measured natively on **NVIDIA RTX A5000** (`N = 256 backbones × 256 seqs` = 65,536 seqs/run for Sample).

| Model | Mode | GPU | L = 256 | L = 384 | L = 512 | Steady Util | Whole Util | Note |
|---|---|---|---:|---:|---:|---:|---:|---|
| **PXDesign** | Infer | H100 | **1.8x** | **9.45x** | **10.99x** | **99.6%** | 93.2% | N=48: 172.3→18.2 s (384), 233.1→21.2 s (512) |
| **PXDesign** | Train | H100 | no upstream | no upstream | no upstream | **96.6%** | 85.9% | PXDesign-d Stage 2 PDB |
| **RFD4-Proteina** | Infer | H100 | **1.85x** | **1.63x** | **1.68x** | **98.4%** | 69.7% | N=16: 150.2→92.0 s (384), 152.0→90.7 s (512); N=48 45s flat 97–100% |
| **RFD4-Proteina** | Train (Flow) | H100 | **4.00x** | **4.08x** | **4.20x** | **99.5%** | **90.0%** | steady step: 52.5 / 79.2 / 70.5 ms (36s flat 100%, 0% zero) |
| **RFD4-Proteina** | Train (AE) | H100 | **4.55x** | **4.89x** | **4.31x** | **87.5%** | **82.0%** | steady step: 28.8 / 31.4 / 37.0 ms |
| **BoltzGen** | Infer | H100 | **1.4x** | **2.01x** | **>1.34x*** | **86.3%** | 80.8% | N=8: 115.4→57.3 s (384); L=512 fj 71.4 s ok (up crashes @ 95.3 s) |
| **BoltzGen** | Train | H100 | **2.34x** | **2.21x** | **up OOM (fj ok)** | **87.7%** | **87.0%** | steady ms/mb: 192.5 / 333.1 / 553.4 ms (L512 gpu/wall 99.2%; small 50-step 148→113 s) |
| **BoltzDesign1** | Infer | H100 | **2.3x** | OOM (80G) | OOM (80G) | **92.6%** | 91.9% | L=192: 1.06x fp32 / 2.34x bf16 (L=256 up OOM) |
| **ef2inv** | Infer | H100 | **1.19x** | **2.59x** | **2.86x** | **97.1%** | 90.9% | trunk vs cueq; wall: 128.6 / 121.5 / 182.9 s |
| **BindCraft** | Infer | H100 | **4.83x** | **5.65x** | **12.92x** | **94.8%** | 90.5% | vs JAX: 229.6→47.6 s (256), 373.5→66.2 s (384), 1294.3→100.2 s (512) |
| **ProteinMPNN** | Sample | A5000 | **10.68x** | **15.18x** | **15.34x** | **99.8%** | **99.8%** | N=256×256: 40.1 / 61.3 / 82.3 s; L=2048: **36.6x** (479.5 s) |
| **ProteinMPNN** | Score | A5000 | **22.1x** | **14.9x** | **12.4x** | — | — | 10k tok: 19.5 / 19.6 / 20.1 ms (5090: 13.2–19.7x) |
| **ProteinMPNN** | Train | A5000 | **3.69x** | **3.73x** | **3.77x** | **100.0%** | — | steady step (10k tok): 70.9 / 71.2 / 73.5 ms |
| **LigandMPNN** | Sample | A5000 | **5.33x** | **5.32x** | **9.18x** | **99.5%** | **99.5%** | N=256×256: 37.0 / 56.6 / 75.8 s; L=2048: **22.8x** (470.0 s) |
| **LigandMPNN** | Score | A5000 | **13.7x** | **13.4x** | **13.1x** | — | — | 3k tok: 16.4 / 16.3 / 16.3 ms (5090: 12.6–13.3x) |
| **LigandMPNN** | Train | A5000 | **2.75x** | **2.76x** | **2.76x** | **100.0%** | — | steady step (3k tok): 71.1 / 71.4 / 71.8 ms |

\* BoltzGen Infer `L = 512` upstream crashes at 38% of Step 4 (`design_folding`) after `95.3 s` due to upstream PyTorch `pin_memory` + stream-capture race, while FoldJet completes all 4 steps cleanly in `71.4 s` (`>1.34x` lower bound).

## Key Engineering Highlights Integrated on `design`

1. **Zero `biotite` / `atomworks` / `gemmi` dependencies**: Unified native structure core (`src/foldjet/structure/`) + `compat.install("boltzgen" | "rfd4")` shims + shared `ParsedStructureCache` and `configured_loader_factory`.
2. **Host-side & DataLoader Bottleneck Elimination**:
   - Direct-allocation `_fast_pad_and_stack` (5.4x faster AE collate, 2.1x faster Flow collate, 100% bit-identical) with recursive dict/dataclass batching for `task`/`extra_info`.
   - `ae_only=True` Flow-feature pruning in `rfd4/data.py`, vectorized `_apply_and_spread_segment_wise` via `np.*.reduceat` (7.2x faster `ConditionalRoute`), forced `fork` context in `dataloader.py`.
   - Module-level `_AUTO_RADIUS_CACHE` + single-pass `calculate_atomwise_rasa`, 0-unindexed fast-path, and per-worker deterministic pre-crop prefix cache (`_cached_prefix_getitem`, stages 0–14).
   - `CpuPrefetchLoader`, `validate_every=64`, and 0-atomized chirality short-circuit.
3. **MPNN Defaults**: `compile: bool = True` set as default in `src/foldjet/design/mpnn/train.py` and `src/foldjet/design/cli.py`.
