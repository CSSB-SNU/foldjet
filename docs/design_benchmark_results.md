# FoldJet Design Models — Benchmark Status (measured rows only)

> Re-measured 2026-12-18 on one NVIDIA H100 80GB HBM3 (node01/node02, one job per row, every upstream-vs-FoldJet pair in the
> same job and on the same node). FoldJet: branch `w-fix2` on `design` 1838055 (+ the fixes of that branch); engine `50948aa2f`.
> Every number below comes from a log listed in the footer; a cell without a measurement says `not measured` and why.
> The earlier version of this file carried numbers without logs (commits 518f6fd, c385840, b6a8ecb, 5199ae6, dd2601c, e7f2a12);
> they are gone.

## Unified table (inference and training)

Medians over warm repeats (the cold and the 2nd run of every arm dropped; spread = min-max), CUDA-graph paths as shipped.
Utilisation: **GPU utilisation of the FoldJet arm**, tool = `nvidia-smi --query-gpu=utilization.gpu` sampled every 100 ms
(`tools/design_measure/util.py`). **Whole** = mean over the whole command (process start to end); **Steady** = mean over the
window from the first to the last 1 s bin with >= 50 % (window length in brackets).

| Model | Mode | Config measured | Upstream | FoldJet | Speedup | Steady util | Whole util | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| **PXDesign** | Infer | PDL1 quick start, N=4, 200 steps, bf16, seed 101 | 40.2 s (39.9-40.5), n=5 | 7.9 s (7.8-8.2), n=5 | **5.09x** | 100.0 % (1 s) | 19.5 % (17.0-20.0) | command wall; upstream util: steady 95.0 / whole 17.1 |
| **PXDesign** | Train | smoke set (1 complex, 5o45 A:B:1-116), 60 steps, `design train --model pxdesign` | no upstream training code | 2.128 s/step (2.117-2.137), 3 runs x 58 steps | n/a | 98.9 % (129 s) (98.6-99.0) | 91.6 % (88.9-91.6) | not the PDB-shard set (`pxdesign-build-data` is broken, see below) |
| **RFD4-Proteina** | Infer | `binder.yaml`, N=8, seed 0, 60 steps / 180 trunk passes | 51.0 s (49.3-57.5), n=5 | 12.4 s (12.2-13.5), n=5 | **4.11x** | 92.8 % (5 s) (91.4-94.3) | 39.1 % (35.7-39.5) | upstream = the pre-c385840 tree with `--engine off` (upstream program, no engine); same recycle schedule both sides (native hard-codes `thinking_medium` = upstream's default `recycle_strategy: thinking_medium`, `[[5,6],[10,5],[5,4],[10,3],[20,2],[10,1]]`, checked in `configs/recycle_strategy/medium/front_loaded.yaml`); upstream util: steady 78.8 / whole 39.6; the native sampler's structures are not compared with upstream's here, only their validity (8 CIFs, finite) |
| **RFD4-Proteina** | Train (AE) | batch 4, test dataset, 7 loader workers | 158 ms/step (derived) | 25 ms/step (derived) | **6.3x** per step; 3.08x whole 320-step command | 90.3 % (7-8 s) (74.6-93.1) | 27.0 % (24.2-29.5) | step time = (wall of 320 steps - wall of 80 steps)/240 from arm medians (UP 86.9 / 49.0 s; FoldJet 28.2 / 22.2 s), n=5 warm each; upstream steady util 47.1 % (windows of 0-24 s; loader-bound) |
| **RFD4-Proteina** | Train (Flow) | | not measured | not measured | not measured | not measured | not measured | no harness run in this pass |
| **BoltzGen** | Infer | `1g13prot.yaml`, N=8, 5 pipeline steps, `--budget 8` | 79.9 s (72.7-88.2), n=5 | 51.1 s (50.7-53.2), n=5 | **1.56x** | 58.3 % (36 s) (54.9-58.9) | 41.9 % (40.4-42.9) | upstream util: steady 42.7 / whole 30.4; 41 valid CIFs, same file list for upstream, FoldJet and the pre-c385840 tree |
| **BoltzGen** | Train | small config, accumulate 16, 160 micro-batches/run | 426.8 / 425.0 ms/mb (plain fp32; TF32 upstream 433.1 / 423.7) | 126.0 / 139.8 ms/mb, 155 warm mb per run | **3.2x** (3.05-3.38x) | 78.1 / 80.9 % (23 s) | 42.9 / 48.8 % | 2 runs per arm; per-run micro-batch max 408 ms (graph capture) |
| **BoltzDesign1** | Infer | | not measured | not measured | not measured | not measured | not measured | the current native path needs a converted Boltz-2 checkpoint: `--weights boltz1_conf.ckpt` fails with "boltz2 loads the miniworld checkpoint format"; also needs `lmdb`/`biomol` (absent from the `bd1-env`) |
| **ef2inv** | Infer | | not measured | not measured | not measured | not measured | not measured | `esmfold2-fast loads the miniworld checkpoint format; ef2-fast is not one`: no converted weights installed |
| **BindCraft** | Infer | PDL1 5o45 chain A, binder 100, N=2, seed 0 | not measured (no JAX BindCraft baseline run) | 50.8 s (49.4-51.4), n=5 | not measured | 99.3 % (39 s) (98.9-100.0) | 78.5 % (77.6-79.4) | |
| **ProteinMPNN** | Sample / Score / Train | | not measured | not measured | not measured | not measured | not measured | MPNN runs on RTX 5090 / A5000 only; no such run in this pass, old numbers had no log |
| **LigandMPNN** | Sample / Score / Train | | not measured | not measured | not measured | not measured | not measured | same |

## Method and caveats

* One job per row; both arms of a pair in the same job (same node, same GPU). Repeats: 7 runs per arm, first two dropped
  (n=5 warm). AE: 7 runs at each of 80 and 320 steps. BoltzGen Train: 160 micro-batches per run, 155 warm, two runs per arm
  (fewer than 5 runs, but 155 warm micro-batches each). BindCraft: 7 runs. PXDesign Train: 3 runs.
* Speedup = upstream median / FoldJet median of the command wall (training: per step or micro-batch where stated).
* Several FoldJet commands are short (PXDesign 7.9 s), so "steady" is a window of a few seconds and "whole" is dominated by
  start-up; both are given because both were asked for.
* Not comparable columns of the old table (`L = 256 / 384 / 512`) are gone: the configs above are single targets.

## Defects found while measuring

* `foldjet design pxdesign-build-data` fails for every entry: `AtomArray.from_table` does not exist
  (`design/pxdesign/data.py:194`, left by c2628a2).
* `design hallucinate boltzdesign1` and `ef2inv` at `design` HEAD need converted checkpoints / packages the installed
  environments lack (see the table); the earlier consolidation smokes had passed on older trees.
* PXDesign / BoltzGen native AF3 backends: no registered family loads the released weights (`pxdesign_v0.1.0.pt` holds a
  diffusion module only, 732 tensors under `module.diffusion_module...`; `boltzgen1_*.ckpt` are BoltzGen's own design
  checkpoints); the backends now fail with `weights missing: ... at <path>` instead of `KeyError: unknown model 'protenix'`.

## Logs (all under `$HOME/fj-w-fix2-logs/`)

| Row | Job log | Per-run data |
|---|---|---|
| PXDesign Infer + deterministic pre/new check | `fjf2_px_93457.log` | `px_93457/` (`*.smi.csv`, `o_*`) |
| RFD4 Infer | `fjf2_rfd_93459.log` | `rfd_93459/` |
| BoltzGen Infer | `fjf2_bg_93458.log` | `bg_93458/` |
| BoltzGen Train | `fjf2_bgt_93460.log` | `bgt_93460/` |
| PXDesign Train | `fjf2_pxt_93466.log` | `pxt_93466/` |
| RFD4 AE Train | `fjf2_ae2_93484.log` (first, shorter pass: `fjf2_ae_93467.log`) | `ae_93484/` |
| BindCraft | `fjf2_hall_bc_93462.log` | `hall_bc_93462/` |
| BoltzDesign1 failures | `fjf2_hall_bd1_93463.log`, `fjf2_hall_bd1b_93486.log`, `fjf2_hall_bd1c_93488.log`, `fjf2_hall_bd1d_93489.log` | `hall_bd1_*/` |
| ef2inv failure | `fjf2_hall_ef2_93494.log` | `hall_ef2_93494/` |
| Native AF3 backends, H100 weights check | `fjf2_i1_93496.log` | |
| FOLDJET_* env switches on H100 | `fjf2_i2_93461.log` | |

Tools: `tools/design_measure/` (`common.sh`, `util.py`, `summ.py`, `cifcheck.py`); job scripts `*.sbatch` next to the logs.
