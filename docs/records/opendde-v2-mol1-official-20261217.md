# OpenDDE-v2 and Mol-1 as official models: correctness, speed, memory (2026-12-17)

Both models fold on the FoldJet graph, convert straight from the release file, and run with every module on an engine `cuda` kernel on
H100 when the engine's `newshapes` kernels are present (foldjet-engine 1.0.5, not yet published). This file records what was measured
for that. It is not edited afterwards. Data: [data/opendde-v2-mol1-20261217_5i28.csv](data/opendde-v2-mol1-20261217_5i28.csv).

## Setup

- FoldJet: branch `newmodels` (origin/main 0.2.1 merged), foldjet-engine **newshapes at `e45ca0296`** (kernel sources JIT-built on
  first use into a cache copied from earlier runs; the engine branch has since moved to `8962fc9ed`, which differs from the measured
  commit only in version pins, the split of the sm90 kernel wheel, 5090 judge tokens and docs: no kernel source), torch 2.13.0+cu129.
  Weights: `foldjet weights download` of `mol-1-base.pt` and `opendde_v2.pt` (HF `aurekaresearch/OpenDDE` rev `e37b53cd`), converted by
  the pipeline in this branch; release code `molence/Mol-1 442a4df`, `aurekaresearch/OpenDDE bc9ebfa`.
- Hardware: NVIDIA H100 80GB HBM3 (node02), one GPU, 2 CPU cores per job, 10 minute jobs; A100 and RTX 5090 below.
- "Strict" = `engine.unsupported: error`: any call an engine kernel refuses raises instead of falling back to Triton or PyTorch.
- Arms: **cuda** = newshapes kernels, strict; **v104** = the shipped foldjet-engine 1.0.4 wheel, default fallback ladder (cuda, then
  Triton, then PyTorch); **pytorch** = `engine.skip: [engine_modules]` (every engine module on its PyTorch reference).

## (a) Correctness against each release, real weights

**Trunk, teacher-forced** (5I28; the release's own trunk inputs fed to FoldJet's trunk, release fp32 with TF32 off; relative rms error):

| model | FoldJet arm | single | pair |
|---|---|---|---|
| opendde-v2 | fp32, `pytorch` | 3.7e-7 | 1.2e-6 |
| opendde-v2 | bf16, engine kernels (newshapes, strict) | 1.0e-2 | 5.9e-2 |
| opendde-v2 | bf16, `pytorch` | 1.1e-2 | 6.8e-2 |
| mol1 | fp32, `pytorch` | 2.3e-7 | 1.7e-6 |
| mol1 | bf16, engine kernels (newshapes, strict) | 2.1e-3 | 5.1e-2 |
| mol1 | bf16, `pytorch` | 2.1e-3 | 4.9e-2 |
| mol1 | the release at its own bf16 autocast | 4.3e-3 | 4.9e-2 |

The kernel arms sit at bf16 noise (the release against itself at fp32 vs bf16 is as far). 3PTB behaves alike.

**End-to-end folds, `foldjet validate`** (3 seeds x 5 samples against the releases' own folds; Mol-1 on 1A1K six seeds):
[docs/validation/newmodels.md](../validation/newmodels.md). At fp32 on the `pytorch` backend **8 of 8 rows PASS** (5I28, 3PTB
protein + ligand + ion, 1A1K DNA + protein, and 5I28 with the shared 6,789-row MSA, for both models). With the strict engine kernels at
bf16: OpenDDE-v2 4 of 4 PASS, Mol-1 3 of 4: **Mol-1 on 1A1K fails the pLDDT and placement checks (64.9 against 79.1) because the
release itself gives 64.6 there at its default bf16**; FoldJet at bf16 reproduces that, and fp32 reproduces the release's fp32. Mol-1 on
DNA / RNA complexes should be run with `precision: fp32`.

**Templates and MSA.** The MSA condition is compared (the `5i28-msa` rows). A template comparison is not possible: the releases take
templates from an hmmsearch hit list plus PDB mmCIFs, FoldJet from LMDB records, so the two cannot be given the same templates. Folds with
4 real templates and the real MSA run on every arm (the 5I28 ladder below), with no parity claim.

**`distance_constraint` (OpenDDE-v2 only).** New input block, FoldJet's own front end (see
[INPUTS-AND-OUTPUTS](../guides/INPUTS-AND-OUTPUTS.md#distance-constraints-opendde-v2-only)). 7ST3 (antigen + nanobody, the release's own
constraint example, its precomputed MSAs), `site` constraint "antigen residue 69 within d A of the nanobody"; mean over 5 samples x
seeds 0-2 for FoldJet (bf16 kernels, strict) and seeds 0-1 for the release (fp32; its third seed hit the job time limit):

| input | FoldJet pTM / ipTM | release pTM / ipTM | residue-69 CA to nearest nanobody CA, FoldJet / release |
|---|---|---|---|
| no constraint | 0.937 / 0.954 | 0.936 / 0.956 | 7.09 / 7.06 A |
| site, d = 8 A | 0.923 / 0.944 | (not run) | 7.06 A / - |
| site, d = 5 A | 0.923 / 0.944 | 0.922 / 0.944 | 7.06 / 7.03 A |
| site, d = 3 A | 0.923 / 0.944 | 0.922 / 0.944 | 7.06 / 7.03 A |

The constraint changes the confidences the same way in both programs (pTM -0.014, ipTM -0.010 in FoldJet; -0.014, -0.012 in the release), and both ignore the threshold value (5 and 3 A give the same numbers),
so the embedder reads "this token must be in contact". It does not move this geometry, because residue 69 is already in contact (CA to CA
7 A) without it: the check shows that FoldJet feeds the embedder as the release does, not that a violated constraint gets repaired. No example with
a violated constraint was available. Left out: the release's TFG sampler guidance (`constraint`, `--use_tfg_guidance`) and the design
checkpoint `opendde_v2_co.pt` (needs `X`-masked inputs and a design workflow; a different feature from the fold model).

## (b) End-to-end times on H100: the 5I28 ladder

n identical 5I28 chains (128 n tokens), real MSA and 4 distinct real templates on every chain, 4 trunk passes, 200 steps, 5 samples, bf16,
compile + CUDA graphs, `benchmarks/5i28_ff/run_5i28_ff.py`. Warm = median of 3 warm forwards (model forward, CUDA-synchronised, without
featurisation); cold = the first forward of the size in a fresh process with empty compile caches (the kernel cache was warm; see the JIT
note). Seconds.

| n (tokens) | opendde-v2 cuda warm / cold | opendde-v2 v104 warm | opendde-v2 pytorch warm | mol1 cuda warm / cold | mol1 v104 warm | mol1 pytorch warm |
|---|---|---|---|---|---|---|
| 1 (128) | 0.68 / 18 | 1.46 | 2.32 | 0.43 / 20 | 1.03 | 1.58 |
| 2 (256) | 1.52 / 21 | 3.24 | 6.92 | 0.87 / 16 | 2.21 | 3.97 |
| 4 (512) | 4.71 / 27 | 9.84 | OOM | 2.53 / 17 | 6.00 | 36.1 |
| 8 (1,024) | 19.6 / 42 | 37.7 | OOM | 9.48 / 24 | 22.0 (2 repeats) | OOM |
| 12 (1,536) | 45.3 / 77 | 83.4 | OOM | 23.1 / 39 | 50.4 | OOM |
| 16 (2,048) | 91.6 / 108 | OOM | OOM | 46.7 / 61 | 95.1 (1 repeat) | OOM |

The newshapes kernels make OpenDDE-v2 1.8-2.1x and Mol-1 2.0-2.5x faster than the shipped 1.0.4 engine (whose Triton fallback serves
the shapes the kernels lacked), and 3.4-4.6x (OpenDDE-v2, n <= 2) / 3.7-14x (Mol-1, n <= 4) faster than the PyTorch reference, which also runs
out of memory from n = 4 (OpenDDE-v2) or n = 8 (Mol-1). The cold times of the `v104` and `pytorch` arms include their Triton / inductor
compiles (e.g. 178 s for Mol-1 n = 2 on `v104`).

**Re-measured on the published engine** (2026-12-17, foldjet-engine 1.0.5 from PyPI in a clean virtual environment, FoldJet merged tree, H100 node02, `engine.unsupported: error`, same protocol, 3 warm repeats, fresh `FOLDJET_HOME`): OpenDDE-v2 0.66 / 4.74 / 19.2 s and Mol-1 0.43 / 2.49 / 9.29 s for n = 1 / 4 / 8 (cold 18 / 21 / 33 s and 19 / 17 / 27 s). They agree with the `cuda` columns above within 2 %; no cell changed beyond run-to-run spread, so the table stays. A 3PTB fold under the same strict setting (every call served by `cuda`, 0 refusals, 0 Triton calls) reproduces the rows above: OpenDDE-v2 ranking 0.973, mean pLDDT 96.4; Mol-1 ranking 0.127, mean pLDDT 68.5 (the release itself gives 70.4 at its default precision).

CLI walls on H100 (strict engine, `--no-cuda-graph`, 1 sample, a fresh process each, whole command including load): OpenDDE-v2 1UBQ 18 s,
3PTB 17 s; Mol-1 3PTB 20 s (1UBQ 185 s: the first run JIT-compiled `opm_x_sm90`, see below). `foldjet fold-batch` (two inputs, two trunk seeds
each) and `ff.load_model` + `model(...)` ran on both models.

**JIT note for the engine release.** With a kernel cache copied from earlier engine work, the first Mol-1 fold still JIT-compiled
`opm_x_sm90 [2cc363a3]` for 154 s. A user on H100 pays that unless engine 1.0.5 ships it prebuilt; check the wheel before release.

## (c) Memory and largest input on H100 (80 GB)

Peak allocated / reserved GiB of the cell (n as above; the cell includes 5 diffusion samples).

| n (tokens) | opendde-v2 cuda | mol1 cuda | opendde-v2 v104 | mol1 v104 |
|---|---|---|---|---|
| 1 (128) | 6.9 / 9.2 | 4.2 / 6.6 | 6.2 / 8.5 | 3.2 / 5.9 |
| 4 (512) | 20.3 / 34.6 | 11.0 / 24.0 | 18.8 / 33.1 | 9.9 / 23.1 |
| 8 (1,024) | 31.6 / 42.5 | 20.3 / 22.0 | 31.0 / 37.5 | 18.7 / 20.9 |
| 12 (1,536) | 42.5 / 61.3 | 41.5 / 48.5 | 49.8 / 68.7 | 38.6 / 50.8 |
| 16 (2,048) | 62.4 / 78.4 | 47.7 / 67.8 | OOM | 46.5 / 62.5 |

Largest n that completed (one warm repeat, `cuda` arm): **OpenDDE-v2 n = 19 (2,432 tokens)**, 144 s warm, 78.2 GiB reserved, n = 20 OOM;
**Mol-1 n = 20 (2,560 tokens)**, 79.9 s warm, 78.4 GiB reserved, n = 21 OOM. `v104`: OpenDDE-v2 completes n = 12 and fails n = 16 (13-15
not run), Mol-1 completes n = 16 (larger not run). `pytorch`: OpenDDE-v2 n = 2, Mol-1 n = 4.
These are repeated-5I28 inputs with 5 samples in one call, not the paper's F9 inputs; the table in
[INPUTS-AND-OUTPUTS](../guides/INPUTS-AND-OUTPUTS.md#gpu-memory) says so.

## (d) Per-model tables

`MODEL_COST` in `src/foldjet/batch/schedule.py` gained rows (warm seconds of one trunk seed, `max(floor, a * tokens^b)`):
`opendde-v2` (7.53e-5, 1.927, 3.55) and `mol1` (7.98e-6, 2.148, 1.74). Measured on the FoldBench size ladder (8 targets: 7uba and 8amy at
256, 7fu2 and 7xn2 at 384, 8upc and 8w4b at 768, 8q1k and 8dcm at 1,152 tokens, one trunk seed, default recycles / 200 steps / 5 samples,
bf16 compile + CUDA graphs, newshapes). The second target of a bucket is warm: OpenDDE-v2 3.55 / 7.64 / 23.1 / 66.5 s and Mol-1 1.74 / 2.97 /
11.1 / 32.6 s at 256 / 384 / 768 / 1,154 tokens. Each (a, b) is a fit through those three warm points >= 300 tokens and the floor is the
warm 256-token target; unlike the older rows it has not been checked on other targets (the scheduler uses it only for ordering).
`foldjet.batch.schedule.default_cost` uses the row by model name.

## (e) Triton on H100

With `engine.unsupported: error` no call may fall back, and none did: every fold of the validation set (`nsh-bf16` arm: 5I28, 3PTB, 1A1K,
5I28-msa, 3 seeds, both models), the 5I28 ladder (`cuda` arm) and the batch / API runs completed. The engine dispatch report of a 3PTB fold
(calls served per class, summed over modules; refusals 0 everywhere):

| class | OpenDDE-v2 | Mol-1 |
|---|---|---|
| TriangleMultiplication | cuda x124 modules / 1,216 calls | cuda x116 / 1,208 |
| TriangleAttention | cuda 124 / 1,216 | cuda 100 / 1,048 |
| AttentionPairBias | cuda 56 / 488 | cuda 52 / 484 |
| TokenDiTProtenix | cuda 24 / 4,800 | cuda 24 / 4,800 |
| MSAPairWeightedAveraging | cuda 4 / 40 | cuda 4 / 40 |
| OuterProductMean, Transition, LayerNorm, AtomDiTProtenix | cuda | cuda |

The counters do not see calls inside compiled regions or CUDA-graph replays; the strict guard acts at capture, so a refusal cannot
hide there. Inductor still emits its own Triton kernels for glue under `compile: true`; that is not the engine's Triton backend.

## A100 and RTX 5090 (one fold each, no tuning)

The engine on these cards was the shipped 1.0.4 wheel (its prebuilt sm80 / sm120 kernels), not newshapes, so a fold shows 1.0.4
behaviour with the default fallback ladder; the engine branch carries judge tokens for sm120 only. 3PTB (232 tokens), default config.

**A100 80 GB: not measured.** The A100 partition (cssb3) had the job's estimated start at 2026-12-18 13:00, about 20 hours after it was
queued (every usable GPU in use, a long array ahead of it), so the fold was cancelled rather than waited for. Everything for it is in place on cssb3
(`/home/psk6950/foldjet-scratch/fjn`: this branch's source, both converted blobs, the CCD database, a copy of the pixi env at its H100 path,
`a100.sbatch`); `cd /home/psk6950/foldjet-scratch/fjn && sbatch a100.sbatch` folds 3PTB with both models and prints the per-class served
backends. From the engine's own refusal tables (ENGINE-UNSUPPORTED), the 1.0.4 wheel refuses Mol-1's `Transition` 448 / 320 / 192 and
`OuterProductMean` (192, 448) on sm80 in addition to the sm90 gaps.

**RTX 5090** (32 GB, sm120): 3PTB, whole-command wall: OpenDDE-v2 29 s (ranking 0.973), Mol-1 17 s (0.116). Served classes:

| class | OpenDDE-v2 | Mol-1 |
|---|---|---|
| AtomDiTProtenix, LayerNorm, Transition, TriangleAttention | cuda | cuda (`Transition`: part triton, d_hidden 192 / 320 not built) |
| AttentionPairBias, OuterProductMean | cuda | cuda / OuterProductMean pytorch (d_pair 448 not built) |
| TriangleMultiplication | cuda | cuda 40 calls, triton 15 (d_pair 320 outside the kernels) |
| MSAPairWeightedAveraging | triton | pytorch |
| TokenDiTProtenix | triton (no sm120 conditioned-transition build) | cuda |

## What is left out, and why

- `opendde_v2_co.pt` and TFG guidance: design / sampler features, not the fold model (above).
- Template parity with the releases: inputs are not comparable (above).
- fp32 with strict kernels: the H100 TriMul kernels are bf16 only, so `precision: fp32` + `engine.unsupported: error` is refused by
  design; the fp32 validation therefore runs on the `pytorch` backend.
- A100 / RTX 5090 with the new kernels, A100 / 5090 largest-input sweeps, and any comparison with the Anthropic kit (its kits cover
  OpenDDE v1, not these models).
- Pin: `pyproject.toml` still says `foldjet-engine==1.0.4` (and `pixi.lock`); after 1.0.5 is published change it to `==1.0.5` and relock.
  Without the newshapes kernels both models still fold (the fallback ladder), at the `v104` speeds above.

## Why the PyTorch baseline runs out of memory

The PyTorch backend materialises dense triangle-attention logits in `foldjet_engine/modules/triangle.py` (`_forward_pytorch` -> `_attention`, an fp32 `bhijd,bhikd->bhijk` einsum, O(N^3)). For OpenDDE-v2 the template pair stack needs 4 templates x 16 heads x 512^3 x 4 bytes = 32 GiB in one request at 4 copies (512 tokens), and 64 GiB at 8 copies, so it fails on an 80 GB card with or without `expandable_segments` (reproduced in job 92795, the process itself held 67.6 GiB). The CUDA path replaces it with a fused kernel and runs to 19 copies. Mol-1 has a PairMixer trunk without triangle attention and fits up to 4 copies (23.7 GiB allocated) before the 56 GiB request at 8 copies. The failure is therefore real for the PyTorch fallback and is not caused by a shared GPU.
