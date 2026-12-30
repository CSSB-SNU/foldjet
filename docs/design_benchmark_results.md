# FoldJet Design Models — Benchmark Status (measured rows only)

> Re-measured 2026-12-18 on one NVIDIA H100 80GB HBM3 (node01/node02, one job per row, every upstream-vs-FoldJet pair in the
> same job and on the same node). FoldJet: branch `w-fix2` on `design` 1838055 (+ the fixes of that branch); engine `50948aa2f`.
> Every number below comes from a log listed in the footer; a cell without a measurement says `not measured` and why.
> The earlier version of this file carried numbers without logs (commits 518f6fd, c385840, b6a8ecb, 5199ae6, dd2601c, e7f2a12);
> they are gone.
> The ProteinMPNN and LigandMPNN rows were measured on 2026-12-21 on an RTX 5090 (`cssb-rtx`) and an RTX A5000 (`cssb` gpu02),
> branch `w-mpnnu` on `int-newmodels` with engine `e-mpnnu`; those two families do not run on the H100 (see the section at the
> end of this file).
> Rows dated later than 2026-12-18: BoltzGen Infer (2026-12-21, `w-bgi14`), AlphaProtein Novo cuda backend and training (2026-12-21, `w-apt` / `e-apt`, logs `$HOME/apt-logs/`), ESM3 engine trunk ops (2026-12-21, engine branches `e-apk` / `e-esmc`, logs in `$HOME/apk-logs/` and `$HOME/esmc-logs/`); a cell that was not measured says so.
> The length sweep (L = 256 / 384 / 512) of AlphaProtein Novo, BindCraft2, ESM3-open and ESM-IF1 inference was measured on 2026-12-21 (branch `w-meas2`, section "Length sweep" below). The AlphaProtein Novo cuda backend at those lengths was then sped up with a tensor-core self-attention (2026-12-21, `w-apl` / `e-apl`, section "AlphaProtein Novo at L = 256 / 384 / 512" below).

## Unified table (inference and training)

Medians over warm repeats (the cold and the 2nd run of every arm dropped; spread = min-max), CUDA-graph paths as shipped.
Utilisation: **GPU utilisation of the FoldJet arm**, tool = `nvidia-smi --query-gpu=utilization.gpu` sampled every 100 ms
(`tools/design_measure/util.py`). **Whole** = mean over the whole command (process start to end); **Steady** = mean over the
window from the first to the last 1 s bin with >= 50 % (window length in brackets).

| Model | Mode | Config measured | Upstream | FoldJet | Speedup | Steady util | Whole util | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| **PXDesign** | Infer | PDL1 quick start, N=4, 200 steps, bf16, seed 101 | 40.2 s (39.9-40.5), n=5 | 7.9 s (7.8-8.2), n=5 | **5.09x** | 100.0 % (1 s) | 19.5 % (17.0-20.0) | command wall; upstream util: steady 95.0 / whole 17.1 |
| **PXDesign** | Train | smoke set (1 complex, 5o45 A:B:1-116), 60 steps, `design train --model pxdesign` | no upstream training code | 2.128 s/step (2.117-2.137), 3 runs x 58 steps | n/a | 98.9 % (129 s) (98.6-99.0) | 91.6 % (88.9-91.6) | smoke set only (one complex repeated); the PDB-shard row follows |
| **PXDesign** | Train | 78 real PDB complexes (`pxdesign-build-data` over the mirror `~/data/cif_raw`, 150 entries tried, seed 0, crop 640), batch 64, 60 steps, `design train --model pxdesign` | no upstream training code | 11.59 s/step (11.586-11.593), 2 runs x 58 warm steps | n/a | 99.2 % (703-706 s) (99.0-99.3) | 97.0 % (96.5-97.5) | n=2 runs only (one run is 12 min on the shared queue); shapes differ per example, 18 graph captures per run; peak 31.5 GiB; nvidia-smi 100 ms |
| **RFD4-Proteina** | Infer | `binder.yaml`, N=8, seed 0, 60 steps / 180 trunk passes | 51.0 s (49.3-57.5), n=5 | 12.4 s (12.2-13.5), n=5 | **4.11x** | 92.8 % (5 s) (91.4-94.3) | 39.1 % (35.7-39.5) | upstream = the pre-c385840 tree with `--engine off` (upstream program, no engine); same recycle schedule both sides (native hard-codes `thinking_medium` = upstream's default `recycle_strategy: thinking_medium`, `[[5,6],[10,5],[5,4],[10,3],[20,2],[10,1]]`, checked in `configs/recycle_strategy/medium/front_loaded.yaml`); upstream util: steady 78.8 / whole 39.6; the native sampler's structures are not compared with upstream's here, only their validity (8 CIFs, finite) |
| **RFD4-Proteina** | Train (AE) | batch 4, test dataset, 7 loader workers | 158 ms/step (derived) | 25 ms/step (derived) | **6.3x** per step; 3.08x whole 320-step command | 90.3 % (7-8 s) (74.6-93.1) | 27.0 % (24.2-29.5) | step time = (wall of 320 steps - wall of 80 steps)/240 from arm medians (UP 86.9 / 49.0 s; FoldJet 28.2 / 22.2 s), n=5 warm each; upstream steady util 47.1 % (windows of 0-24 s; loader-bound) |
| **RFD4-Proteina** | Train (Flow) | | not measured | not measured | not measured | not measured | not measured | no harness run in this pass |
| **BoltzGen** | Infer | `1g13prot.yaml`, N=8 (10 designs), 5 pipeline steps, `--budget 8`; the state of 2026-12-21 (`w-bgi14` base arm, same-job A/B, 5 kept repeats) | 79.9 s (72.7-88.2), n=5 (the 2026-12-18 pair; not re-run in the w-bgi14 job) | 43.5 s (42.9-44.6), n=5 | **1.84x** (derived: 79.9 / 43.5, two different jobs) | 93.7 % (91.8-93.7) | 54.5 % (52.5-55.2) | jobs 96868 / 96869 / 96870; 98 % was tried and not reached (see the BoltzGen Infer sections; no further work on it); the 2026-12-18 state of this row was 51.1 s, 58.3 % steady, 41.9 % whole (1.56x) |
| **BoltzGen** | Infer | same, N=32 (40 designs) | not measured | 112.6 s (111.6-117.0), n=3 | not measured | 96.1 % (95.6-96.2) | 78.9 % (77.0-80.0) | job 96870 (5 runs a job, 3 kept) |
| **BoltzGen** | Train | small config, accumulate 16; 160 micro-batches/run in the upstream pair, 480 (30 steps) in the 2026-12-21 re-measure | 426.8 / 425.0 ms/mb (plain fp32; TF32 upstream 433.1 / 423.7), `fjf2_bgt_93460` | 149.6-151.0 ms/mb (30-step run, median of 6 runs 150.5, cold + 2nd dropped); command wall 89.5 s (88.7-104.0, n=6) | **2.83x** (2.82-2.85x) | **99.85 %** (99.69-99.98) | **80.2 %** (69.4-81.2) | jobs 97329 / 97330 (branch `w-bgt2`), 30 steps = 480 micro-batches, `window.py`, same-job A/B against the same tree with `runtime.off=micro_split,micro_dtype` (the 48-graph path: 143.2-144.9 ms/mb, wall 109.0 s (100.6-125.8, n=9), steady 99.86 % (99.45-100.0), whole 66.5 % (57.8-72.6)); three H100 jobs ran side by side on node02, which is why both arms' walls spread more than in the single-job 105.9 s of the row it replaces. The 48 recycle / bucket / mask-dtype graphs are 6 micro-batch graphs + 6 embedder graphs + 1 recycle graph (prewarm 18.7-20.8 s -> 2.7-2.9 s), the price is +4.7 % GPU time per micro-batch (the embedder runs twice when r > 0). Loss bit-equal and gradients at the eager noise floor against the whole-micro-batch graph under one seed, see "BoltzGen training: the recycling passes as graphs of their own". `nvidia-smi` 100 ms; trunk and structure gradients both flow; no NaN loss, `Grad is None` 0 |
| **BoltzDesign1** | Infer | PDL1 (`pdl1.yaml`), binder 100, 155 steps (30/75/45/5), 3 recycles, native Boltz-2 weights (`foldjet weights` cache `boltz2.miniworld.pt`) | 642 s wall for 1 design, n=1: the run crashed in the semi-greedy step after the 155 epochs (upstream Boltz-1 `boltzdesign.py`, `--run_ligandmpnn/--run_alphafold/--run_rosetta False`) | 112.1-113.5 s per design (design loop, 2 designs), 246.6 s command wall for 2, n=1 | not measured (n=1 each, different model: Boltz-1 vs Boltz-2) | 100.0 % (225 s) (n=1) | 91.9 % (n=1) | rc 0, 2 designs written; upstream util: steady 99.6 / whole 92.5; the 7-repeat job (FoldJet) and 3 x 2-repeat jobs (upstream) sat in the queue for 60 min with a start estimate of 8 h and were cancelled |
| **ef2inv** | Infer | 5o45 chain A, binder 60, 150 steps, native `esmfold2-fast` (converted, 64-bin head), 1 replicate, whole step as one CUDA graph (binder features and ESM-C pair built on the device) | not measured (no like-for-like baseline: upstream = ESM cookbook on ESMFold2-Experimental-Fast, a different checkpoint). Host-featurised eager step of the same code, same process: 75.4 s (75.0-78.3), n=3 | 29.77-30.86 s per design in the command's own `summary.csv` (8 designs, 4 runs; the pseudo-perplexity term now runs on the real ESM-C weights, the step costs the same) | not re-measured (the eager arm was measured before the fix: 2.53x at 29.75 s) | 100.0 % (59.3-60.5 s window; 100.00 / 99.99 / 99.99 / 100.00 over 4 runs; min 1-s bin 99.2-99.8 %) | 68.4-70.7 % (4 runs; 86-89 s wall) | 4 command runs of 2 designs, one process each, job 97897 (log `$HOME/ef2l/ef2l_m_97897.log`), `tools/design_measure/window.py`, 100 ms samples, H100 node02; A/B job 97867. Backend line printed: `ef2inv: backends: atom_blocks=cuda x9, dit_blocks=cuda x12, layernorm=cuda x180, single_attention=cuda x4, transition=cuda x42, trimul=cuda x68 (...; Triton: none)`. Accuracy: for one soft sequence and one RNG state the device-featurised graph fold and the host-featurised fold give identical distogram logits and identical gradients w.r.t. the soft sequence (max and rms difference 0.0; the device features are bit-equal to `foldjet.data.featurise`'s, the ESM-C pair bit-equal to `language.pair_representation`). Same seed, four separate processes: identical design `.npz` (sha256 836b924d... and fcd6e670...). The pseudo-perplexity term used a random-initialised ESM-C until this row (`from_pretrained(path)` matched none of the port layout's `esmc.*` keys): it now loads through `language_model.load_esmc_masked_lm` (strict, tower and head), so the design trajectory differs from the earlier row's (expected); the LM is a second ESM-C copy beside the folding tower (about 12.7 GB more in bf16, not measured), as the tower runs engine modules without a backward. Test: `tests/design/test_ef2inv_esmc_weights.py` (masked-token accuracy on ubiquitin > 0.4 and NLL < 2.2 on the real weights, random init far worse). The per-step `ptm`/`iptm`/`plddt` columns and the design structure are not produced (distogram only; as before). |
| **BindCraft** | Infer | PDL1 5o45 chain A, binder 100, N=2, seed 0 | not measured (no JAX BindCraft baseline run) | 50.8 s (49.4-51.4), n=5 | not measured | 99.3 % (39 s) (98.9-100.0) | 78.5 % (77.6-79.4) | |
| **BindCraft2** | Infer | PDL1 `hPDL1.pdb` chain A, hotspots 54,56,66,115, binder 60 (175 tokens), 5 AlphaFold-Multimer parameter sets, N=2, seed 0, `--length-bucket 0` (exact length) | not measured in this pass (no JAX `bindcraft design` arm was run at this binder length; the `w-bc2` branch's own pair at binder 100 was 195.4 s upstream vs 125.9 s FoldJet, logs `~/fj-w-bc2-logs/bc2_b_{new,up}_9615*.log`) | 99.0 s (98.1-102.3), n=5 | not measured | **99.2 %** (73-75 s) (98.9-99.6) | 75.5 % (73.0-77.8) | job 96460, merged tree `35c8d36` (the AF2FlatBank and packed Rot3Array/Vec3Array of `w-bc2k` included). Before that merge the same arm was 117.3 s at 87.7 % steady (job 96333) |
| **BindCraft2** | Infer | same, `--length-bucket 64` (175 -> 192 tokens, the default) | same | 103.3 s (100.9-105.8), n=5 | **0.96x** vs the unpadded run (4.3 % slower for 9.7 % more tokens) | **99.3 %** (76-79 s) (99.1-99.6) | 77.0 % (74.1-77.7) | job 96461; both arms run without activation checkpointing (192 and 175 are both under the 224 threshold), so this pair is the cost of the padding alone. The padding is masked, but the designs' losses and sequences are the run's own, not the unpadded run's (a different reduction order is a different number). Before the merge: 119.9 s at 88.2 % (job 96332) |
| **BindCraft2** | Infer | same target, binder 100 (215 tokens), `--length-bucket 0` | not measured here (see the row above) | 107.9 s (106.3-109.4), n=5 | - | **99.5 %** (84-85 s) (99.2-99.7) | 79.1 % (78.8-80.5) | job 96462; 215 padded residues -> activation checkpointing off. Before the merge: 126.0 s at 88.2 % (job 96353) |
| **BindCraft2** | Infer | same, binder 100, `--length-bucket 64` (215 -> 256 tokens) | same | 124.5 s (123.1-125.4), n=5 | **0.87x** vs the unpadded run | **99.5 %** (100-104 s) (99.0-99.8) | 82.9 % (82.0-83.7) | job 96463; 256 padded residues cross the 224 threshold, so this arm recomputes the trunk in the backward (activation checkpointing on) and fits in 80 GB. The 15.4 % of extra wall buys 19 % more tokens per step. Before the threshold was made to look at the *padded* size this setting ended in `torch.OutOfMemoryError` (38.3 GiB of capture pools; jobs 96297, 96318); before the merge it was 145.6 s at 90.4 % (job 96378) |
| **BindCraft2** | Infer | same, binder 200 (315 -> 320 tokens), `--length-bucket 64`, N=1 | not measured | 121.3 s (120.3-135.3), n=5 | - | **99.5 %** (96-101 s) (95.9-99.6; `window.py` 99.90-99.93) | 80.9 % (73.2-81.5) | job 96573, merged tree; the longest length tried. Under the old rule (threshold 320 on the *unpadded* length) 315 residues ran without checkpointing and could not fit. Before the merge: 130.0 / 131.9 s (job 96379) |
| **BindCraft2** | Infer + validation | same target, binder 60, `--length-bucket 64`, 3 design parameter sets + 2 held-out for the validation stage (`--mpnn-weights` BindCraft2's `v_48_020`, `--validation-weights` models 4 and 5), `validation_recycles` 3, **N=1** | not measured | 73.9 s (71.9-76.3), n=5: design loop 38.9 s, validation stage **4.60 s** (4.45-4.62) | - | whole command **98.8 %** (43-44 s) (97.4-99.5; `window.py` 99.31-99.64); **the validation stage's own window 97.4 %** (96.1-99.0, `steady10` 99.5-99.8) | 61.1 % (58.7-62.2) | job 96622. The refolds are CUDA graphs now (`targets.ValidationFold`): one per shape, replayed per held-out set and candidate, the set drawn by the same flat-bank copy as the design step's. Per-part: `validate.refold` 4.38 s, `validate.redesign` 0.19 s, `validate.filters` 0.021 s, `validate.write` 0.002 s. The two captures (6.5-8.1 s, `validate.fold.capture`) are taken at setup beside the weight loading, so they are outside the window. Eagerly the same stage was 24.9 s at 24.9-27.4 % (jobs 96533, 96541) |
| **BindCraft2** | Infer + validation | same, **N=2** | not measured | 117.5 s (115.3-118.6), n=5: validation stage 8.87 s for the two designs (4.32-4.45 s each) | - | whole command **99.2 %** (85-88 s) (98.9-99.4; `window.py` 99.19-99.66); **the second design's validation window 98.7 %** (93.6-99.6) | 75.5 % (74.1-76.4) | job 96623; the captures are shared by both designs, so the per-design stage cost is the replay cost alone |
| **AlphaProtein Novo** | Infer | `foldjet design generate apnovo`, random-initialised parameters (no real weights), 1000 steps, K = 8, B = 1, L = 128 / 512 | upstream JAX warm per design (jit scan, bf16, as-shipped padding to L = 512 / K = 128): L = 128 3.565 s, L = 512 5.776 s (7 warm runs, spread < 0.1 %); first call (jit + run) 73-90 s | command wall 12.2 s (11.7-13.8) at L = 128 and 13.3 s (13.2-13.5) at L = 512, n=5 each; warm 3.301 s / 4.613 s per design (head-major attention operands) | **1.08x / 1.25x** warm per design (6-7x on the command incl. upstream's jit) | 100 % (3-5 s) | 24-29 % / 34-36 % | jobs 96139, 96154; util of the FoldJet arm (`window.py`); upstream util not measured (a private JAX env, timed for the run time only); parameters random: speed does not depend on values |
| **AlphaProtein Novo** | Infer | same, batched designs: B = 8 / 16 at L = 128, B = 8 at L = 512 | same upstream rows | command wall 14.1 s (13.7-14.3) / 16.0 s (15.9-16.9) / 25.6 s (25.2-26.2), n=5 each; warm per design 0.660 / 0.472 / 2.119 s | **5.4x / 7.6x / 2.7x** warm per design | 100 % (5-17 s) | 38 / 45-49 / 66-68 % | jobs 96139, 96154; the padding of upstream is 512 whatever the design length, FoldJet pads to a multiple of 64 |
| **AlphaProtein Novo** | Infer (engine `apnovo_step` cuda backend vs the earlier pytorch path) | `foldjet design generate apnovo`, random-initialised parameters, K = 8, L = 128; B = 1 (1000 steps) and B = 8 (300 steps), warm per call | earlier pytorch path (same tree, `backend=pytorch`): 3.064 s (B = 1), 1.585 s (B = 8) | cuda backend: 2.804 s (B = 1), 1.527 s (B = 8), 3 warm repeats each | **1.084x (B = 1, same-process alternating A/B, `apk11-97234.out`) / 1.04x (B = 8)** vs the earlier path; separate-process ratio of this table row 1.093x / 1.038x | 100.00 % (11.1 s) B = 1 / 100.00 % (6.0 s) B = 8 | 74.0 % / 60.8 % | `$HOME/apk-logs/apku-97233.out` and `util_97233/` (`window.py`); the earlier path: steady 99.98 % (12.2 s) / 99.78 %, whole 50.5 % / 41.6 %; coordinates agree with the earlier path at rms 5.3e-4 (max 3.2e-3, scale 15.3), `apk11-97234.out`; one job, 3 warm repeats: the ratio is that of this job |
| **AlphaProtein Novo** | Infer (tensor-core self-attention of `apnovo_step`, long lengths) | `foldjet design generate apnovo` shapes, REAL parameters, K = 8, B = 1, 1000 steps, L = 512 / 384 / 256 | before (CUDA-core attention): 5.400 / 4.057 / 3.172 s; the opt-in Inductor path: 4.363 / 4.025 / 3.261 s; upstream JAX 5.560 / 4.690 / 3.807 s (length-sweep table) | 3.726 / 3.283 / 2.814 s, 7 warm reps each, same-process alternating A/B | **1.449x / 1.236x / 1.127x** vs before; 1.171x / 1.226x / 1.159x vs the Inductor path; **1.49x / 1.43x / 1.35x** vs upstream | 99.98-99.99 % / 99.99 % / 99.93-99.98 % | 88.9-90.1 % / 84.9-89.1 % / 85.3-86.3 % | section "AlphaProtein Novo at L = 256 / 384 / 512" below; jobs 98166 (A/B), 98171 (util), 98173 (accuracy); coordinates vs own float64 rms 8.4e-4 / 8.3e-4 / 8.2e-4, as the CUDA-core kernel |
| **AlphaProtein Novo** | Train | `foldjet design train --model apnovo --smoke-data` (synthetic chains, random init), B = 16, L = 128 bucket, K = 32 motif rows, 32 blocks (147.5 M), 4000 steps, assumed recipe | no upstream training code (the release is inference only) | 73-74 ms/step (4000-step command); same-process A/B of the captured step: 109.0 ms (first version) -> 96.3 (TF32 backward GEMMs) -> **71.6** (+ `F.layer_norm` under autograd); torch SDPA 1.01x (dropped), bf16 attention 0.95x (opt-in) | n/a (no baseline) | **98.69 %** (292.9 s) | 95.0 % | jobs 97688 (A/B, equivalence), 97696 (run, `window.py`); gradients vs fp64: rms 4.0e-4 of the norm, max 1.9e-3 of the largest (float32 floor 3.9e-4 / 1.9e-3); loss 8208 -> 2.47, recovery 5 -> 54 %, coordinate error 816 -> 485 A^2 (origin baseline 2950); synthetic set, recipe ASSUMED (see DESIGN.md "Training AlphaProtein Novo"); no custom backward kernel; real structures: 11 PDB entries, 400 steps, error 64.7 -> 13.2 A^2 (job 97722) |
| **ESM3-open** | Infer (sequence from structure) | 1utn chain A (223 res), N=32, 20 steps, release defaults, batch 16 | 6.01 s (5.92-6.03), n=5, `batch_generate` 16, in-process generate | 2.59 s (2.58-2.62), n=5, in-process incl. graph capture | **2.32x** | 99.8 % (2.2 s) (98.6-99.9) | 21.9 % (21.0-24.5) | whole-command wall 11.8 s vs 12.3 s (1.04x: ~6 s weight load + imports are in both); details in the ESM3 section |
| **ESM3-open** | Infer (sequence from structure) | same, batch 1 (sequential `generate`) | 21.90 s (21.10-22.21), n=5 | 5.14 s (5.14-5.15), n=5 | **4.26x** | 99.3 % (5.0 s) (99.0-99.5) | 37.1 % (36.8-37.6) | whole-command wall 13.8 s vs 29.1 s (2.1x) |
| **ESM3-open** | Infer (structure from sequence) | same chain's sequence, N=32, 20 steps, batch 16, + structure decoder | 6.16 s (6.06-6.50), n=5 | 2.45 s (2.43-2.61), n=5 | **2.51x** | 99.9 % (1.6 s) (99.8-100.0) | 21.0 % (18.2-22.3) | whole-command wall 11.5 s vs 13.8 s (1.20x) |
| **ESM3-open** | Infer (structure from sequence) | same, batch 1 | 21.35 s (21.13-22.33), n=5 | 5.02 s (5.01-5.03), n=5 | **4.25x** | 99.2 % (4.4 s) (99.2-99.4) | 34.8 % (34.5-35.1) | whole-command wall 13.8 s vs 28.6 s (2.1x) |
| **ESM3-open** | Infer (engine trunk ops, `esm3_trunk` cuda backend, vs the same tree's torch path) | random-initialised weights at the real sizes, L = 223, N = 32, 20 steps, batch 16, CUDA-graph forward, sequence track | torch path (`pytorch` backend): 2.2515 s (2.2245-2.2555), n=20 | cuda trunk ops: 1.0928 s (1.0835-1.0967), n=20 | **2.06x** | 99.67 % (8.6 s) | 32.5 % | `$HOME/esmc-logs/esmc_final-97147.out`; 4 of 7200 generated tokens differ between the backends (bf16 kernels); the torch arm: steady 99.81 % (17.8 s), whole 53.2 % |
| **ESM3-open** | Infer (engine trunk ops vs the torch path) | same, structure track | torch path: 1.6886 s (1.6865-1.7148), n=20 | cuda trunk ops: 1.0496 s (1.0472-1.0518), n=20 | **1.61x** | 99.55 % (8.4 s) | 31.4 % | same job; 0 of 7200 tokens differ; the torch arm: steady 99.72 % (13.6 s), whole 42.9 % |
| **ESM3-open** | Train | | not measured | not measured | not measured | not measured | not measured | no training code in the open release; none written |
| **ESM-IF1** | Infer (sequence from structure) | 4UV3 chain A (248 residues), T = 1, N = 4 / 64 / 256 sequences per call, fp32, calls pipelined (`sample_stream`) | upstream `GVPTransformerModel.sample` decodes one sequence per call: 3.563 s (3.553-3.579) at N = 4, i.e. **0.891 s per sequence** (fp32, incremental decoding, no CUDA graph) | 0.253 / 0.398 / 0.656 s per call, median of the kept repeats (spread < 0.5 %) | **14.1x / 143x / 348x** (upstream measured at N = 4 and taken as linear, which it is: one sequence per call) | **99.91 / 99.96 / 99.91 %** (2.2 / 5.2 / 8.6 s) | 37.1 / 59.4 / 72.0 % | job 96643, branch `w-if1u`, engine `e-if1u`; `window.py` over the repeats. The encoder and the cross-attention cache are captured with the step, one graph per 64-slot cache block, and call k+1 is enqueued before the designs of call k are built. Peak 1.0-2.9 GB. Whole util is low because the command is 6-12 s, mostly imports, the 1.7 GB checkpoint and capture |
| **ESM-IF1** | Infer (sequence from structure) | same, bf16 | same | 0.235 / 0.274 / 0.309 s per call | **15.2x / 208x / 738x** | **100.00 / 100.00 / 99.94 %** (3.0 / 5.6 / 6.4 s) | 48.8 / 62.5 / 63.2 % | job 96643; sequences are reproducible in bf16 (no cuDNN SDPA, the GVP aggregation as a deterministic incidence GEMM) and identical to fp32's at a fixed seed in the parity run. Without the pipelining the same arms are 0.235 / 0.274 / 0.336 s at 99.13 / 99.68 / 99.40 % (job 96642), and before the capture of the encoder N = 256 bf16 was 0.352 s at 97.1 % |
| **ESM-IF1** | Train | | not measured | not measured | not measured | not measured | not measured | inverse folding only; no training code written |
| **ProteinMPNN** | Sample | 2GFB (3464 residues), 32 sequences, batch 8, T = 0.1, `v_48_020.pt`, **RTX 5090** | 15.80 s (15.77-15.81), n=5 | 4.29 s (4.28-4.30), n=5 | **3.68x** | 98.2 % (2.5 s) (96.2-98.6) | 58.7 % (57.7-66.5) | upstream `protein_mpnn_run.py`, same structure / count / batch / temperature; upstream util: steady 63.3 % (9.9 s) / whole 50.2 %. nsys kernel union of the FoldJet arm: 97.3 % busy in the window, of which 1.0 % is the 11 gaps of 1-5 ms at the four batch boundaries and 1.5 % the 13.8 k sub-5 us gaps between the per-residue graph replays (one replay per decoded position). Second configuration: 4GYT (354 residues), 64 sequences, batch 16 — 2.87 s vs 1.87 s (**1.53x**), too short for a busy window |
| **ProteinMPNN** | Score | 2GFB, own sequence, 500 random decoding orders, **RTX 5090** | 21.66 s (21.63-21.67), n=5 | 1.78 s (1.78-1.79), n=5 | **12.2x** | **100.0 % (3.0 s) (99.7-100.0)** at 5000 orders, n=5 (500 orders: 100.0 %, 0.5 s) | 63.0 % (62.6-70.6) at 5000 orders (22.2 % (8.4-27.8) at 500) | at 500 orders the compute interval is 0.3 s, too short for a steady window, so the util is measured at 5000 orders of the same command (`--orders 5000`, wall 4.78 s (4.76-4.78), window 3.0-3.4 s; 2000 orders: 100.0 %, 1.0 s window, whole 37.5 %); the whole figure is import + weight load + capture, not GPU idle. upstream `protein_mpnn_run.py --score_only 1 --num_seq_per_target 500`; upstream util: steady 100.0 % (18.7 s) / whole 86.8 %. The FoldJet arm's GPU phase is 0.32 s of kernels, so the command is import- and weight-load-bound; this row is after the capture fix below (before it: 1.84 s, 9185 launches, 45 % kernel-union busy, no busy window at all). Second configuration: 4GYT, 200 orders — 2.15 s vs 1.58 s |
| **ProteinMPNN** | Train | 10k-token batches of the unit-DB cache (`design mpnn-train`, bf16, forward+backward in one CUDA graph per padded shape, fused Adam outside it), **A5000**, 600 steps x 5 runs | 353.7 ms/step (352.7-354.8), n=5 — the released `training/model_utils.py` as shipped (fp16 autocast, its own checkpointing, Adam), same shape 640x15 | 71.4 ms/step (71.3-71.5), n=5 at the same shape; the command's own log: 72.1 ms/step (71.2-72.4) over the run (600 steps) | **4.95x** per step | **99.6 % (47.0 s) (99.1-99.7)**, n=5, whole steady window; 99.3 % over its second half | 72.7 % (72.0-73.5) | the released training script's data pipeline (`pdb_2021aug02`) is not on this cluster, so the speedup is the step at matched shapes, not its command. Capture cost is moved out of the steps: the training bucket is 128 tokens (32 padded shapes up to 4096; it was 64 with 59 shapes hit in 600 steps) and `design mpnn-train` captures all 32 graphs (one warm-up pass, one capture, one replay each, 9.4 s) before the first step (2.1 s: one eager warm-up of the first shape, the other 31 captured straight with the allocator cache kept, no per-shape replay; it was 9.4 s with a warm-up and a replay of each), `torch.compile` is off by default (it retraced each shape, 14 s for the first and 1.5 s each after, and only the first 8 shapes ever got compiled, dynamo's cache limit; it also made the first window 87 %). The window definition is unchanged; the capture loop now launches no GPU work, so it lies before the window (the earlier 98.5 % median / 97.0 % worst had it inside; whole util is lower than before because the warm-up and replay GPU time that trained nothing is gone). Command log 72.4 ms/step (71.9-72.6). The step is 1.2 % slower than before (72.1 vs 71.3 ms: 128-padding, no compile). Loss / gradient equivalence of the new path against the old one (bucket 64, compile, on-demand capture; noise and dropout 0, 4 real batches, fp64 pytorch reference): gradient rms 8.4e-3 / max 6.4-6.8e-3 vs the reference for both, new-vs-old rms 6.4e-4 - 1.0e-3 (the bf16 noise floor), summed loss within 6e-5 relative. Loader wait 1.2-1.5 % of the step time. L = 256, B = 39: released 359.9 vs FoldJet 74.5 ms (**4.83x**). On the 5090 the same shape is 148.3 vs 17.3 ms (**8.6x**), but that card has no training cache, so only the step was measured there |
| **LigandMPNN** | Sample | 2GFB with its ligand, 32 sequences, batch 8, T = 0.1, `ligandmpnn_v_32_010_25.pt`, **RTX 5090** | 17.82 s (17.78-17.93), n=5 | 4.40 s (4.34-4.41), n=5 | **4.05x** | 98.4 % (2.5 s) (96.0-100.0) | 57.7 % (56.1-61.2) | upstream `run.py --model_type ligand_mpnn`, 4 batches of 8; upstream util: steady 91.0 % (0.5 s) / whole 28.4 %. nsys kernel union of the FoldJet arm: 97.2 % busy (same two causes as ProteinMPNN Sample). Second configuration: 4GYT, 64 sequences, batch 16 — 3.52 s vs 1.93 s (**1.82x**) |
| **LigandMPNN** | Score | 2GFB with its ligand, own sequence, 500 random decoding orders, **RTX 5090** | 40.50 s (39.98-41.64), n=5 | 1.86 s (1.78-1.86), n=5 | **21.8x** | **100.0 % (2.5 s) (100.0-100.0)** at 5000 orders, n=5 (500 orders: GPU phase 0.26 s, under the busy-run rule, no window) | 60.2 % (59.4-62.7) at 5000 orders (15.5 % (0.3-22.2) at 500) | measured at 5000 orders of the same command (`--orders 5000`, wall 4.24 s (4.23-4.26), window 2.0-2.5 s; 2000 orders: 100.0 %, 1.0 s window, whole 37.9 %); the whole figure is import + weight load + capture, not GPU idle. upstream `score.py --autoregressive_score 1 --number_of_batches 500`; upstream util: steady 100.0 % (32.0 s) / whole 78.8 %. Second configuration: 4GYT, 200 orders — 3.01 s vs 1.73 s |
| **LigandMPNN** | Train | 10k-token batches of the ligand cache (`design mpnn-train --model ligand`), **A5000**, 300 steps x 5 runs | not measured at 10k tokens: the released module's training step runs out of memory on the A5000 (24 GB) at 640x15 and at 256x39, asking for 2.9 GiB more than is left; ours peaks at 7.9 GiB there. At the batches the released arm does fit: 134.1 ms/step (134.0-134.3) at 2048 tokens and 168.9 ms (168.7-169.1) at 2560, n=5 | 240.0 ms/step (239.6-240.2), n=5 at 10k tokens (peak 7.9 GiB); the command's own log 247.9 ms/step (247.4-248.6) over the run (300 steps); 48.9 ms (48.7-48.9) at 2048 tokens, 61.6 ms at 2560 | **2.74x** at 2048 and at 2560 tokens (the only batches both sides fit) | **99.0 % (83.9 s) (98.8-99.0)**, n=5, whole steady window (98 % bar reached); 98.6 % over its second half | 44.1 % (44.1-44.3) | the released arm is LigandMPNN's own teacher-forced `score` (the release ships no training script), fp16 autocast + Adam. Loader wait 0.9-1.1 %. Same change as ProteinMPNN Train (bucket 128, 32 graphs precaptured before the first step, no compile; the ligand precapture is now 4.0 s (3.8-4.2) and GPU-free: one eager warm-up of the first shape, the other 31 shapes captured straight with the allocator cache kept (`release_cache=False`), no replay. It was 25.7 s of warm-up + capture + replay at ~85 % duty inside the window; measured by phase per shape: warm-up 0.2-0.27 s GPU, capture 0.3 s host with the GPU idle, replay 0.2-0.25 s GPU. Whole util is lower (44.1 vs 49.4 %) because the GPU work that trained nothing is gone and the 97 s cache load dominates the whole command. Step 247.6 ms (245.9-247.7), unchanged. 5 runs, median; 1 s timeline: first 30 s of the window 99.0 %, rest 98.7 %). Before: 88.7 % / 45.5 %. Equivalence (re-run on the new precapture; ligand, noise and dropout 0, 4 real batches, fp64 pytorch reference): gradient rms 8.2-8.7e-3 for the new path (the old compiled path 8.7-9.7e-3), new-vs-old rms 4.6e-3 - 5.3e-3, max 4.1e-3 - 6.3e-3 (the old path's compile is the larger deviation from the reference) |

## Method and caveats

* One job per row; both arms of a pair in the same job (same node, same GPU). Repeats: 7 runs per arm, first two dropped
  (n=5 warm). AE: 7 runs at each of 80 and 320 steps. BoltzGen Train: 160 micro-batches per run, 155 warm, two runs per arm
  (fewer than 5 runs, but 155 warm micro-batches each). BindCraft: 7 runs. PXDesign Train (smoke): 3 runs; PXDesign Train (78 shards): 2 runs x 58 warm steps; BoltzDesign1 and ef2inv: one run each (the repeat jobs never got a GPU slot).
* Speedup = upstream median / FoldJet median of the command wall (training: per step or micro-batch where stated).
* Several FoldJet commands are short (PXDesign 7.9 s), so "steady" is a window of a few seconds and "whole" is dominated by
  start-up; both are given because both were asked for.
* Not comparable columns of the old table (`L = 256 / 384 / 512`) are gone: the configs above are single targets.
* The MPNN rows are not on the H100: ProteinMPNN and LigandMPNN run on the RTX 5090 and the A5000 only, so Sample and Score are
  the 5090 (`cssb-rtx`, which has both released upstreams and no queue) and Train is the A5000 (the training caches are there).
  Their kernels are Triton on every card, by design, so "Triton connected" is the expected backend of these rows.

## Defects found while measuring

* `foldjet design pxdesign-build-data` failed for every entry (`AtomArray.from_table` does not exist, left by c2628a2): fixed by reading the
  native `AtomTable` directly (tests/design/test_pxdesign_build_data.py); 150 entries tried, 78 shards written (the rest has no
  protein-protein interface of the required size).
* `design hallucinate boltzdesign1` needs the converted Boltz-2 checkpoint (`--weights ~/.cache/foldforge/checkpoints/boltz2/boltz2.miniworld.pt`, from `foldjet weights`) and `lmdb` + the CCD lmdb (the `foldjet` pixi env has both; `bd1-env` has neither). `ef2inv` ran into three defects at `design` HEAD, fixed here: the family refuses a fold without its language model (the ESM-C pair is now computed per binder through the release shim), the loop assumed 128 distogram bins while the registry's `esmfold2-fast` head has 64 (bins are read off `distogram_head.breaks`: 2.31-21.69 A); and the step is now one CUDA graph: `ef2inv_device.DeviceComplex` builds the binder's features (per-amino-acid atom tables, the atom-attention gathers as scatters by atom rank) and the ESM-C input on the device from the argmax, with the family's input conventions applied (the release's reference conformers, no terminal OXT, the self-MSA once), `--no-graph` keeps the host-featurised eager step. Known and not changed here: the pseudo-perplexity term's `ESMCForMaskedLM.from_pretrained(esmc)` leaves the weights at their random initialisation (the loader's own warning lists every `esmc.*` key as newly initialised; `modules/language_model._load_esmc_weights` documents why).
* PXDesign / BoltzGen native AF3 backends (`--spec/--weights/--out`) removed: the mapping to `protenix1` / `boltz2` was wrong, not only unconverted. `pxdesign_v0.1.0.pt` = condition embedder + Protenix diffusion module (732 tensors, 139.0 M parameters, no trunk); `boltzgen1_diverse.ckpt` = BoltzGen's own design model (4739 tensors, 496.5 M parameters: contact conditioning, design-mask and binding-type embeddings, bfactor module). Neither is a folding checkpoint, and folding a poly-G binder with a folding model is not design. They run through their own command line (`design generate pxdesign|boltzgen -- ...`, rows above); `design generate pxdesign --spec ...` now says so. A trunk-less PXDesign family (new architecture, converter, native design featurizer) would be new work.

## Logs (`$HOME/fj-w-fix2-logs/`; rows marked `fj-w-weights-logs` are under `$HOME/fj-w-weights-logs/`)

| Row | Job log | Per-run data |
|---|---|---|
| PXDesign Infer + deterministic pre/new check | `fjf2_px_93457.log` | `px_93457/` (`*.smi.csv`, `o_*`) |
| RFD4 Infer | `fjf2_rfd_93459.log` | `rfd_93459/` |
| BoltzGen Infer | `fjf2_bg_93458.log` | `bg_93458/` |
| BoltzGen Train | `fjf2_bgt_93460.log` | `bgt_93460/` |
| PXDesign Train | `fjf2_pxt_93466.log` | `pxt_93466/` |
| RFD4 AE Train | `fjf2_ae2_93484.log` (first, shorter pass: `fjf2_ae_93467.log`) | `ae_93484/` |
| BindCraft | `fjf2_hall_bc_93462.log` | `hall_bc_93462/` |
| BoltzDesign1 (FoldJet smoke, 2 designs) | `$HOME/fj-w-weights-logs/fjw_s_bd1_93549.log` | `hall_bd1_93549/` |
| BoltzDesign1 upstream (crashed after the design loop) | `$HOME/fj-w-weights-logs/fjw_bd1up_93583.log` | `bd1up_93583/` |
| ef2inv (FoldJet smoke, 2 designs) | `$HOME/fj-w-weights-logs/fjw_s_ef2_93584.log` | `hall_ef2_93584/` |
| PXDesign Train, 78 real shards | `$HOME/fj-w-weights-logs/fjw_pxt_93548.log` | `pxt_93548/`, shards `pxshards/` (build log `fjw_pxb_93532.log`) |
| Weight-format checks (PXDesign / BoltzGen checkpoints) | `fjw_keys_93541.log`, `fjw_keys2_93551.log`, `fjw_shapes_93578.log` | |
| FOLDJET_* env switches on H100 | `fjf2_i2_93461.log` | |
| BindCraft2 `--length-bucket` 0 vs 64, merged tree `35c8d36` (2026-12-21, branch `int-newmodels`) | binder 60: `$HOME/fj-int-bench/bc2k_b0_L60_96460.log`, `bc2k_b64_L60_96461.log`; binder 100: `bc2k_b0_L100_96462.log`, `bc2k_b64_L100_96463.log` | `$HOME/fj-int-bench/bench_b*_*/` |
| BindCraft2 validation stage with the refolds captured, and binder 200 on the merged tree (2026-12-21) | `$HOME/fj-int-bench/bc2p_val_n1_96622.log`, `bc2p_val_n2_96623.log`, `bc2g_b64_L200_96573.log`; the per-stage windows `bc2p_valutil_96661.log`; the eager stage it replaces `bc2k_val_L60_96533.log`, `bc2k_val2_L60_96541.log` (windows `bc2k_valutil_96537.log`, `bc2k_valutil2_96550.log`), and the first captured version, before the captures were moved to setup, `bc2g_val_n1_96571.log`, `bc2g_val_n2_96572.log` (windows `bc2g_valutil_96614.log`) | `$HOME/fj-int-bench/val_b64_*/` |
| The same four arms before the `w-bc2k` merge, and binder 200 (2026-12-20) | `bc2_b0_L60_96333.log`, `bc2_b64_L60_96332.log`, `bc2n_b0_L100_96353.log`, `bc2n_b64_L100b_96378.log`, `bc2n_b64_L200_96379.log`; the out-of-memory runs before the checkpointing threshold was fixed: `bc2_b64_96297.log`, `bc2_b64_w3_96318.log` | `$HOME/fj-int-bench/bench_b*_*/` |
| BindCraft2: is the padded run's coordinate move the padding's? | `$HOME/fj-int-bench/bc2_flip_96316.log` (`$HOME/fj-bc2-flip.py`) | |

Tools: `tools/design_measure/` (`common.sh`, `util.py`, `summ.py`, `cifcheck.py`); job scripts `*.sbatch` next to the logs.

## Length sweep L = 256 / 384 / 512 of the new design models (2026-12-21, H100 node02, branch `w-meas2`; logs `$HOME/meas2/logs/`)

One H100 per job; FoldJet tree `design` 781eea9 (jobs before the 781eea9 merge ran `ade2775`: the `src/` is identical, only docs and `stepu.py` differ), engine `fb88ffb98`. Steady = `window.py` `wsteady`
(first to last run of >= 5 consecutive >= 90 % 100 ms samples of `nvidia-smi`, nothing cut inside), whole = process start to end (`util.py`), both of the **FoldJet arm**; medians of the kept
repeats (cold and 2nd dropped), spread = min-max. Backend lines are in the logs: no Triton in any engine run (AP-novo `cuda`, ESM-IF1 decoding step `cuda`, ESM3 `trunk=cuda x 345, encoder=cuda x 8,
decoder=cuda x 214 ... Triton: none`, BindCraft2 `TriangleMultiplicationAF2/TriangleAttentionAF2/TransitionAF2/IPA = cuda`, `OuterProductMean = pytorch`, the MSA attentions = `upstream`). Scripts: `tools/design_measure/meas2/`.

| Model | Mode | L | Speedup | Upstream | FoldJet | Steady | Whole | Tool / log |
|---|---|---:|---:|---|---|---:|---:|---|
| **AlphaProtein Novo** | Infer, B = 1, K = 8, 1000 steps | 256 | **1.20x** | 3.807 s (3.804-3.809), n=6 (JAX jit scan, bf16, as released) | 3.18 s (3.176-3.188), n=14 | **99.99 %** (28.8 s) | 82.8-86.9 % | `m2_apn_97933.log` |
| | | 384 | **1.15x** | 4.690 s (4.687-4.692), n=6 | 4.07 s (4.069-4.287), n=14 | **99.98-99.99 %** (37.0-37.7 s) | 89.4-90.1 % | same |
| | | 512 | **1.03x** | 5.560 s (5.553-5.564), n=6 | 5.42 s (5.418-5.451), n=14 | **99.99-100.0 %** (48.8-49.1 s) | 92.1-92.5 % | same |
| **BindCraft2** | Infer (binder design, trajectory only, 5 AF2-multimer sets, `--length-bucket 0`), L = hPDL1 (115) + binder | 256 (binder 141, N=2) | **2.04x** | 254.8 s (252.7-254.8), n=3 of 5 runs (upstream `bindcraft design --core benchmark`) | 125.1 s (123.6-125.7), n=5 of 7 | **99.72 %** (100 s) | 82.4 % (80.8-82.7) | `m2_bc2_{new,up}_L256_9792{7,8}.log` |
| | | 384 (binder 269, N=1) | **2.19x** | 270.4 s (269.5-271.2), n=2 of 4 | 123.4 s (123.2-127.8), n=5 of 7 | **99.93 %** (99 s) | 82.4 % (79.3-83.1) | `..._L384_9792{9,30}.log` |
| | | 512 (binder 397, N=1) | **2.19x** | 407.5 s (406.4-408.6), n=2 of 3 | 186.5 s (185.0-189.2), n=4 of 6 | **96.84 %** (171 s) (94.9-97.0) **< 98 %** | 89.4 % (88.0-90.0) | `..._L512_9793{1,2}.log` |
| | | **after `w-bc2u`** (2026-12-21): 256 / 384 / 512 | - | - | 256: 118.7 s (118.2-119.5), n=3; 384: 118.5 s (118.4-119.0), n=3; 512: 184.6 s (184.1-184.8), n=3 (a 4th rep, 240.5 s, ran on a disturbed node and is left out) | 256: **99.72 %** (99 s); 384: **99.92 %** (98 s); 512: **96.93 %** (168 s) (96.88-96.97) **< 98 %** | 256: 84.1 % (83.5-84.2); 384: 83.7 % (83.5-84.2); 512: 89.0 % (88.9-89.3) | `$HOME/bc2u/logs/bc2u_b_L{256,384,512}_9818*.log`, `98132`; cause of the 512 shortfall: 4.9 s of the 168 s window is the host recording of three CUDA graphs (see the note under the table) |
| **ESM3-open** | Infer, sequence from structure, N=32, 20 steps, batch 16, bf16 as shipped (`esm` package `batch_generate`) | 256 | **4.53x** (in-process) | 7.07 s (6.87-7.41), n=5 | 1.56 s (1.56-1.66), n=5 | **98.71 %** (1.4 s) | 13.8 % (12.9-14.7) | `m2_esm3_L256_97971.log` |
| | | 384 | **4.00x** | 9.31 s (8.93-9.57), n=5 | 2.33 s (2.32-2.34), n=5 | **99.00 %** (2.2 s) | 19.7 % (18.8-20.0) | `..._L384_97972.log` |
| | | 512 | **3.54x** | 11.00 s (10.93-11.32), n=5 | 3.11 s (3.11-3.12), n=5 | **99.27 %** (3.0 s) | 23.7 % (20.6-25.1) | `..._L512_97973.log` |
| **ESM3-open** | same, **N=256** (realistic run length; FoldJet only) | 256 / 384 / 512 | not run upstream | 11.65 / 17.65 / 23.65 s in-process | wall 22.8 / 28.9 / 34.6 s | **99.69 / 99.73 / 99.84 %** (11.2 / 17.4 / 23.4 s) | **51.3 / 62.9 / 68.8 %** (n=2 kept of 4) | same logs (`FJ256`) |
| **ESM-IF1** | Infer, fp32, per call, calls pipelined, N = 4 / 64 / 256 sequences per call | 256 | **13.6x / 139x / 368x** | 3.448 s per N=4 call = 0.862 s per sequence (one sequence per call; N=64 / 256 taken linear), n=5 | 0.253 / 0.398 / 0.599 s per call, n=10 | **100.0 / 100.0 / 100.0 %** (3.2 / 5.2 / 7.8 s) | 46.7 / 61.6 / 70.6 % | `m2_if1_L256_97959.log` |
| | | 384 | **12.5x / 130x / 338x** | 5.295 s per N=4 call = 1.324 s per sequence | 0.422 / 0.654 / 1.003 s per call | **100.0 / 99.95 / 100.0 %** (5.4 / 8.4 / 13.0 s) | 63.5 / 73.8 / 80.6 % | `..._L384_97960.log` |
| | | 512 | **11.2x / 122x / 303x** | 7.000 s per N=4 call = 1.750 s per sequence | 0.626 / 0.920 / 1.480 s per call | **99.80 / 99.98 / 99.97 %** (8.2 / 11.8 / 19.1 s) | 69.8 / 75.4 / 83.9 % | `..._L512_97961.log` |
| | bf16 | 256 | **17.5x / 262x / 847x** | same | 0.197 / 0.211 / 0.260 s per call, n=10 / 18 / 18 | **100.0 / 100.0 / 99.89 %** (2.4 / 4.4 / 5.4 s) | 44.8 / 58.5 / 64.2 % | same |
| | | 384 | **16.7x / 245x / 795x** | same | 0.317 / 0.346 / 0.426 s per call | **100.0 / 100.0 / 99.93 %** (4.2 / 7.2 / 9.0 s) | 56.6 / 67.9 / 73.3 % | same |
| | | 512 | **15.3x / 226x / 670x** | same | 0.458 / 0.495 / 0.668 s per call | **100.0 / 100.0 / 100.0 %** (5.8 / 10.2 / 14.0 s) | 61.0 / 74.1 / 79.1 % | same |

Inputs and method. **AP-novo**: the shapes of the existing AP-novo rows (padded length L, K = 8 motif rows, 10 fixed residues, 3 ligand-style rows, coordinates random), speed does not depend on the values; both arms
load the same REAL parameters (`~/apn-private/refdata_real/params.npz`, converted from the released weights, never copied or committed). Upstream = `tools/design_measure/apnovo_reference/time_upstream.py` in the JAX
env: `jit(sample_trajectory)`, first call (jit + run) 75.2 / 75.2 / 93.6 s dropped, 7 timed calls, the 1st of them also dropped. FoldJet = `cuda` backend of `apnovo_step`, CUDA graph, two processes of 8 calls each, the
cold and the 1st warm call of each dropped. Different processes (JAX and torch cannot share one), same job, same card. The FoldJet level moves between jobs by up to 7 % at one length (L = 256: 3.18 s here and 3.41 s
in the later job `m2_apn2_98003`; L = 384: 4.07 s and 4.29 s, both seen inside one process; L = 512: 5.42 s and 5.61 s), so read **1.03-1.20x** as the honest range at L = 512 down to 256 and the table's medians as that job's.
**At L = 512 the shipped `cuda` backend is slower than the opt-in Inductor path of the same tree**: `--compile` (pytorch backend + `torch.compile`, Triton, experiment only) 4.35 and 4.62 s in its two processes (build 3.3 s, first call 20 s)
vs `cuda` 5.61 s in the same job (`m2_apn3_98027.log`), vs the uncompiled pytorch backend 9.8-10.7 s (`m2_apn2_98003.log`); against upstream that would be 1.20-1.28x. The earlier row's 4.613 s at L = 512 is that compile path.
The cuda backend's step was not yet at its best above L = 256 when these rows were measured; the section "AlphaProtein Novo at L = 256 / 384 / 512: the self-attention on the tensor cores" below supersedes the cuda column (3.73 / 3.28 / 2.81 s at L = 512 / 384 / 256).
**BindCraft2**: upstream = the `bindcraft design` JAX run of `~/ext/bc2` (`settings` = `up_settings.json`: trajectory only, thresholds 0, `binder_lengths [B, B]`, `max_trajectories` N), FoldJet = `foldjet design hallucinate bindcraft2`

**BindCraft2 at L = 512 (2026-12-21, `w-bc2u`)**: the steady window of `window.py` starts at the first run of busy samples, which at L = 512 is the tail of the first eager warm-up step; from there to the first replay the card idles while the host records the three CUDA graphs (gradient step with dropout, gradient step without, one-sequence predict; about 1.6 s each at 512, 4.9 s in all = 2.9 % of the 168 s window), and that is the whole 3 % of samples below 50 %. At L = 256 / 384 no busy run starts before the captures, so the window starts after them. The loop itself is 99.9 % busy at 512. Two changes keep the trajectories bit-identical (same loss, sequence and pLDDT) and cut 2.4 s (512) and 5 s (256, 384) off the wall: only the first gradient capture runs an eager warm-up step (a first capture without it fails: `get_chi_atom_indices` copies a CPU tensor during the capture), and the predict capture runs none. 98 % at 512 stays open: it needs the host cost of recording a graph (about 1.6 s each through Python launches of the engine kernels) cut by about a third.
with the same 5 AF2-multimer parameter sets, `--length-bucket 0` (141, 269 and 397 residues + the 115 of hPDL1 are exactly 256 / 384 / 512 tokens), N designs. Walls are of the **whole command incl. upstream's JAX jit
and FoldJet's graph capture**; the arms ran as two simultaneous jobs on node02 (JAX and torch envs, one card each), not alternating in one process. N = 2 at L = 256, N = 1 at 384 / 512 (time limit), so the walls
are not comparable across L; the speedup is per row. n is small for upstream (252-480 s per run, 25 min limit; the budget guard stopped the loop): 5 / 4 / 3 runs, 3 / 2 / 2 kept. The FoldJet L = 512 job was
preempted by the scheduler after run 6 (rc 0 for the six that ended). Upstream's own util (window metric): steady 84.3 / 89.2 / 92.9 %, whole 75.5 / 78.7 / 85.6 %.
**The L = 512 FoldJet steady util, 96.8 %, is below the 98 % target**: 3 % of the samples inside the window are < 50 % and one 1-s bin is idle; not investigated.
**ESM3**: FoldJet `foldjet design generate esm3 --structure ... --generate sequence --num N --batch-size 16 --accept-terms`; upstream = the `esm` package's `ESM3_sm_open_v0` in bf16, `batch_generate` 16 (`bench_up2.py`, one process per
repeat, 7 repeats, cold + 2nd dropped); the same input for both: **chain A of 1AO6 (human serum albumin, 578 residues with a complete backbone) cropped to its first 256 / 384 / 512 residues**
(`$HOME/meas2/pdb/hsa_L*.pdb`, RCSB download). In-process = the generate call (FoldJet's includes its graph capture); the command wall is dominated by the ~6 s weight load and imports (upstream 14.3 / 16.9 / 18.2 s vs FoldJet
11.8 / 12.3 / 13.7 s, 1.21x / 1.37x / 1.33x), so whole util is low at N = 32; at **N = 256** the whole-command util is 51-69 % (weights and graph capture are 12-15 s of 23-35 s). Upstream's window util: no 5-sample
busy run at 256 / 384, 71.7 % at 512. Only the N = 32 batch-16 pair was run (not batch 1, not N = 256 upstream).
**ESM-IF1**: `esmif1_b2.py` = `esmif1_bench.py` with a backend line (fair-esm `GVPTransformerModel.sample`, `esm` + biotite from `~/ext/esmif1-upstream` and `~/ext/esmif1-pkgs`, fp32 incremental decoding, one sequence per call) vs
`Sampler.sample_stream` (calls pipelined, one CUDA graph per 64-slot cache block), same checkpoint, T = 1, same 1AO6 chain A crops (first 256 / 384 / 512 residues). Upstream measured at N = 4 (7 repeats, 5 kept) and taken as
linear in N, which it is. Util is one process per cell (n = 1, `window.py`), not repeated; the `N = 256` fp32 median hides a bimodal call time (pipelined results arrive in pairs: min 0.145 / 0.172 / 0.199 s).

## AlphaProtein Novo at L = 256 / 384 / 512: the self-attention on the tensor cores (2026-12-21, H100 node02, branches `w-apl` / `e-apl`; logs `$HOME/apl/logs/`)

Why: in the length sweep above the `cuda` backend was slower than the opt-in Inductor path at L = 512 (5.42-5.61 s vs 4.35-4.62 s) and only 1.03x faster than upstream there. Profile first (torch profiler, one eager
step after the capture, `apl_prof_98036.log`, `prof.py`): at L = 512 the engine's CUDA-core self-attention (`attn_k`) was **2.10 ms of 5.85 ms** kernel time per step (32 launches x 66 us, ~4 TFLOP/s), the
GEMMs 1.9 ms (cuBLASLt TF32, 64x64 / 64x128 / 128x64 tiles, 8-11 us each), the three modulation kernels 0.43 ms, the pair-logit kernel 0.28 ms, the per-block modulation GEMM 0.25 ms. The SDPA path never ran
(B x L = 512 rows is the threshold, not above it), bias and mask handling were not the cost. Change: `attn_tc_k` (`kernels/apnovo_step/step.cu`), same numerics, `Q K^T` and `P V` on the tensor cores (fp32 softmax
weights split into two bfloat16 for `P V`), keys split over 8 warps, bias and query fragments loaded before the K / V staging (details in `docs/version_history/modules.apnovo.md` of the engine).

Same-process alternating A/B (`tools/design_measure/meas2/apnovo_ab.py`, job 98166 `apl_ab_98166.log`): B = 1, K = 8, 1000 steps, the REAL parameters (`refdata_real`, converted from the released weights, never copied or
committed), CUDA graph, 9 repetitions per arm, cold and 2nd dropped, 7 kept; every rep runs the 4 arms in turn. Upstream = the JAX numbers of the length-sweep table above (3.807 / 4.690 / 5.560 s, not re-measured in this job).

| L | Upstream JAX | `cuda` before (CUDA-core attention) | `cuda` now | now / before | Inductor `--compile` path, same process | now / compile | now / upstream | steady util | whole util |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 3.807 s | 3.172 s (3.170-3.172) | **2.814 s** (2.813-2.823) | **1.127x** (1.123-1.128) | 3.261 s (3.260-3.264) | **1.159x** | **1.35x** | **99.93-99.98 %** (25-27 s) | 85.3-86.3 % |
| 384 | 4.690 s | 4.057 s (4.056-4.059) | **3.283 s** (3.282-3.286) | **1.236x** (1.235-1.236) | 4.025 s (4.025-4.026) | **1.226x** | **1.43x** | **99.99 %** (30-31 s) | 84.9-89.1 % |
| 512 | 5.560 s | 5.400 s (5.399-5.401) | **3.726 s** (3.722-3.727) | **1.449x** (1.449-1.451) | 4.363 s (4.360-4.364) | **1.171x** | **1.49x** | **99.98-99.99 %** (33-35 s) | 88.9-90.1 % |

Util: `window.py` steady window and the whole command, `apnovo_b2.py` with 8 warm calls, 3 processes per length (`apl_util_98171.log`, `$HOME/apl/util_98171/`); the whole-command value is
low because the 8 calls sit between a ~12 s start (imports, build, capture) and the exit, as in the table above. The warm time of one process moves between jobs and inside one job (L = 384: 3.277 s in the first process,
3.497 s in the next two; L = 512: 3.944 / 3.736 / 3.735 s): the table's A/B medians are the same-process numbers, the per-process warm times of the util runs give 1.35x (L = 256), 1.34-1.43x (384), 1.41-1.49x (512) against the
same upstream numbers. Launch shapes of the attention kernel measured per call (graph-replayed): 4 warps / 8 warps / two row tiles per warp / 16 warps = L = 512 13.4 / 10.4 / 16.0 / 14.6 us, L = 384 11.2 / 8.8 / 13.5 / (8.8),
L = 256 7.3 / 5.4 / 9.1 / 5.2 us; the CUDA-core kernel 62.4 / 29.6 / 16.9 us (`apl_chk_98144.log`). Per-step region times after the first version of the kernel (4 warps, `apnovo_regions.py`, `apl_prof2_98099.log`, L = 512):
conditioning embeddings 707 us, per-block modulation GEMM + motif-row keys 532 us, 32 blocks 2413 us, head 76 us, i.e. **1.24 ms (33 %) of the step is before the first block** and is the next target
(the pair-logit kernel is 285 us of it at ~9 TFLOP/s fp32, the motif-row keys are ~280 us of tiny kernels).

Accuracy (rms / max of the difference to our float64 network, `apnovo_attn_acc.py`, `apl_acc_rnd_98173.log`, the random-initialised parameters of `apnovo_parity.py` as the earlier AP-novo rows): L = 100 (the shape that keeps the
CUDA-core kernel) coordinates 6.37e-4 / 4.34e-3 (unchanged from before); at L = 256 / 384 / 512 coordinates **8.17e-4 / 8.29e-4 / 8.39e-4** rms and 7.76e-3 / 5.38e-3 / 6.01e-3 max with the tensor-core kernel against 8.10e-4 /
8.28e-4 / 8.44e-4 and 6.79e-3 / 5.63e-3 / 6.40e-3 with the CUDA-core one (the `pytorch` backend: 8.16e-4 / 8.26e-4 / 8.50e-4), aatype logits 1.03e-3 / 1.03e-3 / 1.05e-3 (1.02e-3 / 1.02e-3 / 1.06e-3), motif logits likewise;
the two kernels differ from each other by coordinates rms 3.6e-4 (max 3.1e-3): the bfloat16 rounding of the attention average flips on a few elements. With the REAL parameters (`apl_acc_98165.log`) every arm, including the
`pytorch` backend, is 0.3-1.9 rms / 6.7-33 max away from the float64 network on coordinates of scale 18-37 (the real network amplifies bf16 attention noise over 32 blocks); the tensor-core kernel is within the
CUDA-core one there (L = 256 / 384 / 512 rms 1.89 / 1.55 / 1.23 vs 1.66 / 1.51 / 1.23), so the accuracy standard (not worse than the current) holds; this is not a fixed-point statement about the real weights.

Measured and not kept: the conditioning branches (pair-logit kernel, per-block modulation GEMM, motif-row keys) on side streams inside the captured graph, **1.009x / 1.011x** at L = 512 / 384 (same-process A/B, job 98145,
`tc1` vs `tc1-ov0`), below the 1.05x bar; not in the code. Not measured: upstream JAX in this job; B > 1; A100 / 5090 / B200 (the kernel builds for sm80 / sm90 / sm100 like the extension, not run there).

## ESM3-open Infer (2026-12-20, H100 node02, branch `w-esm3`; logs `$HOME/esm3-work/logs/esm3_bench_{95783,95812,95836,95837}.log`, per-run logs `$HOME/esm3-work/bench_*`)

Three arms per mode, 7 repeats each, cold and 2nd dropped, n=5 warm: upstream sequential `generate` (batch 1), upstream
`batch_generate` (batch 16), FoldJet (batch 16 and batch 1, same designs/steps/release-default sampler). Every repeat is a new
process. "In-process" is the time of the generate call itself (upstream `generate` print; FoldJet `esm3: ... in X s`, which
includes its graph capture), "wall" is the whole command (process start to end, 6 s of it weight load in both). Steady util =
`tools/design_measure/window.py` `wsteady` (window of >= 5 consecutive >= 90 % samples, its length in brackets); the upstream
steady numbers are the older `util.py` 1 s-bin metric, because no window of 5 consecutive 90 % samples exists in its runs.

| mode, N=32 | arm | in-process (s) | wall (s) | steady util (%) | whole util (%) |
|---|---|---:|---:|---:|---:|
| sequence from structure | upstream `generate` | 21.90 (21.10-22.21) | 29.1 (27.8-30.5) | 48.1 (46.8-49.5) | 33.5 (32.2-35.5) |
| | upstream `batch_generate` 16 | 6.01 (5.92-6.03) | 12.3 (12.1-12.5) | 55.3 (53.8-57.0) | 25.7 (25.1-26.3) |
| | FoldJet batch 1 | 5.14 (5.14-5.15) | 13.8 (13.8-13.9) | 99.3 (99.0-99.5), 5.0 s | 37.1 (36.8-37.6) |
| | FoldJet batch 16 | 2.59 (2.58-2.62) | 11.8 (10.9-12.3) | 99.8 (98.6-99.9), 2.2 s | 21.9 (21.0-24.5) |
| structure from sequence | upstream `generate` | 21.35 (21.13-22.33) | 28.6 (28.0-30.1) | 50.0 (0-50.5) | 33.0 (32.0-34.3) |
| | upstream `batch_generate` 16 | 6.16 (6.06-6.50) | 13.8 (13.2-16.0) | 49.4 (45.5-52.9) | 22.0 (18.3-22.3) |
| | FoldJet batch 1 | 5.02 (5.01-5.03) | 13.8 (13.8-13.9) | 99.2 (99.2-99.4), 4.4 s | 34.8 (34.5-35.1) |
| | FoldJet batch 16 | 2.45 (2.43-2.61) | 11.5 (10.7-12.8) | 99.9 (99.8-100.0), 1.6 s | 21.0 (18.2-22.3) |

Equal-batch speedups (in-process): 16 vs 16 **2.32x** (sequence) / **2.51x** (structure); 1 vs 1 **4.26x** / **4.25x**. Wall: the
~6 s weight load plus imports are common to both sides, so the whole-command ratio is 1.04x / 1.20x at batch 16 and 2.1x / 2.1x
at batch 1; with N=32 the steady windows are only 1.6-5 s long and whole util is low because load and imports are 50 % of the
command. A longer run (larger N) would raise whole util; not measured. Caveats: the in-process FoldJet time includes the
graph capture (cold in every process); the upstream steady figure is not the window metric; upstream runs bf16 with its own
sampler and RNG, so the designs are not the same samples (the check of the logits and of greedy decoding is in DESIGN.md).

Defect found while measuring (fixed before the rows above): the first FoldJet version took 16.3 s for the same sequence run
(batch 16) because `torch.cdist`'s direct kernel was 87 % of the step (88 ms per call, 4 calls per step); three coordinate-wise
differences give the same direct distances.

### More modes and larger N (same method; logs `$HOME/esm3-work/logs/esm3_bench_{95964,95995,95996,96005,...}.log`)

Same designs/steps as above (1utn chain A, N=32, 20 steps for the prompt modes; `free` = length 150, sequence then structure; `func` = function
annotation of the chain's sequence, 8 steps, plus the function decoder). n=5 warm medians. FoldJet steady = `wsteady`; upstream steady = `util.py`.

| mode, N=32 | arm | in-process (s) | wall (s) | steady util (%) | whole util (%) |
|---|---|---:|---:|---:|---:|
| free generation | upstream `generate` | 38.33 (36.40-39.79) | 45.2 | 49.3 | 39.2 |
| | upstream `batch_generate` 16 | 7.52 (7.47-8.19) | 14.6 | 54.3 | 27.7 |
| | FoldJet batch 1 | 8.85 (8.65-9.12) | 17.6 | 98.4, 8.2 s | 47.2 |
| | FoldJet batch 16 | 3.34 (3.32-3.64) | 12.2 | 98.1, 2.8 s | 25.5 |
| SS8 prompt | upstream `generate` | 18.57 | 24.9 | 50.5 | 34.8 |
| | upstream `batch_generate` 16 | 3.87 | 10.2 | 47.6 | 19.0 |
| | FoldJet batch 1 | 4.43 | 9.7 | 99.2 | 43.2 |
| | FoldJet batch 16 | 1.67 | 7.1 | 99.8 | 21.8 |
| SASA prompt | upstream `generate` | 18.41 | 24.7 | 51.4 | 35.6 |
| | upstream `batch_generate` 16 | 3.90 | 10.0 | 48.1 | 19.6 |
| | FoldJet batch 1 | 4.44 | 9.8 | 99.25 | 42.6 |
| | FoldJet batch 16 | 1.67 | 7.1 | 99.8 | 21.5 |
| function annotation | upstream `generate` | 19.90 | 25.9 (25.8-26.6) | 51.1 (50.5-51.6) | 36.8 (35.8-37.2) |
| | upstream `batch_generate` 16 | 6.12 | 12.2 (12.1-12.3) | 48.1 (46.7-50.5) | 24.3 (23.8-24.6) |
| | FoldJet batch 1 | 6.30 (6.07-7.37) | 11.9 | 90.8 (79.8-95.7); wsteady **99.0** (81.9-99.4), 5.2 s | 46.7 |
| | FoldJet batch 16 | 3.56 (3.56-3.80) | 9.3 | 92.1 (85.4-95.7); wsteady **99.2** (98.3-99.8), 2.8 s | 33.5 |

N=128 (batch 16, in-process, n=5 median): sequence FoldJet 9.58 s vs upstream 19.55 s (**2.04x**), steady 99.7 % (9.4 s window) vs 61.7 %,
whole 52.3 % vs 45.0 %, wall 18.5 vs 26.5 s; structure FoldJet 8.52 s vs 20.22 s (**2.37x**), steady 99.4 % (8.0 s) vs 56.3 %, whole 47.0 % vs
39.9 %, wall 17.8 vs 28.8 s. Larger N raises whole util as expected (21 -> 47-52 %), but whole stays below 98 % because ~9 s of the command is
process start, weight load and the CUDA-graph capture.

Function annotation (job 96031, after the fix below; the earlier 4.01 s / 80.6 % and 6.43 s / 88.1 % rows are replaced): speedup at
equal batch 1.72x (16 vs 16) and 3.16x (1 vs 1), wsteady 99.2 % / 99.0 %. What was idle: (1) the decoder was copied to the card and
warmed after generation (0.3-1.5 s of idle at the hand-over); it is now read, copied (bf16 as stored, widened on the card; the unused TF-IDF
head, a third of the checkpoint, is neither built nor copied), and run once on a full chunk from a thread on a side stream right after the
first graph capture, under a lock that keeps later captures away from it, so it is ready before the last step; (2) the decode no longer
waits on the host per chunk: the thresholded masks of 8192 rows are collected on the card and read with one `nonzero` per head. The
logits head stays fp32 (the release runs it in bf16; no accuracy trade was needed). The merge of the hits into runs and the label
lookup remain on the host after the last kernel (outside the steady window).

Multi-chain complex (`--structure complex_1utn_AB.pdb --chain A,B --generate sequence`, 447 rows with the break, N=32, job 96032, FoldJet only,
no upstream arm): batch 16 6.55 s (6.55-7.41) in-process, wall 16.0 s, wsteady 99.7 % (6.0 s window), whole 40.1 %; batch 1 8.70 s (8.39-8.71),
wall 17.8 s, wsteady 99.6 % (8.4 s), whole 48.1 %. Chain-B placement (structure track) is not solved: for this synthetic complex (chain A plus a
copy shifted 40 A) the greedy structure decode matches the release on chain A (CA RMSD 0.54 A) but not on the full complex (4.56 A, FoldJet pTM
0.52); the encoder tokens and the break token are identical, the greedy sequence is 96.6 % identical. Not investigated further.

## Where the GPU idles (2026-12-18, H100, `tools/design_measure/stepsutil.py`; logs `$HOME/fj-w-util-logs/`)

* **BoltzGen Infer** (N=8, `bgprof_93530`, `bgi_93601`): per step GPU util design 32 % (11.3 s), inverse_folding 5-7 % (2.9 s), folding 67 % (18.7 s),
  design_folding 49 % (10.3 s), analysis 0 % (1.1 s); about 5.7 s of imports before the first line and 2 s after the last. Each step spends 1.5-3 s on
  trainer + model build (`Module._apply` host-to-device copy 1.0-1.4 s) and 1.4-1.6 s waiting for the writer processes. Staging the later steps' checkpoints on the
  card from a thread (opt-in `design.boltzgen.opt_in=gpuckpt`) took folding 18.7 -> 17.2 s but the design step 11.3 -> 12-13 s: no net gain, off. Steady util stays 55-63 %.
* **BoltzGen Train**: `torch.cuda.set_sync_debug_mode("warn")` shows 8 host waits per micro-batch (svd/`.any()` in `weighted_rigid_align`, `torch.eye(L).to(pred)` in the
  distogram loss, `torch.any(cyclic)`, `torch.tensor(0.0, device=cuda)`, the smooth-LDDT `torch.equal`) and ~80 pageable H2D copies on the main thread.
  `design/boltzgen/syncfree.py` removes them and `SideStreamPrefetch(threaded=True)` moves the copies to a thread. That pass saw 128 -> 166 ms/mb and non-finite
  gradients and left both opt-in; the next section explains both numbers (neither came from the sync-free code) and the two are now on by default.
* **RFD4 Infer** (`rfx_93642`, engine branch `w-util` dddfb259d, not merged): the nvcc host-compiler probe (1.7-2.8 s, `ops.ext > expand_flags`) is cached on disk:
  12.3 s -> 11.3 s median (4 warm runs each, same job), whole util 39.4 -> 43.2 %; engine branch merged into `design` (`dddfb259d`) on 2026-12-19.
* **RFD4 AE Train**: 3-4 s of the startup are `transformers` loaded by torchmetrics; the harness of this pass failed (rc=1): `DATA_PATH` has to be `~/rfd4-testdata` for the test dataset (it was `~/rfd4-weights`). Measured in the section below.

## BoltzGen Infer: resident models (2026-12-19, H100 node01, N=8, `tools/design_measure/`; logs `$HOME/fj-w-bgi-logs/`)

Row: BoltzGen Infer, 1g13prot, `--num_designs 8 --diffusion_batch_size 10 --steps design inverse_folding folding design_folding analysis`, CUDA graph, nvidia-smi 100 ms.

* **Fix first:** the design head (`b590354`) raised `NameError: os` at every checkpoint load (`fast_load` in `core.py`, introduced with the staged-checkpoint opt-in), so no BoltzGen command ran
  (`prof_93806/r1.log`). `import os` restored.
* **Change:** `resident_models` (`runtime.off=residentmodels` leaves it): Lightning's `Strategy.teardown` no longer moves the module to the host and `model_to_device` skips a module that is
  already on the card. Upstream's `Boltz._apply` clears the packed weights and captured graphs on every such move, so the refold had re-packed what the fold had just built.
* **Result, same job, 5 alternating repeats (`ab_93904`; before = design head + the `os` fix, after = + `resident_models`; no repeat dropped, cold runs included), median (min-max):**

| | before | after | upstream (`up_93905`, 3 repeats, same node, other GPU) |
|---|---|---|---|
| wall, whole command | 55.0 s (53.0-58.3) | 50.4 s (49.2-51.4) | 83.5 s (79.4-85.4); after in that job 51.0 s (50.9-52.4) = 1.64x |
| steady-window util | 57.8 % | 64.2 % | 44.7 % |
| whole-command util | 39.6 % | 42.7 % | 31.0 % |

  Per step (`ab_93904` r3, before -> after): design 14.0 -> 10.8 s, inverse_folding 4.6 -> 2.5 s, folding 19.6 -> 17.7 s (util 64 -> 71 %), design_folding 10.4 -> 8.7 s (51 -> 58 %).
  `diff -rq` of the two output trees (metrics files excluded) is empty (`ab_93891`, `ab_93904`).
* **Still far from 95 %.** Inside folding and design_folding the card is 93-96 % busy once running (`bgi_93601` 1 s bins); what is left is per-step host work with the card idle (`tools/design_measure/gaps.py`
  over `prof_93814`): the design step's writer wait (1.5-1.9 s, one batch of ten written by one process), inverse_folding (2.5 s: dataloader first batch 0.9 s, MPNN move + graph capture, writer wait 0.6 s),
  folding head (model build 1.2 s CPU for 5,880 modules + weights to the card 0.7 s + engine connect 0.5 s + first-call weight packing and graph capture about 2 s), design_folding head (~2 s of re-packing in the
  first forward), and the tail of every step.
* **Measured and dropped (all in `fj-w-bgi-logs`, no net gain):** (a) building the folding model on a thread during the design sampler, 3 repeats: folding 17.8 -> 15.6-15.9 s but design 10.4 -> 11.5-12 s
  (`ab_93842`, `ab_93856`); the same thread started when the design step waits for its writers: design 13 s, wall 49.1-51.1 s against 48.9-50.9 s without it (`ab_93871`). The thread holds the GIL; the main thread
  is not as idle as it looks. (b) Skipping `Predict.run`'s own `_invalidate_inference_caches` for resident models: design_folding 8.2-9.1 s, the same as without (`ab_93871` OLD arm). (c) `FoldingWriter` in the
  background writer processes: wall 50.7-52.3 s against 48-50 s (`ab_93891`). (d) `Boltz.load_from_checkpoint` of the confidence checkpoint is 1.2 s on the host (`bgi_bprof_93888`), so a faster construction is worth at most that.
* **What would be needed for 95 %:** overlapping the next step's host work with the card's work of the previous one needs the GIL-free parts split into processes (model construction cannot be shipped to a
  process), or one persistent process with all stage models built before the first sampler and the fold/refold steps merged into one prediction loop (they read the same inverse-folded designs and write to
  different directories). Not done.

### BoltzGen Infer: where the 95 % goes (2026-12-19, analysis of `prof_93857`; no code change, nothing merged for speed)

Main-thread inclusive seconds per step (`tools/design_measure/incl.py` over the 50 ms stack samples of `prof_93857/r1`, N=8, same run as the util trace):

* **design 10.7 s, card busy about 3.4 s.** `diffusion._sample_fast_graph` 3.0 s (graph replays 2.65 s), `Boltz.load_from_checkpoint` 1.2 s (`torch.load` 1.0 s, `kaiming_uniform_` init 0.3 s that the
  checkpoint then overwrites), writer wait in `on_predict_epoch_end` 1.7 s, first-call kernel set-up (`custom_ops.backend_impl` / `_compile.run`) 1.4 s, the rest data and Lightning.
* **inverse_folding 2.5 s:** 1.3 s waiting for the first batch of the loader, 0.7 s writer wait.
* **folding 17.8 s:** the confidence pairformer runs eagerly (`pairformer.forward` 6.7 s, `confidence._forward_impl` 2.4 s), so the main thread launches kernels and the card follows it (71 %); sampler 3.3 s.
* **design_folding 10.2 s:** eager pairformer 4.1 s, writer pipe wait 1.2 s, first-call set-up 0.8 s.
* **Imports before the first step:** `-X importtime` (`bgi2_imp_93938`) 5.2 s: `boltzgen.task.predict.predict` 2.9 s (of it `pytorch_lightning` 2.3 s, through torchmetrics `text.bert`, which pulls in `transformers`
  0.96 s), `boltzgen.cli` 1.2 s, `foldjet.models.design.generation` 1.0 s (torch 0.95 s). Stubbing the `transformers` debugger / flex-attention / loss modules with `lean_imports.stubbed(ef2inv._STUBS)` (4 repeats each,
  `bgi2_imp2_93941`): 5.92/5.35/5.36/5.20 s without, 5.51/5.34/5.32/5.37 s with; `torch._dynamo` is imported by something else anyway. No gain, not adopted.

Arithmetic of the steady window (39.6 s, 64 % = 25.6 s busy): the host-only stretches (design front and writer tail 7.3 s idle, inverse_folding 2.4 s, the folding and design_folding fronts 4-5 s, the
eager-pairformer launch gaps) make up the 14 s between 64 % and 95 %. The two thread variants measured before (model pre-build, GPU staging of the checkpoints) lose to the GIL; a second *process* that
imports, builds, moves and connects the folding model while the first runs design and inverse_folding would hide at most the folding front (build 1.2 s + weights 0.7 s + connect 0.5 s of the 4.6 s), because the
packed weights and captured graphs are dropped by `_invalidate_inference_caches` when a model is reused and the graphs depend on the real inputs. That is about 2-3 s of 50 s (steady 64 -> about
68 %, an estimate, not measured) for splitting the pipeline over two processes with a hand-off; it was not built. 95 % needs the eager confidence pairformer on a CUDA graph, the design step's front
(checkpoint read, init, first-call set-up) and the writer tails gone, none of which is a startup-overlap problem.

## BoltzGen Infer: the waiting lane works while the sampler runs (2026-12-19, H100, `tools/design_measure/window.py`; logs `$HOME/fj-w-bgi8-logs/`)

Row: BoltzGen Infer, 1g13prot, `--num_designs N --diffusion_batch_size 10 --steps design inverse_folding folding design_folding analysis`, CUDA graph, nvidia-smi 100 ms.
Upstream, before (design `450ce3e`) and after (`w-bgi8`) in the same job, 7 repeats each, cold + second dropped (5 warm: mean, range).

| N | arm | steady (window.py) | whole | wall | peak GPU memory | job |
|---|---|---|---|---|---|---|
| 8 | upstream | 43.6 % (40.8-47.0) | 30.8 % | 81.7 s (78.7-84.3) | 7.1-8.6 GiB | `bgi8_ab_95101` |
| 8 | before | 79.5 % (78.7-80.2) | 50.7 % | 46.8 s (46.3-47.0) | 22.1 GiB | `bgi8_ab_95101` |
| 8 | after | **91.3 %** (90.6-92.4) | 52.1 % | **45.7 s** (45.0-47.3) | 23.2 GiB | `bgi8_ab_95101` |
| 32 | upstream | 66.0 % | 53.7 % | 186.8 s | 9.5 GiB | `bgi8_n32_95102` (1 run) |
| 32 | before | 90.4 / 90.8 % | 76.1 / 76.7 % | 117.8 / 116.7 s | 28.1 GiB | `bgi8_n32_95102` (2 runs) |
| 32 | after | 93.2 / 92.5 % | 77.1 / 76.6 % | 117.6 / 118.5 s | 28.0 GiB | `bgi8_n32_95102` (2 runs) |

* nsys cross-check (after, N=8, `--cuda-graph-trace=graph`): kernel/memcpy union 89.1 % over the same 25.1 s window rule (smi 90.5 % in that run). Idle in
  the window 2.7 s: 21 gaps >= 5 ms = 1.16 s (stage boundaries, sampler start), 0.3-5 ms gaps 0.77 s, < 0.3 ms launch gaps 0.82 s (eager parts of the refold
  and sampler start: template features, input embedding, first Triton loads).
* What changed: at N <= 10 lane 1 inverse-folds every design while lane 0 samples (`runtime.off=handoffif`); a lane waiting for its designs captures the
  inverse-folding decode graph and both refold trunk graphs meanwhile, from the moment the design sampler starts (`handoffwarm`); 10 writer and 10 feature
  processes (one design each), the featuriser's numba compile made ahead, served steps' loaders without worker processes.
* Identity: byte-identical to `runtime.off=stagehandoff` (PYTHONHASHSEED=0, metrics excluded, `ca_coords_sequences.pkl.gz` by content) at N = 4/8/12/20 x
  lanes 1/2/3 (`bgi8_id2_95099`, `bgi8_id2_95100`). Per-design files equal across lanes and across N with the same design count (`bgi8_id2_95095/95096`).
* Still idle at N=8 (stack-sampled profile `prof_95093`, about 3 s in a 25 s window): design files -> features -> inverse folding -> its files -> refold features,
  about 2 s between the sampler's last kernel and the refolds' first (each link is host work on the dependency chain of a one-batch run); the sampler start
  (design trunk capture, first steps) about 0.6 s; the refold eager first call about 0.3 s; the run's tail 0.3 s.

### BoltzGen Infer: host twins, one-pickle hand-over, preloaded blobs, view collate (2026-12-19, H100, `w-bgi9`; logs `$HOME/fj-w-bgi8-logs/`)

Before = design `854ffd7` (the section above), after = `w-bgi9`; upstream, before and after alternate in the same job (N=8: 5 runs each), window rule of `window.py`.

| N | arm | steady (window.py) | whole | wall | peak GPU memory | job |
|---|---|---|---|---|---|---|
| 8 | upstream | 45.6 % (41.5-48.0) | 32.6 % | 82.0 s (77.1-87.4) | 7.2-8.6 GiB | `bgi9_ab_95149` |
| 8 | before | 89.9 % (88.6-91.1) | 50.9 % | 46.9 s (45.9-49.6) | 23.4 GiB | `bgi9_ab_95149` |
| 8 | after | **92.7 %** (91.5-93.2) | 52.6 % | **45.1 s** (44.3-45.8) | 23.5 GiB | `bgi9_ab_95149` |
| 32 | upstream | 66.3 % | 55.5 % | 185.2 s | 9.5 GiB | `bgi9_n32_95175` (1 run) |
| 32 | before | 91.7 / 92.8 % | 75.1 / 76.4 % | 120.0 / 118.0 s | 28.1 GiB | `bgi9_n32_95175` (2 runs) |
| 32 | after | **95.8 / 96.0 %** | 78.1 / 78.4 % | **115.5 / 114.4 s** | 28.5 GiB | `bgi9_n32_95175` (2 runs) |

* nsys (after, N=8, complete trace `n32_95175/after8.sqlite`): kernel/memcpy union 91.7 % over the 23.7 s window (smi 93.1 % in that run).
* What changed: the deferred inverse-folding / refold datasets also start when the configs set `num_targets` above the lane's count (it never did before);
  a deferred dataset's blobs are unpickled by a thread as the daemons make them (`handoff.preload`); a design batch handed to the writers is pickled once and each
  writer gets a hard link (was once per writer); tensors a step only read go back to the writers as their host copies, with no device-to-host copy (`core.with_host_twins`,
  checked by the version counter; `runtime.off=hosttwins`); the served loaders collate a one-item batch as views (`handoff.single_collate`: `torch.stack([v])` copied every
  tensor of every item, 0.1 s an item, on the N=32 inverse-folding path 16 items before the first group moved; same values, shape, dtype and strides; `viewcollate`);
  the first refold step's memory is mapped while the lane waits (`reserve_ahead`).
* Identity: byte-identical to design `854ffd7` with `runtime.off=stagehandoff` at N = 4/8/12/20 x lanes 1/2/3, 12 of 12 cells, 0 differing files (`bgi9_id_95150`,
  `bgi9_id_95168`); per-design files of a 10- and a 20-design run equal for all 10 shared designs (`names_95136`, names mapped `_k` <-> `_0k`).
* Tried, measured, not kept (N=8, same-job A/B, 4 runs each): a lane yielding its second trunk capture to its designs (92.2 vs 93.1 %), the step end not waiting for its
  writers (90.8 vs 92.1 %), the token counts published at the design item's start (92.0 vs 92.9 %, wall 44.1 vs 45.6 s), a featuriser augmentation with the same bits on
  float32 scalars (10-20 % faster featurise per design, 92.2 vs 92.4 %).
* Still idle at N=8 (~1.6 s of the 23-24 s window): the sampler-end -> inverse folding -> refold chain (design writers, inverse-folding featurise 0.1-0.13 s a design,
  the inverse-folding step 0.3-0.4 s host-bound, its writers, refold featurise 0.08-0.11 s a design), and run to run whether the inverse-folding lane's warm-ups
  (decode graph 0.85 s + trunk graphs 2.0 s, started when the sampler starts, ~3 s before it ends) finish before the designs land (91.5-93.2 %).

## RFD4 Infer and AE Train: startup and logging (2026-12-19, H100 node01, `tools/design_measure/`; logs `$HOME/fj-w-rfd-logs/`)

Before = `design` 4deacd7 (engine `dddfb259d`, i.e. with the nvcc host-compiler cache merged); after = branch `w-rfd`. Same job, same node, arms alternating,
7 runs per arm, cold and 2nd dropped, median of 5 (min-max). Run as the console script does (`bin/foldjet`, so `generation.leave` applies), byte-code
cache on (`PYTHONPYCACHEPREFIX`); the pre-round harnesses ran `python -c` with `PYTHONDONTWRITEBYTECODE=1`, whose numbers are therefore higher and not comparable.
Util columns: **steady10** = mean of the 100 ms `nvidia-smi` samples from the first to the last 1 s bin >= 50 %, first and last 10 % of that span cut;
**steady** = the same span uncut (1 s bins); **whole** = process start to end (`tools/design_measure/util.py`).

| Row | Config | Before | After | x upstream | Steady10 util | Steady util | Whole util | Log |
|---|---|---|---|---|---|---|---|---|
| RFD4 Infer | `binder.yaml`, N=8, seed 0 | 11.1 s (10.8-11.3) | **8.9 s** (8.8-9.4) | 5.73x (upstream 51.0 s, n=5, `fjf2_rfd_93459.log`, another job) | 99.5 % (96.0-100.0), 5 s window; before 99.3 % | 94.0 % (88.2-100.0); before 96.2 % | **52.3 %** (51.2-55.2); before 43.2 % | `rfd_iab_93964.log` |
| RFD4 AE Train, 320 steps | batch 4, test dataset, 7 workers | 25.0 s (24.4-25.5) | **22.2 s** (21.8-23.5) | 3.72x (upstream 82.5 s, n=3 warm) | **97.9 %** (97.3-98.3), 8 s window; before 94.5 % | 92.6 % (90.7-97.9); before 91.5 % | 33.7 % (32.1-35.0); before 30.3 % | `rfd_aab_93963.log`, upstream `rfd_aup_93965.log` |
| RFD4 AE Train, 80 steps | same | 19.1 s (18.7-20.9) | 16.2 s (15.7-16.8) | 2.77x (upstream 44.8 s) | 97.2 % (81.8-98.6); before 89.9 % | 91.5 %; before 83.0 % | 12.9 %; before 11.1 % | same |
| RFD4 AE Train, per step | (320 - 80)/240 | 24.6 ms | 25.0 ms | 6.3x (upstream 157 ms) | | | | derived from the medians above |

Equality: Infer, the 8 CIFs are byte-identical between before and after in 7 of 7 runs (`diff -rq`, `rfd_iab_93964.log`; seeds as before, sample i independent of N,
untouched). AE, the first 14 logged `train/loss_step` rows (steps 9-139) equal in before and after, `metrics.csv` has the same header and 34 lines; the later rows
differ in the 3rd digit between runs of the *same* arm too (before-run r3 diverges from r1 at step 139 exactly like the after-runs; `aab_93894/`), a nondeterminism that is not new.

What changed and what it was worth (each measured on its own before it stayed):

* **Infer**: the checkpoint is read into the page cache from the first line of `design generate rfd4` (`design/prefetch.py`), its `load_file` runs on a thread beside the
  model build, the trunk is built on the meta device (the engine's initialisers draw nothing there: scipy's truncated normals were 1-1.5 s) and then `to_empty`;
  `models/execution.py` no longer imports `torch._dynamo` at module level (1.0 s; a command that reads the compile counters imports it); the console-script run ends
  through `generation.leave`, as before. 12.0 -> 10.0 s for read-ahead + thread + meta build (`rfd_iab_93861.log`, old harness), 11.1 -> 8.9 s in the final harness, which adds the lazy `torch._dynamo` (`rfd_iab_93964.log`).
* **AE Train**: `transformers` is stubbed during upstream's import (torchmetrics binds its names for BERTScore/CLIPScore; scoped by `lean_imports.stubbed`, removed after),
  `cuequivariance_torch` and `lightning` are imported on threads beside the structure compat layer (`lean_imports.import_ahead`), and the command ends through `generation.leave`
  (about 2.3 s of teardown). 24.4 -> 21.7 s (`rfd_aab_93894.log`). Blocking `cuequivariance` out (`DISABLE_CUEQUIVARIANCE=1`, 0.8 s more) is not allowed: the loss trajectory changes
  from the 6th logged row (`rfd_acq_93950.log`), so the AE does use it.
* **AE steady util** (nsys, `--cuda-graph-trace=graph`, `nsae_93918/`): the step is two graphs of 11.1 and 11.6 ms; the 5 % of idle card were the logging steps: every `self.log`
  of a Python float is a card tensor made by a blocking host-to-device copy, so the first waited for the step's graphs and the other ~24 ran, ~11 ms of Python, with the card
  idle. The group metrics and the sample/parameter counters are now host tensors (no copy). Steady10 94.5 -> 97.9 %.
* **Loader**: not the cause. With the step's `_next_data` timed (`aep2_93852`), the steady wait is 1.65 ms per batch (256 steady batches, none over 20 ms; 1.1 s over the whole
  run, 0.53 s of it the first batch). The old "8 % loader wait" of the 5 s window was the first batch and the pageable copies. The batch copies are 21 small pageable copies per step
  on the side stream (not on the compute stream), overlapped with the graphs; a prefetch thread would not move the number, so none was added.

What still blocks 95 % *whole*: the command, not the window. Infer: 8.9 s of which about 5 s are the GPU window; the remaining ~4 s are Python imports (torch 1.1 s, engine
modules, CUDA init) and the model build. AE Train: 22.2 s, window 8 s; imports ~6 s (rfproteina 3.3 s of which `cuequivariance_torch` 2.9 s, Lightning 1.7 s, run in parallel
but GIL-bound), upstream's CPU model init ~1.5 s (kept: it is seeded and a from-scratch run depends on it), graph capture ~2.5 s. A whole-command 95 % would need those to be
below a few hundred ms, i.e. a resident process; per command it is not reachable. `steady` over 1 s bins stays 92-94 % only because the 1 s bins at the two edges of an 8 s / 5 s window are partial.

  12.3 s -> 11.3 s median (4 warm runs each, same job), whole util 39.4 -> 43.2 %.
* **RFD4 AE Train**: 3-4 s of the startup are `transformers` loaded by torchmetrics; the measurement harness of this pass failed (rc=1, test dataset path), so no number.

## RFD4 steady-window util, one definition (2026-12-19, H100 node02, `tools/design_measure/window.py`; logs `$HOME/fj-w-rfd98-logs/`)

**The window** (`window.py smi|nsys`, the same rule for both sources): `nvidia-smi` 100 ms samples of the whole card (all processes), or the 100 ms busy share of the kernel / copy / memset / graph-launch union of an
`nsys --cuda-graph-trace=graph` run. A *busy run* is >= 5 consecutive samples (0.5 s) that are each >= 90 % busy; the window runs from the first sample of the first busy run to the last sample of the last busy run.
Before it: imports, model build, warm-up, graph capture, the first partial 100 ms; after it: teardown. **Nothing inside is cut** (the old `steady10` dropped 10 % at each end; the old `steady` used 1 s bins >= 50 %, whose two
partial edge bins were the "92-94 %" of the previous round). `min1s` is the worst 1 s bin inside the window. Whole = process start to end.

Same job and node, arms alternating, 7 runs per arm, cold and 2nd dropped, median of 5 (min-max); run as the console script (`generation.leave` applies); nsys numbers are one profiled run; the nsys column is one profiled run per row, and its union also counts the ~1.4 us gaps between graph nodes and eager kernels that `nvidia-smi` does not resolve.

| Row | Config | Before | After | x upstream | Steady util, window (min 1 s bin) | nsys kernel-union, window | Whole util | Log |
|---|---|---|---|---|---|---|---|---|
| RFD4 Infer | `binder.yaml`, N=8, seed 0 | 8.8 s (8.6-8.9) | 8.6 s (8.4-8.7); code unchanged, two arms of the same code | 5.93x (upstream 51.0 s) | **99.4 %** (99.35-99.43), 4.6 s window (99.2) | 97.7 % | 54.9 % | `r98_ab_94627`, `base_94611` |
| RFD4 Infer | N=32 | 22.4 s (22.2-23.1) | 22.6 s (22.4-23.1); code unchanged | not measured upstream | **99.7 %** (99.55-99.82), 18.7 s window (99.2) | 97.6 % | 82.2 % | same |
| RFD4 AE Train | 320 steps, batch 4, test dataset | 20.5 s (20.3-20.7), 98.91 % (98.85-99.26), min 1 s bin 97.2 | 20.4 s (20.3-22.4), **99.95 %** (99.69-100.0), 7.4 s window, min 1 s bin 99.6 | 4.04x (upstream 82.5 s, `rfd_aup_93965.log`) | **99.95 %** | 98.3 % -> 98.5 % | 36.9 -> 37.3 % | `r98_ab_94658`, `nsae_94664` |

Re-stated with the one definition, the rows the previous round listed as 94.0 % (Infer, 1 s bins) and 97.9 % (AE, steady10) are 99.4 % and 98.9 % on the unchanged code: the shortfall was the partial edge bins and
the definition, not idle card inside the run.

**Every gap inside the window (nsys, unchanged code, `window.py nsys --gaps`):**

* Infer N=8, 4.5 s window, kernel-union 97.7 %: 82 ms (1.8 %) are 57 000 gaps below 5 us between the eager per-sub-step kernels (about 45 small kernels, 170 us, after each 2.9 ms graph launch: noise draws, time
  fills, the sampler's update arithmetic) and the graph nodes; 4.7 + 5.0 + 1.4 ms are 5-300 us gaps; 11 ms are the 8 design boundaries (1.0-1.3 ms each: the two result copies to the host, then the host work of the next
  design before its first launch). The sub-5 us class is launch latency of kernels that are already back to back; it cannot be filled, only fused (not done). `nvidia-smi` counts none of it. N=32: the same classes, 98 % in every 1 s bin, the two last bins are the end.
* AE: a step is `[1.4 us fill, graph 11.57 ms, graph 11.08 ms]` back to back with 4 us between the graphs, idle 55 us per step (0.24 %). Before: every 50th step an 8-13 ms burst of about 25 host-bound logging launches ran with the
  card idle (upstream's `log_tensor_statistics` selects `v[mask]`, a host wait that drains the queue of graphs), 24.8 ms per run in 4 gaps >= 5 ms and 109 gaps of 100-300 us (26 ms).

**What changed (AE only):** `ae_train._log_statistics`: the sampled statistics (`train_stats_latent_{mean,scale,z}_LS`, `train_kl_latent`, `..._active_thresh_0p1`) are masked reductions on the card, logged as card tensors that
`deferred_lightning_logging` reads one interval late; `median` is the lower median as `torch.median`, `std` unbiased; a step with a histogram (`global_step % 5000 == 0`, step 0) and the per-restype statistics stay upstream's. Gaps
100-300 us: 109 -> 13; >= 5 ms: 4 -> 2 (the remaining ones below); kernel-union in the window 98.29 -> 98.46 %, `nvidia-smi` window 98.91 -> 99.95 % (the 5 warm runs of the two arms do not overlap: 98.85-99.26 vs 99.69-100.0).
Equality: the first logged `train/loss_step` rows (3 of 3 shown by `epochloss.sh`) are equal in old and new, 34-line `metrics.csv` equal in layout; the sampled statistics at steps 9-79 (`train_kl_latent/{max,min,median,std,mean}`,
`train_stats_latent_*`): max, min, median, std equal to every printed digit, means of 0/1 indicators differ in the 7th digit (0.2987912893 vs 0.2987912595, a different fp32 summation order). Accuracy against fp64
(`tests/design/test_rfd4_ae_train.py`, 3 x 17 x 5 values, 70 % masked in): rms and max relative error <= 1e-6 for mean/std, max/min/median exact. The later `train/loss_epoch` differs in the 3rd digit between two runs of
the same arm too (old r3 0.07235, old r5 0.07246; new r3 0.07276, new r5 0.07258): the nondeterminism the previous round recorded, not new.

**What still keeps a row below 98 %:**

* `nvidia-smi` window: nothing; all three rows are >= 98 % (Infer 99.4 / 99.7, AE 99.95).
* nsys kernel-union: Infer 97.6-97.7 % (below 98): the 1.8 % of sub-5 us launch gaps between the eager glue kernels and graph nodes (needs kernel fusion of the sampler step, not done), plus 0.5 % of design-boundary
  and 5-300 us gaps. AE 98.5 %.
* AE, two host stalls of 11.7 and 13.2 ms per run (at t = 4.36 s of the window, and 3.6 + 4.3 ms at t = 1.12 s, about the first logging step, where the group logs allocate their pinned host buffer: a guess, not tested): not 50-step
  periodic, source of the t = 4.36 s one not isolated (an allocator or pinned-memory synchronisation is the candidate; a drain of a 4-step queue needs a synchronous call).
* Whole-command util is unchanged (Infer 55 / 82 %, AE 37 %): imports, model build and capture are outside the window by design and need a resident process.


## BoltzGen Train: non-finite gradients, the old 126 ms, and what keeps util below 95 % (2026-12-19, H100, logs `$HOME/fj-w-bgt-logs/`)

* **Non-finite gradients were a CUDA-graph bug, not the sync-free code.** A per-micro-batch check of every parameter's `.grad` (`nanhunt.py`, `nh1_93808`) found 1-3 non-finite
  weights in 4 of 4 runs of the unmodified `design` head (`base1-4`), with the opt-ins off, and in the sync-free / thread runs alike. Bisection (`nh2_93824`, `nh4_93838`):
  upstream eager, engine eager, engine + fast eager: 0 bad runs; structure graph on: bad; one private memory pool per structure-graph bucket (`pool=None`): 0 of 4;
  a per-parameter clone hook: 0 of 4; a synchronising hook: 0 (so it is a race, not a numeric). Cause: `GraphedStructure` captured every bucket into ONE shared pool;
  `own_cublas_workspace` frees the first graph's cuBLAS workspace after its capture, the next capture was handed that block as static gradient buffers, and the first
  graph's split-K GEMMs then wrote into them on every replay. Second defect in the same code (`tests/design/test_boltzgen_graphed_param_grads.py`, 1 passed, accumulated
  gradient 1.063x the reference without the fix): `make_graphed_callables` returns the backward graph's static buffers and autograd keeps them as `param.grad` after every
  `zero_grad`, so the next replay rewrote an earlier micro-batch's gradient (`g2 + g2` instead of `g1 + g2`). Fixes: a private pool per bucket (+2.3 GiB for 5 buckets,
  peak 17.6 -> 19.9 GiB), `own_gradient_buffers` (zero buffers refilled after `optimizer.zero_grad`, once per optimiser step; a per-parameter hook did the same but cost
  45 ms/mb of host time), and a capture in the middle of an accumulation no longer sets the stack's `.grad` to `None`. After the fix: 0 non-finite gradients in 8 of 8
  runs (`v1_93942`, 4 default + 4 sync-free + thread), 0 NaN losses in the 35 timing runs below.
* **The 126-140 ms/mb headline was a step without the trunk's gradient.** In `design` head runs (`tm_94002`, `OLD_r1-7`) `Boltz.on_before_optimizer_step` printed
  `Grad is None for: pairformer_module...` (the whole Pairformer, MSA module and recycling projections) in 4 of 7 runs; three of them took 125.6-130.4 ms/mb at 65-72 % steady util
  (the fourth, with a third of the lines, 162.5 at 80.7 %), the 3 runs in which the trunk got its gradient took 173-177 ms/mb at 82-85 %. The same split is in
  `fjf2_bgt_93460` (`NEW1/2` = 2088 / 1740 such lines). Upstream and the code in this branch never lose the trunk gradient (0 of 35 runs here, 0 in `fjf2_bgt_93460` UP/UPTF).
  The mechanism of the intermittent loss is not isolated (it does not occur with the pool / buffer fix, and did not occur in 5 instrumented `design` runs, `rg1_93997`).
* **Same-job medians (155 warm micro-batches per run, drop cold + 2nd, 5 warm runs; `tm_94002`, `tm_94003`, node01 H100, CUDA graph, TF32):**

| Arm | ms/mb median (run-median range) | steady util, `nvidia-smi` 100 ms | whole-command util | x upstream 425.9 |
|---|---|---|---|---|
| `design` head 1743466 (trunk gradient lost in 4 of 7 runs) | 130.4 (125.6-173.3) | 72.0 (65.2-84.6) | 41.4 | 3.27 (not a valid step) |
| this branch, `runtime.off=syncfree,h2d_thread` | 175.6 / 174.8 (174.2-176.9) | 84.0 / 84.2 | 52.1 / 53.0 | 2.43 |
| + sync-free pieces without the Kabsch kernel (`runtime.off=sf_rigid`) | 174.5 (172.3-174.9) | 84.5 | 53.0 | 2.44 |
| + sync-free + H2D thread (default now) | 166.9 / 165.9 (163.7-168.5) | 85.9 / 87.1 | 53.2 / 54.4 | 2.56 |
| sync-free only (`runtime.off=h2d_thread`, `tm_93957`, earlier tree state) | 169.4 (168.6-170.2) | 84.3 | 52.2 | 2.51 |
| H2D thread only (`runtime.off=syncfree`, `tm_93957`) | 177.8 (174.9-180.3) | 82.2 | 51.9 | 2.40 |

  The whole gain of the sync-free set is the Kabsch kernel (`weighted_rigid_align`: two `.any()` waits and a `gesvd` status read per call, replaced by upstream's own
  sync-free Triton kernel, `boltzgen/model/kernels/kabsch.py`): 174.5 -> 166.9 ms/mb. Accuracy against an fp64 SVD (`acc_94004`, 48 pairs, N = 64-2560): rms 3.9e-7 - 8.3e-6,
  max 2.1e-6 - 8.3e-5 for the kernel, rms 1.5e-6 - 1.2e-5, max 1.1e-5 - 1.2e-4 for upstream's fp32 `gesvd`. The kernel is Triton (upstream BoltzGen's, not an engine
  backend); `runtime.off=sf_rigid` keeps the other pieces without it.
* **What keeps steady util at 86-87 % (not 95 %).** `nsys --cuda-graph-trace=node` over micro-batches 40-71 (`ns2_93909`, the branch with the opt-ins off): kernel union busy
  75 % of the span, 11.4-12.1 k kernel launches per micro-batch. The torch profiler (`tp1_93989`, 5 micro-batches, opt-ins on) puts 58 ms/mb of the 111 ms/mb of kernel time in
  the two structure / trunk graphs (`GraphedBackward` 40.0, `Graphed` 18.0) and 53 ms/mb in eager ops (the ones listed here are about 2.4 k launches): `aten::copy_` 619 launches, `aten::mm` 322, `aten::add_` 1054
  (one `AccumulateGrad` add per parameter and micro-batch), `aten::mul` 192, `aten::add` 151, and the engine's `ieee_f32_*` trunk kernels (5 per micro-batch, eager). Those run launch-bound
  on one host thread; with no host wait left the GPU still idles between them. Reaching 95 % needs these eager stretches inside a graph (the whole micro-batch from the
  trunk to the loss per bucket, or at least the parameter-gradient accumulation and the loss), which this pass did not do.

### BoltzGen Infer: stage pipeline (lanes), split design writers (2026-12-19, H100, `1g13prot`, `--diffusion_batch_size 10`, nvidia-smi 100 ms; logs `$HOME/fj-w-bgi5-logs/`)

`design.boltzgen.lanes` (default 2) lane processes share the card; `runtime.off=stagepipeline` is the sequential pipeline. Same-job alternating repeats (`bgi_ab4_94648`, node01, N=8, 4 repeats per arm, the 25-minute job limit allowed no more):

| N=8 | upstream | sequential (this tree) | 2 lanes |
|---|---|---|---|
| wall | 88.7 / 86.3 / 83.4 / 81.7 s | 49.4 / 49.5 / 50.2 / 49.7 s | 47.2 / 50.5 / 49.2 / 46.8 s |
| steady-window util | 43.9 / 44.6 / 43.1 / 40.8 % | 65.4 / 63.6 / 64.1 / 65.8 % | 76.7 / 74.0 / 76.3 / 79.3 % |
| whole-command util | 29.9 / 30.6 / 29.5 / 28.0 % | 43.0 / 42.7 / 42.8 / 43.7 % | 49.8 / 46.8 / 47.8 / 50.3 % |
| peak GPU memory | 7.2-8.3 GB | 13.8-14.0 GB | 22.6-22.8 GB |

Larger runs (same arms; N=16 `bgi_ab4_94666`, N=32 `bgi_ab4_94667`, run at the same time on one node): N=16 upstream 134.1 / 122.4 s, steady 56.3 / 53.1 %; sequential 76.9 / 76.8 s, 69.9 / 68.0 %; 2 lanes 74.2 s, 83.7 %.
N=32 (one repeat) upstream 189.4 s, 65.8 %; sequential 121.0 s, 78.3 %; 2 lanes 118.7 s, 90.2 % (whole 75.0 %, peak 28.8 GB).

Identity (`diff` of every output file, PYTHONHASHSEED=0, metrics included): sequential against 2 lanes at N=4/8/12/20, against 3 lanes at N=8/12/20 and 1 lane at N=8: all files identical; only `ca_coords_sequences.pkl.gz` differs (gzip header time stamp).
Without PYTHONHASHSEED the liability columns of `aggregate_metrics_analyze.csv` and `metrics_tmp/*.npz` differ between two sequential runs of the same command (upstream's analysis; not the lanes).

Found and fixed on the way:
* a design run's checkpoint switch (`Boltz.load_checkpoint_weights`) wrote new weights into the tied parameters but the engine's split copies and captured graphs kept the first checkpoint's: designs from the second checkpoint were not the second checkpoint's. The connection is now remade after the switch (`connector.on_first_use`); designs 10+ of a 2-batch run changed, and now equal a run with that checkpoint alone.
* a writer hand-over that could not pickle wrote device tensors from its thread beside the loop (a design file was lost); it writes the host copies now.

Residual idle stretches at N=8, 2 lanes (stack samples, `prof_94607`, seconds after the first step mark): sampler ends 9.6; design writers 9.6-10.5 (0.9 s); inverse_folding 10.5-13.0 (dataloader first group 0.65 s, decode, group writer 0.5 s); lane 0 refold model load/move 13.2-16.0 (3 s), lane 1 first-call set-up until about 16; so about 6 s with the card below 50 % between the sampler and the first folding kernel, plus the sampler's own 6-8 s start ramp. 98 % steady is not reached (76-79 % at N=8, 90 % at N=32).
## BoltzGen training: the whole micro-batch as one CUDA graph (`w-bgt3`)

`foldjet.models.design.models.boltzgen.micrograph`: `Boltz.training_step` (embedder, MSA, trunk, heads, diffusion, losses) **and its backward** are captured as one CUDA graph per
`(recycling_steps, sampling_steps, batch shapes)`; parameter gradients accumulate inside the graph into the `OwnedGrads` buffers (`param.grad`), the loss is divided by
`accumulate_grad_batches` inside it, the optimiser / clipping / EMA / logging stay outside, losses are cloned only at logging steps. All shapes of the run
(4 recycling draws x 6 atom buckets 1536..4096 x the 2 `fake_atom_mask` dtypes the loader produces = 48 graphs, 29 s once) are captured at the start (`micro_prewarm`), so no capture lands in the steady window.
Opt-out: `runtime.off=micrograph` (earlier per-stack graphs), `runtime.off=micro_sharedpool` (private pool per graph), `runtime.off=micro_prewarm`.

Randomness audit of the micro-batch path: every draw is a `torch.cuda` default-generator draw (dropout `rand_like`, `randn` noise, sigma, random rotation / translation, the engine's
Philox dropout scales), which a graph captured through `torch.cuda.graph` advances at every replay; the only host draws (`recycling_steps` / `sampling_steps`, numpy seeded by `global_step`)
are made outside and name the graph; the masker is deterministic; the featuriser's randomness is in the loader workers and arrives as input tensors.
`accequiv_micro.py`: two replays without reseeding give different losses; under seed 55 graph 6.371910 = graph again 6.371910 = eager 6.371910 (seed 56 eager: 6.279044).

Same-job interleaved, 30 optimiser steps x 16 micro-batches (475 timed), H100, CUDA graph, TF32, `jobs 94671 / 94646 / 94647` (OLD = `runtime.off=micrograph`, 2 warm runs each after dropping cold + 2nd;
upstream `94672` / `94603`, fp32, 3 runs, separate job):

| Arm | ms/mb (median of run medians) | x upstream | steady util, whole run incl. start-up | post-prewarm window util (nvidia-smi 100 ms) | tail 50 % util | kernel union busy (nsys `--cuda-graph-trace=graph`, 32 mb, 2 optimiser steps) | peak mem |
|---|---|---|---|---|---|---|---|
| upstream fp32 | 433 (431-436) | 1.00 | 91.2 | - | 92.4 | - | 30.0 GiB |
| per-stack graphs (`runtime.off=micrograph`) | 164 (162-168) | 2.6 | 90.0 | - | 91.0 | - | 17.7-19.1 GiB |
| **whole micro-batch graph** | **144 (143.5-145.1)** | **3.0** | 79.8 (the 29 s prewarm and start-up are inside) | **99.0-99.4** | 99.5 | **99.3 %** | 22.2-22.3 GiB |

Correctness (`jobs 94561 / 94575 / 94579`, `accequiv_micro.py`, 3 micro-batches, recycles 2, same seeds): graph vs eager accumulated gradients global rel_rms 4.5e-9 - 1.1e-8, worst per-parameter rel_rms
7e-7 (the eager-vs-eager noise floor is 6e-9 / 7.7e-7), 1031 gradients in both arms (0 missing, 0 extra), 0 non-finite, after an in-place weight update the graph still matches eager (7.7e-9). `nanhunt_micro.py`
(`94645`): 8 runs x 80 micro-batches, 0 micro-batches with a non-finite gradient, 0 `Grad is None`. 30-step loss means (480 micro-batches): new 0.3848 / 0.3854 / 0.3855, per-stack 0.3852 / 0.3853.

### BoltzGen training: the prewarm and the start-up, cut (2026-12-21, H100 node01, `w-bgt`; logs `$HOME/fj-w-bgt4-logs/`)

Same benchmark as the table above (`bgtrain/run_train.py`, small config, accumulate 16, 30 steps = 480 micro-batches, 3 workers, CUDA graph, TF32);
7 runs per arm, drop cold + 2nd, median of 5 (range); `ab_96683` (this tree) and `ab_96684` (`design` 2be1d59) at the same time on node01;
steady = `tools/design_measure/window.py` (first to last busy run), whole = process start to end, nvidia-smi 100 ms.

| Arm | wall | steady window | whole | ms/mb (run medians) | prewarm | peak |
|---|---|---|---|---|---|---|
| `design` 2be1d59 | 118.6 s (117.9-119.2) | 99.72 % (86.1-99.99) | 65.3 % (65.1-65.9) | 143.4-144.5 | 29.0-30.5 s, two passes | 22.2-23.3 GiB |
| this tree | **105.9 s** (104.9-106.4) | **99.56 %** (99.42-99.91) | **69.4 %** (68.3-70.0) | 143.4-145.2 | **19.7-20.9 s**, one pass | 22.2-22.3 GiB |

Where the time of a warm `design` run went (timeline `tl_96544`, 117.7 s): 0.2 s imports of the runner, **11.3 s** task / model construction (5 s of it
`scipy.stats.truncnorm.rvs` of upstream's weight init, about 5 s imports through Lightning / torchmetrics / transformers), 0.9 s loader start, 2.6 s first
(eager, lazy initialisation) micro-batch, 1.9 s seven more eager micro-batches (the loss connection's host checks), **29.1 s prewarm** (48 graphs: probe
13.1 s, capture recording 13.3 s, capture end + instantiation 2.5 s), 66.7 s steady, 4.2 s teardown / exit. The prewarm ran as two passes (one per
`fake_atom_mask` dtype, int64 / float64: upstream's featuriser gives float64 when a token's atom list is empty); when the second dtype's first batch
came after some replays, the second pass landed inside the steady window (86 % in 1 of 5 `design` runs here, 2 of 3 in `pr_96577`).

Changes (all numerics-neutral, below):
* one pass: both mask dtypes are captured at the first batch (cast 0/1 masks); the second dtype's probe draws are undone and made at its first batch;
* one side stream for every probe (a new stream per probe could not reuse a cached block) and captures that keep the allocator cache
  (`capture_graph(release_cache=False)`; `torch.cuda.graph` empties it at every entry, so every probe allocated its activations anew); one `empty_cache` after the prewarm;
* the probe's backward only for the first draw of each batch shape (the other draws run the same backward kernels); its forward still for every key;
* Python's cyclic GC held off during the prewarm (no measurable change);
* `truncnorm` quantiles of the weight init on a thread pool (same uniforms from the global `RandomState`, elementwise `_ppf`, values bit-identical,
  `tests/design/test_boltzgen_truncnorm_init.py`), `transformers` stubbed while Lightning is imported (BoltzGen never calls it), Lightning / hydra /
  scipy.stats imported side by side: construction 11.3 -> 7.4-8.2 s.

Prewarm phases now (median run): forward probes 5.3 s, backward probes 1.3 s, recording 10.8 s, end 2.6 s. The recording (host time of one
training step per graph) and the forward probes (their CUDA generator draws are the run's) are what is left; 29-34 of the 48 graphs are replayed in a
30-step run (one atom bucket never occurs in the smoke data), but which ones is a property of the data, not of the configuration.

Numerics: under a seeded harness (`numpy.random.default_rng` seeded through `seeded_default_rng`, otherwise the featuriser draws from OS entropy)
runs are reproducible (`pr_96577`: 480 of 480 losses equal). This tree against that reference: 480 of 480 losses bit-equal in `eq_96652` r2,
`eq_96664` S, `eq_96679`; the Philox offset after the prewarm is the old one (11008, plus 7104 made at the float64 dtype's first batch; old: 21360
after the second pass). Some runs of both trees split at micro-batch 112 by 4e-11 (0.38494044309 / 0.38494044313, seen in old-state runs too):
run-to-run nondeterminism of the step, not the prewarm.

### BoltzGen training: the recycling passes as graphs of their own (2026-12-21, H100 node02, `w-bgt2`; logs `$HOME/fj-w-bgt5-logs/`)

48 captured graphs (4 recycling draws x 6 atom buckets x 2 `fake_atom_mask` dtypes) were most of the 20 s prewarm. The recycling count only repeats a no-gradient
pass, so it is no longer part of a graph's name (`foldjet.models.design.models.boltzgen.micrograph.SplitMicroBatchGraph`, on by default; `runtime.off=micro_split` selects the
48-graph path, `runtime.off=micro_dtype` keeps the two mask dtypes apart):

* micro-batch graph (per atom bucket): `Boltz.training_step` with `recycling_steps = 0` and its backward, whose single (differentiated) pass reads the previous
  pass's `s` / `z` from two static buffers (`s_norm` / `z_norm` read the buffers; zeros when r = 0);
* embedder graph (per atom bucket, replayed when r > 0): masker, input embedder, initial embeddings and the recycle-invariant token-distance / template / MSA features,
  made with gradients enabled (with `no_grad` the engine picks other kernels and the loss moved by 1.3e-5, gradients by 3e-2 relative) and copied into the recycle graph's buffers;
* recycle graph (one for the run, replayed r times): one no-gradient pass over those buffers, writing `s` / `z` back; every replay advances the CUDA generator, as every eager pass does.
* `fake_atom_mask` is cast to float64 before it names a graph (the loss computes that part in fp64 for every batch, as it did for the batches that arrived as float64): 12 -> 6 micro-batch graphs.

Same-job A/B (`ab.sbatch`, 30 steps = 480 micro-batches, 3 workers, TF32, accumulate 16; 5 runs per arm per job, cold + 2nd dropped; pooled over the jobs; steady = `window.py`,
whole = process start to end, `nvidia-smi` 100 ms):

| Arm | n | wall | steady window | whole | ms/mb | prewarm | captured micro-batch graphs | peak |
|---|---|---|---|---|---|---|---|---|
| 48 graphs (`runtime.off=micro_split,micro_dtype`) | 9 | 109.0 s (100.6-125.8) | 99.86 % (99.45-100.0) | 66.5 % (57.8-72.6) | 143.2-144.9 | 18.7-20.8 s | 48 | 22.2-22.3 GiB |
| split, mask dtypes apart (`micro_dtype` off) | 3 (+2 in the first job) | 92.3 s (90.3-103.2) | 99.86 % (99.59-99.93) | 78.5 % (70.7-80.5) | 149.9-150.5 | 4.8-4.9 s | 12 + 6 + 1 | 20.9-21.0 GiB |
| **split + one mask dtype (default)** | 6 | **89.5 s** (88.7-104.0) | **99.85 %** (99.69-99.98) | **80.2 %** (69.4-81.2) | 149.6-151.0 | **2.7-2.9 s** | 6 + 6 + 1 | 20.7 GiB |

The ms/mb is 4.7 % higher (the embedder part of a micro-batch runs once more when r > 0, 75 % of the micro-batches, and the graphs are 2-3 launches instead of one); the saved
17-18 s of prewarm and the shorter start of the first micro-batch are worth more than the 480 x 6.7 ms. The steady window stays at 99.7-100 %. The last run of each job is
slower (wall 100-104 s in the 5th run of both arms, three jobs sharing the node), which is the spread in the wall column.

Numerics (`tools/design_measure/accequiv_split.py`, one fixed batch (seeded featuriser), 2 micro-batches per recycling count r = 0..3, dropout off, TF32, jobs 97283 / 97292 / 97328):
under one seed the split micro-batch is the whole-micro-batch graph's and eager's: loss bit-equal in all 8 (r, arm) cases, accumulated gradients global rel_rms 2.7e-9 - 6.8e-9
against eager (eager-vs-eager floor 3e-9 - 7e-9, worst single parameter 5e-7 - 8e-7), the Philox offset after each step equal to eager's (96, 176, 256, 336), 1031 of 1031 gradients, replay twice equal.
The mask dtype cast: on a float64 batch bit-equal as above; on an int64 batch the loss moves by 1e-8 relative and the gradients by 1.7e-4 - 3.1e-4 global rel_rms (the part of the loss that
sees the mask is now computed in fp64; the worst single parameter, `atom_feat_to_atom_pos_update.0.bias`, 3.9e-3 - 3.7e-2, is the near-zero-gradient bias). A fp64 whole-model reference was
not possible: the upstream step hard-codes fp32 casts (`bmm` mixed Float / Double fails), so there is no fp64 number for the full step; the recycle split itself changes no module, only the order
and the capture of the same kernels, and the one dtype change goes toward fp64. Unit test `tests/design/test_boltzgen_micrograph.py::test_split_recycle_graphs_equal_eager_for_every_recycling_count`
(toy step: loss, gradients and the generator offset equal to eager for r = 0..3 from 1 + 1 + 1 graphs).

### BoltzGen Infer: pre-warmed stage workers, tried and not kept (2026-12-19, H100, `1g13prot`, N=8 = 10 designs, same-job alternating repeats, nvidia-smi 100 ms; logs `$HOME/fj-w-bgi6-logs/`)

Aim: hide the host stretches between the design sampler and the first folding kernel behind GPU work. Two changes were built on top of the 2-lane default and measured against it in the same job (`runtime.off=lanewarm` / default arm), 3 repeats each:

* the waiting lane runs a first-call set-up of its prebuilt refold model on a stand-in input (the run's own design item 0, featurised by the design step's featuriser; 283 tokens, 5.4 s of host time, `predict_step` under the lane's seed context);
* the inverse-folding model (`SolubleMPNN.__init__`, 1.5-2 s of host work) built ahead (waiting lane: in its wait loop, coordinator: in a thread while the sampler runs) and taken over by the step.

| N=8, 3 repeats | wall (s) | steady window util (%) | whole (%) | peak GPU MiB |
|---|---|---|---|---|
| default (2 lanes, `c2300a1`) | 46.9 / 46.1 / 46.4 (job `94705`) | 77.4 / 80.0 / 79.6 | 50.4 / 51.0 / 51.1 | 22613-22819 |
| + refold warm-up + IF pre-build | 49.9 / 48.4 / 48.4 | 78.1 / 78.3 / 78.6 | 50.1 / 51.2 / 51.9 | 20563-22027 |
| default (job `94709`) | 46.2 / 46.7 / 47.1 | 78.3 / 77.2 / 77.6 | 51.1 / 50.2 / 50.2 | 22609-22613 |
| IF pre-build only (`runtime.off=lanewarm`) | 47.2 / 47.3 / 47.1 | 81.3 / 78.8 / 77.6 | 50.6 / 50.1 / 49.4 | 22613-22739 |

Neither moved the steady window beyond the run-to-run spread (77-81 %), and the warm-up made the wall 2 s longer: the sampler is graph-bound and saturates the card, so the warm-up's GPU work and host time stretch it one for one (design step 12.0 s against 10.6 s). Both were dropped; the patch is `$HOME/fj-w-bgi6-logs/prewarm_attempt.patch`.

Why the gap does not close: with both models resident and warm the card still idles 3.6-4 s (smi bins 1, 2, 15, 56 % after the sampler's last 100 %) between the sampler's end and the first folding kernel. That is the dependency chain itself, no first-call set-up in it: design writers (0.9-1.2 s, files appear only when the batch has finished; a single batch up to 10 designs cannot be split under byte identity), the inverse-folding step (Lightning trainer, data module, first group's featurisation, decode, group writer: 2.4-2.7 s of the step wall) and the folding step's own trainer / data loader / first featurised design before its first kernel (about 1.8 s after the step's start print). At N=8 the window is 28-31 s, so each second of it is 3-3.5 points: 98 % needs at most 0.6 s of idle in the window, the chain alone is 3.6-4 s. There is no other GPU work to put into the gap at N<=10 (one design batch, then the stages that depend on it), so 98 % is not reachable at N=8 by hiding host stretches; with the chain shortened to its 1-2 s floor the ceiling is about 90 %. At N=32 the sampler's later batches overlap the chain: 90.2 % (one run, recorded above); the nsys cross-check and a new N=32 row were not run because no code change was kept.

### BoltzGen Infer: lane count and a sampler-only lane 0, tried and not kept (2026-12-19, H100 node01, `1g13prot`, N=8 = 10 designs, same-job alternating repeats, nvidia-smi 100 ms; logs `$HOME/fj-w-bgi7-logs/`, jobs 94718 / 94721)

| N=8, 3 repeats | wall (s) | steady util, `util.py` (%) | whole (%) | peak GPU MiB |
|---|---|---|---|---|
| 2 lanes (default) | 47.7 / 46.0 / 49.2; 48.4 / 48.1 / 46.8 | 77.8 / 77.7 / 72.6; 76.3 / 76.9 / 78.5 | 48.0-51.0 | 22613-22813 |
| 3 lanes | 51.1 / 51.2 / 50.7 | 74.7 / 74.2 / 75.3 | 48.3-49.0 | 23818 |
| 4 lanes | 52.1 / 51.8 / 51.8 | 73.9 / 76.3 / 73.8 | 48.2-49.3 | 32500-32700 |
| 3 lanes, lane 0 samples only | 51.4 / 50.1 / 49.8 | 73.8 / 80.1 / 80.6 | 47.7-49.0 | 24018 |

More lanes only lengthen the wall (the sampler and the host stretches of the extra lanes contend); a sampler-only lane 0 is inside the spread. Nothing kept. The in-process hand-off of the design/IF/fold stages (no files, no per-stage Lightning trainer) was not built: the stages' inputs are featurised from the written cif/npz (coordinates rounded by the cif text), so a byte-identical bypass has to reproduce that parse and the loader/collate path.

### BoltzGen Infer: where the last 7 % at N=8 sit, and a deferred trunk capture, not kept (2026-12-21, H100 node02, `w-bgi13`; logs `$HOME/fj-w-bgi13-logs/`, jobs 96855 / 96856 / 96857 trace, 96842 CPU profile, 96861 A/B)

Timeline of one N=8 run (trace timestamps (a local, uncommitted trace patch) in the writer processes, the feature daemons, `Boltz.predict_step` and the lookups, joined with the 100 ms `nvidia-smi` log; the
trace code is not committed). Seconds from the sampler's last step (job 96856, run 3); the window is 6.2 -> 27.1 s of the run:

| span | idle (smi < 85 %) | what is on the chain |
|---|---|---|
| sampler end -> inverse-folding kernels | 0.4 s at 0-4 % | design writers 0.22 s (hand-over, pickle, `to_mmcif`), feature daemons 0.22 -> 0.52 s, inverse-folding lane collates, first decode at +0.8 s |
| inverse-folding end -> first refold kernels | 0.9 s at 3-10 % | hand-over 0.11 s, 10 writers 0.04-0.19 s, refold features done 0.30-0.65 s after the hand-over, lane 1's step set-up (trainer, loader, model cache) until the first lookup at +0.5 s, then its first forward 0.47 s on the host (template features, input embedder, first Triton cache loads) before the first 100 % bin |
| design_folding entry | 0.3 s | first call of the second token count |
| rest of the window (8.4 -> 21.5 s and 22 -> 27 s) | 0 | both lanes' items alternate with the 0.17-0.19 s item gap of each lane never coinciding: 100 % in every bin |

* **Hand-over of the inverse-folding output in memory (item 1):** the daemons' per-design featuriser call is 135 ms (folding) / 86 ms (design_folding), of which `parse_mmcif` is 16 / 15 ms
  (`cpuprof_96842`, 10 designs of the reference run, cProfile; `process_atom_features` is 121 / 51 ms). Skipping the file round trip therefore removes at most ~15 ms a design from the
  daemon, and the writer (0.04-0.19 s after its 0.11 s hand-over) is the only other part, on a chain that also holds the lane's step set-up; a Structure handed over in memory would also have
  to reproduce the three-decimal rounding of the written mmCIF to keep the npz coordinates byte-identical. Not built: the bound is ~0.2 s of the 1.3 s transition, about 1 point.
* **Pre-launching the non-trunk Triton kernels (item 2):** not built. The refold model's `_invalidate_inference_caches` (called by `Predict.run` / `train` / `_apply`) drops the captured graphs at each
  step start, so only the Python / Triton-dispatch part of a stand-in forward would survive, and a stand-in forward needs a refold-shaped batch that no file provides before the designs exist
  (the design step's batch has other keys and its first-forward side effects on `inference_counter` and the sampler noise ordinal would have to be undone).
* **Graphing the eager glue of design_folding (item 3):** not built. The 3,959 gaps of 0.1-1 ms (0.96 s in the nsys union) are not visible to `nvidia-smi` (every 100 ms bin of the middle of the run reads 100 %),
  so they cannot move the steady-window util the rows report.
* **Tried, measured, not kept:** lane 0 captures only the first refold token count after its sampler and the second one between its first refold item and the next (where lane 1 keeps the card busy),
  instead of both before its first refold (`runtime.off=deferrest`). The capture works (0.43 s, graphs equal; run outside autocast: inside the step's autocast the capture raised
  `BackendUnsupported` and switched the runner off for the rest of the process, 2 of 7 runs 85 %). Same-job alternating, 7 runs each, cold and 2nd dropped (n=5): steady 92.3 % (75.9-94.3) vs 92.0 % (81.4-93.8)
  without it, wall 49.7 s (44.9-51.5) vs 44.6 s (44.4-48.5). No gain; the node showed 1-2 stalled runs per arm of ~10 s that the earlier rounds did not see (run 1 and 3 of the new arm, 6 of the old).
* **What 98 % needs at N=8:** at most 0.45 s of idle in the 21 s window; the chain above holds 1.6 s that no step shortened by the rounds so far (and none here) closes, because each link is host work
  on the dependency design -> inverse folding -> refold of ONE batch of ten designs. Overlapping the transition with GPU work needs the design batch split in two sampler calls (the first five designs
  would go through inverse folding and refolding while the second five sample), which changes the bf16 roundings of the samples (`lanes.plan`: a batch of 5 draws other roundings than a batch of 10), so the files are no longer
  byte-identical to the unsplit run. Not done without the owner's decision.

### BoltzGen Infer: the design batch in sampler sub-batches (2026-12-21, H100 node02, `w-bgi14`; logs `$HOME/fj-w-bgi14-logs/`, jobs 96868 N=8 / 96869 N=16 / 96870 N=32 A/B, 96863 / 96872 equivalence, 96865 timeline)

`design.boltzgen.subbatches=S` (`design.boltzgen.subbatches`, default 1 = off; `runtime.off=subbatch` forces it off) cuts one design item of 10 designs into S sampler calls of 10/S designs
(S must divide `diffusion_samples`; only where lane 1 is the idle inverse-folding lane, i.e. the layout of `runtime.off=handoffif` absent). Lane 0 samples all sub-batches; lane 1 inverse-folds a
sub-batch's designs as soon as its files exist (the inverse-folding group is one sub-batch, still padded to the 16-row decode graph) and a share that spans several sub-batches is read part by part
(`lanes.segments`, `_Deferred`), so the first sub-batch is inverse-folded and its refold inputs made while the next one samples. Design `i` keeps its noise rows (`sample_generator(seed, i)`),
its file number and its item seed; only the batch the kernels see changes (5 or 2 rows instead of 10), so the bf16 roundings differ.

Same-job interleaved A/B (arms alternate per repeat in one job; cold and 2nd repeat dropped; median (min-max) of the kept repeats; steady = `window.py` rule, whole = whole command; the three jobs ran
at the same time on one node, 16 CPUs each). `base` = `design.boltzgen.subbatches=1` of the same tree (= the previous tree's path), `s2` = 5 + 5 designs, `s5` = 5 calls of 2 designs.

| N | arm | repeats kept | steady | whole | wall (s) |
|---|---|---|---|---|---|
| 8 (10 designs) | base | 5 | 93.7 % (91.8-93.7) | 54.5 % (52.5-55.2) | 43.5 (42.9-44.6) |
| 8 | s2 | 5 | 94.6 % (92.3-95.0) | 55.6 % (52.0-56.3) | 44.8 (44.5-47.7) |
| 8 | s5 | 5 | **95.4 %** (92.2-96.1) | 59.7 % (57.1-60.1) | 48.4 (47.8-50.2) |
| 16 (20 designs) | base | 5 | 94.0 % (89.2-94.2) | 68.6 % (65.6-68.9) | 67.8 (67.5-69.1) |
| 16 | s5 | 5 | 94.1 % (92.3-95.4) | 71.7 % (70.5-72.7) | 77.4 (76.0-78.3) |
| 32 (40 designs) | base | 3 (5 runs a job) | 96.1 % (95.6-96.2) | 78.9 % (77.0-80.0) | 112.6 (111.6-117.0) |
| 32 | s5 | 3 | 96.6 % (95.0-96.8) | 81.5 % (81.3-83.4) | 132.8 (130.0-133.2) |

Not kept as a default: **98 % is not reached** (N=8 best arm 95.4 %, N=16 no change, N=32 +0.5 within the spread), and the whole-command wall grows (+3 % at s2, +11 % at s5 for N=8; +14 % N=16; +18 % N=32)
because sampler calls of 2 designs run less efficiently than one of 10 (their GPU time is longer, which is part of why the util share rises). It stays an opt-in flag.
At N=16 / 32 the rule also changes the layout: with sub-batches lane 0 samples every design (items >= lanes no longer split the items over the lanes).

Where the idle is with sub-batches (stack-sampled run, `prof_96865`, N=8, 100 ms bins, s5): the window is 28 s with ~1.5 s below 90 %: the sampler end -> first refold kernel stretch is 1.2 s (s2: ~2 s; unsplit ~1.7 s)
and now holds only lane 0's step transition (dataloader reset, the analysis children's fork, `srun` validation: 0.5 s, 8.3 -> 8.8 s) followed by both lanes' first eager refold forward (8.8 -> 9.6 s at 17-35 %: `cast_weights` / Triton cache loads / first launches of the refold stacks, which
each lane does once in its own process); the rest are the start of the design_folding step (0.3 s) and the tail (0.3-0.5 s). 98 % at 28 s needs <= 0.56 s of idle: these three ~1.2 + 0.3 + 0.4 s are what remains,
and none of them is shortened by cutting the sampler batch further.
Tried and not kept: forking the analysis children at the command's start instead of at lane 0's first generated step (`runtime.off=earlywatch`, reverted): steady 96.0 % vs 95.8 % (n=5, s5, N=8), but the wall 69.8 s vs 48.6 s.

Equivalence (not bit identity; design `i` is a different draw of the same sampler distribution once the batch changes): `tools/design_measure/subbatch_equiv.py`, same command and seed, unsplit vs split output directories, PYTHONHASHSEED=0.
* N=8, S=2 (10 designs, `smoke_96863`): the 1 design whose residue types and atom count equal in both arms (file `i` in the design step's output) differs by 0.25 Å raw rms / 0.11 Å after a rigid fit (the spread between different designs of the same run: 11-15 Å); 9 of 10 designs have a different residue
  composition (the design step writes the designed sequence), so atom counts differ and there is no coordinate comparison; per-design metrics agree in distribution (N=10 each arm: iptm 0.189 +- 0.069 vs 0.181 +- 0.065, complex pLDDT 0.669 +- 0.021 vs 0.663 +- 0.013, design ptm 0.749 +- 0.016 vs 0.751 +- 0.009, liability score 174 vs 171).
* N=32, S=5 (40 designs, `smoke_96872`): the 4 designs with equal atom counts in the design step's output: raw rms median 0.43 Å (max 2.4), fitted rms median 0.12 Å (max 2.3), against 11.1 Å between different designs; inverse-folded sequence identity of the 2 designs with equal length 96 % / 98 %;
  metric means (unsplit vs split, sd of the unsplit arm): iptm 0.285 vs 0.306 (0.176), ptm 0.527 vs 0.539 (0.078), complex pLDDT 0.661 vs 0.675 (0.031), complex ipde 9.27 vs 8.88 (3.9), bb_rmsd_design 1.46 vs 1.24 (1.1), interaction pae 20.7 vs 20.1 (5.2), design ptm 0.732 vs 0.740 (0.056) -- every mean within 0.7 sd of the other arm.
* The fp64 reference check of the accuracy standard is not applicable to this change: the kernels and their numerics are unchanged, only the batch dimension of the sampler call differs (rows are independent), so the per-row error vs fp64 is the unsplit run's; the observable effect is the trajectory divergence above.
## ESM-IF1 sampling (2026-12-20, H100, 4UV3 chain A = 248 residues, T = 1, reference script outside the repository (upstream needs biotite for its structure loader); logs `$HOME/esmif1-logs/bench-*.out`)

Upstream `GVPTransformerModel.sample`, one sequence per call (fp32, incremental decoding, no CUDA graph; it cannot batch draws), against the
port (`Sampler.sample`, encoder + noise + graph replays + read-back in the timed call, CUDA-graph step). Cold and 2nd repeat dropped, median of
the rest (spread = min-max); steady = `window.py` over the repeats, whole = the whole command incl. imports, weight load and graph capture.

| N sequences | arm | time (s) | spread (s) | repeats kept | speed-up | steady util (%) | whole (%) |
|---|---|---|---|---|---|---|---|
| 4 | upstream | 3.563 | 3.553-3.579 | 4 | 1 | 0 (no busy window) | 24.6 |
| 4 | port fp32 | 0.318 | 0.317-0.318 | 6 | 11.2x | 98.4 | 38.8 |
| 4 | port bf16 | 0.230 | 0.230-0.231 | 10 | 15.5x | 98.9 | 33.3 |
| 64 | port fp32 | 0.627 | 0.626-0.627 | 10 | 91x (1) | 99.1 | 64.4 |
| 64 | port bf16 | 0.263 | 0.262-0.263 | 18 | 217x (1) | 98.0 | 52.4 |
| 256 | port fp32 | 1.200 | 1.199-1.200 | 10 | 190x (1) | 100.0 | 77.9 |
| 256 | port bf16 | 0.352 | 0.352-0.352 | 18 | 648x (1) | **97.1** | 61.0 |

(1) upstream measured at N = 4 only (0.891 s per sequence); N = 64 / 256 are 0.891 s x N, linear because upstream decodes one sequence per call.
Steady util >= 98 % holds in 6 of 7 rows; bf16 at N = 256 (0.35 s per call) is 97.1 %: the host work between calls (255 per-sample generator
launches, the encoder's launches) is a visible share of a 0.35 s call. Peak GPU memory 0.8-2.9 GB. Whole util is low because the command is
7-20 s, mostly imports, the 1.7 GB checkpoint load and capture. Not measured: A100, 5090, B200; a fused / custom-kernel decoder (the step is
~400 small kernels, launch-bound inside the graph); multi-backbone batches; the encoder inside a graph.

### With the encoder captured and the calls pipelined (2026-12-21, same card and backbone; jobs 96642 sync / 96643 pipelined, logs `$HOME/esmif1-logs/u/`)

The encoder and the cross-attention cache are now captured with the step (one graph per 64-slot cache block), the up/down copies are
pinned and non-blocking, and `sample_stream` enqueues call k+1 before the designs of call k are built. Same rule for the numbers
(cold + 2nd dropped, median of the kept repeats, `window.py` over the repeats).

| N | arm | time (s), pipelined | time (s), sync | steady, pipelined | steady, sync | whole, pipelined | speed-up vs upstream |
|---|---|---|---|---|---|---|---|
| 4 | fp32 | 0.253 | 0.255 | 99.91 | 99.73 | 37.1 | 14.1x |
| 64 | fp32 | 0.398 | 0.423 | 99.96 | 99.56 | 59.4 | 143x (1) |
| 256 | fp32 | 0.656 | 0.659 | 99.91 | 99.71 | 72.0 | 348x (1) |
| 4 | bf16 | 0.235 | 0.235 | **100.00** | 99.13 | 48.8 | 15.2x |
| 64 | bf16 | 0.274 | 0.274 | **100.00** | 99.68 | 62.5 | 208x (1) |
| 256 | bf16 | 0.309 | 0.336 | **99.94** | 99.40 | 63.2 | 738x (1) |

(1) the same linear upstream baseline as the table above (0.891 s per sequence). Every row is now >= 98 % steady, including the
bf16 N = 256 call that was 97.1 % before this pass. The pipelining is worth 4-8 % of the wall where the call is long enough for the
host work of building the designs to overlap (N = 64 fp32, N = 256 bf16) and nothing where it is not. Peak 0.8-2.9 GB, unchanged.
bf16 sequences are reproducible run to run and match fp32's at a fixed seed (see the engine side: no cuDNN SDPA, the GVP
aggregation as a deterministic incidence GEMM).

## ProteinMPNN / LigandMPNN (2026-12-21, RTX 5090 `cssb-rtx` and RTX A5000 `cssb` gpu02, branch `w-mpnnu` on `int-newmodels`, engine `e-mpnnu`)

The rows of the unified table above. These two families run on the 5090 and the A5000 only, and their kernels are Triton on
both cards; the H100 tables of `kernels/mpnn_*` are untouched.

### Configurations and the upstream arms

Inputs are the LigandMPNN release's own: `4GYT.pdb` (354 residues, with a ligand) and `2GFB.pdb` (3464 residues, with a ligand).
Weights are the released `v_48_020.pt` (ProteinMPNN) and `ligandmpnn_v_32_010_25.pt` (LigandMPNN).

| Row | FoldJet command | Upstream command |
|---|---|---|
| Sample | `design sample STRUCT --checkpoint W --num 32 --batch 8 --temperature 0.1` | ProteinMPNN `protein_mpnn_run.py --num_seq_per_target 32 --batch_size 8 --sampling_temp 0.1`; LigandMPNN `run.py --model_type ligand_mpnn --batch_size 8 --number_of_batches 4 --temperature 0.1` |
| Score | `design score STRUCT --checkpoint W --orders 500` | ProteinMPNN `protein_mpnn_run.py --score_only 1 --num_seq_per_target 500`; LigandMPNN `score.py --autoregressive_score 1 --batch_size 1 --number_of_batches 500` |
| Train | `design mpnn-train CACHE OUT --model protein|ligand --max-steps N --log-every 25` | no released training command runs here (ProteinMPNN's `training/training.py` wants the `pdb_2021aug02` dataset, LigandMPNN ships no training script), so the comparison is one training step at matched shapes: `tools`-side `step10k.py` runs the released module's own forward + backward + Adam (fp16 autocast, upstream's gradient checkpointing) against the engine's bf16 graphed step |

Both arms of every row run in one session on one card, 7 runs each (cold and 2nd dropped, n=5) except where the row says
otherwise; `nvidia-smi --query-gpu=utilization.gpu` is sampled every 100 ms for the whole session and each run's window is cut
out by its own start and end (`tools/design_measure/window.py` rule: a busy run is >= 5 consecutive samples >= 90 %, nothing
trimmed inside).

### Accuracy against a float64 reference (not bit identity)

Per-residue log-probabilities of the engine's modules with the released weights, L = 640, B = 2, against the same modules'
pytorch backend in float64 on the same inputs. `rms/ref` is the rms error over the rms of the reference (3.55 protein, 3.95
ligand).

| Card | Model | Arm | rms | max | rms/ref |
|---|---|---|---:|---:|---:|
| RTX 5090 | ProteinMPNN | pytorch fp32 | 1.11e-03 | 4.61e-02 | 3.14e-04 |
| RTX 5090 | ProteinMPNN | pytorch bf16 | 8.61e-03 | 1.41e-01 | 2.43e-03 |
| RTX 5090 | ProteinMPNN | **triton bf16 (shipped)** | **8.49e-03** | **1.44e-01** | **2.40e-03** |
| RTX 5090 | LigandMPNN | pytorch fp32 | 8.74e-04 | 5.18e-02 | 2.21e-04 |
| RTX 5090 | LigandMPNN | pytorch bf16 | 1.23e-02 | 2.68e-01 | 3.12e-03 |
| RTX 5090 | LigandMPNN | **triton bf16 (shipped)** | **1.16e-02** | **1.22e-01** | **2.92e-03** |
| A5000 | ProteinMPNN | pytorch bf16 | 9.57e-03 | 1.58e-01 | 2.70e-03 |
| A5000 | ProteinMPNN | **triton bf16** | **8.41e-03** | **1.79e-01** | **2.37e-03** |
| A5000 | LigandMPNN | pytorch bf16 | 1.44e-02 | 1.87e-01 | 3.64e-03 |
| A5000 | LigandMPNN | **triton bf16** | **1.17e-02** | **1.13e-01** | **2.95e-03** |

The Triton path is closer to float64 than the same model's pytorch bf16 path on both cards and both models. Against the
released implementation itself: upstream's own `--score_only` over 200 orders of 4GYT reports mean 1.6753, `design score
--orders 200` 1.6744.

### What was fixed in this pass

* `design score`: the decoding orders replayed one eager model call each (about twenty launches per pass), so the command's GPU
  phase was mostly gaps -- 2GFB with 500 orders ran 9185 launches and 0.32 s of kernels inside a 0.70 s span (45 % busy,
  nsys kernel union) and never reached a busy 100 ms run at all. The pass is now captured once and replayed per order
  (`GRAPH_FROM_ORDERS = 16`, below which the capture costs more than it saves): 1242 launches, 0.575 s span, 55 % busy, and the
  protein row's steady window appears (100 %, 0.5 s). Warm, per command on the 5090: 3.8x at 500 orders on a 354-residue
  backbone (372 -> 97 ms), 1.14x on 2GFB (384 -> 336 ms: that one is kernel-bound). The log-probabilities are bit-identical to
  the eager loop (max difference 0.0e+00 at 4, 10, 50, 200 and 500 orders, both models).
* A5000 launch-config tables: every `design sample` / `design score` run on that card warned that a dozen ops fell back to their
  decorator default (`mpnn_output`, `mpnn_transition`, `mpnn_decoder_preact`, `mpnn_node_message`, the three ligand families).
  The pretuner, run on the card over both modules at the lengths of these configurations, added 46 keys and re-measured 327
  (engine commit "MPNN launch-config tables of the A5000"). One miss is left: `mpnn_output_fwd_triton` float32 at the 384 bucket
  with `LOG_PROB=1` -- a kernel of a few microseconds, which the pretuner's measurement cases do not reach. The 5090 tables had
  no miss in any of the four paths.

### Where the remaining idle is

* Sample (both models, 5090): 97.2-97.3 % kernel-union busy inside the window. 1.0 % of it is 11-12 gaps of 1-5 ms, one pair per
  sampling batch (the per-batch restart and the host copy of the finished batch's probabilities); 1.5 % is 13.8 k gaps under
  5 us between the per-position graph replays -- the decode is one replay per decoded residue, so that share is the launch of a
  replay and cannot go away without decoding several positions per launch. Not fixed (the measured steady util is already >= 98 %).
* Train (both models, A5000): the whole-window figure is 85.5 % (protein) / 88.7 % (ligand) because a 600-step run captures 59
  CUDA graphs, one per padded shape, each with a `torch.compile` of that shape; over the second half of the window, when the
  shapes are mostly captured, the same runs are at 98.7 % / 97.5 %. A paper run is 150k steps, where the captures are noise.
  The loader is not the cause (wait 0.9-1.5 % of the step).
* Score: at 500 orders the whole GPU phase is 0.26-0.32 s, shorter than the busy-run rule's 0.5 s, so the LigandMPNN row had no
  steady figure at 500 orders. `--orders` is a command parameter, so both Score rows are also measured at 5000 orders (compute interval 2.5-3 s, `scscale` logs on `cssb-rtx`): steady 100.0 % (ProteinMPNN) and 100.0 % (LigandMPNN), no idle to fix inside the window; the whole-command figure (63 % / 60 %) is import, weight load and graph capture before the first order, not GPU idle.

### Logs

| Row | Host | Logs |
|---|---|---|
| Sample (both models), Score at 200 orders | `cssb-rtx` | `~/mwe/design/mpnnu/logs/{psample,pscore,lsample,lscore}.{times,smi.csv}`, per-run `out_*.log` |
| Score at 500 orders, before and after the capture | `cssb-rtx` | `~/mwe/design/mpnnu/logs/score500{,g}.{times,smi.csv}` |
| nsys kernel-union analysis, GPU phases, accuracy, 5090 training step | `cssb-rtx` | `~/mwe/design/mpnnu/logs/{nsys,post5090,verify,verify2}.log`, reports `~/mwe/design/mpnnu/nsys/` |
| Train rows (command) | `cssb` | `~/mpnn_train/mpnnu/logs/{trprot3,trlig}.{times,smi.csv}`, trainer logs `~/mpnn_train/mpnnu/work/out/tr_*/log.jsonl`, summaries `sum_19225{25,30,48}.log` |
| Training step at matched shapes | `cssb` | `~/mpnn_train/mpnnu/logs/stepfull_1922516.log` (protein), `stepsmall_1922524.log` (ligand, batches that fit), `stepfull_1922517.log` (the 10k-token out-of-memory) |
| Table coverage, before and after the pretune | `cssb` | `~/mpnn_train/mpnnu/logs/tables_1922403.log`, `misses_1922497.log`, pretune `pretune_1922412.log`, merge `merge_1922458.log` |

Harness: `~/mwe/design/mpnnu/work/bench/` on the 5090 box and `~/mpnn_train/mpnnu/work/bench/` on cssb (`lib.sh`, `row_*.sh`,
`summarise.py`, `step10k.py`, `acc_mpnn.py`, `gpuphase.py`, the `*.sbatch` jobs), with `tools/design_measure/window.py` and
`util.py` copied in beside them.

### BoltzGen Infer: which Triton kernels a real H100 design run launches, and what removing them is worth (2026-12-21, H100 node02, `w-bgi15`; logs `$HOME/fj-w-bgi15-logs/`, audit jobs 97356 / 97364 / 97369 / 97401 / 97405, A/B 97383)

Measured with a `sitecustomize` that wraps `triton.runtime.jit.JITFunction.run` in every Python process of the run (design process, two lane processes), logging the launch count, the
Python call chain and the seconds of each kernel's first launch (harness outside the repository, `$HOME/fj-w-bgi15-logs/aud/`). N=8, warm Triton cache, no Inductor (`dynamo counters {}`), no
nvcc build in the run (every artifact lookup HIT except one probed `triattn_h100_front3_sm90_v2-4432...` variant that is not built and not needed), `engine_mpnn` not in the loop (pytorch).

| Triton kernel | where | why it is there |
|---|---|---|
| `kernels.dit` `_gate_res_adaln`, `_flash_bias`, `_swiglu_ab`, `_ln`, `_adaln`; `kernels.atom` `_k_adaln_qkvg`, `_k_win_attn`, `_k_out_transition`, `_k_segmean`; `kernels.kabsch` `_kabsch3` | upstream's fused diffusion step (`Diffusion.forward_fast_step`, in the sampler graph) | the engine `diffusion` part is opt-in (`design.boltzgen.opt_in=diffusion`) |
| `kernels.pair_bias._pb_kernel`; cuEq `layer_norm_transpose` + `fused_sigmoid_gated_dual_gemm` (triangle multiplication); `kernels.triattn` `_bias_prep`, `_flash_triattn_fwd` | confidence head's 4-block Pairformer in the folding steps | the engine `confidence` part is opt-in (fp32 single track accuracy) |
| cuEq `layer_norm_transpose`, `fused_sigmoid_gated_dual_gemm`; `triattn` `_bias_prep`, `_flash_triattn_fwd` | the 4 pair blocks of the MSA module (`connect_msa` moves only PWA and OPM) | upstream's `pairformer_layer` runs as is |
| `kernels.atom._k_gather_keys` | atom encoders of the input embedder / diffusion conditioning | upstream |
| `kernels.kabsch._kabsch3` | `weighted_rigid_align_fast` in the sampler graph | upstream |

The trunk (64 blocks) and the token-distance stack run on the engine `cuda` backend (census: `Pairformer`, `Triangle*`, `Transition`, `AttentionPairBias` cuda, `LayerNorm` pytorch).

First-launch cost (warm file cache, process-local, fork-reset): 0.18 s (lane 0) / 0.19 s (lane 1) summed over all 16 kernels, of which `_k_gather_keys` 0.06-0.08 s; the whole non-trunk Triton set
costs < 0.2 s per process, 0.5-0.7 points of a 28 s window. cProfile of the first and the later `Boltz.predict_step` of lane 1 (jobs 97405): 2.72 s vs 2.62-2.64 s, so the first forward of a lane costs about 0.1 s more than a later one. The 0.4-0.8 s that
bgi12-14 attributed to Triton cache loads is therefore not Triton.

A/B, N=8, same job, alternating, 6 repeats, cold and 2nd dropped (n=4), `design.boltzgen.opt_in=diffusion,confidence` (every remaining Triton kernel of the table's first two rows replaced by the engine's `cuda` blocks) vs base:

| arm | steady (`window.py`) | wall (s) |
|---|---|---|
| base | 92.8 % (90.8-93.7) | 45.1 (45.0-48.3) |
| diffusion + confidence on the engine | 89.3 % (86.6-91.2) | 85.0 (85.0-91.3) |

Not kept: the engine paths are slower (wall x1.9) and do not raise the steady util; nothing changed in the code.

### BoltzGen Infer: where the N=8 transition idle sits now, and keeping the allocator cache across steps, not kept (2026-12-21, H100 node02, `w-bgi16`; logs `$HOME/fj-w-bgi16-logs/`, profile job 97409, A/B 97416)

Stack-sampled N=8 run (`prof_97409`, 100 ms bins, window 23.4 s, steady 93.7 %): the idle inside the window is the stretch from the sampler's end (3.2 s) to the first refold kernel (4.9-5.3 s), ~1.4 s,
plus the tail (24-26 s, outside the window). In that stretch **lane 0 is not idle on the host: it runs its own `lane_warmup` -> `precapture_trunk`** (two trunk graph captures, 3.2 -> 5.4 s, 0.0-0.5 GPU
util: `cast_weights`, tensor-map encodes, warm-up passes) while lane 1 inverse-folds (3.5-4.2 s, 50-82 %) and then sets its folding step up (4.2 -> 4.9 s: Lightning accelerator `setup` with `empty_cache`,
transfer, Triton cache-key hashing of the first launches). Both lanes are therefore on the host at once, and the card is fed by neither.

Tried: `CUDAAccelerator.setup` leaves cuBLAS workspaces and the allocator cache alone when the module is already resident (as `kept_teardown` already does at the end of a step), so the step's set-up
does no `empty_cache()` and the memory `reserve_ahead` mapped stays mapped. Files byte-identical to the base (md5 over every cif/npz, 7 of 7 repeats, PYTHONHASHSEED=0). Same-job alternating, 7 repeats,
cold and 2nd dropped (n=5), median (min-max):

| N=8 | steady (`window.py`) | whole | wall (s) |
|---|---|---|---|
| base | 93.5 % (85.4-94.4) | 53.2 % (49.0-54.1) | 44.7 (43.8-48.3) |
| setup keeps the cache | 91.1 % (82.1-93.7) | 51.9 % (43.2-53.2) | 45.7 (44.2-54.7) |

No gain (the node showed 1-2 stalled runs per arm); reverted. 98 % at N=8 is still out of reach by host-chain trimming: it needs <= 0.5 s of idle in 23 s, the stretch above holds ~1.4 s and its two halves
(lane 0's captures, lane 1's step set-up) are each host-bound in a different process. N=32 not re-run (nothing kept).

### MPNN fixed-length step rows: Score and Train at L = 256 / 384 / 512 (2026-12-21, `w-meas3`)

`tools/design_measure/stepu.py` (FoldJet arm only, Triton, bf16 autocast, random-init weights, one CUDA graph replayed for 20 s; Train = forward + backward graph + fused Adam, Score = teacher-forced forward only), batches of ~10k tokens (39x256, 26x384, 20x512), 7 runs per cell, cold + 2nd dropped (n=5), `row_stepu.sh` + `window.py` / `util.py` via `summarise.py`. Whole = the whole process (import, build, warm-up, capture, 20 s loop), not the real `design` command (no fixed-length CLI mode exists). No launch-config fallback warning in any log (A5000 and 5090 tables cover 384 and 512). Logs: A5000 `cssb:~/mpnn_train/mpnnu/logs/su_*` (jobs 1924214-1924217), 5090 `cssb-rtx:~/mwe/design/mpnnu/logs/su_*`.

## Mosaic / BoltzDesign1 step at bucket 64: dead work removed (2026-12-23, H100 node01, branches `w-o4mos` / `e-o4mos`; logs `$HOME/kw-o4mos/logs/`)

PDL1 chain A (115) + 60-residue binder = 175 tokens -> bucket 192, CUDA-graph step, same-process alternating A/B (`$HOME/kw-o4mos/run/ab_cfg.py`, 6 warm reps, cold + 2nd dropped, spread <= 0.6 ms). Identical losses (3 steps, 6 digits) and bit-identical
designs (`design_00000.npz` cmp-equal, same sequences) between the start state and the final state, Mosaic and BoltzDesign1.

| change | where | step 192 | step 320 / 448 |
|---|---|---|---|
| start (merged `design`: bucket 64, k2trimul, k1triattn) | | 139.0 ms | 309.3 / 584.5 ms |
| distogram folds run `PairformerBlock.pair_track` (the single attention and single transition of all 64 blocks never feed the distogram) | `targets.py`, engine `modules/pairformer.py` | 136.6 -> 126.8 ms (1.077x alone) | |
| Pairformer blocks keep their activations instead of being checkpointed (each block's forward ran twice) as far as `0.5 x` the free device memory allows (`trunk_kept_blocks`, 6000 B per pair entry per block) | `targets.py` | 126.8 -> 104.5 ms (both: 1.306x) | 251.4 (1.231x) / 529.2 ms (1.105x): 448 keeps about 27 of 64 blocks |
| fused TriangleAttention backward skips `tri_wgrad` when no parameter requires grad (the design models are frozen) | engine `triattn_h100_sm90.py` (`FUSED_NOWG`), `h100_sm90.py` / `h100_up64.py` `wgrad=False` | 103.5 -> 97.2 ms (1.065x) | 296.4 -> 285.5 (1.038x) / 564.4 -> 546.4 ms (1.033x), forced checkpointing |
| final, merged with `design` | | **99.5 ms (1.396x)** | 241.0 / 511.8 ms |

Memory: peak +7.9 GiB (every block checkpointed) -> +20.8 GiB at 192 (12.9 GiB of kept activations); 448 peaks at about 62 GiB. Switches for an A/B: `design.hallucination.trunk_ckpt=always|never|auto`, `design.hallucination.pair_only=0`, `design.hallucination.activation_share`, `FJE_TRIATTN_FUSED_NOWG=0`.
Real command (`design hallucinate mosaic` / `boltzdesign1`, 150 / 155 steps, `window.py`): design loop 20.9 s -> 14.9 s (Mosaic), 21.5 -> 15.1 s (BoltzDesign1); steady 99.87 / 100.00 / 99.99 % (Mosaic x2, BoltzDesign1), whole 59.5-61.0 %.

## Mosaic / BoltzDesign1 steady util, and the AlphaFold 2 step's copy census (2026-12-23, H100 node01, branches `w-o6pair` / `e-o6pair`; logs `$HOME/kw-o6pair/logs/`)

**Real commands, `window.py`** (`design hallucinate mosaic` / `boltzdesign1`, PDL1 chain A, binder 60, 1 design, seed 0, job 102683; one process each, the o5frozen tree): 

| command | window | steady (`window.py`) | min 1-s bin | idle (< 50 %) | whole command | wall |
|---|---|---|---|---|---|---|
| Mosaic (run 1) | 14.0 s | **99.99 %** | 99.8 | 0.00 % | 57.7 % | 24.7 s |
| BoltzDesign1 | 14.4 s | **99.99 %** | 99.8 | 0.00 % | 59.2 % | 24.7 s |
| Mosaic (run 2) | 14.0 s | **100.00 %** | 100.0 | 0.00 % | 58.2 % | 24.4 s |

**Mosaic step census** (175 tokens, bucket 192, graph replay, 92.0 ms/step, job 102684): TriMul joint `b7_joint_nowg` 9.6 %, TriAttn backward (`bwd_q8` 8.9 + `bwd_kv` 6.0 + `tri_head_bwd` 5.3 + `tri_gate_bwd` 3.8) 24.0 %, TriAttn forward 7.5 % (+ `tri_front` 3.4, `tri_tail` 2.5), `single_b1_nowg` 6.9 %, Transition fwd+bwd 8.2 %; copies (`direct_copy`, 45 launches) 1.3 %. No copy group reaches 3 % there; the TriAttn family is 37 % of the step and is the only group where >= 5 % needs kernel work.

**BindCraft2 / AF2 step census** (binder 60, bucket 64 = 192 padded, 202.6 ms of kernels per replay, job 102691): the four `aten` copy kernels are 23.5 ms = 11.6 % in 8340 launches. Attribution by an eager step under a `TorchDispatchMode` (`af2_profile.py`, `AF2_COPY=1`, job 102722; est. time = max(2.5 us, bytes / 2.5 TB/s)):

| group | launches | est. | share of the step |
|---|---|---|---|
| block entry / exit casts of the pair stream (`connect._run`: fp32 -> bf16 in, bf16 -> fp32 out, forward 96 + 96, backward 52 + 52 + the extra stack) | ~470 | 4.0 ms | ~2.0 % |
| `TriangleAttention` end-node `out.contiguous()` (transposed output) | 208 | 1.6 ms | 0.8 % |
| fp32 master -> bf16 weight casts of the shallow-MSA modules under `master_autocast` (msa.py 547-553, 1210-1222) | ~1600 | ~3 ms | ~1.5 % |
| MSA activation / bias-plane casts (`[1,2,192,8,32]`, `[1,8,192,192]`, ...), forward + backward | ~1500 | ~3 ms | ~1.5 % |
| bool mask copies, tiny clones (OPM small_s, upstream attention) | ~3000 | ~4 ms | ~2 % |

No group is 3 % alone, and the pair-stream round trip cannot be dropped by a hand-off between blocks: upstream's block adds the outer-product update to the fp32 stream between the two casts. The fp32 GEMMs (6.3 % of the step, 1100 launches) are upstream's `MSATransition` and the MSA attention projections at 384 rows x 256: the two-row MSA stack that is still upstream (`msa_att_col` 13.7 ms, `msa_transition` 7.0 ms per step in the per-op bench) is the one group above 5 %.

**Shallow-MSA column attention + MSA transition on the engine** (`connect.SHALLOW_MSA_ROUTES`, `design.hallucination.af2_shallow_msa=col,transition|all`; engine `MSAColumnAttention` `col_small` core (cherry-picked from `e-kaf3-column`), `TransitionAF2` `cuda` at d = 256 / 64, update-only). Same-process alternating CUDA-graph A/B (`af2_profile.py`, `AF2_INPROC=msa`, 9-11 reps, first two dropped, spread < 0.2 ms):

| arm vs upstream statements | step | ratio | job |
|---|---|---|---|
| column attention only | 198.67 -> 191.70 ms | 1.036x | 102753 |
| MSA transition only | 211.73 -> 208.48 ms | 1.016x | 102754 |
| both | 211.75 -> 201.17 ms / 198.62 -> 188.56 ms | **1.053x / 1.053x** | 102741 / 102760 |

**Not enabled by default.** The design gradient against the float64 port (`GRADBIS=1 GRAD64=load`, job 102767 vs 102768, the same sequence): `connect msa` cosine 0.966 (row attention only, as shipped) -> 0.663 with both routes (|g| 12.7 -> 44.3; column only 0.926, transition only 0.911); `GRADCHK`, 8 random sequences, mean cosine of the connected step vs the unconnected port: 0.265 shipped, 0.051 both routes, -0.015 column only, 0.067 transition only (jobs 102786-102789). The shipped baseline is itself far from 1 on these sequences (the bf16 pair stream), but both routes move the MSA stream, which upstream keeps in float32, through bf16 GEMMs and make it worse, so the 5 % is not kept on; the code stays behind the switch. Unit level (`test_the_shallow_msa_column_and_transition_routes_match_float64`): update error 4.0e-3 (transition) against float64, MSA gradient 4.4e-2 at the bf16 floor, upstream 3e-7.
