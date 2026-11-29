# F1 addendum: where the GPU idles in a FoldBench run, and what compile changes (2026-11-28)

Measured on the F1 ablation code (FoldForge 671be49 + the `--order input` patch, worktree `wt-idle`; engine 3.0.10; H100, node01), AF3 bf16,
11 trunk passes, 200 steps. The code changes were tried in that worktree behind environment flags (`FB_*`); the ones of the full-run "C"
configuration (section 4) are in this repository since 2026-11-29, as the default: `ExecutionConfig.deferred_finish` (set by the FoldBench
worker), `--release-graphs never`, thread_local graph capture, `_engine_pair` outside the compiled step. `--no-overlap` restores the earlier runner.
Run directories: `~/foldforge-scratch/paper/F1/h100/gpu_idle/`.

## 1. GPU idle

| Where | Size | How measured |
|---|---|---|
| Inside a seed, steady state | GPU busy ~97 % (trunk 98.8 %, diffusion + heads + output 91-94 %) | nsys with NVTX ranges per phase, 8r5w (1,016 tokens), CUDA-graph executions counted (`scripts/seed_nsys.py`, `scripts/nsys_ranges.py`) |
| Output decode on the GPU thread | 0.12 s / seed at 1,016 tokens, 0.30 s at 1,916 | phase timers (`IDLEPROF`): sampler 1.49 / 3.24 s, restore + fold release 0.000 s, heads 0.22 / 1.03 s |
| Size-bucket change (> 512 tokens) | 8-14 s of compile per new bucket, twice | warm-up timers + `TORCH_LOGS=recompiles`; dynamo bytecode tracing 6.9 s, a restarted trace 3.0 s, inductor (cache hits) 2.6 s |
| <= 512-token buckets (seed-grouped) | 0.5-2 s per bucket | same |
| Whole run, 46 mixed targets, 3 workers + MPS | nvidia-smi utilisation mean 82.8 %; low windows = model load, bucket changes, the single-worker small-target stretch | `scripts/idle_analyze.py` (nvidia-smi 100 ms) |

The second compile per bucket came from `TokenDiTStack._engine_pair` (an identity / `_version` cache inside the compiled diffusion step): dynamo guards on
`_pair_source is None`, so the first call compiles, fills the cache and the second recompiles; the `_version` check also breaks the graph.

## 2. Changes tried (wt-idle, A/B on the same targets, outputs compared byte for byte)

| Change (flag) | Effect | Outputs |
|---|---|---|
| `@torch.compiler.disable` on `_engine_pair` | second compile per bucket gone (warm-up 2: 10.7 s -> 0.02 s at 1,024; 9.0 -> 0.02 s at 640); first target of a > 512 bucket 9-13 s faster; est. 1.2-1.7 % of FoldBench | identical (100 / 100 CIFs) |
| Output decode on a finishing thread (`FB_DEFER_FINISH`) + `capture_error_mode="thread_local"` | -0.9 % on 46 targets (<= 512: -4 %; > 1,024: +0.4 %: the GIL slows the trunk launches) | identical (1,150 / 1,150); global capture mode broke 6 targets |
| + no host synchronize around trunk / sampler, event-driven hand-off (`FB_ASYNC`) | -4.6 % processing time on 46 targets, utilisation 86.6 -> 89.9 %, large-target windows 99-100 % | identical (1,150 / 1,150) |
| Engine pair made before the compiled step (`FB_HOIST_PAIR`) | first compile at 1,024: 14.3 -> 11.6 s, other buckets unchanged | identical (250 / 250) |
| Automatic dynamic shapes for the denoiser (`FB_DYN_STEP`) | no effect: still one trace per bucket (not active as written) | identical |

## 3. Accuracy: engine vs PyTorch, compile on vs off

7qrj (homo-trimer, 3 x 184 residues, interface_protein_protein), seed-matched samples (25 per arm):

| Comparison | Superposed all-atom RMSD, best chain permutation (median) |
|---|---|
| engine: compile on vs off | 0.22 A |
| PyTorch: compile on vs off | 0.27 A |
| engine vs PyTorch (both compile off) | 3.93 A |
| engine + compile vs PyTorch + compile | 3.83 A |
| different samples of one run | 2.8-3.2 A |

The earlier "8.4-8.6 A" were unsuperposed numbers; the chain permutation changes 1 of 25 samples (`scripts/perm_rmsd.py`).
Against the experimental structure (upstream FoldBench evaluator; `data/7qrj_gt_*.csv`):

| Arm | DockQ mean (min-max) | success | lDDT | TM |
|---|---|---|---|---|
| engine, compile + graph | 0.287 (0.251-0.319) | 25/25 | 0.709 | 0.797 |
| engine, eager | 0.288 (0.254-0.320) | 25/25 | 0.709 | 0.797 |
| PyTorch, eager | 0.270 (0.233-0.310) | 25/25 | 0.707 | 0.792 |
| PyTorch, compile + graph | 0.270 (0.233-0.303) | 25/25 | 0.708 | 0.792 |
| FoldBench F1 run (engine, compile) | 0.287 | 25/25 | 0.709 | 0.797 |

The 2026-11-17 protocol (`~/foldforge-scratch/ln_acc/dump.py`: PyTorch fp32 reference, engine bf16, PyTorch bf16) re-run on the current code
(`data/recon_7ur2_8fny_7qrj.txt`): 7ur2 / 8fny engine vs fp32 0.10-0.88 A per sample (as on engine 2.5.12), trunk error 1.7e-2 for both bf16 backends;
7qrj 4.2-6.4 A for the engine and 6.2-8.5 A for PyTorch bf16 vs fp32: 7qrj is sensitive to bf16 rounding itself, not to the engine. Consistent with F5
(27 targets, engine vs PyTorch eager, AF3 median Ca RMSD 0.36 A, p90 3.1 A; scores vs experiment within PyTorch's own s.d. for 92 %).

## 4. Full FoldBench with the overlap ("C"), compile on (2026-11-29)

C = graphs kept across residue buckets (`--release-graphs never`) + `FB_ASYNC=1 FB_DEFER_FINISH=1` + the `_engine_pair` and thread_local
fixes. First tried on 78 targets of 600-1,100 tokens (node01, three arms side by side): A (release per bucket, as F1) 2,180 s, B (never)
2,161 s (−0.9 %), C 2,052 s (−5.9 %); utilisation 88.2 → 93.9 %; B and C outputs byte-identical to A (1,950 / 1,950 CIFs, 78 / 78 rankings).

Full runs: all 1,522 targets, multi launch, 2 GPUs, node02 (as the F1 numbers), jobs 68550 / 68551; GPU-h = 2 × wall.

| Precision | no overlap (F1 until 2026-11-28) | compile off (node01) | **C** | C vs no overlap |
|---|---|---|---|---|
| bf16 | 17,939 s / 9.97 GPU-h | 17,973 s / 9.99 | **16,986 s / 9.44** | **−5.3 %** |
| FP8 | 14,835 s / 8.24 GPU-h | 14,566 s / 8.09 | **13,965 s / 7.76** | **−5.9 %** |

0 failures in all; out-of-memory retries (same settings, all passed): bf16 3 (no overlap 2), FP8 4 (4).

Per target size, time from start to done of the same targets (> 512 tokens; ≤ 512 targets share a GPU 3 ways, so per-target times do not
add up to throughput: there the wall time of the final stretch with only small targets left is used):

| Range | bf16 | FP8 |
|---|---|---|
| 513-1,024 (397) | −8.4 % | −6.9 % |
| 1,025-1,536 (85) | −4.0 % | −3.0 % |
| > 1,536 (63) | −1.7 % | −0.4 % |
| final ≤ 512 stretch, s per target | 3.36 → 3.03 (−10 %) | 3.56 → 2.98 (−16 %) |

FP8 gains less on the largest targets. nsys of two FP8 targets of the 1,920-token bucket (8oja first, 8ic7 steady; A vs C side by side,
`nsys_fp8C/`, the worker's `os._exit` patched to flush the trace): steady 8ic7 169.5 → 165.4 s (−2.4 %, under nsys); idle gaps of
0.1-1 s 25 (5.96 s) → 9 (1.72 s); host synchronize 22.4 → 0.9 s; steady windows 99-100 % busy; the decode thread made 6,446 CUDA calls
(1.6 s) and the GPU thread's launches were unchanged, so the decode thread does not slow the GPU thread. The smaller FP8 sum at > 1,536
tokens comes from a few targets 8-11 s slower in C (the first target of a bucket, and the 2,304-token bucket, where out-of-memory retries
happen: kept graphs make the allocator unmap at a bucket change). Removing every such loss would save ≤ 0.2 % of the run; not pursued.

## Files

| File | Content |
|---|---|
| `scripts/seed_nsys.py`, `scripts/nsys_ranges.py` | one target the way the worker runs it, NVTX per phase; per-range busy / idle and largest gaps from the nsys sqlite (include `CUPTI_ACTIVITY_KIND_GRAPH_TRACE`) |
| `scripts/idle_analyze.py` | union of kernel / memcpy intervals from an nsys sqlite |
| `scripts/compare_coords.py`, `scripts/perm_rmsd.py`, `scripts/recon_compare.py` | coordinate comparisons (file order; best chain permutation; vs the fp32 reference) |
| `scripts/nsys_fp8C.sbatch`, `scripts/nsys_ab_analyze.py`, `scripts/nsys_exit_flush_sitecustomize.py` | section 4 nsys A vs C (job 68642; the sbatch ran on the `wt-idle-fp8` worktree with the sitecustomize as `ENGINE_OVERLAY`) |
| `scripts/viewer_prep.py` | data of the 7qrj overlay viewer (ground truth + samples, superposed) |
| `data/` | 7qrj per-sample evaluator tables, the re-run of the 2026-11-17 protocol |
