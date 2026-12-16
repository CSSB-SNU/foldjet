# Environment variables

Every FoldJet environment variable is declared once in [`src/foldjet/env.py`](../../src/foldjet/env.py) and read through its typed accessors. Pre-rename `FOLDFORGE_*` names are copied to unset `FOLDJET_*` names at import time by [`src/foldjet/_envcompat.py`](../../src/foldjet/_envcompat.py).

`tests/runtime/test_env_flags.py` fails if runtime code under `src/foldjet/` reads an undeclared or direct FoldJet environment variable outside the registry.

## Paths

| Name | Type | Default | Description |
|---|---|---|---|
| `FOLDJET_HOME` | path | `~/.cache/foldjet` | Base cache directory (falls back to `~/.cache/foldforge` if present). |
| `FOLDJET_CHECKPOINT_DIR` | path | `<home>/checkpoints` | Override converted-weights directory. |
| `FOLDJET_CCD_DB` | path | `<home>/ccd/preprocessed_CCD.lmdb` | Override preprocessed CCD LMDB path. |
| `FOLDJET_RUNS` | path | `<home>/runs` | Override default prediction runs directory. |
| `FOLDJET_RELEASE_ROOT` | path | `<home>/releases` | Override released-implementations environments directory. |
| `FOLDJET_BENCHMARKS` | path | `<home>/benchmarks` | Override benchmark input sets directory. |

## Structure & native I/O

| Name | Type | Default | Description |
|---|---|---|---|
| `FOLDJET_NATIVE_IO` | bool | `1` (on) | Use native C++ structure core (`0` restores upstream biotite/gemmi/atomworks for debugging). |
| `FOLDJET_NATIVE_LEVEL` | str | `""` | Force native library ISA level (`x86-64` or `x86-64-v3`) with no fallback. |
| `FOLDJET_IO_THREADS` | int | auto | Thread count for native CIF/PDB parallel reader/writer. |
| `FOLDJET_IO_TIMING` | bool | off | Emit C++ native CIF I/O timing breakdown (read in `fjstruct_fast.cpp`). |
| `FOLDJET_CCD_CIF` | path | auto | Path to CCD `components.cif` for native AtomWorks adapter. |
| `FOLDJET_CCD_COMPONENTS` | path | auto | Path to CCD `components.cif` for native writers and BoltzGen/AtomWorks stand-ins. |
| `FOLDJET_STEREO_EXTRA` | path | unset | Optional JSON file supplying stereochemistry reference for file-defined ligands. |
| `FOLDJET_COPY_FALLBACK` | bool | off | `1` forces upstream token loop in `aw_copy` instead of native copy. |
| `FOLDJET_BG_COMPAT` | bool | off | Internal: `1` activates BoltzGen native stand-in modules in spawned children (`sitecustomize`). |
| `FOLDJET_BG_BLOCK` | bool | off | Internal: `1` makes real `biotite`/`gemmi_ext` imports fail in spawned children (`sitecustomize`). |
| `FOLDJET_PX_COMPAT` | bool | `1` (on) | `0` disables FoldJet's native biotite stand-in for PXDesign. |
| `FJ_GEOM_SRC` | path | unset | Development override: path to native geometry library source/binary. |
| `BG_NO_FAST_PARSE` | bool | off | Presence disables BoltzGen native fast CIF parser hook. |

## Runtime, determinism & engine

| Name | Type | Default | Description |
|---|---|---|---|
| `FOLDJET_DETERMINISTIC` | bool | off | `1` enables deterministic algorithms and deterministic CUBLAS workspace in design commands. |
| `FOLDJET_ENGINE_FP8` | str | `""` | Engine 3.x FP8 route spec; when set, batch worker logs FP8 route counters and rescale retries. |
| `FOLDJET_OFF` | set | `""` | Comma-separated list of design start-up/runtime optimisations to switch off for A/B measurement. |
| `FOLDJET_ON` | set | `""` | Comma-separated list of opt-in design parts to enable (e.g. `diffusion`, `confidence`). |
| `FOLDJET_NVTX` | bool | off | Non-empty enables NVTX host-phase ranges in hallucination loop. |
| `FOLDJET_GATHER_GRAD` | bool | `1` (on) | `0` disables custom Triton gather-backward kernel (uses PyTorch backward). |
| `FF_ALLOW_SIZE_MISMATCH` | bool | off | Non-empty allows batch worker to proceed when target size mismatches. |
| `FF_PREFETCH_DEBUG` | bool | off | Non-empty enables `dense_atoms` prefetch debug payload. |

## Design: CLI & hallucination

| Name | Type | Default | Description |
|---|---|---|---|
| `FOLDJET_DESIGN_WARM` | bool | `1` (on) | `0` skips background CUDA context warm-up during design CLI startup. |
| `FOLDJET_DESIGN_WARMUP` | int | `1` | Number of warm-up steps before hallucination CUDA graph capture. |
| `FOLDJET_DESIGN_TIMINGS` | bool | off | Non-empty records and prints wall-clock phase timestamps in hallucination. |

## Design: BoltzGen

| Name | Type | Default | Description |
|---|---|---|---|
| `FOLDJET_BOLTZGEN_SINGLE` | str | `fp32` | Pairformer single/pair stream precision on H100 (`fp32` default; `bf16` opts both tracks out). |
| `FOLDJET_BOLTZGEN_DIFFUSION` | str | `mixed` | Engine BoltzGen denoiser stream mode: `mixed` / `bf16` / `fp32` / `mixed32`. |
| `FOLDJET_BG_TRACE` | bool | off | Non-empty enables verbose BoltzGen denoiser step tracing. |
| `FOLDJET_WRITERS` | int | `3` | Number of forked writer processes for BoltzGen design outputs. |
| `FOLDJET_IF_WORKERS` | int | `6` | Number of forked dataloader workers for BoltzGen inverse folding. |
| `FOLDJET_IF_PREFETCH` | int | `2` | Prefetch queue depth for BoltzGen inverse-folding batches. |
| `FOLDJET_IF_CHECK` | bool | off | Non-empty compares BoltzGen inverse-folding graph decode against upstream sample once per run. |
| `FOLDJET_ANALYSIS_PROCS` | int | `2` | Number of worker processes for BoltzGen early analysis. |
| `FJ_TOK_FP32` | str | unset | Development switch for BoltzGen token DiT hybrid fp32 mode. |
| `BGMAXGRAPHS` | int | `6` | Maximum cached CUDA graphs per BoltzGen training graph wrapper. |
| `BGMAXEVICT` | int | `4` | Maximum graph evictions before BoltzGen training falls back to eager on shape churn. |
| `BGGRAPH_SHARE` | str | `""` | BoltzGen training graph sharing mode (e.g. `stream`). |
| `BGBUCKET` | int | `512` | Atom-count padding bucket multiple for BoltzGen training structure graph (`0` disables). |
| `BGFAST_SKIP` | set | `""` | Comma-separated BoltzGen training engine parts to skip for ablation. |
| `BGNOTRUNKGRAD` | bool | off | Non-empty disables BoltzGen training trunk forward+backward CUDA graph. |

## Design: PXDesign

| Name | Type | Default | Description |
|---|---|---|---|
| `FOLDJET_PX_AHEAD` | int | `2` | Maximum host run-ahead replays for PXDesign sampler (`0` unbounded). |
| `FOLDJET_PX_PAD` | bool | `1` (on) | `0` disables PXDesign fixed-chunk row padding (runs exact sample count). |
| `FOLDJET_PX_MARKS` | bool | off | Non-empty prints MARK stage timestamps during PXDesign runs. |

## Design: RFD4

| Name | Type | Default | Description |
|---|---|---|---|
| `FOLDJET_RFD4_PSK` | bool | `0` (off) | Non-zero enables experimental `rfd4-proteina-psk` architecture variant. |
| `FOLDJET_GRADS_IN_PLACE` | bool | `1` (on) | `0` disables in-place parameter gradient accumulation in RFD4 engine trunk. |
| `FOLDJET_HEADS` | bool | `1` (on) | `0` disables fused RFD4 output heads/losses. |
| `FOLDJET_AE_ENGINE` | bool | `1` (on) | `0` disables engine CUDA kernels in RFD4 autoencoder training. |
| `FOLDJET_FAST_DATA` | bool | `1` (on) | `0` keeps upstream RFD4 training data pipeline unchanged. |
| `FOLDJET_MAIN_THREADS` | int | `1` | CPU thread count for torch ops in RFD4 training main process. |
| `FOLDJET_PARSE_CACHE` | bool | `1` (on) | `0` disables RFD4 training parse cache. |
| `FOLDJET_HYDRA_POLICY_CACHE` | bool | `1` (on) | `0` disables RFD4 Hydra policy namespace cache. |
| `FOLDJET_VALIDATE_EVERY` | int | `1` | Validate every N-th RFD4 training example (default `1` = every example). |
| `FOLDJET_EXAMPLE_CACHE` | path | unset | Optional on-disk RFD4 training example pool directory. |
| `FOLDJET_EXAMPLE_VARIANTS` | int | `4` | Number of cached variants per example when `FOLDJET_EXAMPLE_CACHE` is set. |
| `FOLDJET_EXAMPLE_VERIFY` | int | `0` | Verify first N cache hits per worker against fresh rebuild. |
| `FOLDJET_FUSED_NS` | bool | `1` (on) | `0` replaces fused Newton-Schulz kernel with `torch.baddbmm` in RFD4 Muon. |
| `FOLDJET_FUSED_OPT` | bool | `1` (on) | `0` disables fused optimizer kernels in RFD4 training. |
| `FOLDJET_FUSED_EMA` | bool | `1` (on) | `0` disables fused EMA updates inside RFD4 optimizer kernel. |
| `FOLDJET_PRECAPTURE` | bool | `1` (on) | `0` skips upfront recycle CUDA graph precapture in RFD4 training. |
| `FOLDJET_PAIR_EMBED` | bool | `1` (on) | `0` disables fused pair-embedding kernel in RFD4 training. |
| `FOLDJET_SEQ_FEATS` | bool | `1` (on) | `0` disables fused sequence-feature kernels in RFD4 training. |
| `FOLDJET_PACKED_TRANSFER` | bool | off | `1` opts in to packed host→device batch transfer in RFD4 training. |

## Design: MPNN

| Name | Type | Default | Description |
|---|---|---|---|
| `FJ_PROFILE_PRODUCER` | path | unset | Optional cProfile output path for MPNN batched producer process. |

## Training

| Name | Type | Default | Description |
|---|---|---|---|
| `FOLDJET_FOREACH_GRAD_ACCUM` | bool | `1` (on) | `0` disables foreach gradient accumulation in `train/step.py`. |
| `FF_BENCH_PASSES_SEQ` | str | unset | Comma-separated sequence of recycle pass counts for training benchmark. |
| `FF_STEP_GRAPH_DEBUG` | bool | off | Non-empty enables step-graph debug logging. |
