# Configuration & Bootstrap Environment Variables

FoldJet uses a single typed configuration system ([`src/foldjet/config.py`](../../src/foldjet/config.py)), loaded from `~/.config/foldjet/config.toml` (or the path in `FOLDJET_CONFIG`), instead of ad-hoc environment variables.

`tests/runtime/test_env_flags.py` enforces that runtime code under `src/foldjet/` reads settings through `foldjet.config.get_config()` and never reads `FOLDJET_*`, `BG*`, `FJ_*`, or `FF_*` environment variables directly (only `foldjet.config` does, through the table below), and that no doc or docstring names a `FOLDJET_*` variable that `foldjet.env` or `foldjet.config` does not declare.

## Bootstrap Environment Variables (4 total)

| Name | Scope | Default | Purpose |
|---|---|---|---|
| `FOLDJET_CONFIG` | User | `~/.config/foldjet/config.toml` | Path to FoldJet TOML configuration file. |
| `FOLDJET_HOME` | User | `~/.cache/foldjet` | Base cache directory bootstrap override (used if `paths.home` is unset in `config.toml`). |
| `FOLDJET_BG_COMPAT` | Internal | off | Activates native BoltzGen stand-in modules in spawned child processes (`sitecustomize`). |
| `FOLDJET_BG_BLOCK` | Internal | off | Blocks real `biotite`/`gemmi_ext` imports in spawned child processes (`sitecustomize`). |

## Environment overrides of config fields

Each variable below sets the config field next to it (`foldjet.config.ENV_OVERRIDES`, read once in `load_config`; precedence: `scoped_config` > environment > `config.toml` > default). Booleans take `0/1`, `true/false`, `on/off`; list fields (`runtime.off`, `design.boltzgen.opt_in`) a comma list; an empty value counts as unset; an invalid value raises `ValueError` naming the variable.

| Variable | Config field |
|---|---|
| `FOLDJET_CHECKPOINT_DIR` | `paths.checkpoint_dir` |
| `FOLDJET_CCD_DB` | `paths.ccd_db` |
| `FOLDJET_RUNS` | `paths.runs` |
| `FOLDJET_RELEASE_ROOT` | `paths.release_root` |
| `FOLDJET_BENCHMARKS` | `paths.benchmarks` |
| `FOLDJET_CCD_CIF` | `paths.ccd_cif` |
| `FOLDJET_STEREO_EXTRA` | `paths.stereo_extra` |
| `FOLDJET_IO_THREADS` | `io.threads` |
| `FOLDJET_NATIVE_LEVEL` | `io.native_level` |
| `FOLDJET_NATIVE_IO` | `io.native` |
| `FOLDJET_DETERMINISTIC` | `runtime.deterministic` |
| `FOLDJET_ENGINE_FP8` | `runtime.engine_fp8` |
| `FOLDJET_GATHER_GRAD` | `runtime.gather_grad` |
| `FOLDJET_FOREACH_GRAD_ACCUM` | `runtime.foreach_grad_accum` |
| `FOLDJET_OFF` | `runtime.off` |
| `FOLDJET_ON` | `design.boltzgen.opt_in` |
| `FOLDJET_BOLTZGEN_SINGLE` | `design.boltzgen.single_precision` |
| `FOLDJET_BOLTZGEN_DIFFUSION` | `design.boltzgen.diffusion_mode` |
| `FOLDJET_WRITERS` | `design.boltzgen.writers` |
| `FOLDJET_IF_WORKERS` | `design.boltzgen.if_workers` |
| `FOLDJET_IF_PREFETCH` | `design.boltzgen.if_prefetch` |
| `FOLDJET_ANALYSIS_PROCS` | `design.boltzgen.analysis_procs` |
| `FOLDJET_LANES` | `design.boltzgen.lanes` |
| `FOLDJET_SUBBATCHES` | `design.boltzgen.subbatches` |
| `BGMAXGRAPHS` | `design.boltzgen.max_graphs` |
| `BGMAXEVICT` | `design.boltzgen.max_evict` |
| `BGBUCKET` | `design.boltzgen.bucket_atoms` |
| `FOLDJET_PX_AHEAD` | `design.pxdesign.ahead` |
| `FOLDJET_PX_PAD` | `design.pxdesign.pad_chunks` |
| `FOLDJET_PX_COMPAT` | `design.pxdesign.compat` |
| `FOLDJET_MAIN_THREADS` | `design.rfd4.main_threads` |
| `FOLDJET_FAST_DATA` | `design.rfd4.fast_data` |
| `FOLDJET_PARSE_CACHE` | `design.rfd4.parse_cache` |
| `FOLDJET_FUSED_OPT` | `design.rfd4.fused_opt` |
| `FOLDJET_VALIDATE_EVERY` | `design.rfd4.validate_every` |
| `FOLDJET_EXAMPLE_CACHE` | `design.rfd4.example_cache` |
| `FOLDJET_EXAMPLE_VARIANTS` | `design.rfd4.example_variants` |
| `FOLDJET_EXAMPLE_VERIFY` | `design.rfd4.example_verify` |
| `FOLDJET_DESIGN_WARMUP` | `design.hallucination.warmup_steps` |
| `FOLDJET_DESIGN_TIMINGS` | `design.hallucination.timings` |
| `FOLDJET_NVTX` | `design.hallucination.nvtx` |

`FOLDJET_OFF=a,b` (`runtime.off`) switches off the named measurement-switch optimisations (`sampler`, `overlap`, `writers`, `ifbatch`, `earlyanalysis`, `residentmodels`, `batchednoise`, `itemrng`, `readahead`, `ifgraph`, `stream`, `undrawn`, `streams`, `hostfree`, `aegraph`, `outdirs`, `te`, `early_cuda`, `stagepipeline`, `lanemodel`, `subbatch` (BoltzGen Infer: forces `FOLDJET_SUBBATCHES` back to 1, the design item as one sampler call), `stagehandoff` (BoltzGen Infer stage hand-off: feature daemons featurise each design for the next stage the moment its files exist, and the inverse-folding and refold models are built while the design step starts; `handofffeat` and `handoffbuild` switch off one half each; `handoffgc` keeps upstream's gc.collect + empty_cache between steps; `handoffif` keeps every design's inverse folding in the lane that designed it (on: when the designs are fewer than the lanes, lane 1 inverse-folds them all while lane 0 samples); `handoffwarm` leaves a lane that waits for its designs idle (on: it captures the inverse-folding decode graph and the refold trunk graphs of the run's token counts meanwhile); served only for runs without `skip_existing` / `--subprocess`, anything else is computed as upstream does), `tritonstat` (BoltzGen connected runs: off = Triton's own cache manager, whose lookup `mkdir`s every kernel's cache directory at its first launch; on: an existing directory is only `stat`-ed, a missing one is made as Triton makes it; skipped when `TRITON_CACHE_MANAGER` is set); for BoltzGen training `micrograph` (the whole micro-batch, forward + loss + backward + gradient accumulation, as one CUDA graph per shape; off = the earlier per-stack graphs), `micro_sharedpool` (off = one private memory pool per micro-batch graph) `micro_prewarm` (off = capture each shape when first seen), `micro_split` (off = one graph per recycling count: the recycling passes are graphs of their own, replayed r times) and `micro_dtype` (off = the `fake_atom_mask` int64 / float64 dtypes name separate graphs)). `FOLDJET_ON=diffusion` (`design.boltzgen.opt_in`) connects BoltzGen's opt-in parts. `FOLDJET_BOLTZGEN_SINGLE=bf16` opts BoltzGen's pair and single tracks out of fp32. `FOLDJET_NATIVE_IO=0` leaves upstream's own gemmi/biotite.

## `config.toml` Schema

```toml
[paths]
# home = "~/.cache/foldjet"
# checkpoint_dir = "~/.cache/foldjet/checkpoints"
# ccd_db = "~/.cache/foldjet/ccd/preprocessed_CCD.lmdb"
# runs = "~/.cache/foldjet/runs"
# ccd_cif = "/path/to/components.cif"
# stereo_extra = "/path/to/stereo.json"

[io]
# threads = 8          # omit for auto from CPU affinity
# native_level = ""    # "" = auto ISA, or "x86-64" / "x86-64-v3"

[runtime]
deterministic = false
engine_fp8 = ""
gather_grad = true
foreach_grad_accum = true

[design.boltzgen]
single_precision = "fp32"   # "fp32" | "bf16"
diffusion_mode = "mixed"    # "mixed" | "bf16" | "fp32" | "mixed32"
writers = 3
if_workers = 6
if_prefetch = 2
analysis_procs = 2
max_graphs = 6
max_evict = 4
bucket_atoms = 512
opt_in = []                 # e.g. ["diffusion", "confidence"]

[design.pxdesign]
ahead = 2
pad_chunks = true

[design.rfd4]
main_threads = 1
fast_data = true
parse_cache = true
fused_opt = true
validate_every = 1
# example_cache = "/path/to/cache"
example_variants = 4

[design.hallucination]
warmup_steps = 1
timings = false
nvtx = false
```
