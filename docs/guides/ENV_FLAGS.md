# Configuration (no behaviour-changing environment variables)

FoldJet uses a single typed configuration system ([`src/foldjet/config.py`](../../src/foldjet/config.py)), loaded from `~/.config/foldjet/config.toml` (or the path in `FOLDJET_CONFIG`), the CLI options and the Python API (`scoped_config`). No environment variable changes behaviour.

`tests/runtime/test_env_flags.py` enforces that runtime code under `src/foldjet/` reads settings through `foldjet.config.get_config()` and never reads `FOLDJET_*`, `BG*`, `FJ_*`, or `FF_*` environment variables directly, and that no doc or docstring names a `FOLDJET_*` variable that `foldjet.runtime.env` or `foldjet.config` does not declare.

## Bootstrap Environment Variables (4 total)

| Name | Scope | Default | Purpose |
|---|---|---|---|
| `FOLDJET_CONFIG` | User | `~/.config/foldjet/config.toml` | Path to FoldJet TOML configuration file. |
| `FOLDJET_HOME` | User | `~/.cache/foldjet` | Base cache directory bootstrap override (used if `paths.home` is unset in `config.toml`). |
| `FOLDJET_BG_COMPAT` | Internal | off | Activates native BoltzGen stand-in modules in spawned child processes (`sitecustomize`). |
| `FOLDJET_BG_BLOCK` | Internal | off | Blocks real `biotite`/`gemmi_ext` imports in spawned child processes (`sitecustomize`). |

## Removed environment variables

The variables below used to override a config field. They are no longer read: one that is still set makes `load_config` (and model loading) raise `RuntimeError`, naming the config field to use (`foldjet.config.REMOVED_ENVIRONMENT`). Set the field in `config.toml`, a CLI option, or `scoped_config({...})` in Python; a child process started by FoldJet (BoltzGen lanes, batch workers) gets the active config through `FOLDJET_CONFIG` (`foldjet.config.child_environment()`). List fields (`runtime.off`, `design.boltzgen.opt_in`, `design.static_models`, `design.hallucination.af2_shallow_msa`) are TOML arrays.

| Removed variable | Config field |
|---|---|
| `FOLDJET_CHECKPOINT_DIR` | `paths.checkpoint_dir` |
| `FOLDJET_CCD_DB` | `paths.ccd_db` |
| `FOLDJET_RUNS` | `paths.runs` |
| `FOLDJET_MSA_SERVER` | `runtime.msa_server` |
| `FOLDJET_MSA_TIMEOUT` | `runtime.msa_timeout` |
| `FOLDJET_KEEP_ORIGINALS` | `runtime.keep_originals` |
| `FOLDJET_DEBUG` | `runtime.debug` |
| `FOLDJET_RELEASE_ROOT` | `paths.release_root` |
| `FOLDJET_BENCHMARKS` | `paths.benchmarks` |
| `FOLDJET_CCD_CIF` | `paths.ccd_cif` |
| `FOLDJET_STEREO_EXTRA` | `paths.stereo_extra` |
| `FOLDJET_IO_THREADS` | `io.threads` |
| `FOLDJET_NATIVE_LEVEL` | `io.native_level` |
| `FOLDJET_NATIVE_IO` | `io.native` |
| `FOLDJET_DETERMINISTIC` | `runtime.deterministic` |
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
| `FOLDJET_PX_ENCODER_ONCE` | `design.pxdesign.encoder_once` |
| `FOLDJET_PX_ONE_NOISE` | `design.pxdesign.one_noise` |
| `FOLDJET_PX_STATIC` | `design.pxdesign.hoist_static` |
| `FOLDJET_DESIGN_TIGHT_EXTENT` | `design.tight_extent` |
| `FOLDJET_STATIC` | `design.static` |
| `FOLDJET_STATIC_<MODEL>` | `design.static_models` (entry `"<model>=0"` or `"<model>=weights"`) |
| `FJ_DESIGN_CKPT` | `design.hallucination.trunk_ckpt` |
| `FJ_DESIGN_PAIR_ONLY` | `design.hallucination.pair_only` |
| `FJ_DESIGN_SAVED_BPE` | `design.hallucination.saved_bytes_per_pair_entry` |
| `FJ_DESIGN_ACT_SHARE` | `design.hallucination.activation_share` |
| `FJ_EF2_RAGGED` | `design.hallucination.ragged_rows` |
| `FJ_AF2_SHALLOW_MSA` | `design.hallucination.af2_shallow_msa` |

The engine's own switches (`FJE_*` and the engine's `FOLDJET_ENGINE_FP8`-style names) belong to `foldjet-engine`; FoldJet reads them in one place, `foldjet.models.design.shared.connector.engine_switch`. Variables FoldJet itself sets for the libraries it drives (`CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`, `PYTORCH_CUDA_ALLOC_CONF`, `CUBLAS_WORKSPACE_CONFIG`, `TRITON_CACHE_MANAGER`, `DATA_PATH`, `WANDB_MODE`, `OPENBLAS_*`) are infrastructure, not FoldJet settings.
`runtime.off = ["a", "b"]` switches off the named measurement-switch optimisations (`sampler`, `overlap`, `writers`, `ifbatch`, `earlyanalysis`, `residentmodels`, `batchednoise`, `itemrng`, `readahead`, `ifgraph`, `stream`, `undrawn`, `streams`, `hostfree`, `aegraph`, `outdirs`, `te`, `early_cuda`, `stagepipeline`, `lanemodel`, `subbatch` (BoltzGen Infer: forces `design.boltzgen.subbatches` back to 1, the design item as one sampler call), `stagehandoff` (BoltzGen Infer stage hand-off: feature daemons featurise each design for the next stage the moment its files exist, and the inverse-folding and refold models are built while the design step starts; `handofffeat` and `handoffbuild` switch off one half each; `handoffgc` keeps upstream's gc.collect + empty_cache between steps; `handoffif` keeps every design's inverse folding in the lane that designed it (on: when the designs are fewer than the lanes, lane 1 inverse-folds them all while lane 0 samples); `handoffwarm` leaves a lane that waits for its designs idle (on: it captures the inverse-folding decode graph and the refold trunk graphs of the run's token counts meanwhile); served only for runs without `skip_existing` / `--subprocess`, anything else is computed as upstream does), `tritonstat` (BoltzGen connected runs: off = Triton's own cache manager, whose lookup `mkdir`s every kernel's cache directory at its first launch; on: an existing directory is only `stat`-ed, a missing one is made as Triton makes it; skipped when `TRITON_CACHE_MANAGER` is set); for BoltzGen training `micrograph` (the whole micro-batch, forward + loss + backward + gradient accumulation, as one CUDA graph per shape; off = the earlier per-stack graphs), `micro_sharedpool` (off = one private memory pool per micro-batch graph) `micro_prewarm` (off = capture each shape when first seen), `micro_split` (off = one graph per recycling count: the recycling passes are graphs of their own, replayed r times) and `micro_dtype` (off = the `fake_atom_mask` int64 / float64 dtypes name separate graphs)). `design.boltzgen.opt_in = ["diffusion"]` connects BoltzGen's opt-in parts. `design.boltzgen.single_precision = "bf16"` opts BoltzGen's pair and single tracks out of fp32. `io.native = false` leaves upstream's own gemmi/biotite.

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
gather_grad = true
foreach_grad_accum = true

[design]
tight_extent = true         # false: the whole bucket instead of the tight extent
static = true               # false: capture scopes off for every model
# static_models = ["demo=weights"]   # per model: "<model>=0" or "<model>=weights"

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
ahead_last = 48
pad_chunks = true
compat = true
encoder_once = true
one_noise = true
hoist_static = true
graph_reuse = true
fused_step = true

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
trunk_ckpt = "auto"          # "auto" | "always" | "never"
pair_only = true
saved_bytes_per_pair_entry = 6000
activation_share = 0.5
ragged_rows = 16
# af2_shallow_msa = ["col", "transition"]   # or ["all"]
```
