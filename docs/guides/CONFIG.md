# Configuration

Every option that changes what a fold computes or how it runs is a key of the nested Pydantic `Config`
(`src/foldjet/models/config/runtime.py`), given with `foldjet fold <model> input.yaml --config runtime.yaml`.
A key left out has its default, and the defaults are the behaviour without any override. The config written next to a
run (`model.config.json`) records every key.

```yaml
backend: miniworld          # miniworld | cuequivariance | cuda | triton | anthropic | cueq | pytorch   (BACKENDS.md)
precision: bf16             # bf16 | fp32 | af3_default | model_default
mode: fast                  # fast | exact
trunk: {recycles: null, msa_depth: null}
diffusion: {steps: null}
execution:
  compile: false
  cuda_graph: false         # `foldjet fold` / `fold-batch` turn it on unless the key or flag is given, compile is on, or scope is not denoiser
  scope: denoiser           # denoiser | trunk | model
  confidence_sample_chunk: null   # samples per confidence-head call; null = the head's rule, 1 = sequential
  graph_pool_snapshot: false    # read each captured graph's memory pool (off: crashed a long run, see below)
engine:
  skip: []                  # [engine_modules]: every engine module on its pytorch backend, see below
  ops: {}                   # {op: backend}: single ops on another backend than `backend`, e.g. {trimul: anthropic}
  unsupported: fallback     # fallback | pytorch | error: an op the backend has no kernel for
  skip_dead_modules: true   # skip residual modules whose weights are ~1e-37 at inference, see below
debug:
  dense_spec_override: null # DenseSpec fields to replace, e.g. {confidence_reembed_pair: true}
```

## `trunk.recycles`

The **total number of trunk passes**, including the first, for every model.
`recycles: 10` runs the trunk exactly ten times; `recycles: 1` runs it once.
An omitted or null value defaults to ten. Zero and negative values are rejected.
The Python `load(..., recycles=...)` API and legacy `--recycles` flag use the same rule.
Output JSON records this total in both `recycles` and `trunk_passes`.

Before 2026-10-26, AF3, OpenFold3, Boltz-2, IntelliFold2 and ESMFold2 counted
additional passes: a setting of ten ran eleven. To reproduce those old workloads,
set eleven now. Protenix, OpenDDE, Chai-1 and RoseTTAFold3 already counted totals.
Historical benchmark records retain their original settings and timings.

## Resolved model and observed engine dispatch

The checkpoint report's `resolved_spec` records the final model conventions after family inheritance, `mode: exact` and
`debug.dense_spec_override`. Set-valued fields are sorted lists and infinite bounds are strings, so this is strict JSON. These describe the
loaded equation, not proof of kernel execution.

The load report also holds `backend`, `backends` (the plan: the backend of every op, the fallbacks and their reasons), `engine_backends.modules`
(per module: class, op, requested and chosen backend, reason), `precision` (`master` or `fp32`), `activation_dtype` and `parameter_dtype`
(always `float32`). Runtime results contain `engine_dispatch`: for every engine module that carries a backend guard, its backend and its
**host-observed** calls (`served_host_calls` per backend, `refused_host_calls` per reason; `host_observed: false` when none was seen). The counters
count Python calls including graph capture; compiled regions and CUDA-graph replays do not update them, so they are not a kernel trace and a
module with zero observations is not evidence that it did not run. Replay counts are the separate `cuda_graph_replays` /
`sampler_graph_replays` fields.

## `precision`

`bf16` (default) and `af3_default` run the engine's `master` precision: fp32 parameters, bf16 activations under autocast (`master`); `fp32` runs
plain fp32 (`fp32`); `model_default` is `af3_default`. There are no native-bf16 parameters. `af3_default` loads the released values exactly into
fp32 (a bf16 value is exact in fp32) and runs the diffusion head (denoiser, conditioning) in fp32 with the autocast disabled while the trunk and heads stay `master` (AF3's own policy; about 1.5x slower than `bf16`, measured structures not closer to `fp32`; `bf16` is unchanged; training keeps the head under bf16). The resulting engine precision is
`precision` in the load report.

## `backend`, `engine.ops`, `engine.unsupported`

`backend` is the kernel source of every op of the model: an engine backend (`pytorch`, `cuda`, `triton`, `anthropic`, `cueq`) or one of the two
policy aliases (`miniworld` = the engine's own kernels, per class `cuda` on an H100 else `triton` else `pytorch`; `cuequivariance` = `cueq`).
`engine.ops` pins single ops to another one; `engine.unsupported` says what an op does for a call its backend refuses (`fallback`: the next backend
of the engine ladder, cuda -> triton -> pytorch, after one log line; `pytorch`: the engine `pytorch` backend directly; `error`: raise). The ops, names and how to compare backends: [BACKENDS.md](BACKENDS.md).

## `engine.skip`

A debugging aid: `[engine_modules]` puts every engine module on its `pytorch` backend (what a CPU load does anyway), so the installed backends can
be ruled out at once. An unknown value is a config error. From Python: `load(..., engine_skip=("engine_modules",))`.

## `engine.skip_dead_modules`

Default `true`. A residual engine module whose every parameter is below 1e-30 (Protenix v1 carries 76 of them: the confidence head's triangle
attentions / multiplications and pair transition, 34 attention-pair-bias and 31 transition modules of the trunk) returns its input at inference
(`modules/dense/dead.py` sets the engine's `dead` flag once the weights are final; the output is bit-identical, only the work is skipped).
`false` runs every module: use it for a bit-exact A/B and for training (dead modules have parameters that train; `foldjet.train` clears the
flags itself). The load report lists what was flagged under `dead_modules`.

## `execution.graph_pool_snapshot`

Default `false`. `true` reads the memory pool of every captured CUDA graph (`torch.cuda.memory_snapshot`) to size its retained bytes. Nothing
uses that number, and in a process that captured a few hundred graphs the call crashed with heap corruption, so it is off.

## `engine_cache_dir` (removed)

foldjet-engine 2.5.0 has no autotune cache (launch configs come from the engine's pretuned tables). `engine_cache_dir` in `load_model` /
`predict` / `--engine-cache-dir` is accepted and ignored with one `DeprecationWarning`; `tools/build_autotune_cache.py` and its guide are deleted.

## `debug.dense_spec_override`

Replaces fields of the family's `DenseSpec` after it is chosen, to flip one forward convention of a release and
measure it. A field that changes a parameter shape makes the strict weight load fail loudly.

## CUDA allocator: expandable segments by default

`import foldjet` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` when neither `PYTORCH_CUDA_ALLOC_CONF` nor
`PYTORCH_ALLOC_CONF` (torch's newer name) is in the environment (`src/foldjet/runtime/allocator.py`). A variable that is present is kept as it
is, whatever its value: `PYTORCH_CUDA_ALLOC_CONF=` (empty) runs with torch's own defaults, any other value is yours. torch reads the
variable when its CUDA caching allocator initialises (the first CUDA allocation), so the default takes effect also when `torch` was
imported first; if CUDA is already initialised when `foldjet` is imported, the same setting is applied to the live allocator and the
segments allocated from then on are expandable. Child processes inherit the variable.

Why: on H100 (AF3, engine 2.5.12, bf16, compile + CUDA graphs, 2026-11-17; 3 targets of ~1,160 tokens) the same speed or 1-2 % faster
and 24 % less peak reserved memory, CUDA graph capture and replay unaffected.

## What stays an environment variable

Bootstrap and the machine, not behaviour: `FOLDJET_CONFIG`, `FOLDJET_HOME` (the locations `paths.checkpoint_dir`, `paths.ccd_db`, `paths.runs`, `paths.release_root`, `paths.benchmarks` are config fields); `CUDA_VISIBLE_DEVICES`, `SLURM_*`, `XDG_CACHE_HOME`,
`TORCH_EXTENSIONS_DIR`, `CUTLASS_PATH`, `PYTORCH_CUDA_ALLOC_CONF` (default above); the location of the Anthropic release for the `anthropic` backend, `FOLDJET_ENGINE_ANTHROPIC_ROOT` (BACKENDS.md); `CUBLAS_WORKSPACE_CONFIG` (set by `utils.seed` for deterministic cuBLAS); the
test inputs `FOLDJET_TEST_CCD_DB` and `FOLDJET_ENGINE_TEST_SOURCE`.

## Removed variables

These used to change behaviour and are now an error if they are set (`RuntimeError` from `Config(...)` and from the
loader), never silently ignored:

| removed | now |
|---|---|
| `FF_ENGINE_SKIP` | `engine.skip` |
| `FOLDJET_DENSE_SPEC_OVERRIDE` | `debug.dense_spec_override` |
| `FOLDJET_CONFIDENCE_SAMPLE_CHUNK` | `execution.confidence_sample_chunk` |
| `FF_TRUNK_BF16` | deleted: an experiment (bf16 trunk on an fp32 release under `af3_default`), concluded; the released dtypes stay |

The `FOLDJET_*` / `FJ_*` / `BG*` variables that overrode a config field or switched a design optimisation are listed in [ENV_FLAGS.md](ENV_FLAGS.md) (same error when set).
