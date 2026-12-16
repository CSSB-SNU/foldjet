# Configuration & Bootstrap Environment Variables

FoldJet uses a single typed configuration system ([`src/foldjet/config.py`](../../src/foldjet/config.py)), loaded from `~/.config/foldjet/config.toml` (or the path in `FOLDJET_CONFIG`), instead of ad-hoc environment variables.

`tests/runtime/test_env_flags.py` enforces that runtime code under `src/foldjet/` reads settings through `foldjet.config.get_config()` and never reads ad-hoc `FOLDJET_*`, `BG*`, `FJ_*`, or `FF_*` environment variables directly.

## Bootstrap Environment Variables (4 total)

| Name | Scope | Default | Purpose |
|---|---|---|---|
| `FOLDJET_CONFIG` | User | `~/.config/foldjet/config.toml` | Path to FoldJet TOML configuration file. |
| `FOLDJET_HOME` | User | `~/.cache/foldjet` | Base cache directory bootstrap override (used if `paths.home` is unset in `config.toml`). |
| `FOLDJET_BG_COMPAT` | Internal | off | Activates native BoltzGen stand-in modules in spawned child processes (`sitecustomize`). |
| `FOLDJET_BG_BLOCK` | Internal | off | Blocks real `biotite`/`gemmi_ext` imports in spawned child processes (`sitecustomize`). |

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
