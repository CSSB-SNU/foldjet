# FoldJet

**Many structure predictors, one environment, one set of kernels.**

FoldJet runs twelve released AlphaFold3-family structure predictors through one PyTorch graph on one GPU engine,
[foldjet-engine](https://github.com/CSSB-SNU/foldjet-engine) (fused kernels and the modules that wrap them). Every
predictor reads the same input file (YAML, FASTA or AF3 JSON; [INPUTS-AND-OUTPUTS.md](docs/guides/INPUTS-AND-OUTPUTS.md)) and
one CCD database. Each predictor is one entry in a table of its differences from AF3 (equations, checkpoint layout, confidence
head; `DenseSpec` in the code), not a second implementation. The repository also
holds the benchmark harness of the paper (`benchmarks/paper/F1`..`F11`).

Inference uses PyTorch; input preparation uses NumPy. No JAX, Haiku or Chex at inference, input preparation or weight conversion.

Formerly **FoldForge**: `import foldforge`, the `foldforge` command, `FOLDFORGE_*` variables and an existing `~/.cache/foldforge`
still work.

## Predictors

`foldjet models` prints this list (without loading Torch). Registry: `src/foldjet/models/__init__.py`.

| model id | release |
|---|---|
| `af3` | AlphaFold 3 (DeepMind; weights are access-gated) |
| `protenix1`, `protenix2` | Protenix v1 (`protenix_base_default_v1.0.0`) and v2 (ByteDance) |
| `boltz2` | Boltz-2 |
| `chai1` | Chai-1 (token stream mostly ESM2-3B) |
| `intellifold2` | IntelliFold-v2 (the AF3 graph at wider channels) |
| `openfold3`, `openfold3-preview2` | OpenFold3 v0.5.0 (OpenBind) and the superseded preview-2 |
| `rosettafold3` | RoseTTAFold3 (RosettaCommons foundry) |
| `opendde` | OpenDDE (folds on structural tokens) |
| `esmfold2`, `esmfold2-fast` | ESMFold2 + ESM-C 6B; the Fast variant has 24 trunk blocks and no MSA stack |

Per-family checkpoint evidence and validation scope: [MODEL-INTEGRATION.md](docs/guides/MODEL-INTEGRATION.md).
Against each release's own code, 37 of 38 family x condition rows pass in both modes ([docs/validation/](docs/validation/README.md)).

## Install

Linux x86-64, an NVIDIA driver for CUDA 12.9 (or 13), [pixi](https://pixi.sh), `git`, and a C++20 host compiler on `PATH` or in
`CC` / `CXX` (the AF3 data component, `third_party/af3-data`, is built from source during the install and fetches its C++
dependencies from GitHub; GCC 12 works, the GCC 8 of RHEL 8 is too old). One environment, Python 3.12: torch 2.13.0+cu129,
foldjet-engine 1.0.0 with its prebuilt kernels, cuEquivariance 0.12, FlashAttention-4. About 11 GB for the environment.

```bash
git clone https://github.com/CSSB-SNU/foldjet.git
cd foldjet
pixi install                     # `pixi install -e cu13` for the CUDA 13 build; no GPU needed to install
source tools/activate_env.sh     # puts the environment first on PATH (or `pixi shell`)
foldjet models                   # smoke test: the predictor list
```

GPUs: on H100, A100, RTX 5090 and B200 the engine runs its own CUDA kernels (prebuilt, nothing compiles); any other CUDA GPU runs
the engine's Triton and PyTorch backends, with no change to how you call FoldJet. On A100 / A5000 / A6000 also install
FlashAttention-2 into the environment: `pip install --no-build-isolation "flash-attn==2.8.3.post1"` (a source build, about 40 min).

On a shared Slurm cluster (install on a compute node, the host compiler for kernel builds, batch scripts): [docs/guides/CLUSTER.md](docs/guides/CLUSTER.md).

Without pixi (Python 3.12 and a C++20 toolchain; the native AF3 data component is its own wheel):

```bash
python -m pip install ./third_party/af3-data
python -m pip install '.[weights,language]'  # `weights`: download / conversion; `language`: Transformers for ESM-C
```

**Engine pin.** `pyproject.toml` pins `foldjet-engine==1.0.0` (Python package `foldjet_engine`); the committed `pixi.lock` records it
and its five kernels wheels from PyPI. The engine changes contracts between releases: after changing the pin, refresh the lock and
re-run the tests.

## Quick start

Weights of one model (download the release, then convert it once, offline, to the miniworld checkpoint format; every model,
disk space and the AF3 terms: [WEIGHTS.md](docs/guides/WEIGHTS.md)):

```bash
foldjet weights download boltz2
foldjet weights convert boltz2                 # writes $FOLDJET_HOME/checkpoints/boltz2/boltz2.miniworld.pt
```

The chemical component database, once for all models (downloads the pinned wwPDB CCD and its RDKit molecules, ~630 MB, checks
their SHA-256 and builds `$FOLDJET_HOME/ccd/preprocessed_CCD.lmdb`; a few minutes on a CPU):

```bash
foldjet ccd download
```

A fold, on a machine with a GPU (every family takes the same YAML and flags):

```bash
foldjet fold boltz2 --spec docs/examples/inference/1ubq.yaml --out boltz2-1ubq
```

More inputs: [3ptb](docs/examples/inference/3ptb/3ptb.yaml) (protein + ion + ligand by CCD code),
[1a1k](docs/examples/inference/1a1k/1a1k.yaml) (protein + DNA + ions), [5i28-msa](docs/examples/inference/5i28-msa/5i28-msa.yaml) (with an MSA),
[3ptb-smiles](docs/examples/inference/3ptb/3ptb-smiles.json) (a ligand as SMILES).
Writing inputs, MSAs, and every output file: [INPUTS-AND-OUTPUTS.md](docs/guides/INPUTS-AND-OUTPUTS.md).

From Python:

```python
import foldjet as ff

inputs = ff.load_inputs("docs/examples/inference/3ptb/3ptb.yaml")
with ff.load_model("boltz2", device="cuda:0") as model:          # config=: a YAML / dict of CONFIG.md keys
    model(inputs).save("./results/my-run")
    # test-time scaling: keep the trunk, sample diffusion repeatedly
    with model.run_trunk(inputs, recycles=10, seed=0) as trunk:
        for seed in range(10):
            model.sample_diffusion(trunk, samples=5, steps=200, seed=seed).save(f"./results/seed-{seed}")
```

CLI outputs (CIF, confidences and a JSON report of the actual precision, sampling, compile and CUDA-graph settings) always go under
the runs tree `$FOLDJET_RUNS` (default `$FOLDJET_HOME/runs`): `--out NAME` is `<runs>/NAME`, no `--out` gives
`<runs>/<model>/<timestamp-id>/`, and an absolute path outside the runs tree is refused. `result.save(dir)` in Python writes to the
directory you give it. API details: [PYTHON-API.md](docs/guides/PYTHON-API.md).

Other commands: `foldjet ccd prepare|verify` (the CCD LMDB), `foldjet checkpoints` (verify converted blobs against
`checkpoints.lock`), `foldjet validate` (judge a run against the release references). `foldforge` is the same command (old name).

## Backends, precision, modes

- `backend`: `miniworld` (default: per module `cuda` where the engine class has it, else `triton`, else `pytorch`), or one of
  `pytorch | cuda | triton | anthropic | cueq` (`cuequivariance` is an alias). Single ops can be pinned with `engine.ops`;
  `engine.unsupported: fallback | error`. See [BACKENDS.md](docs/guides/BACKENDS.md).
- `precision`: `bf16` (default; fp32 parameters, bf16 autocast = engine `master`) or `fp32`; see [CONFIG.md](docs/guides/CONFIG.md).
- `mode`: `fast` (default; AF3's computation wherever a release's own folds the same) or `exact` (every release convention kept).
- MSA: every predictor keeps up to 16,384 rows and embeds a fresh random 1,024 per trunk pass (the AF3 rule;
  [MINIWORLD-FORMAT.md](docs/guides/MINIWORLD-FORMAT.md)).

## Where things live

```
src/foldjet/        the package: cli.py, api.py, paths.py, models/ (registry, the one AF3 architecture, checkpoints,
                    loading, execution), modules/ (FoldJet-own graph pieces, the engine adapter, ESM-C), diffusion/,
                    data/, eval/, guidance/, train/, utils/
src/foldforge/      compatibility alias of the old name
tests/              pytest suites by responsibility; references/ and release_references/ are frozen ground truth
docs/               user guides, validation verdicts, benchmark records, archive  -> docs/README.md
benchmarks/         paper experiments F1-F11, 5I28 and FoldBench harnesses        -> benchmarks/README.md
tools/              environment, checks, audits, conversion, profiling utilities   -> tools/README.md
scripts/            training drivers (Protenix v1 / AF3, MiniWorld fine-tune)      -> scripts/README.md
third_party/        af3-data: the AF3 feature package (own wheel)
```

Nothing machine-specific lives in the checkout. `$FOLDJET_HOME` (default `~/.cache/foldjet`) holds `checkpoints/`,
`ccd/preprocessed_CCD.lmdb`, `runs/`, `releases/` and `benchmarks/`, each overridable (`FOLDJET_CHECKPOINT_DIR`,
`FOLDJET_CCD_DB`, `FOLDJET_RUNS`, `FOLDJET_RELEASE_ROOT`, `FOLDJET_BENCHMARKS`; `src/foldjet/paths.py`).
Code ownership and where a change goes: [CODE-STRUCTURE.md](docs/guides/CODE-STRUCTURE.md).

## Developing FoldJet

- **Never quote a speed number without its conditions**: device, dtype, MSA depth, warm or cold, and which backend *both*
  sides ran. Fold times of the same target and config have differed by 6% across processes from run-to-run variation alone, so
  a before / after taken from two jobs is noise with a sign. A/B in one process, with a same-arm control for the noise floor.
- Tests: `pytest tests` on a compute node (GPU tests skip without a GPU; [tests/README.md](tests/README.md)).
  Lint and types: `bash tools/check_quality.sh` ([CODE-QUALITY.md](docs/guides/CODE-QUALITY.md)).

All documentation: [docs/README.md](docs/README.md).

## Licence

FoldJet's own code has no licence file yet; the AF3 feature code in `third_party/af3-data` is CC BY-NC-SA 4.0 (non-commercial),
and each model's weights follow the terms of their release. Details: [LICENSES.md](docs/guides/LICENSES.md).
