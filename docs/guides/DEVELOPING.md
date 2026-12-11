# Developing FoldJet

Notes for working on FoldJet itself. Using it: the [README](../../README.md).

## Environment from source

Linux x86-64, an NVIDIA driver for CUDA 12.9 (or 13), [pixi](https://pixi.sh) and `git`; nothing is compiled during the install.
One environment, Python 3.12: torch 2.13.0+cu129, foldjet-engine 1.0.2 with its prebuilt kernels, cuEquivariance 0.12,
FlashAttention-4. About 11 GB.

```bash
git clone https://github.com/CSSB-SNU/foldjet.git
cd foldjet
pixi install                     # no GPU needed to install
source tools/activate_env.sh     # puts the environment first on PATH (or `pixi shell`)
foldjet models                   # smoke test: the predictor list
```

The pixi environment also carries what the PyPI package leaves out: cuEquivariance (`cuequivariance-ops-torch-cu12==0.12.*`, only
for the `cueq` comparison backend) and FlashAttention-4 (an engine path the predictors do not use).

On a shared Slurm cluster (install on a compute node, the host compiler for kernel builds, batch scripts): [CLUSTER.md](CLUSTER.md).

### CUDA 13

A CUDA 13 environment exists too (`pixi install -e cu13`, torch 2.13.0+cu130), but the engine's prebuilt kernels are CUDA 12.9 builds:
under CUDA 13 every engine CUDA kernel is compiled on first use (minutes per kernel family, once per machine), which needs a CUDA 13
`nvcc` on the machine, and FlashAttention-4 is not installed. It also needs an NVIDIA driver that runs CUDA 13 (driver 580 or newer;
`nvidia-smi` shows "CUDA Version: 13.x"): on an older driver torch stops with "The NVIDIA driver on your system is too old", so use the
default (CUDA 12.9) environment there. Measured on a B200 (driver 580.95, nvcc 13.1): the first af3 run compiled 102 kernels in about
23 min, and its outputs were identical to the default environment's. Use the default environment unless your driver cannot run CUDA 12.9.

The same holds for a plain `pip install foldjet` without the CUDA 12.9 index: PyPI's torch 2.13.0 is the CUDA 13 build.

### Engine pin

`pyproject.toml` pins `foldjet-engine==1.0.2` (Python package `foldjet_engine`); the committed `pixi.lock` records it and its kernel
wheels from PyPI. The engine changes contracts between releases: after changing the pin, refresh the lock and re-run the tests.

## Where things live

```
src/foldjet/        the package: cli.py, api.py, query.py (CLI inputs), msa_server.py, paths.py,
                    models/ (registry, the one AF3 architecture, checkpoints, loading, execution),
                    modules/ (FoldJet-own graph pieces, the engine adapter, ESM-C), diffusion/,
                    data/, eval/, guidance/, train/, utils/
src/foldforge/      compatibility alias of the old name
tests/              pytest suites by responsibility; references/ and release_references/ are frozen ground truth
docs/               user guides, validation verdicts, benchmark records, archive  -> docs/README.md
benchmarks/         paper experiments F1-F11, 5I28 and FoldBench harnesses        -> benchmarks/README.md
tools/              environment, checks, audits, conversion, profiling utilities   -> tools/README.md
scripts/            training drivers (Protenix v1 / AF3, MiniWorld fine-tune)      -> scripts/README.md
```

Nothing machine-specific lives in the checkout. `$FOLDJET_HOME` (default `~/.cache/foldjet`) holds `checkpoints/`,
`ccd/preprocessed_CCD.lmdb`, `releases/` and `benchmarks/`, each overridable (`FOLDJET_CHECKPOINT_DIR`, `FOLDJET_CCD_DB`,
`FOLDJET_RELEASE_ROOT`, `FOLDJET_BENCHMARKS`; `src/foldjet/paths.py`). `FOLDJET_RUNS` sets the parent of CLI outputs written
without `--out` (default `./foldjet_out`). Code ownership and where a change goes: [CODE-STRUCTURE.md](CODE-STRUCTURE.md).

## Rules

- **Never quote a speed number without its conditions**: device, dtype, MSA depth, warm or cold, and which backend *both*
  sides ran. Fold times of the same target and config have differed by 6% across processes from run-to-run variation alone, so
  a before / after taken from two jobs is noise with a sign. A/B in one process, with a same-arm control for the noise floor.
- Tests: `pytest tests` on a compute node (GPU tests skip without a GPU; [tests/README.md](../../tests/README.md)).
  Lint and types: `bash tools/check_quality.sh` ([CODE-QUALITY.md](CODE-QUALITY.md)).
- The repository also holds the benchmark harness of the paper (`benchmarks/paper/F1`..`F11`).
