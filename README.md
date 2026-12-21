# FoldJet

**Many structure predictors, one environment, one set of kernels.**

FoldJet runs twelve released AlphaFold3-family structure predictors through one PyTorch graph on one GPU engine,
[foldjet-engine](https://github.com/CSSB-SNU/foldjet-engine) (fused kernels and the modules that wrap them). Every
predictor reads the same input (a YAML file that may point at FASTA / MSA files, or AlphaFold 3's JSON format from Python;
[INPUTS-AND-OUTPUTS.md](docs/guides/INPUTS-AND-OUTPUTS.md)) and
one CCD database. Each predictor is one entry in a table of its differences from AF3 (equations, checkpoint layout, confidence
head; `DenseSpec` in the code), not a second implementation. That design, one AF3 graph switched per release by named
convention flags, together with the flag names, the porting oracle and the checkpoint layout, comes from Sergey Ovchinnikov's
[af3-any-model](https://github.com/sokrypton/alphafold3/tree/af3-any-model) (now
[sokrypton/colabfold-jax](https://github.com/sokrypton/colabfold-jax)); see [Acknowledgements](#acknowledgements). The repository also
holds the benchmark harness of the paper (`benchmarks/paper/F1`..`F11`).

Inference uses PyTorch; input preparation uses NumPy. No JAX, Haiku or Chex at inference, input preparation or weight conversion.

Formerly **FoldForge**: `import foldforge`, the `foldforge` command, `FOLDFORGE_*` variables and an existing `~/.cache/foldforge`
still work.

## Predictors

`foldjet models` prints this list (without loading Torch). Registry: `src/foldjet/models/__init__.py`.

| model id | release |
|---|---|
| `af3` | AlphaFold 3 (Google DeepMind; weights: public download, non-commercial terms of use) |
| `protenix1`, `protenix2` | Protenix v1 (`protenix_base_default_v1.0.0`) and v2 (ByteDance) |
| `boltz2` | Boltz-2 |
| `chai1` | Chai-1 (token stream mostly ESM2-3B) |
| `intellifold2` | IntelliFold-v2 (the AF3 graph at wider channels) |
| `openfold3`, `openfold3-preview2` | OpenFold3 v0.5.0 (OpenBind) and the superseded preview-2 |
| `rosettafold3` | RoseTTAFold3 (RosettaCommons foundry) |
| `opendde` | OpenDDE (folds on structural tokens) |
| `esmfold2`, `esmfold2-fast` | ESMFold2 + ESM-C 6B; the Fast variant has 24 trunk blocks and no MSA stack |

Which one to start with: every model takes the same input and flags, so switching is one word. Facts that usually decide:
the weights (all install with `foldjet weights download` except `protenix2`, which needs a local copy you may use; AF3's weights are
non-commercial only), memory (`af3`, `openfold3`, `protenix1`, `boltz2` and `rosettafold3` fit the largest inputs; `opendde`,
`intellifold2` and `chai1` the smallest: [GPU memory](docs/guides/INPUTS-AND-OUTPUTS.md#gpu-memory)), and MSAs (the ESMFold2 models
take their evolutionary signal from the ESM-C language model; `esmfold2-fast` has no MSA stack at all). Accuracy differs per target
class; FoldJet reproduces each release, it does not rank them.

Per-family checkpoint evidence and validation scope: [MODEL-INTEGRATION.md](docs/guides/MODEL-INTEGRATION.md).
Against each release's own code, 37 of 38 family x condition rows pass in both modes ([docs/validation/](docs/validation/README.md)).

## Install

Linux x86-64, an NVIDIA driver for CUDA 12.9 (or 13), [pixi](https://pixi.sh) and `git`; nothing is compiled during the install.
One environment, Python 3.12: torch 2.13.0+cu129,
foldjet-engine 1.0.1 with its prebuilt kernels, cuEquivariance 0.12, FlashAttention-4. About 11 GB for the environment.

```bash
git clone https://github.com/CSSB-SNU/foldjet.git
cd foldjet
pixi install                     # no GPU needed to install
source tools/activate_env.sh     # puts the environment first on PATH (or `pixi shell`)
foldjet models                   # smoke test: the predictor list
```

GPUs: on H100, A100, RTX 5090 and B200 the engine runs its own CUDA kernels (prebuilt, nothing compiles); any other CUDA GPU runs
the engine's Triton and PyTorch backends, with no change to how you call FoldJet. On A100 / A5000 / A6000 also install
FlashAttention-2 into the environment: `pip install --no-build-isolation "flash-attn==2.8.3.post1"` (a source build, about 40 min).

A CUDA 13 environment exists too (`pixi install -e cu13`, torch 2.13.0+cu130), but the engine's prebuilt kernels are CUDA 12.9 builds:
under CUDA 13 every engine CUDA kernel is compiled on first use (minutes per kernel family, once per machine), which needs a CUDA 13
`nvcc` on the machine, and FlashAttention-4 is not installed. It also needs an NVIDIA driver that runs CUDA 13 (driver 580 or newer;
`nvidia-smi` shows "CUDA Version: 13.x"): on an older driver torch stops with "The NVIDIA driver on your system is too old", so use the
default (CUDA 12.9) environment there. Measured on a B200 (driver 580.95, nvcc 13.1): the first af3 run compiled 102 kernels in about
23 min, and its outputs were identical to the default environment's. Use the default environment unless your driver cannot run CUDA 12.9.

On a shared Slurm cluster (install on a compute node, the host compiler for kernel builds, batch scripts): [docs/guides/CLUSTER.md](docs/guides/CLUSTER.md).

Without pixi (Python 3.12):

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu129 "torch==2.13.0"   # the CUDA 12.9 build
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu129 '.[weights,language]'  # `weights`: download / conversion; `language`: Transformers for ESM-C
```

Another torch build works too, but then the engine's CUDA kernels are compiled on first use instead of coming prebuilt (and need a
matching `nvcc`). The pixi environment's optional extras are not pip dependencies: cuEquivariance (`pip install
"cuequivariance-ops-torch-cu12==0.12.*"`, only for the `cueq` comparison backend) and FlashAttention-4 (an engine path the twelve
predictors do not use). FoldJet is not on PyPI: install it from
the checkout as above (`pip install -e '.[weights]'` for an editable install).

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

That runs eagerly (the default). For repeated or large folds add `--config docs/examples/inference/graph-bf16.yaml`: the diffusion
denoiser is captured in CUDA graphs, slower on the first fold, faster after (with size buckets as well:
`graph-buckets-bf16.yaml`).
GPU memory and the largest input that fits each model: [INPUTS-AND-OUTPUTS.md](docs/guides/INPUTS-AND-OUTPUTS.md#gpu-memory).

More inputs: [3ptb](docs/examples/inference/3ptb/3ptb.yaml) (protein + ion + ligand by CCD code),
[1a1k](docs/examples/inference/1a1k/1a1k.yaml) (protein + DNA + ions), [5i28-msa](docs/examples/inference/5i28-msa/5i28-msa.yaml) (with an MSA),
[3ptb-smiles](docs/examples/inference/3ptb/3ptb-smiles.json) (a ligand as SMILES).
Writing inputs, MSAs, and every output file: [INPUTS-AND-OUTPUTS.md](docs/guides/INPUTS-AND-OUTPUTS.md).

Many inputs (a directory, a `.txt` list or files; YAML specs or AF3 JSON) on one or more GPUs, the model loaded once per GPU, each target's
outputs as `foldjet fold` writes them (same predictions), resumable ([BATCH.md](docs/guides/BATCH.md)):

```bash
foldjet fold-batch boltz2 docs/examples/inference/{1ubq.yaml,3ptb/3ptb.yaml,1a1k/1a1k.yaml,5i28-msa/5i28-msa.yaml} \
    --out boltz2-examples --seeds 1,2 --gpus 0,1 \
    --config docs/examples/inference/graph-buckets-bf16.yaml
```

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

Other commands: `foldjet ccd prepare|verify` (the CCD LMDB), `foldjet checkpoints verify` (verify converted blobs against
`checkpoints.lock`), `foldjet validate` (judge a run against the release references). `foldforge` is the same command (old name).

## Design models

`foldjet design` runs the protein-design models on the same engine kernels, one verb per capability and the model as a word:
`generate {rfd4,pxdesign,boltzgen,apnovo,esm3}`, `hallucinate {bindcraft,bindcraft2,boltzdesign1,ef2inv}`,
`sequence {score,sample} [proteinmpnn|ligandmpnn|esmif1]`, `train`. Every command takes `--seed` (default 0, one seed module); a model
whose weights carry terms of use prints them on every run and needs `--accept-terms` typed on that command line. FoldJet ships no
design weights: each `--weights` / `--checkpoint` is your own copy. Guide: [docs/guides/DESIGN.md](docs/guides/DESIGN.md); measurements:
[docs/design_benchmark_results.md](docs/design_benchmark_results.md); licences: [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md).

## Backends, precision, modes

- `backend`: `miniworld` (default: per module `cuda` where the engine class has it, else `triton`, else `pytorch`), or one of
  `pytorch | cuda | triton | anthropic | cueq` (`cuequivariance` is an alias). Single ops can be pinned with `engine.ops`;
  `engine.unsupported: fallback | error`. See [BACKENDS.md](docs/guides/BACKENDS.md).
- `precision`: `bf16` (default; fp32 parameters, bf16 autocast = engine `master`) or `fp32`; see [CONFIG.md](docs/guides/CONFIG.md).
- `mode`: `fast` (default: where a release's own convention and AF3's give the same structure, AF3's shared computation is used) or
  `exact` (every convention of the release kept as released).
- MSA: every predictor keeps up to 16,384 rows and embeds a fresh random 1,024 per trunk pass (the AF3 rule;
  [MINIWORLD-FORMAT.md](docs/guides/MINIWORLD-FORMAT.md)).

## Where things live

```
src/foldjet/        the package: cli.py, api.py, paths.py, models/ (registry, the one AF3 architecture, checkpoints,
                    loading, execution), modules/ (FoldJet-own graph pieces, the engine adapter, ESM-C), diffusion/,
                    data/, design/ (the design models), eval/, guidance/, structure/ (native structure core), train/, utils/
src/foldforge/      compatibility alias of the old name
tests/              pytest suites by responsibility; references/ and release_references/ are frozen ground truth
docs/               user guides, validation verdicts, benchmark records, archive  -> docs/README.md
benchmarks/         paper experiments F1-F11, 5I28 and FoldBench harnesses        -> benchmarks/README.md
tools/              environment, checks, audits, conversion, profiling utilities   -> tools/README.md
scripts/            training drivers (Protenix v1 / AF3, MiniWorld fine-tune)      -> scripts/README.md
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

## Acknowledgements

FoldJet's multi-model port is built on [af3-any-model](https://github.com/sokrypton/alphafold3/tree/af3-any-model) by Sergey
Ovchinnikov and contributors (the `af3-any-model` branch of sokrypton/alphafold3, now continued as
[sokrypton/colabfold-jax](https://github.com/sokrypton/colabfold-jax); Apache-2.0), which runs many released AlphaFold3-family
models on one AlphaFold 3 graph. From it FoldJet takes:

- the design of one AF3 graph plus per-model convention flags, and the flags' names (`DenseSpec`);
- the reference oracle its modules were checked against while the families were ported;
- the checkpoint conversion: FoldJet ran af3-any-model's converters until 2026-12-08, and its own converters reproduce their
  parameter layout and names;
- the reconstruction of Chai-1 (released only as TorchScript) onto the AF3 graph.

Details and the pinned revision: [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md#af3-any-model-apache-20).

FoldJet also builds on:

- [xfold](https://github.com/Shenggan/xfold) (Shenggan Cheng and the xfold authors; Apache-2.0), the PyTorch port of AlphaFold 3 FoldJet's model code
  started from; that code has since been rewritten, keeping AlphaFold 3's module structure and parameter names;
- [Protenix](https://github.com/bytedance/Protenix) and [OpenDDE](https://github.com/aurekaresearch/OpenDDE) (Apache-2.0): files
  and conventions listed in the notices, and the preprocessed CCD FoldJet downloads;
- the Apache-2.0 [AlphaFold 3](https://github.com/google-deepmind/alphafold3) code (the sample ranking, data tables) and
  [DSSP](https://github.com/PDB-REDO/dssp) (BSD-2-Clause; the ranking's solvent accessibility);
- [FoldBench](https://github.com/BEAM-Labs/FoldBench) (MIT), with OpenStructure and DockQ, for the benchmark;
- AlphaFold 3, Protenix, OpenDDE, Boltz-2, Chai-1, OpenFold3, RoseTTAFold3, IntelliFold2 and ESMFold2 / ESM-C, whose authors
  released the models and weights it runs.

## Licence

`MIT AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause`. FoldJet's own code is MIT ([LICENSE](LICENSE)); the files derived from Protenix, OpenDDE and a Biohub fork
of Transformers, the dense family spec and checkpoint converters built on af3-any-model, and a few data tables taken from the
Apache-2.0 AlphaFold 3 code, are Apache-2.0; the solvent-accessibility part of the sample ranking is ported from DSSP (BSD-2-Clause); the dihedral-error gradient follows RoseTTAFold3 (BSD-3-Clause).
No non-commercial AlphaFold 3 (v3.0.1, CC BY-NC-SA) code is carried, and AlphaFold 3 is not imported; the sample ranking follows the Apache-2.0 AlphaFold 3 code. Each model's weights follow the terms of their release (AF3's, among others, are non-commercial). Per-file attributions:
[licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md); what that means in practice: [LICENSES.md](docs/guides/LICENSES.md).
