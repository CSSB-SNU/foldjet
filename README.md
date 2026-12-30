# FoldJet

[![CI](https://img.shields.io/github/actions/workflow/status/CSSB-SNU/foldjet/ci.yml?style=flat-square&label=CI)](https://github.com/CSSB-SNU/foldjet/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/foldjet?style=flat-square)](https://pypi.org/project/foldjet/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue?style=flat-square)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0%20%2F%20BSD-green?style=flat-square)](LICENSE)

[Install](#install) · [Quick Start](#quick-start) · [Models](#models) · [Python](#python) · [Design](#design-models) · [Docs](docs/README.md)

> Latest version and changes: [Releases](https://github.com/CSSB-SNU/foldjet/releases) · [CHANGELOG.md](https://github.com/CSSB-SNU/foldjet/blob/main/CHANGELOG.md).
> To reproduce the FoldJet bioRxiv preprint, use [FoldJet v0.1.0](https://github.com/CSSB-SNU/foldjet/releases/tag/v0.1.0) with [foldjet-engine 1.0.2](https://github.com/CSSB-SNU/foldjet-engine/releases/tag/foldjet-engine-v1.0.2).

**Fourteen AlphaFold 3-family structure predictors and protein-design models — one install, one CLI, one set of fused GPU kernels ([foldjet-engine](https://github.com/CSSB-SNU/foldjet-engine)).**

Run Boltz-2, OpenFold3, Protenix, Chai-1, RoseTTAFold3, IntelliFold-v2, OpenDDE (v1/v2), Mol-1, ESMFold2, AlphaFold 3, and 15 protein-design models with a single input format and consistent flags — switching models is one word.

![FoldJet Latency Benchmark](docs/assets/benchmark_latency_a100.svg)

## Install

Requires **Linux**, **Python 3.12**, and an **NVIDIA GPU** with a CUDA 12.9+ driver (no CPU mode):

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install foldjet --extra-index-url https://download.pytorch.org/whl/cu129
foldjet gpu   # verify GPU, driver, and prebuilt CUDA kernels
```

> **Tip:** Without `--extra-index-url .../cu129`, pip installs PyPI's CUDA 13 torch which a CUDA 12 driver cannot run.
> Using conda: `conda create -n foldjet python=3.12 && conda activate foldjet && pip install foldjet --extra-index-url https://download.pytorch.org/whl/cu129`.

<details>
<summary>Disk space, prebuilt kernel cache, supported GPUs, and source install</summary>

- **Disk space**: ~11 GB for CUDA PyTorch, 36–109 MB for prebuilt GPU kernels (fetched once into `~/.cache/foldjet_engine_kernels/<version>/<arch>`, or preinstalled via `pip install "foldjet-engine[h100]"`), plus per-model weights (`foldjet weights list`).
- **Supported GPUs**: Developed and tuned on **H100, A100, B200, and RTX 5090**. **RTX A5000 / A6000** (`sm86`) are partly tuned (CUDA kernels within 99 KB shared memory, Triton elsewhere). Other CUDA GPUs run via Triton with a warning.
- **From source**: `git clone https://github.com/CSSB-SNU/foldjet.git && cd foldjet && pixi install` ([DEVELOPING.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DEVELOPING.md)).

</details>

## Quick start

```bash
foldjet fold boltz2 MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
```

- **Zero setup**: First run auto-downloads model weights (Boltz-2: ~2 GB), the CCD database (~90 MB), and prebuilt GPU kernels (36–109 MB) into `~/.cache/foldjet`.
- **Outputs**: Writes 5 ranked `.cif` structures, `best.cif`, and a confidence report JSON to `foldjet_out/query/` (change name with `--name NAME`, directory with `--out DIR`).
- **MSAs**: Pass `--msa-server` to fetch MSAs from the public ColabFold server (`api.colabfold.com`), or supply `.a3m` paths in a FASTA file.

```
GPU: cuda:0 NVIDIA H100 80GB HBM3 (sm90, 84 GB free), prebuilt CUDA kernels
Wrote 5 structure(s) to foldjet_out/query
Best: query-seed0-3.cif (ranking_score 0.913, ptm 0.913)
Mean pLDDT: 93.5
Full report (confidences, settings): foldjet_out/query/query-seed0.json
```

With an MSA from ColabFold:

```bash
foldjet fold openfold3 complex.fasta --msa-server
```

## Inputs

`foldjet fold MODEL INPUT` takes any of:

| INPUT | example |
|---|---|
| a sequence | `MQIFVKTL...`; several chains: `SEQ1:SEQ2` |
| a FASTA file | below |
| an AlphaFold 3 JSON file | `input.json` (AlphaFold 3's own input format, `"dialect": "alphafold3"`; an AlphaFold Server job file is a different dialect, which FoldJet refuses, naming the formats it reads) |
| a FoldJet YAML file | one FASTA file per chain, optional A3M files, covalent bonds (`bonded_atom_pairs`), MSA / template LMDBs: [INPUTS-AND-OUTPUTS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/INPUTS-AND-OUTPUTS.md) |

FASTA headers are `>ID|TYPE` or `>ID|TYPE|MSA`:

```
>A|protein
IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVHPSYNSNTLNNDIMLIKLKSAASLNSRVASISLPTSCASAGTQCLISGWG...
>B|ccd
CA
>C|smiles
NC(=N)c1ccccc1
>D|dna
ACGTTGCA
```

- `TYPE` is `protein`, `dna`, `rna`, `ccd` (e.g. `ATP` or `NAG NAG`) or `smiles`.
- `MSA` is an `.a3m` file next to the FASTA (protein/RNA chains), or pass `--msa-server`.
- **Modified residues**: inline CCD code in parentheses — e.g. `...DYNIQKE(SEP)TLHLV...` or `AT(5CM)GC`.
- **RCSB FASTA headers** work as-is (`>1HSG_1|Chains A, B|...`).

<details>
<summary>Advanced input notes (covalent glycans, templates, distance constraints, multi-seed AF3 JSON)</summary>

- **Covalent bonds / glycans**: FASTA headers cannot express covalent bonds (`>B|ccd` with `NAG NAG` is non-covalent). Use `bondedAtomPairs` in AF3 JSON or `bonded_atom_pairs` in YAML.
- **Templates**: Loaded from MiniWorld-format template LMDBs (`template_db` in YAML); FASTA/JSON/sequence inputs run without templates.
- **Constraints**: `opendde-v2` supports `distance_constraint` in YAML ([details](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/INPUTS-AND-OUTPUTS.md#distance-constraints-opendde-v2-only)); other models reject constraint blocks.
- **Multi-seed AF3 JSON**: `foldjet fold` folds a single `modelSeeds` entry (overridden by `--seed`); multi-seed JSONs direct you to `foldjet fold-batch --seeds`.

</details>

Example inputs: [docs/examples/inference/](https://github.com/CSSB-SNU/foldjet/tree/main/docs/examples/inference/).

## Models

`foldjet models` prints this list; `foldjet weights list` shows which weights are installed.

| model | release | weights | download |
|---|---|---|---|
| `boltz2` | Boltz-2 | automatic | 2.0 GB |
| `openfold3` | OpenFold3 v0.5.0 (`openfold3-preview2`: the superseded preview-2) | register ([below](#weights-you-download-and-register-yourself)) | 2.3 GB |
| `protenix1` | Protenix v1 (ByteDance) | automatic | 1.5 GB |
| `protenix2` | Protenix v2 | register | 1.9 GB |
| `chai1` | Chai-1 | automatic | 7.0 GB (with ESM2) |
| `rosettafold3` | RoseTTAFold3 | automatic | 1.5 GB |
| `intellifold2` | IntelliFold-v2 | automatic | 3.4 GB |
| `opendde` | OpenDDE | register | 2.6 GB |
| `opendde-v2` | OpenDDE-v2 (512 channels)\* | automatic (fetched from publisher) | 2.0 GB |
| `mol1` | Mol-1 (PairMixer trunk) | register | 2.4 GB |
| `esmfold2`, `esmfold2-fast` | ESMFold2 + ESM-C 6B (no MSA needed; `-fast` has no MSA stack) | automatic | 26.4 GB (with ESM-C 6B) |
| `af3` | AlphaFold 3 | register | 1.0 GB |

\* `opendde-v2` weights are under the [OpenDDE-v2 Community License](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/LICENSES.md#model-weights) (service use for third parties requires notice to Aureka).

Every model reproduces its release ([validation](https://github.com/CSSB-SNU/foldjet/blob/main/docs/validation/README.md)); FoldJet does not rank them. GPU memory and the largest
input each model fits: [INPUTS-AND-OUTPUTS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/INPUTS-AND-OUTPUTS.md#gpu-memory).

### Weights

**Automatic**: the first `foldjet fold <model>` (or `foldjet weights download <model>`) downloads the weights, checks their SHA-256,
and needs no conversion. For `boltz2`, `chai1`, `intellifold2`, `protenix1`, `rosettafold3`, `esmfold2` and `esmfold2-fast`
these are FoldJet's converted copies of the original releases, hosted on Hugging Face
([PSK1123/foldjet-weights](https://huggingface.co/PSK1123/foldjet-weights)); each folder carries the upstream licence and a
notice naming the original authors. They are converted copies, not official releases. Chai-1's ESM2 language model and ESM-C 6B
(ESMFold2) are downloaded from their publishers.

`opendde-v2` is automatic but not hosted by FoldJet: the first fold downloads `checkpoints/v2/opendde_v2.pt` from the publisher's
Hugging Face repository (`aurekaresearch/OpenDDE`, a pinned revision, SHA-256 checked) and converts it once on your machine. Its
weights are under the [OpenDDE-v2 Community License](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/LICENSES.md#model-weights).

#### Weights you download and register yourself

`af3`, `opendde`, `mol1`, `openfold3`, `openfold3-preview2` and `protenix2` are not downloaded by FoldJet: get the official file from the
publisher, read its terms, and register it once. FoldJet accepts no terms on your behalf.

```bash
foldjet weights register af3 /path/to/af3.bin.zst
```

`foldjet weights register MODEL FILE` identifies FILE by its SHA-256 (the name does not matter), converts it once on the CPU to the
file inference loads, and leaves your file untouched. `foldjet weights register MODEL` without a file prints this page's
information for that model. `foldjet fold MODEL` before registering prints the same.

| model | official file | where | terms |
|---|---|---|---|
| `af3` | `af3.bin.zst` | [alphafold3](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters) | [Non-commercial weights & output terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) |
| `openfold3` | `of3-ob-2025-06-30-174k.pt` | [openfold-3](https://github.com/aqlaboratory/openfold-3) ([direct](https://openfold3-data.s3.amazonaws.com/openfold3-parameters/of3-ob-2025-06-30-174k.pt)) | [Parameter docs](https://openfold-3.readthedocs.io/en/latest/parameters_reference.html) |
| `openfold3-preview2` | `of3-p2-155k.pt` | [openfold-3](https://github.com/aqlaboratory/openfold-3) ([direct](https://openfold.s3.amazonaws.com/staging/of3-p2-155k.pt)) | Same as above |
| `opendde` | `opendde.pt` (v1) | [OpenDDE HF](https://huggingface.co/aurekaresearch/OpenDDE) ([direct](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v1/opendde.pt)) | Publisher terms (v1 checkpoint) |
| `protenix2` | `protenix-v2.pt` | [Protenix](https://github.com/bytedance/Protenix) | Proprietary; register only your authorized copy |
| `mol1` | `mol-1-base.pt` | [Mol-1](https://github.com/molence/Mol-1) ([direct](https://mol-1-release.oss-cn-shanghai.aliyuncs.com/checkpoint/mol-1-base.pt)) | Repo is Apache-2.0; verify weight terms with Molence Bio |

```bash
foldjet weights register openfold3 ~/Downloads/of3-ob-2025-06-30-174k.pt
foldjet weights register opendde   ~/Downloads/opendde.pt
foldjet fold openfold3 complex.fasta
```

Details, shared storage and offline installs: [WEIGHTS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/WEIGHTS.md).

## Common options

| option | meaning |
|---|---|
| `--out DIR` | output directory (default `./foldjet_out/<input name>`; an existing non-empty one is reused with a warning) |
| `--name NAME` | name of the output files and default directory (a bare sequence is `query`) |
| `--msa-server` | fetch MSAs from the ColabFold MMseqs2 server for chains without one |
| `--samples N` | structures to sample (default 5) |
| `--seed N` | random seed (default: an AF3 JSON input's `modelSeeds`, else 0) |
| `--device cuda:1` | which GPU |
| `--no-cuda-graph` | sample without CUDA graphs (on by default: faster, same structures) |
| `--config FILE` | settings file ([CONFIG.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/CONFIG.md)) |
| `--no-download` | fail instead of downloading missing weights |

`foldjet fold --help` lists the rest. Precision, backends and every config key: [CONFIG.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/CONFIG.md),
[BACKENDS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/BACKENDS.md).

## Outputs

In the output directory (`<name>` is the input name, `S` the seed, `k` the sample number):

- `best.cif`: the top-ranked structure (the one the `Best:` line names; a copy of `<name>-seed<S>-<k>.cif`);
- `<name>-seed<S>-<k>.cif`: one structure per sample, with pLDDT (0..100) in the B-factor column;
- `<name>-seed<S>.json`: the report: per-sample confidences, AF3's sample ranking (`af3_ranking`: a score per sample and `best_cif`),
  and the settings that ran. This is the "ranking JSON";
- `<name>-seed<S>.prediction.pt`: the raw outputs as tensors (`torch.load`): coordinates, pLDDT (0..1), PAE and PDE (angstrom,
  tokens x tokens), pTM, ipTM;
- `<name>-seed<S>.npz` (some models): extra model-specific arrays, as a NumPy archive;
- `msa/`: the alignments `--msa-server` fetched.

Every file: [INPUTS-AND-OUTPUTS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/INPUTS-AND-OUTPUTS.md#outputs).

## Many inputs

A directory or list of inputs (FASTA, JSON, YAML) on one or more GPUs, the model loaded once per GPU, resumable ([BATCH.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/BATCH.md)); `--msa-server` works here too:

```bash
foldjet fold-batch boltz2 inputs/ --out results --seeds 1,2 --gpus 0,1
```

Design models: [below](#design-models).

## Python

```python
import foldjet

inputs = foldjet.protein("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG", name="ubiquitin")
with foldjet.load_model("boltz2", device="cuda:0") as model:
    model(inputs).save("results/ubiquitin")
    # sample more structures from one trunk pass
    with model.run_trunk(inputs, seed=0) as trunk:
        for seed in range(10):
            model.sample_diffusion(trunk, samples=5, seed=seed).save(f"results/ubiquitin-seed{seed}")
```

As with the CLI, the weights of the automatic models and the CCD database are downloaded on first use (`download=False` turns this off); the other models need a one-time `foldjet weights register` first ([Weights](#weights)).
`foldjet.load_inputs("complex.fasta")` reads a FASTA (same headers as the CLI), AF3 JSON or YAML file; `foldjet.__version__` is the installed version.
[PYTHON-API.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/PYTHON-API.md).

## Design models

`foldjet design` runs 15 protein-design models on the same GPU kernels — one verb per capability, model name as a word:

```bash
foldjet design models                                                                        # list models, runtime & MPNN wiring
foldjet design sequence sample backbone.pdb --checkpoint v_48_020.pt --num 8                 # ProteinMPNN / LigandMPNN
foldjet design generate rfd4 --spec in.yaml --weights rfd4_weights/ --num 8 --out out/       # RFD4-Proteina backbone generation
foldjet design hallucinate bindcraft --target t.pdb --chain A --binder-length 80 --weights params_model_1_multimer_v3.npz --out out/
```

Every randomized command takes `--seed` (default `0`). FoldJet ships no design checkpoints (pass your own `--checkpoint` / `--weights`); models with separate terms require `--accept-terms`. From Python: `import foldjet.models.design as fd` (`fd.describe_models()`, `fd.sample_sequence()`, `fd.score_sequence()`, `fd.run_design()`).

Quickstart: [DESIGN-QUICKSTART.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN-QUICKSTART.md) · Full guide:
[DESIGN.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN.md) · Benchmarks:
[design_benchmark_results.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/design_benchmark_results.md) · Licenses:
[THIRD_PARTY_NOTICES.md](https://github.com/CSSB-SNU/foldjet/blob/main/licenses/THIRD_PARTY_NOTICES.md).

## Backends, precision, modes

- `backend`: `miniworld` (default: per module `cuda` where the engine class has it, else `triton`, else `pytorch`), or one of
  `pytorch | cuda | triton | anthropic | cueq` (`cuequivariance` is an alias). Single ops can be pinned with `engine.ops`;
  `engine.unsupported: fallback | error`. See [BACKENDS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/BACKENDS.md).
- `precision`: `bf16` (default; fp32 parameters, bf16 autocast = engine `master`) or `fp32`; see [CONFIG.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/CONFIG.md).
- `mode`: `fast` (default: where a release's own convention and AF3's give the same structure, AF3's shared computation is used) or
  `exact` (every convention of the release kept as released).
- MSA: every predictor keeps up to 16,384 rows and embeds a fresh random 1,024 per trunk pass (the AF3 rule;
  [MINIWORLD-FORMAT.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/MINIWORLD-FORMAT.md)).

## More

- All documentation: [docs/README.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/README.md); working on FoldJet: [DEVELOPING.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DEVELOPING.md).
- Formerly **FoldForge**: the `foldforge` package, command and `FOLDFORGE_*` variables are gone (use `foldjet`); converted weights and databases already under `~/.cache/foldforge` are still read, so nothing has to be downloaded again.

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

Details and the pinned revision: [licenses/THIRD_PARTY_NOTICES.md](https://github.com/CSSB-SNU/foldjet/blob/main/licenses/THIRD_PARTY_NOTICES.md#af3-any-model-apache-20).

FoldJet also builds on:

- [xfold](https://github.com/Shenggan/xfold) (Shenggan Cheng and the xfold authors; Apache-2.0), the PyTorch port of AlphaFold 3 FoldJet's model code
  started from; that code has since been rewritten, keeping AlphaFold 3's module structure and parameter names;
- [Protenix](https://github.com/bytedance/Protenix) and [OpenDDE](https://github.com/aurekaresearch/OpenDDE) (Apache-2.0): files
  and conventions listed in the notices;
- [Mol-1](https://github.com/molence/Mol-1) (Molence Bio, Apache-2.0; itself derived from Protenix): its PairMixer trunk and
  width adapters, re-implemented on foldjet-engine modules from its released code; no Mol-1 file is carried;
- the Apache-2.0 [AlphaFold 3](https://github.com/google-deepmind/alphafold3) code (the sample ranking, data tables) and
  [DSSP](https://github.com/PDB-REDO/dssp) (BSD-2-Clause; the ranking's solvent accessibility);
- [ColabFold](https://github.com/sokrypton/ColabFold) and [MMseqs2](https://github.com/soedinglab/MMseqs2), whose public server
  `--msa-server` uses (please cite them when you use it);
- [FoldBench](https://github.com/BEAM-Labs/FoldBench) (MIT), with OpenStructure and DockQ, for the benchmark;
- AlphaFold 3, Protenix, OpenDDE, Boltz-2, Chai-1, OpenFold3, RoseTTAFold3, IntelliFold2, Mol-1 and ESMFold2 / ESM-C, whose authors
  released the models and weights it runs.

## License

`MIT AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause`:

- **Code**: FoldJet's own code is MIT ([LICENSE](https://github.com/CSSB-SNU/foldjet/blob/main/LICENSE)).
- **Derived files**: Apache-2.0 (Protenix, OpenDDE, Biohub Transformers fork, `af3-any-model` converters, Apache-2.0 AlphaFold 3 ranking/tables), BSD-2-Clause (DSSP SASA), and BSD-3-Clause (RoseTTAFold3 dihedral gradient). No non-commercial AF3 code is carried or imported.
- **Model weights**: Governed by each upstream release's terms; FoldJet hosts converted weights only where permitted. See [THIRD_PARTY_NOTICES.md](https://github.com/CSSB-SNU/foldjet/blob/main/licenses/THIRD_PARTY_NOTICES.md) and [LICENSES.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/LICENSES.md).

## Citation

If you use FoldJet in your work, please cite the repository:

```bibtex
@software{foldjet,
  author = {Park, Sanggeun},
  title  = {FoldJet: Unified AlphaFold 3-family structure prediction and protein design},
  year   = {2026},
  url    = {https://github.com/CSSB-SNU/foldjet}
}
```
