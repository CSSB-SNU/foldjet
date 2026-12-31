# FoldJet

[![CI](https://img.shields.io/github/actions/workflow/status/CSSB-SNU/foldjet/ci.yml?style=flat-square&label=CI)](https://github.com/CSSB-SNU/foldjet/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/foldjet?style=flat-square)](https://pypi.org/project/foldjet/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue?style=flat-square)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0%20%2F%20BSD-green?style=flat-square)](LICENSE)

[Speedups](#speedups-at-a-glance) · [Install](#install) · [Quick Start](#quick-start) · [Models](#models) · [Python](#python) · [Docs](docs/README.md)

> Latest version and changes: [Releases](https://github.com/CSSB-SNU/foldjet/releases) · [CHANGELOG.md](https://github.com/CSSB-SNU/foldjet/blob/main/CHANGELOG.md).
> To reproduce the FoldJet bioRxiv preprint, use [FoldJet v0.1.0](https://github.com/CSSB-SNU/foldjet/releases/tag/v0.1.0) with [foldjet-engine 1.0.2](https://github.com/CSSB-SNU/foldjet-engine/releases/tag/foldjet-engine-v1.0.2).

**Fourteen AlphaFold 3-family structure predictors and fifteen protein-design models — one install, one CLI, one set of fused GPU kernels ([foldjet-engine](https://github.com/CSSB-SNU/foldjet-engine)).**

Run **structure prediction** (`foldjet fold`: AF3, Boltz-2, OpenFold3, Protenix v1/v2, Chai-1, RoseTTAFold3, IntelliFold-v2, OpenDDE v1/v2, Mol-1, ESMFold2) and **protein design** (`foldjet design`: RFD4-Proteina, PXDesign, BoltzGen, Genie 3, AP-Novo, ESM3, BindCraft / BindCraft2, Mosaic, ColabDesign, BoltzDesign1, ef2inv, ProteinMPNN, LigandMPNN, ESM-IF1) with a unified CLI, Python API, and native C++ CIF/PDB I/O.

![FoldJet unified structure prediction and protein design stack with measured end-to-end GPU speedups](docs/assets/foldjet_hero.svg)

## Speedups at a glance

Measured end-to-end speedups with `foldjet-engine` CUDA kernels and CUDA graphs (every number from committed benchmark tables — no estimates):

### Structure prediction (H100)

| Model | vs PyTorch (FoldBench 27, bf16) | vs PyTorch (FP8) | vs Anthropic Kit (5I28, 128–2,048 tok) |
|---|---:|---:|---:|
| **Protenix v1** | **16.0×** | **17.6×** | **1.7–3.2×** (2.5× FP8 @ 2,048) |
| **OpenFold3** | **15.8×** | **17.5×** | **1.4–2.3×** (1.8× FP8 @ 2,048) |
| **RoseTTAFold3** | **15.8×** | **17.0×** | **1.8–5.2×** (2.2× FP8 @ 2,048) |
| **AlphaFold 3** | **15.7×** | **17.4×** | **1.3–2.6×** (1.7× FP8 @ 2,048) |
| **Boltz-2** | **15.3×** | **16.0×** | **1.6–1.9×** (1.7× FP8 @ 2,048) |
| **ESMFold2** | **14.2×** | **16.9×** | **1.4–1.6×** (kit OOMs @ 2,048) |
| **Protenix v2** | **13.8×** | **14.7×** | **1.2–1.7×** (1.5× FP8 @ 2,048) |
| **Chai-1** | **13.4×** | **14.0×** | **2.3–10.7×** (med **3.9×**) |
| **OpenDDE** | **11.2×** | **12.0×** | **1.8–7.7×** (9.1× FP8 @ 2,048) |
| **IntelliFold-v2** | **8.6×** | **9.5×** | **2.4–2.6×** (3.0× FP8 @ 2,048) |

> Sources: FoldBench 27 total wall ratio ([F4_foldbench27_times](https://github.com/CSSB-SNU/foldjet/tree/main/benchmarks/paper/F4_foldbench27_times)) and 5I28 1–16 copies steady median ([F3_5i28_times](https://github.com/CSSB-SNU/foldjet/tree/main/benchmarks/paper/F3_5i28_times)).

### Protein design (H100 & RTX 5090)

| Model | Capability | GPU | vs Stock Upstream | vs Anthropic Design Kit (`fast`) | Steady GPU Util |
|---|---|---|---:|---:|---:|
| **BindCraft / ColabDesign** | Hallucination | H100 | **18.0×** / design (1.7× / step) | **4.1×** / design (1.07× / step) | 99.4% |
| **Caliby** | Sequence | RTX 5090 | **12.2×** (13.8× on A5000) | **7.8×** | — |
| **ESM-IF1** | Sequence | H100 | **9.3×** (up to 348× batched) | **1.9×** | 100.0% |
| **ProteinMPNN** | Sequence | RTX 5090 | **10.9–30.9×** (100 bb, L=100–500) · **7.6×** (32 bb) · **12.2×** score | **2.2×** (`exact_nohybrid`, 32 bb) | — |
| **Mosaic** | Hallucination | H100 | **7.6×** | **1.6×** (`exact`) / **1.0×** (`fast`) | 100.0% |
| **PXDesign** | Diffusion | H100 | **6.8×** | **5.7×** | 100.0% |
| **BoltzGen** | Diffusion | H100 | **5.7×** | **4.1×** | 84.0% |
| **RFD4-Proteina** | Flow matching | H100 | **4.1×** infer / **6.3×** AE train | — | — |
| **LigandMPNN** | Sequence | RTX 5090 | **4.1×** sample / **21.8×** score | — | — |
| **Genie 3** | Diffusion | H100 | **3.9×** | **1.9×** | 100.0% |
| **ef2inv** | Hallucination | H100 | **3.2×** wall | **1.5×** wall | 100.0% |

> Sources: Round 5 multi-repeat final table ([DESIGN-KITS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN-KITS.md)) and end-to-end design benchmarks ([design_benchmark_results.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/design_benchmark_results.md)).

### Training (structure prediction & protein design)

Whole-model structure-prediction training (384 tokens / 4,096 atoms, 48 diffusion augmentations, `af3_default` precision, CUDA step graphs):

| Model | GPU | FoldJet (s/example) | vs PyTorch | vs PyTorch + `compile` | vs cuEquivariance + `compile` |
|---|---|---:|---:|---:|---:|
| **Protenix v1** | B200 | **0.429 s** | **7.6×** | **4.2×** | **3.9×** |
| **AlphaFold 3** | B200 | **0.438 s** | **7.5×** | **4.6×** | **4.2×** |
| **Protenix v1** | H100 | **0.787 s** | **6.6×** | **3.5×** | **2.9×** |
| **AlphaFold 3** | H100 | **0.812 s** | **6.2×** | **3.7×** | **3.1×** |
| **Protenix v1** | A100 | **3.291 s** | **2.9×** | **1.9×** | **1.5×** |
| **AlphaFold 3** | A100 | **3.330 s** | **2.9×** | **1.9×** | **1.5×** |
| **Protenix v1 / AF3** | RTX 5090 | **1.763 / 1.756 s** | PyTorch OOM | **2.4×** | **1.7×** |

Protein-design training (`foldjet design train`):

| Model | GPU | Baseline (Upstream / PyTorch) | FoldJet | Speedup | Steady GPU Util |
|---|---|---:|---:|---:|---:|
| **ProteinMPNN** | RTX 5090 / A5000 | 148.3 / 353.7 ms/step (upstream) | **17.3 / 71.4 ms/step** | **8.6×** (5090) / **5.0×** (A5000) | 99.6% |
| **RFD4-Proteina (AE)** | H100 | 158 ms/step (upstream) | **25 ms/step** | **6.3×** | 90.3% |
| **PXDesign** | H100 | 12.30 s/step (PyTorch eager, B=16) | **3.17 s/step** | **3.9×** | 99.2% |
| **RFD4-Proteina (Flow)** | H100 | 283.6 ms/step (PyTorch eager) | **76.9 ms/step** | **3.7×** | — |
| **AlphaProtein Novo** | H100 | 124.5 ms/step (PyTorch eager, B=16) | **33.9 ms/step** | **3.7×** | 98.7% |
| **BoltzGen** | H100 | 426.8 ms/mb (upstream) | **150.5 ms/mb** | **2.8×** | 99.9% |
| **LigandMPNN** | A5000 | 134.1 ms/step (upstream; OOM @ 10k) | **48.9 ms/step** (fits 10k @ 7.9 GiB) | **2.7×** | 99.0% |

> On real 2×H100 Protenix v1 fine-tuning ([F7_finetune_loss](https://github.com/CSSB-SNU/foldjet/tree/main/benchmarks/paper/F7_finetune_loss)), FoldJet completes **1,424 optimizer steps** in 42.9 h vs **433 steps** for PyTorch + `torch.compile` in 44.4 h (**3.4×** faster per step, matching loss curves at Pearson *r* = 0.979). Sources: [F6_training_speed](https://github.com/CSSB-SNU/foldjet/tree/main/benchmarks/paper/F6_training_speed) and [design_benchmark_results.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/design_benchmark_results.md).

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

### Structure prediction

```bash
foldjet fold boltz2 MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
foldjet fold openfold3 complex.fasta --msa-server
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

### Protein design

One verb per capability (`sequence`, `generate`, `hallucinate`), model name as a word:

```bash
# List all 15 design models, runtime (native/upstream), and MPNN wiring
foldjet design models

# 1. Fixed-backbone sequence design (ProteinMPNN / LigandMPNN / ESM-IF1)
foldjet design sequence sample backbone.pdb --checkpoint v_48_020.pt --num 8 --seed 0 --out designed.fa

# 2. Backbone / binder generation (RFD4-Proteina, Genie 3, PXDesign, BoltzGen, AP-Novo, ESM3)
foldjet design generate rfd4 --spec in.yaml --weights rfd4_weights/ --num 8 --seed 0 --out rfd4_out/

# 3. Gradient-based binder hallucination (BindCraft, BindCraft2, Mosaic, ColabDesign, BoltzDesign1, ef2inv)
foldjet design hallucinate bindcraft --target t.pdb --chain A --binder-length 80 \
  --weights params_model_1_multimer_v3.npz --num-designs 4 --seed 0 --out bindcraft_out/
```

Every randomized command takes `--seed` (default `0`). See [DESIGN-QUICKSTART.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN-QUICKSTART.md) and [DESIGN.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN.md) for per-model flags, `--mpnn` stage wiring, and upstream connectors.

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
- **Templates**: Loaded from FoldJet-format template LMDBs (`template_db` in YAML); FASTA/JSON/sequence inputs run without templates.
- **Constraints**: `opendde-v2` supports `distance_constraint` in YAML ([details](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/INPUTS-AND-OUTPUTS.md#distance-constraints-opendde-v2-only)); other models reject constraint blocks.
- **Multi-seed AF3 JSON**: `foldjet fold` folds a single `modelSeeds` entry (overridden by `--seed`); multi-seed JSONs direct you to `foldjet fold-batch --seeds`.

</details>

Example inputs: [docs/examples/inference/](https://github.com/CSSB-SNU/foldjet/tree/main/docs/examples/inference/).

## Models

### Structure prediction (14 models)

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

Every model reproduces its release ([validation](https://github.com/CSSB-SNU/foldjet/blob/main/docs/validation/README.md)); FoldJet does not rank them. GPU memory and the largest input each model fits: [INPUTS-AND-OUTPUTS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/INPUTS-AND-OUTPUTS.md#gpu-memory).

### Protein design (15 models)

`foldjet design models` prints this list (`--json` / `--plain` / `--capability`).

| capability | models | runtime | MPNN wiring | command |
|---|---|---|---|---|
| **Generate** (6) | `rfd4`, `genie3`, `apnovo`, `esm3` | native | `stage` / `handoff` | `foldjet design generate <model>` |
| | `pxdesign`, `boltzgen` | upstream + engine kernels | `handoff` (`pxdesign`) | `foldjet design generate <model>` |
| **Hallucinate** (6) | `bindcraft`, `bindcraft2`, `mosaic`, `colabdesign`, `ef2inv` | native | `stage` (`bindcraft*`) | `foldjet design hallucinate <model>` |
| | `boltzdesign1` | upstream + engine kernels | — | `foldjet design hallucinate boltzdesign1` |
| **Sequence** (3) | `proteinmpnn`, `ligandmpnn`, `esmif1` | native | — | `foldjet design sequence sample\|score` |

FoldJet ships no design checkpoints (pass your own `--checkpoint` / `--weights`); models with separate upstream terms require `--accept-terms`. Guides: [DESIGN-QUICKSTART.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN-QUICKSTART.md) · [DESIGN.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN.md) · [DESIGN_SEED.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN_SEED.md).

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

`foldjet fold --help` and `foldjet design --help` list the rest. Precision, backends and every config key: [CONFIG.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/CONFIG.md), [BACKENDS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/BACKENDS.md).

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

## Python

```python
import foldjet

# 1. Structure prediction
inputs = foldjet.protein("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG", name="ubiquitin")
with foldjet.load_model("boltz2", device="cuda:0") as model:
    model(inputs).save("results/ubiquitin")
    # sample more structures from one trunk pass
    with model.run_trunk(inputs, seed=0) as trunk:
        for seed in range(10):
            model.sample_diffusion(trunk, samples=5, seed=seed).save(f"results/ubiquitin-seed{seed}")

# 2. Protein design (lazy import — no torch loaded until a model call runs)
for row in foldjet.design.describe_models("sequence"):
    print(row["model"], "-", row["summary"])

designs = foldjet.design.sample_sequence(
    "results/ubiquitin/best.cif",
    checkpoint="/path/to/v_48_020.pt",
    num=8,
    temperature=0.1,
    seed=0,
)
```

As with the CLI, the weights of the automatic prediction models and the CCD database are downloaded on first use (`download=False` turns this off); the other models need a one-time `foldjet weights register` first ([Weights](#weights)).
`foldjet.load_inputs("complex.fasta")` reads a FASTA (same headers as the CLI), AF3 JSON or YAML file; `foldjet.__version__` is the installed version.
[PYTHON-API.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/PYTHON-API.md) · [DESIGN-QUICKSTART.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN-QUICKSTART.md).

## Backends, precision, modes

- `backend`: `miniworld` (default: per module `cuda` where the engine class has it, else `triton`, else `pytorch`), or one of
  `pytorch | cuda | triton | anthropic | cueq` (`cuequivariance` is an alias). Single ops can be pinned with `engine.ops`;
  `engine.unsupported: fallback | error`. See [BACKENDS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/BACKENDS.md).
- `precision`: `bf16` (default; fp32 parameters, bf16 autocast = engine `master`) or `fp32`; see [CONFIG.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/CONFIG.md).
- `mode`: `fast` (default: where a release's own convention and AF3's give the same structure, AF3's shared computation is used) or
  `exact` (every convention of the release kept as released).
- MSA: every predictor keeps up to 16,384 rows and embeds a fresh random 1,024 per trunk pass (the AF3 rule;
  [FORMAT.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/FORMAT.md)).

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
- AlphaFold 3, Protenix, OpenDDE, Boltz-2, Chai-1, OpenFold3, RoseTTAFold3, IntelliFold2, Mol-1, ESMFold2 / ESM-C, and the upstream protein-design model authors whose models and weights FoldJet runs.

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
