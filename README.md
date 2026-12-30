# FoldJet

[![CI](https://img.shields.io/github/actions/workflow/status/CSSB-SNU/foldjet/ci.yml?style=flat-square&label=CI)](https://github.com/CSSB-SNU/foldjet/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/foldjet?style=flat-square)](https://pypi.org/project/foldjet/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue?style=flat-square)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0%20%2F%20BSD-green?style=flat-square)](LICENSE)

> Latest version and changes: [Releases](https://github.com/CSSB-SNU/foldjet/releases) · [CHANGELOG.md](https://github.com/CSSB-SNU/foldjet/blob/main/CHANGELOG.md).
> To reproduce the FoldJet bioRxiv preprint, use [FoldJet v0.1.0](https://github.com/CSSB-SNU/foldjet/releases/tag/v0.1.0) with [foldjet-engine 1.0.2](https://github.com/CSSB-SNU/foldjet-engine/releases/tag/foldjet-engine-v1.0.2).

**Fourteen AlphaFold3-family structure predictors, one install, one command.**

FoldJet runs Boltz-2, OpenFold3, Protenix, Chai-1, RoseTTAFold3, IntelliFold-v2, OpenDDE (v1 and v2), Mol-1, ESMFold2 and AlphaFold 3 on one PyTorch graph
and one set of fused GPU kernels ([foldjet-engine](https://github.com/CSSB-SNU/foldjet-engine)). Every model takes the same input
and the same flags, so switching models is one word. The one-graph design, with each release a set of named convention flags,
comes from Sergey Ovchinnikov's [af3-any-model](https://github.com/sokrypton/alphafold3/tree/af3-any-model) (now
[sokrypton/colabfold-jax](https://github.com/sokrypton/colabfold-jax)); see [Acknowledgements](#acknowledgements).

## Install

Linux, Python 3.12 and an NVIDIA GPU with a driver for CUDA 12.9 (there is no CPU mode).

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install foldjet --extra-index-url https://download.pytorch.org/whl/cu129
```

Without uv: `conda create -n foldjet python=3.12 && conda activate foldjet`, then `pip install foldjet --extra-index-url
https://download.pytorch.org/whl/cu129`. The extra index gives the CUDA 12.9 build of torch, which matches the engine's prebuilt
kernels; without it you get PyPI's CUDA 13 torch, which a CUDA 12 driver cannot run. Plan for about 11 GB of disk for the install
itself (CUDA torch), plus the engine's CUDA kernels, which it
unpacks into `$FOLDJET_ENGINE_KERNEL_CACHE` (default `$XDG_CACHE_HOME/foldjet_engine_kernels/<engine version>/<arch>`, so
`~/.cache/foldjet_engine_kernels/1.0.5/sm90`) the first time a fold needs them (36 MB to download for an RTX 5090, 39 MB for an A100,
106 MB for a B200, 109 MB for an H100, more once unpacked; `pip install "foldjet-engine[h100]==1.0.5"` installs them with the package
instead), plus the weights of each model you use: the download column of the [models table](#models)
is the total for one model, shared language models included (Chai-1 fetches ESM2, ESMFold2 the ESM-C 6B); `foldjet weights list` shows the
same figures ([layout](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/WEIGHTS.md#where-each-model-is-installed)).

Check the machine:

```
$ foldjet gpu
torch CUDA build: 12.9
NVIDIA driver:    575.51.03 (runs CUDA up to 12.9)
cuda:0  NVIDIA H100 80GB HBM3 (sm90), 84 of 85 GB free: prebuilt CUDA kernels
Ready.
```

One line a device. `prebuilt CUDA kernels` means they are installed, as the `[h100]` extra above installs them. Without the extra the
line reads `prebuilt sm90 CUDA kernels, fetched into the engine cache on first use`, and a footnote under the report gives the
`pip install "foldjet-engine[h100]==1.0.5"` that installs them with the package instead; where the download is turned off, or torch is
built for another CUDA, the line says that the kernels are compiled on first use (which needs `nvcc`), and `foldjet gpu` does not check
that `nvcc` is there.

FoldJet is developed and tested on H100, A100, B200 and RTX 5090. RTX A5000 and A6000 (sm86) are supported but only partly tuned: with
the current engine (1.0.5) every kernel runs on Triton, with later engine releases the CUDA kernels that fit the card's 99 KB of shared
memory are used and Triton serves the rest. On any other GPU FoldJet prints a warning and runs untested (the engine's Triton kernels
where it has no CUDA kernels). When something is wrong, `foldjet gpu` (and `foldjet fold`, before downloading anything) says what and
how to fix it.

From source, with [pixi](https://pixi.sh): `git clone https://github.com/CSSB-SNU/foldjet.git && cd foldjet && pixi install`
([DEVELOPING.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DEVELOPING.md)).

## Quick start

```bash
foldjet fold boltz2 MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
```

The first run downloads the model's weights (Boltz-2: about 2 GB) and the chemical component database (about 90 MB) into
`$FOLDJET_HOME` (default `~/.cache/foldjet`) and, unless they were installed with the package, the engine's CUDA kernels for this GPU
(36 to 109 MB, by architecture) into the kernel cache above; no `foldjet weights convert` or `foldjet ccd download` is needed first
(the input is checked after the small database and before the weights). A bare sequence is named `query`; `--name NAME` changes the
output names. Output (a first run prints its download progress after the `GPU:` line):

```
Warning: no MSA for at least one protein chain, so it is folded from its sequence alone, which is often much less accurate.
  Add --msa-server to fetch one (sends the sequences to api.colabfold.com), or give an .a3m file: >A|protein|chain_A.a3m
GPU: cuda:0 NVIDIA H100 80GB HBM3 (sm90, 84 GB free), prebuilt CUDA kernels
Wrote 5 structure(s) to foldjet_out/query
Best: query-seed0-3.cif (ranking_score 0.913, ptm 0.913)
Mean pLDDT: 93.5
Full report (confidences, settings): foldjet_out/query/query-seed0.json
```

The warning is the default: without an MSA a protein is folded from its sequence alone (Boltz-2 and most others are much less accurate then; ESMFold2 needs none). `--msa-server` is opt-in because it sends the sequence to the public ColabFold server; with it the search runs first and the warning goes away. The `Best:` line names the top-ranked sample; the same structure is also written as `best.cif` in the output directory. `--out DIR` reuses an existing directory (files with the same name are overwritten, older samples stay; the CLI warns).

With an MSA from the public ColabFold server (sends your sequences to api.colabfold.com):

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

- `TYPE` is `protein`, `dna`, `rna`, `ccd` (one or more CCD codes, e.g. `ATP` or `NAG NAG`) or `smiles`. Any other word
  (`>A|prot`) is an error that lists the valid types.
- `MSA` is an `.a3m` file next to the FASTA (protein and RNA chains), or `--msa-server` fetches one.
- **Modified residues**: write the residue inline as its CCD code in parentheses, in a protein, DNA or RNA sequence:
  `...DYNIQKE(SEP)TLHLV...` (phosphoserine), `AT(5CM)GC`. FoldJet turns each into an AF3 `modifications` entry (`ptmType` /
  `modificationType`) and, with `--msa-server`, searches the sequence with the parent residue (`SEP` as `S`; unknown codes as `X`).
- **RCSB headers** work as they come: `>1HSG_1|Chains A, B|HIV-1 PROTEASE|...` gives one copy per listed chain (here A and B),
  `Chains A[auth H], B[auth L]` names them H and L (the author ids). Other plain headers are labels: the type is read from the
  header or the sequence and chain ids are given in order (A, B, ...). Write `>A|protein` to be explicit.
- A protein sequence with an `X` (unknown residue) triggers a warning: for a modified residue use `(CCD)` instead.
- A glycan written as `>B|ccd` with `NAG NAG` is **one ligand of two unconnected components** (non-covalent); a FASTA header cannot
  state covalent bonds, so no covalent glycan or glycosylation site comes from a FASTA. Covalent bonds are `bondedAtomPairs` in an AF3
  JSON input, or `bonded_atom_pairs` in the YAML spec.
- Templates: FoldJet reads templates only from a template LMDB in the MiniWorld format (YAML `template_db`); there is no option to
  pass a template structure file, so with FASTA, JSON or sequence input a fold runs without templates.
- Contact / pocket constraints are not available: no released model defines such an input, FoldJet has no option for one, and such
  a key is refused in a YAML spec (in an AF3 JSON it is caught when the input is featurised). The one constraint input FoldJet has
  is `opendde-v2`'s `distance_constraint` block in a YAML input, which that model was trained with
  ([INPUTS-AND-OUTPUTS.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/INPUTS-AND-OUTPUTS.md#distance-constraints-opendde-v2-only));
  every other model refuses the block.
- An AF3 JSON input may name the seed to fold in `modelSeeds`: `foldjet fold` folds that seed, and `--seed`, `--trunk-seed`,
  `--diffusion-seed` or a configuration's own seed overrides it (a lone `[0]`, which the format requires of a file that cares
  nothing for seeds, asks for nothing; a seed named twice is one seed). A file naming several seeds stops the run and names
  `foldjet fold-batch --seeds`, which folds one input at many seeds -- unless a seed was asked for, which is folded instead with a
  line saying so, so neither a batch nor a `--seed` run dies on a multi-seed input. `foldjet fold-batch` itself folds every input at
  the seeds of `--seeds` and warns about inputs whose `modelSeeds` it therefore does not fold.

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
| `opendde-v2` | OpenDDE-v2 (OpenDDE 2.0.0, 512 channels; weights under the [OpenDDE-v2 Community License](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/LICENSES.md#model-weights): running it as a service for third parties needs notice to Aureka) | automatic (downloaded from the publisher, converted on your machine) | 2.0 GB |
| `mol1` | Mol-1 (Molence Bio; the Protenix v2 graph with a PairMixer trunk; the authors state no separate weights terms) | register | 2.4 GB |
| `esmfold2`, `esmfold2-fast` | ESMFold2 + ESM-C 6B (no MSA needed; `-fast` has no MSA stack) | automatic | 26.4 GB (with ESM-C 6B) |
| `af3` | AlphaFold 3 | register | 1.0 GB |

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
| `af3` | `af3.bin.zst` | [alphafold3, "Obtaining model parameters"](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters) | [weights terms of use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md): non-commercial use by non-commercial organisations only, no sharing of the parameters; [output terms](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md) |
| `openfold3` | `of3-ob-2025-06-30-174k.pt` (OpenBind-0) | [openfold-3](https://github.com/aqlaboratory/openfold-3), [direct link](https://openfold3-data.s3.amazonaws.com/openfold3-parameters/of3-ob-2025-06-30-174k.pt) | the page and its [parameter documentation](https://openfold-3.readthedocs.io/en/latest/parameters_reference.html) |
| `openfold3-preview2` | `of3-p2-155k.pt` | [openfold-3](https://github.com/aqlaboratory/openfold-3), [direct link](https://openfold.s3.amazonaws.com/staging/of3-p2-155k.pt) | as above |
| `opendde` | `opendde.pt` (v1) | [OpenDDE on Hugging Face](https://huggingface.co/aurekaresearch/OpenDDE), [direct link](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v1/opendde.pt) | the model page; this is the v1 checkpoint (the v2 checkpoint is the separate model `opendde-v2`, under another licence) |
| `protenix2` | `protenix-v2.pt` | [Protenix](https://github.com/bytedance/Protenix) | the Protenix README calls the v2 weights proprietary and confidential, with no public download and no redistribution without the rights holder's consent; register your copy only if you are permitted to use it |
| `mol1` | `mol-1-base.pt` | [Mol-1](https://github.com/molence/Mol-1), [direct link](https://mol-1-release.oss-cn-shanghai.aliyuncs.com/checkpoint/mol-1-base.pt) | the repository is Apache-2.0; neither it nor its documentation states separate terms for the weights, so check with Molence Bio before relying on them for anything the repository licence does not plainly cover |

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

`foldjet design` runs protein-design models on the same engine kernels, one verb per capability and the model as a word:

```bash
foldjet design models                                                         # list models, runtime (native/upstream) and MPNN wiring
foldjet design sequence sample backbone.pdb --checkpoint v_48_020.pt --num 8  # ProteinMPNN / LigandMPNN sampling
foldjet design generate rfd4 --help                                           # diffusion / flow generation (rfd4, pxdesign, boltzgen, apnovo, esm3, genie3)
foldjet design hallucinate bindcraft --help                                   # gradient hallucination (bindcraft, bindcraft2, boltzdesign1, ef2inv, mosaic, colabdesign)
```

Every command takes `--seed` (default 0, one seed contract); a model whose weights carry terms of use prints them on every run and
needs `--accept-terms` typed on that command line. FoldJet ships no design weights: each `--weights` / `--checkpoint` is your own
copy. From Python: `import foldjet.design as fd` (`fd.describe_models()`, `fd.sample_sequence()`, `fd.score_sequence()`, `fd.run_design()`).

Quickstart: [docs/guides/DESIGN-QUICKSTART.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN-QUICKSTART.md); full guide:
[docs/guides/DESIGN.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/DESIGN.md); measurements:
[docs/design_benchmark_results.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/design_benchmark_results.md); licences:
[licenses/THIRD_PARTY_NOTICES.md](https://github.com/CSSB-SNU/foldjet/blob/main/licenses/THIRD_PARTY_NOTICES.md).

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

`MIT AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause`. FoldJet's own code is MIT ([LICENSE](https://github.com/CSSB-SNU/foldjet/blob/main/LICENSE)); the files derived from Protenix, OpenDDE and a Biohub fork
of Transformers, the dense family spec and checkpoint converters built on af3-any-model, and a few data tables taken from the
Apache-2.0 AlphaFold 3 code, are Apache-2.0; the solvent-accessibility part of the sample ranking is ported from DSSP (BSD-2-Clause); the dihedral-error gradient follows RoseTTAFold3 (BSD-3-Clause).
No non-commercial AlphaFold 3 (v3.0.1, CC BY-NC-SA) code is carried, and AlphaFold 3 is not imported; the sample ranking follows the Apache-2.0 AlphaFold 3 code. Each model's weights follow the terms of their release (AF3's, among others, are non-commercial; OpenDDE-v2's are under the OpenDDE-v2 Community License, which requires notice to or an agreement with Aureka before the model is run as a service for third parties; Mol-1's are not separately stated); FoldJet hosts converted weights only for models whose licence allows it, and has you download the others yourself. Per-file attributions:
[licenses/THIRD_PARTY_NOTICES.md](https://github.com/CSSB-SNU/foldjet/blob/main/licenses/THIRD_PARTY_NOTICES.md); what that means in practice: [LICENSES.md](https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/LICENSES.md).
