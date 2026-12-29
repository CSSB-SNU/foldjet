# Installing model weights

Two kinds of model (`opendde-v2` is automatic but downloaded from its publisher, not from FoldJet's hosted copies):

- **Automatic** (`boltz2`, `chai1`, `esmfold2`, `esmfold2-fast`, `intellifold2`, `opendde-v2`, `protenix1`, `rosettafold3`): `foldjet fold <model> ...`
  downloads the weights on first use. To do it ahead of time: `foldjet weights download <model>`.
- **Register yourself** (`af3`, `mol1`, `opendde`, `openfold3`, `openfold3-preview2`, `protenix2`): FoldJet does not download these.
  You get the official file from its publisher, read its terms, and register it once:
  `foldjet weights register <model> <file>` ([below](#models-you-register-yourself)).

Automatic models other than `opendde-v2` install FoldJet's converted copy of the original release, hosted on Hugging Face
([PSK1123/foldjet-weights](https://huggingface.co/PSK1123/foldjet-weights)): the file inference loads
(`<model>.miniworld.pt`, [below](#the-miniworld-format-after-the-download)) is downloaded as it is, checked by SHA-256 and size, and nothing is
converted on your machine. Each model's folder there carries the upstream licence and a notice naming the original authors; these
are converted copies, not official releases. Two language models stay with their publishers and are downloaded from there:
Chai-1's ESM2 (chaiassets.com) and ESM-C 6B for ESMFold2 (Hugging Face `biohub/ESMC-6B`). `--keep-originals` /
`runtime.keep_originals = true` (config) keep downloaded release files (only relevant where a release is converted locally, see below).
`foldjet weights list` shows, for every model, how it installs and whether it is installed.

`opendde-v2` is not hosted: the first fold downloads `checkpoints/v2/opendde_v2.pt` from the publisher (Hugging Face
`aurekaresearch/OpenDDE`, pinned revision, SHA-256 checked) and converts it once on your machine (about 8 GB RAM), like the
registered models after `register`. Its licence is the OpenDDE-v2 Community License ([LICENSES.md](LICENSES.md#model-weights)).

## Quick start

Weights come with use: the first `foldjet fold <model> ...` downloads what it needs, and `foldjet weights download <model>` does it ahead
of time. Neither needs anything beyond the [README's install](../../README.md#install); a pixi checkout is for developers
([DEVELOPING.md](DEVELOPING.md)), not for getting weights. A fold checks its input (residue letters, SMILES, CCD codes) after fetching the
small CCD database (about 90 MB) and before the multi-GB weights, so a typo costs no weight download. If the host cannot be reached the
command stops with one message pointing to the [offline install](#offline).

```bash
pip install foldjet --extra-index-url https://download.pytorch.org/whl/cu129

# shared storage: set the same variable for the download and for inference
export paths.checkpoint_dir=/data/foldjet/checkpoints

foldjet weights download boltz2 chai1              # several models at once
foldjet weights list                               # every model: automatic or register, installed or not
foldjet weights download --all --dry-run           # the plan and the file sizes, no download
foldjet weights download --all                     # every automatic model (and any you registered); lists the others
foldjet weights register openfold3 of3-ob-2025-06-30-174k.pt   # a model you download yourself
```

`--all` installs the 8 automatic models and prints the ones you register yourself; it does not fail on them. A model you name that
cannot be installed (for example `foldjet weights download af3` before registering) prints what to do and the command exits with `1`.
`--all-public` is the same selection as `--all` without the list of the others.

The default location is `paths.checkpoint_dir`, else `$FOLDJET_HOME/checkpoints` (`FOLDJET_HOME` default: `~/.cache/foldjet`).
`--root /data/foldjet/checkpoints` sets it for one call; inference then needs the same `paths.checkpoint_dir`.

```python
import foldjet as ff

model = ff.load_model("boltz2")
inputs = ff.load_inputs("input.yaml")
result = model(inputs)
```

## Models you register yourself

`foldjet fold <model>` (CLI, `fold-batch`, `foldjet.load_model`, `foldjet.predict`) for a model that is not registered stops with
the instructions below instead of downloading anything; `foldjet weights register <model>` (no file) prints them too.

```bash
foldjet weights register openfold3                 # prints where to get the file and what to read
foldjet weights register openfold3 /path/to/of3-ob-2025-06-30-174k.pt
```

Registering identifies the file by its **SHA-256** (the file name does not matter; a file that is not the pinned release is refused
and nothing is installed), converts it once on the CPU (about 8 GB RAM; on a cluster, a compute node) to
`<model>.miniworld.pt` in the checkpoint directory, and leaves your file where it is, unmodified. Registering again does nothing.
FoldJet accepts no terms on your behalf: read the publisher's terms before you download.

| model | file to get (SHA-256 checked) | official page | direct link | terms |
|---|---|---|---|---|
| `af3` | `af3.bin.zst`, 1.02 GB, `74d02586...33ff` (the older `2ce4cd3b...` release is accepted too) | [alphafold3 README](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters) | on that page | [weights terms of use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md), [prohibited use policy](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md), [output terms](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md): non-commercial use by non-commercial organisations only, no sharing of the parameters |
| `openfold3` | `of3-ob-2025-06-30-174k.pt` (OpenBind-0), 2.29 GB, `bd43301c...29e4` | [openfold-3](https://github.com/aqlaboratory/openfold-3) | [of3-ob-2025-06-30-174k.pt](https://openfold3-data.s3.amazonaws.com/openfold3-parameters/of3-ob-2025-06-30-174k.pt) | the page and the [parameter documentation](https://openfold-3.readthedocs.io/en/latest/parameters_reference.html) |
| `openfold3-preview2` | `of3-p2-155k.pt`, 2.29 GB, `3ae79a70...0b77` | [openfold-3](https://github.com/aqlaboratory/openfold-3) | [of3-p2-155k.pt](https://openfold.s3.amazonaws.com/staging/of3-p2-155k.pt) | as above |
| `opendde` | `opendde.pt` (v1), 2.63 GB, `7b826620...07cc` | [OpenDDE](https://huggingface.co/aurekaresearch/OpenDDE) | [opendde.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v1/opendde.pt) | the model page; this is the v1 checkpoint (the v2 checkpoint is the separate automatic model `opendde-v2`, another licence) |
| `protenix2` | `protenix-v2.pt`, 1.86 GB, `8f931f97...d599` | [Protenix](https://github.com/bytedance/Protenix) | none public | the Protenix README: the v2 weights are proprietary and confidential and may not be passed on without the rights holder's consent. Register yours only if you are permitted to use it |
| `mol1` | `mol-1-base.pt`, 2.39 GB, `d5b83a86...6bd6` | [Mol-1](https://github.com/molence/Mol-1) | [mol-1-base.pt](https://mol-1-release.oss-cn-shanghai.aliyuncs.com/checkpoint/mol-1-base.pt) | the repository is Apache-2.0; neither it nor its documentation states separate terms for the weights: check with Molence Bio before relying on them for anything the repository licence does not plainly cover |

`foldjet weights register` also takes the model's `<model>.bin.zst` of an older FoldJet install (the locked file in
`checkpoints.lock` / `conversions.lock`).

## Where each model is installed

The model names are shared by the Python API and the CLI. The path and GB are those of the model's *blob* (`<model>.bin.zst`, what
`--from-dir` imports and the lock files pin); the installed `<model>.miniworld.pt` is in the same directory and about the same size.

| model | main weight path | GB | weights | release / conditions |
|---|---|---:|---|---|
| `boltz2` | `boltz2/boltz2.bin.zst` | 1.88 | automatic | the confidence weights of [Boltz-2](https://huggingface.co/boltz-community/boltz-2) (MIT); the affinity model is not included |
| `opendde` | `opendde/opendde.bin.zst` | 2.47 | register | `opendde.pt` of [OpenDDE](https://huggingface.co/aurekaresearch/OpenDDE) |
| `openfold3` | `openfold3/openbind0.bin.zst` | 1.37 | register | the OpenBind 0 release of [OpenFold3](https://github.com/aqlaboratory/openfold-3) |
| `openfold3-preview2` | `openfold3/openfold3.bin.zst` | 1.37 | register | OpenFold3 preview-2; different weights from the row above |
| `rosettafold3` | `rosettafold3/rosettafold3.bin.zst` | 1.36 | automatic | `rf3_foundry_01_24_latest_remapped.ckpt` of [Foundry RF3](https://github.com/RosettaCommons/foundry/blob/production/models/rf3/README.md) (BSD-3-Clause) |
| `esmfold2` | `esmfold2/esmfold2.bin.zst` | 0.87 | automatic | a pinned earlier release of [ESMFold2](https://huggingface.co/biohub/ESMFold2) (MIT) + LM sidecar + ESM-C 6B |
| `esmfold2-fast` | `esmfold2-fast/esmfold2_fast.bin.zst` | 0.70 | automatic | a pinned earlier release of [ESMFold2-Fast](https://huggingface.co/biohub/ESMFold2-Fast) (MIT) + LM sidecar + ESM-C 6B |
| `af3` | `af3/af3.bin.zst` | 1.02 | register | Google DeepMind's [AlphaFold 3 parameters](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters), non-commercial terms of use (above); installed as released, no conversion beyond the file format |
| `chai1` | `chai1/chai1.bin.zst` | 1.20 | automatic | the six release files of [Chai-1](https://github.com/chaidiscovery/chai-lab) (Apache-2.0) + ESM2 3B from chaiassets.com |
| `intellifold2` | `intellifold2/intellifold2.bin.zst` | 3.16 | automatic | [IntelliFold-v2](https://github.com/IntelliGen-AI/IntelliFold) (Apache-2.0) |
| `protenix1` | `protenix/protenix1.bin.zst` | 0.99 | automatic | the v1.0.0 release of [Protenix](https://github.com/bytedance/Protenix) (Apache-2.0) |
| `protenix2` | `protenix/protenix2.bin.zst` | 1.33 | register | not a public download (above) |
| `opendde-v2` | `opendde-v2/opendde_v2.bin.zst` | 1.54 | automatic (from the publisher, converted locally) | `checkpoints/v2/opendde_v2.pt` of [OpenDDE](https://huggingface.co/aurekaresearch/OpenDDE) (revision `e37b53cd`); **OpenDDE-v2 Community License**: serving it to third parties needs notice to / an agreement with Aureka ([LICENSES.md](LICENSES.md#model-weights)); not hosted by FoldJet |
| `mol1` | `mol1/mol1.bin.zst` | 2.15 | register | `mol-1-base.pt` of [Mol-1](https://github.com/molence/Mol-1) (Molence Bio; the URL its README names, sha256 `d5b83a86884a`); no separate weights terms stated |

`foldjet design generate esm3` (ESM3-open) is not installed by `foldjet weights`: download `data/weights/esm3_sm_open_v1.pth`,
`esm3_structure_encoder_v0.pth`, `esm3_structure_decoder_v0.pth` and `esm3_function_decoder_v0.pth` from
[biohub/esm3-sm-open-v1](https://huggingface.co/biohub/esm3-sm-open-v1) into a private directory and pass it as `--weights`
(2.8 GB trunk), together with its `data/hyperplanes_8bit_58641.npz` and the residue-annotation `.csv`. The function and
keyword tables (`keyword_vocabulary_*.txt`, `keyword_idf_*.npy`, `interpro_*_to_keywords_*.csv`, `entry_list_*.list`) are the files
of `esm/data` in the [upstream code repository](https://github.com/evolutionaryscale/esm); copy them to the `data/` of the same
directory. The files are read as they are (bf16 trunk, fp32 tokenizer and decoders), nothing is converted or copied; all of them are
plain text, `.npy` or `.npz` (no pickle). Read the
licence first ([LICENSES.md](LICENSES.md#model-weights)); the command shows the terms and needs `--accept-terms`.

Conversion constraints and the manual conversion procedure: [CHECKPOINTS.md](CHECKPOINTS.md). That a release can be downloaded and
that it is validated as a FoldJet checkpoint are two different facts. The command never changes a lock file and never installs a
file that does not match.

## Language models

The two ESMFold2 models need their own `*.lm.npz` and the shared `esmc-6b/` directory; no extra package is needed (ESM-C is
vendored and does not use Transformers). The shared [ESM-C 6B](https://huggingface.co/biohub/ESMC-6B) release is about **25.4 GB**; asking
for both models downloads it once (config, shard index, every weight shard and the tokenizer files, at a pinned revision).

Revisions: ESMFold2 `8fc3ff471022fdce52c77030685eb775de0c00a3`, Fast `c6c7958d63f5f2f1f0fed0bb9462316f8ccceea6`, ESM-C
`45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a`. The current HEAD of those repositories is not compatible with this converter / language
model loader; do not substitute it.

Importing Chai-1 from a local directory also needs this file in the source directory:

```text
chai1/esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt
```

<a id="offline"></a>

## Importing validated weights / offline install

A checkpoint directory you are entitled to use is imported without network access. It must have the layout of the table above; the
source files are not modified. Shared language models and sidecars are copied too, with their SHA-256 checked.

The weights are not the only download a first fold makes: a plain `pip install foldjet` carries no CUDA kernels, and the engine
fetches the ones this GPU needs from PyPI the first time a fold runs. On a node with no network, install them with the package
instead -- `pip install "foldjet-engine[h100]==1.0.5"` (or `[a100]`, `[rtx5090]`, `[b200]`, `[all]`) -- or let the engine compile
them, which needs `nvcc`. `foldjet gpu` says whether the prebuilt kernels are installed, will be fetched, or will be compiled; it does
not check that `nvcc` is there.

```bash
foldjet weights download boltz2 chai1 --from-dir /shared/authorized-checkpoints
foldjet weights download --all --from-dir /shared/authorized-checkpoints
```

A model you register yourself (AF3, Mol-1, OpenDDE, OpenFold3, Protenix2) can also be imported this way when its `<model>.bin.zst` is in the
tree; for the official file itself use `foldjet weights register` ([above](#models-you-register-yourself)). AF3's
[terms of use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) apply to every copy: non-commercial
use by non-commercial organisations only, no sharing of the parameters, outputs under the
[output terms](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md). FoldJet accepts nothing on your
behalf. A file that matches neither approved lock file is refused.

## Checks, re-runs, disk space

- Release files and installed files are checked by **size and full SHA-256**. A conversion must match the shipped
  `checkpoints.lock` or `conversions.lock` (validated additional releases); LM sidecars and language models have their own hashes.
- A correct installed file is reused; an unknown existing file is never overwritten. If an existing file fails its check, move it
  aside and run again.
- Hugging Face transfers and public HTTPS links both resume an interrupted file. A re-run does
  not download finished files again.
- Downloads and conversion scratch live in `<root>/.weights/` until the model is installed. A failed or interrupted conversion
  deletes nothing and installs nothing; run the same command again. Its log is `.weights/converted/<model>/conversion.log`.
- A hosted download is the finished file: no conversion and no release files, so its peak is the file itself (Boltz-2: 2.0 GB, a
  second name for the same bytes while it is placed). Registering needs your file plus the converted file while it converts.
- `foldjet weights clean` deletes what installed models no longer need: release files kept with `--keep-originals`, and what an
  older FoldJet left behind (release files, download cache, the pinned `<model>.bin.zst`). `--dry-run` says how much first.
- Conversions run one after another on the CPU, no GPU, in FoldJet's own converters (`models/checkpoints/converters/`, built on af3-any-model's), every model;
  no Git and no other repository are needed. They need conversion memory (about 8 GB RAM); on a cluster run them on a compute
  node, not the login node.

```bash
foldjet checkpoints verify      # hash check of every installed model's weight file; an unregistered manual model shows as "not registered", others as missing
foldjet weights list --json     # the pinned release URLs, revisions and hashes
```

On a Hugging Face access error, check the model page's access conditions and your login. Use `HF_TOKEN` or Hugging Face's login
where needed; the token is never taken as a command argument and never sent to plain HTTPS download servers.

## Conversion without JAX, and compatibility

Inference uses PyTorch, CPU input preparation NumPy and standard `dataclasses`. The converters need no JAX, jaxlib, Haiku or Chex;
the Protenix and ESMFold2 configuration checks use FoldJet's model specs. `haiku.py` in the code is a local codec of AF3's binary
record format and does not use the Haiku framework.

The CPU conversion profile `cpu-v1` pins NumPy 2.5.3, zstandard 0.25.0 and the single-threaded OpenBLAS Haswell path. Conversions
run in a separate process on an x86-64 / AVX2 CPU; they do not change the numerics settings of the inference process.

The hashes in `checkpoints.lock` are unchanged. Additional conversion releases of IntelliFold2, Chai1, Protenix1 and Protenix2 are
registered with exact hashes in `conversions.lock`; a file of a new size loads only once its hash is checked, and previously
validated files keep working. A file with an unapproved hash is not installed. The official AF3 direct distribution is registered
with its exact hash too; strict parameter loading and JAX-free CPU and GPU inference were checked. AF3 is installed as released,
without conversion.

The conversion's floating-point rounding can depend on the CPU. The pinned conversions were made and re-checked on Intel Xeon CPUs
(AVX-512, Sapphire Rapids); on an AMD Ryzen 9 9950X3D (Zen 5) the conversions of Chai-1, Protenix1, IntelliFold2 and Protenix2 from
their release files end with a SHA-256 mismatch and install nothing. That is why the automatic models are downloaded already
converted. A model you register is converted on your machine: if `foldjet weights register` reports a checksum mismatch of the
conversion (not of your file), run it on another x86-64 machine, preferably an Intel one.

Those four models passed the existing release-reference criteria on a protein (5I28), a ligand complex (3PTB) and a multi-chain
complex (1A1K), 3 seeds x 5 samples. In the parameter comparison IntelliFold2 is bitwise equal, and the Chai1 and Protenix1
differences are limited to the rounding of composed FP32 operations. Protenix2, converted from the local release, passed the
reference judgement. No numerical criterion was relaxed.

## The miniworld format (after the download)

Inference reads one file per model, in the **miniworld format** (`<model>.miniworld.pt`). `foldjet weights download` writes it;
`load_model` never converts an existing blob at run time. If you have a `<model>.bin.zst` of your own:

```bash
foldjet weights convert af3 boltz2     # blob -> <model>.miniworld.pt in the same directory
foldjet weights convert --all          # every model whose blob is installed (others skipped)
```

Format and conversion rules: [CHECKPOINT-FORMAT.md](CHECKPOINT-FORMAT.md).
