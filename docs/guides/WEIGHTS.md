# Downloading and installing model weights

Prepare the weights once, before inference, in two commands per model:

| step | command | from -> to |
|---|---|---|
| 1 | `foldjet weights download <model>` | the release's own files -> `<model>.bin.zst`, FoldJet's checked archive of the release weights |
| 2 | `foldjet weights convert <model>` | `<model>.bin.zst` -> `<model>.miniworld.pt`, the file inference loads ([below](#the-miniworld-format-after-the-download)) |

`download` takes several models at once and checks every file's SHA-256; `convert` runs offline. `ff.load_model()` never downloads
or converts by itself: a missing file fails with the command to run.

## Quick start

The pixi checkout's default environment already has the `weights` and `language` extras (`foldjet weights download --all-public`
after `source tools/activate_env.sh`). The `pip` step below is for a separate Python environment; run it in the environment where
FoldJet is installed (from a source checkout: `pip install -e '.[weights]'`).

```bash
pip install -e '.[weights]'     # in the FoldJet checkout (FoldJet is not on PyPI)

# shared storage: set the same variable for the download and for inference
export FOLDJET_CHECKPOINT_DIR=/data/foldjet/checkpoints

foldjet weights download boltz2 opendde            # several models at once
foldjet weights list                               # supported models and whether each installs automatically
foldjet weights download --all-public --dry-run    # the plan and the release-file sizes, no download
foldjet weights download --all-public              # every model that installs automatically, AF3 included
foldjet weights download --all                     # every model, local-only ones included
```

`--all` targets all 12 models; **11 install automatically from their public release**. Protenix2 is the exception: it is imported
from local weights you are entitled to use. If any model fails, the command prints a per-model result at the end and exits with
`1`; `--all` does not mean every model got installed.

The default location is `$FOLDJET_CHECKPOINT_DIR`, else `$FOLDJET_HOME/checkpoints` (`FOLDJET_HOME` default: `~/.cache/foldjet`).
`--root /data/foldjet/checkpoints` sets it for one call; inference then needs the same `FOLDJET_CHECKPOINT_DIR`.

```python
import foldjet as ff

model = ff.load_model("boltz2")
inputs = ff.load_inputs("input.yaml")
result = model(inputs)
```

## Where each model is installed

The model names are shared by the Python API and the CLI. GB is the decimal size of the converted main weight file, without the
release cache and the separate language models.

| model | main weight path | GB | installs automatically | release / conditions |
|---|---|---:|---|---|
| `boltz2` | `boltz2/boltz2.bin.zst` | 1.88 | yes | the confidence weights of [Boltz-2](https://huggingface.co/boltz-community/boltz-2); the affinity model is not included |
| `opendde` | `opendde/opendde.bin.zst` | 2.47 | yes | `opendde.pt` of [OpenDDE](https://huggingface.co/aurekaresearch/OpenDDE) |
| `openfold3` | `openfold3/openbind0.bin.zst` | 1.37 | yes | the OpenBind 0 release of [OpenFold3](https://github.com/aqlaboratory/openfold-3) |
| `openfold3-preview2` | `openfold3/openfold3.bin.zst` | 1.37 | yes | OpenFold3 preview-2; different weights from the row above |
| `rosettafold3` | `rosettafold3/rosettafold3.bin.zst` | 1.36 | yes | `rf3_foundry_01_24_latest_remapped.ckpt` of [Foundry RF3](https://github.com/RosettaCommons/foundry/blob/production/models/rf3/README.md) |
| `esmfold2` | `esmfold2/esmfold2.bin.zst` | 0.87 | yes | a pinned earlier release of [ESMFold2](https://huggingface.co/biohub/ESMFold2) + LM sidecar + ESM-C 6B |
| `esmfold2-fast` | `esmfold2-fast/esmfold2_fast.bin.zst` | 0.70 | yes | a pinned earlier release of [ESMFold2-Fast](https://huggingface.co/biohub/ESMFold2-Fast) + LM sidecar + ESM-C 6B |
| `af3` | `af3/af3.bin.zst` | 1.02 | yes | a pinned object version of [Google DeepMind's public download](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters), non-commercial terms of use (below); installed as released, no conversion |
| `chai1` | `chai1/chai1.bin.zst` | 1.20 | yes | the six release files + ESM2 3B; checked with a pinned CPU conversion profile |
| `intellifold2` | `intellifold2/intellifold2.bin.zst` | 3.16 | yes | recorded in the common container; parameter values bitwise equal to the earlier direct conversion |
| `protenix1` | `protenix/protenix1.bin.zst` | 0.99 | yes | the v1.0.0 release; checked against FoldJet's spec, no JAX |
| `protenix2` | `protenix/protenix2.bin.zst` | 1.33 | local import | not a public download; import a converted file you may use with `--from-dir` |

`foldjet design esm3` (ESM3-open) is not installed by `foldjet weights`: download `data/weights/esm3_sm_open_v1.pth`,
`esm3_structure_encoder_v0.pth`, `esm3_structure_decoder_v0.pth` and `esm3_function_decoder_v0.pth` from
[biohub/esm3-sm-open-v1](https://huggingface.co/biohub/esm3-sm-open-v1) into a private directory and pass it as `--weights`
(2.8 GB trunk), together with its `data/hyperplanes_8bit_58641.npz` and the residue-annotation `.csv`. The function and
keyword tables (`keyword_vocabulary_*.txt`, `keyword_idf_*.npy`, `interpro_*_to_keywords_*.csv`, `entry_list_*.list`) are the files
of `esm/data` in the [upstream code repository](https://github.com/evolutionaryscale/esm); copy them to the `data/` of the same
directory. The files are read as they are (bf16 trunk, fp32 tokenizer and decoders), nothing is converted or copied; all of them are
plain text, `.npy` or `.npz` (no pickle). Read the
licence first ([LICENSES.md](LICENSES.md#model-weights)); the command shows the terms and needs `--i-have-read-the-esm3-terms`.

Conversion constraints and the manual conversion procedure: [CHECKPOINTS.md](CHECKPOINTS.md). That a release can be downloaded and
that it is validated as a FoldJet checkpoint are two different facts. The command never changes a lock file and never installs a
file that does not match.

## Language models

The two ESMFold2 models need their own `*.lm.npz` and the shared `esmc-6b/` directory, and running them needs
`pip install -e '.[language]'`. The shared [ESM-C 6B](https://huggingface.co/biohub/ESMC-6B) release is about **25.4 GB**; asking
for both models downloads it once (config, shard index, every weight shard and the tokenizer files, at a pinned revision).

Revisions: ESMFold2 `8fc3ff471022fdce52c77030685eb775de0c00a3`, Fast `c6c7958d63f5f2f1f0fed0bb9462316f8ccceea6`, ESM-C
`45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a`. The current HEAD of those repositories is not compatible with this converter / language
model loader; do not substitute it.

Importing Chai-1 from a local directory also needs this file in the source directory:

```text
chai1/esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt
```

## Importing validated weights / offline install

A checkpoint directory you are entitled to use is imported without network access. It must have the layout of the table above; the
source files are not modified. Shared language models and sidecars are copied too, with their SHA-256 checked.

```bash
foldjet weights download boltz2 chai1 --from-dir /shared/authorized-checkpoints
foldjet weights download --all --from-dir /shared/authorized-checkpoints
```

AF3: Google DeepMind distributes the parameters as a public download
([obtaining the parameters](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters)), which `foldjet weights
download af3` fetches at a pinned object version (or put that file at `af3/af3.bin.zst` and import it as above). Their
[terms of use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) still apply: non-commercial use by
non-commercial organisations only, no sharing of the parameters, outputs under the
[output terms](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md). The command prints this notice and
accepts nothing on your behalf. A release that matches neither approved lock file is refused.

## Checks, re-runs, disk space

- Release files and installed files are checked by **size and full SHA-256**. A conversion must match the shipped
  `checkpoints.lock` or `conversions.lock` (validated additional releases); LM sidecars and language models have their own hashes.
- A correct installed file is reused; an unknown existing file is never overwritten. If an existing file fails its check, move it
  aside and run again.
- Hugging Face transfers use that library's cache and resume; a public HTTPS link restarts only the interrupted file. A re-run does
  not download finished files again.
- Release caches and conversion candidates live in `<root>/.weights/`. A failed conversion is never installed on the inference
  path; its log is `.weights/converted/<model>/conversion.log`.
- Release cache, working copies, conversion output and the installed file all take space. The `--dry-run` size is the release
  files only, not the disk needed; installing every automatic model the first time wants generous free space (e.g. 120 GB or more).
- Conversions run one after another on the CPU, no GPU, in FoldJet's own converters (`models/checkpoints/converters/`, built on af3-any-model's), every model;
  no Git and no other repository are needed. They need conversion memory; on a cluster run them on a compute
  node, not the login node.

```bash
foldjet checkpoints verify      # hash check of every main weight file; models not installed show as missing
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

Those four models passed the existing release-reference criteria on a protein (5I28), a ligand complex (3PTB) and a multi-chain
complex (1A1K), 3 seeds x 5 samples. In the parameter comparison IntelliFold2 is bitwise equal, and the Chai1 and Protenix1
differences are limited to the rounding of composed FP32 operations. Protenix2, converted from the local release, passed the
reference judgement. No numerical criterion was relaxed.

## The miniworld format (after the download)

Inference does not read the downloaded blob (`<model>.bin.zst`) directly but a file converted once to the **miniworld format**
(`<model>.miniworld.pt`). The conversion runs once, offline (a CPU allocation is enough); `load_model` never converts at run time
and, when the file is missing, fails with the exact command to run.

```bash
foldjet weights convert af3 boltz2     # blob -> <model>.miniworld.pt in the same directory
foldjet weights convert --all          # every model whose blob is installed (others skipped)
```

Format and conversion rules: [CHECKPOINT-FORMAT.md](CHECKPOINT-FORMAT.md).
