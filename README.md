# FoldJet

**Fourteen AlphaFold3-family structure predictors, one install, one command.** Boltz-2, OpenFold3, Protenix, Chai-1, RoseTTAFold3,
IntelliFold-v2, OpenDDE (v1, v2), Mol-1, ESMFold2 and AlphaFold 3 run on one PyTorch graph and one set of fused GPU kernels
([foldjet-engine](https://github.com/CSSB-SNU/foldjet-engine)), with the same input and flags: switching models is one word.

## Speed

![Warm time per 5I28 size, FoldJet against each model's Anthropic kit, one H100](docs/images/speed_h100.png)

| Model | Baseline | Speed-up on H100, 1 copy (128 tokens) | 8 copies (1,024) | 16 copies (2,048) | Largest input, H100 |
|---|---|---:|---:|---:|---:|
| AlphaFold 3 | Anthropic kit | **2.59x** | **1.60x** | **1.54x** | 5,120 |
| OpenFold3 | Anthropic kit | 2.22x | 1.57x | 1.39x | 5,120 |
| Protenix v1 | Anthropic kit | 3.30x | 1.68x | 1.89x | 4,608 |
| Protenix v2 | Anthropic kit | 1.72x | 1.21x | 1.22x | 3,840 |
| Boltz-2 | Anthropic kit | 1.69x | 1.70x | OOM | 4,352 |
| RoseTTAFold3 | Anthropic kit | 5.20x | 2.40x | 1.71x | 4,224 |
| ESMFold2 | Anthropic kit | 1.26x | 1.22x | OOM | 3,200 |
| OpenDDE (v1) | Anthropic kit | 6.92x | 1.83x | OOM | 2,432 |
| Chai-1 | Anthropic kit | **12.48x** | **3.68x** | **2.48x** | 2,816 |
| OpenDDE-v2 | PyTorch backend | 3.41x | OOM | OOM | 2,432 |
| Mol-1 | PyTorch backend | 3.67x | OOM | OOM | 2,560 |

*Speed-up = baseline time / FoldJet time (OOM: the baseline ran out of memory). One H100 80GB, bf16, compile + CUDA graphs; n copies of 5I28
with real MSA and 4 templates, 200 steps, 5 samples, warm median, model forward only. OpenDDE-v2 and Mol-1 have no Anthropic kit and are compared with
FoldJet's own PyTorch backend, whose dense triangle attention runs out of memory from 512 tokens (OpenDDE-v2) / 1,024 tokens (Mol-1). IntelliFold-v2 is not measured yet.
Records: [engine 2.5.12](docs/records/5i28_foldforge_20261117_engine_2512.md), [OpenDDE-v2 / Mol-1](docs/records/opendde-v2-mol1-official-20261217.md); data: [speed_h100.csv](docs/images/speed_h100.csv), vector figure: [svg](docs/images/speed_h100.svg).*

<details><summary>Terms used above</summary>

- **5I28**: a 128-residue protein (azurin); *n copies* are n identical chains, 128 n tokens.
- **Token**: the unit a model works on, one residue or nucleotide or one ligand atom; memory grows with the square of the token count.
- **Anthropic kit**: Anthropic's optimised reference implementation of each model, the baseline of the speed-ups.
- **OOM** (out of memory): the baseline did not fit that input into the 80 GB of the H100, so there is no speed-up to give.
- **Protenix v2**: its weights are proprietary and not publicly available (see Models); the row needs your own licensed copy.

</details>

## Quick start

```bash
pip install foldjet --extra-index-url https://download.pytorch.org/whl/cu129   # Linux, Python 3.12, NVIDIA driver for CUDA 12.9
foldjet fold boltz2 MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
```

The first run downloads the weights and the chemical component database once into `~/.cache/foldjet`. It prints
`Wrote 5 structure(s) to foldjet_out/query` and `Best: query-seed0-3.cif (ranking_score 0.913, ...)`; the top-ranked structure is also `foldjet_out/query/best.cif`
(plus per-sample `.cif` files with pLDDT, a `.json` report and raw `.prediction.pt` tensors).

```bash
foldjet fold openfold3 complex.fasta --msa-server     # FASTA / AF3 JSON / YAML input; MSAs from the public ColabFold server
foldjet fold-batch boltz2 inputs/ --out results --gpus 0,1   # many inputs, model loaded once per GPU, resumable
foldjet gpu                                           # check the machine; foldjet models lists the models
```

Install details, options, Python: [INSTALL.md](docs/guides/INSTALL.md) · input formats and outputs: [INPUTS-AND-OUTPUTS.md](docs/guides/INPUTS-AND-OUTPUTS.md) ·
batch: [BATCH.md](docs/guides/BATCH.md) · Python API: [PYTHON-API.md](docs/guides/PYTHON-API.md) · settings: [CONFIG.md](docs/guides/CONFIG.md).

## Models

| `foldjet fold` name | What | Weights | Download | Licence of the weights |
|---|---|---|---:|---|
| `boltz2` | Boltz-2 | automatic | 2.0 GB | MIT |
| `openfold3` | OpenFold3 v0.5.0 | register | 2.3 GB (you fetch it) | official page terms |
| `openfold3-preview2` | OpenFold3 preview-2 (superseded) | register | 2.3 GB (you fetch it) | official page terms |
| `protenix1` | Protenix v1 | automatic | 1.5 GB | Apache-2.0 |
| `protenix2` | Protenix v2 | register; **not publicly available** (bring your own licensed copy) | 1.9 GB (your copy) | proprietary per the Protenix README |
| `chai1` | Chai-1 | automatic | 7.0 GB (incl. ESM2 5.7 GB) | Apache-2.0 |
| `rosettafold3` | RoseTTAFold3 | automatic | 1.5 GB | BSD-3-Clause |
| `intellifold2` | IntelliFold-v2 | automatic | 3.4 GB | Apache-2.0 |
| `opendde` | OpenDDE (v1) | register | 2.6 GB (you fetch it) | model page terms |
| `opendde-v2` | OpenDDE-v2 (512 channels) | automatic, from the publisher | 2.0 GB (converted on your machine) | OpenDDE-v2 Community License (notice to Aureka to run as a service) |
| `mol1` | Mol-1 (Protenix v2 graph, PairMixer trunk) | register | 2.4 GB (you fetch it) | no separate terms stated |
| `esmfold2` | ESMFold2 + ESM-C 6B (no MSA needed) | automatic | 26.4 GB (incl. ESM-C 6B 25.4 GB) | MIT |
| `esmfold2-fast` | ESMFold2-Fast + ESM-C 6B | automatic | 26.2 GB (ESM-C 6B is shared with `esmfold2`) | MIT |
| `af3` | AlphaFold 3 | register | 1.0 GB (you fetch it) | non-commercial (AF3 weights terms) |

**Automatic** models download on first use (FoldJet's converted copies on [Hugging Face](https://huggingface.co/PSK1123/foldjet-weights), SHA-256 checked;
`opendde-v2` and the language models come from their publishers). **Register** models you fetch from the publisher and read the terms of yourself, once:
`foldjet weights register af3 /path/to/af3.bin.zst` (`foldjet weights register MODEL` prints where to get the file). FoldJet accepts no terms on your behalf.
Sources, hashes, offline installs: [WEIGHTS.md](docs/guides/WEIGHTS.md); terms: [LICENSES.md](docs/guides/LICENSES.md). Every model reproduces its official release
([validation](docs/validation/README.md)); memory and largest inputs: [INPUTS-AND-OUTPUTS.md](docs/guides/INPUTS-AND-OUTPUTS.md#gpu-memory).

## More

[All documentation](docs/README.md) · [adding a model](docs/guides/MODEL-INTEGRATION.md) · [developing](docs/guides/DEVELOPING.md) ·
[Releases](https://github.com/CSSB-SNU/foldjet/releases) · [CHANGELOG](CHANGELOG.md). To reproduce the bioRxiv preprint use
[FoldJet v0.1.0](https://github.com/CSSB-SNU/foldjet/releases/tag/v0.1.0) with
[foldjet-engine 1.0.2](https://github.com/CSSB-SNU/foldjet-engine/releases/tag/foldjet-engine-v1.0.2). Formerly FoldForge (`foldforge` names still work).

## Acknowledgements and licence

The one-graph design with per-model convention flags, the reference oracle, the checkpoint-conversion layout and the Chai-1 reconstruction come from Sergey
Ovchinnikov's af3-any-model (now [sokrypton/colabfold-jax](https://github.com/sokrypton/colabfold-jax); Apache-2.0).
FoldJet also builds on [xfold](https://github.com/Shenggan/xfold), [Protenix](https://github.com/bytedance/Protenix), [OpenDDE](https://github.com/aurekaresearch/OpenDDE),
[Mol-1](https://github.com/molence/Mol-1), the Apache-2.0 [AlphaFold 3](https://github.com/google-deepmind/alphafold3) code, [DSSP](https://github.com/PDB-REDO/dssp),
[ColabFold](https://github.com/sokrypton/ColabFold) / [MMseqs2](https://github.com/soedinglab/MMseqs2) (`--msa-server`; please cite them) and
[FoldBench](https://github.com/BEAM-Labs/FoldBench), and runs the models and weights released by their authors. Full list: [LICENSES.md](docs/guides/LICENSES.md#acknowledgements).

Licence: `MIT AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause`; FoldJet's own code is MIT ([LICENSE](LICENSE)), files derived from Protenix, OpenDDE, af3-any-model and the
Apache-2.0 AlphaFold 3 code are Apache-2.0. No non-commercial AlphaFold 3 (CC BY-NC-SA) code is carried. **Each model's weights follow the terms of their release** (AF3's are
non-commercial; OpenDDE-v2's require notice to Aureka before running it as a service). Per-file attributions:
[licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md); practice: [LICENSES.md](docs/guides/LICENSES.md).
