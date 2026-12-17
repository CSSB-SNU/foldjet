# Licences and terms of use

Short version: the code is permissive (`MIT AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause`); **what restricts use is the model weights**. Each model's weights
carry their own terms, and some of them (AF3's, for one) are non-commercial.

## The code in this repository

The package licence expression is `MIT AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause`. Which file is under which licence, with the upstream pins:
[licenses/THIRD_PARTY_NOTICES.md](../../licenses/THIRD_PARTY_NOTICES.md). In short:

| part | licence |
|---|---|
| FoldJet's own code (root [`LICENSE`](../../LICENSE)), including the dense AF3-family graph and the input featurisation | MIT |
| files derived from Protenix, OpenDDE and a Biohub fork of Transformers (ESM-C); the dense family spec (`modules/dense/spec.py`) and the checkpoint converters (`models/checkpoints/converters/`), built on [af3-any-model](https://github.com/sokrypton/alphafold3/tree/af3-any-model) (now [sokrypton/colabfold-jax](https://github.com/sokrypton/colabfold-jax)); the sample-ranking terms and data tables taken from the Apache-2.0 AlphaFold 3 code | Apache-2.0 |
| the solvent-accessibility part of the sample ranking (`eval/ranking.py`, `eval/_dssp_dots.py`), ported from DSSP | BSD-2-Clause |
| the dihedral-error gradient of the chirality term (`modules/dense/chirality.py`), from [RoseTTAFold3](https://github.com/RosettaCommons/foundry) | BSD-3-Clause |

The `foldjet` package carries no CC BY-NC-SA AlphaFold 3 (v3.0.1) code and imports no AlphaFold 3; its sample ranking follows the Apache-2.0 AlphaFold 3 code. Outside the package, the benchmark kits that run the
released AlphaFold 3 as a baseline (`benchmarks/5i28_kits/`, `benchmarks/paper/F1_foldbench_af3/kit/`) install it in their own
environments. The one-time checkpoint conversion runs FoldJet's own converters ([CHECKPOINTS.md](CHECKPOINTS.md)), whose key maps
and parameter layout follow af3-any-model's converters (which FoldJet ran until 2026-12-08).

## Dependencies

[foldjet-engine](https://github.com/CSSB-SNU/foldjet-engine) (the kernels and modules; `MIT AND Apache-2.0 AND BSD-3-Clause`) and the
PyPI dependencies come with their own licences; `pip show <package>` prints each one.

## Model weights

The package contains no weights. Each model's weights stay under the terms of their release, and FoldJet handles them in one of
three ways ([WEIGHTS.md](WEIGHTS.md)):

**Hosted by FoldJet** (downloaded automatically on first use). FoldJet publishes converted copies of these releases at
[PSK1123/foldjet-weights](https://huggingface.co/PSK1123/foldjet-weights) because their licences allow redistribution. Each is a
conversion to another file format of the original release, not an official release; each folder carries the upstream licence text and
a notice naming the original authors, the source, its revision and SHA-256. Chai-1's ESM2 language model and ESM-C 6B are not hosted
and are downloaded from their publishers.

| model | licence of the weights | basis |
|---|---|---|
| `boltz2` | MIT | Boltz README and model card |
| `chai1` | Apache-2.0 | chai-lab README: "both code and model weights" |
| `intellifold2` | Apache-2.0 | IntelliFold README: "including code and model parameters"; NOTICE kept |
| `protenix1` | Apache-2.0 | Protenix README: "code and model parameters" (this does **not** cover Protenix-v2) |
| `rosettafold3` | BSD-3-Clause | Foundry `LICENSE.md`: "covers both the source code and model weights" |
| `esmfold2`, `esmfold2-fast` | MIT | model cards (`license: mit`) and the Biohub/esm README; Biohub also asks you to follow its [Acceptable Use Policy](https://biohub.org/acceptable-use-policy/) |

**OpenDDE-v2** (`opendde-v2`; downloaded from the publisher on first use, not hosted by FoldJet): the OpenDDE code and the v1 weights (`opendde`) are Apache-2.0, but the v2 weights
  (`opendde_v2.pt`, Hugging Face `aurekaresearch/OpenDDE` revision `e37b53cd`) are under the
  [OpenDDE-v2 Community License](https://github.com/aurekaresearch/OpenDDE/blob/main/LICENSE-OpenDDE-v2.md) of Aureka
  Biotechnologies (copy as of upstream `bc9ebfa`:
  [`provenance/opendde-v2/LICENSE-OpenDDE-v2.md`](../../src/foldjet/models/checkpoints/provenance/opendde-v2/LICENSE-OpenDDE-v2.md);
  Aureka may revise it, the version in its repository applies). In short, and the licence text governs:
  research, internal use, fine-tuning and drug discovery / development (including commercial) need no fee or registration;
  running the model as an **External Model Service** for any party outside your organisation (an API, website, hosted endpoint
  or agent, or commissioned / CRO model work, paid or free) needs a written agreement with Aureka or, except for a hosting
  provider, prior notice to Aureka under the licence's interim authorisation (Section 7); a hosting provider needs a signed
  agreement before offering it; the acceptable-use and biosecurity terms of Section 7 apply to every use; a voluntary
  publication of how a drug candidate was found must acknowledge OpenDDE-v2 where it contributed materially (Section 5).
  Redistributing the weights requires the licence and copyright notice to go with them; FoldJet does not redistribute
  them (yet): the first `foldjet fold opendde-v2` fetches them from Aureka's repository to your machine. A hosted copy would carry the licence text and a notice of the changes.

**Registered by you** (`foldjet weights register <model> <file>`). FoldJet does not download these, never accepts terms for you and
prints the official page and the terms to read before you fetch the file:

- **AF3**: Google DeepMind's
  [weights terms of use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) and
  [prohibited use policy](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md): non-commercial use
  by non-commercial organisations only, no sharing of the parameters. Predictions made with them follow the
  [output terms of use](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md) (for example, not for training
  similar structure predictors).
- **Protenix2**: the Protenix README states that the v2 weights are proprietary and confidential and may not be passed on without the
  rights holder's written consent; there is no public download. Register a copy only if you are permitted to use it.
- **OpenDDE** (v1): the model page's licence for the `opendde.pt` checkpoint; the v2 checkpoint is the separate model `opendde-v2` below.
- **OpenFold3, OpenFold3-preview2**: the terms on the official page and its parameter documentation.
- **Mol-1** (register yourself): `mol-1-base.pt`, from the URL in [Mol-1's README](https://github.com/molence/Mol-1). Mol-1's
  repository is Apache-2.0; neither it, its documentation nor its technical report states separate terms for the weights, so check
  with Molence Bio before relying on them for anything the repository licence does not plainly cover. Only the base model is released
  (Mol-1-constraint runs only on Molence's web platform).

## Data

The CCD database `foldjet ccd download` installs is built from the wwPDB Chemical Component Dictionary (`components.cif`);
the wwPDB data are free of all copyright restrictions ([wwPDB usage policy](https://www.wwpdb.org/about/usage-policies)).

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

Details and the pinned revision: [licenses/THIRD_PARTY_NOTICES.md](../../licenses/THIRD_PARTY_NOTICES.md#af3-any-model-apache-20).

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
