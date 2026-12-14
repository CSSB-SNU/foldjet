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

FoldJet downloads no weights unless you run `foldjet weights download`, and each model's weights stay under the terms of their
release. The release of every model (link and pinned revision) is in [WEIGHTS.md](WEIGHTS.md#where-each-model-is-installed);
read its terms before using it. In particular:

- **AF3**: a public download from Google DeepMind, under its
  [weights terms of use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) and
  [prohibited use policy](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md): non-commercial use
  by non-commercial organisations only, no sharing of the parameters. Predictions made with them follow the
  [output terms of use](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md) (for example, not for training
  similar structure predictors). `foldjet weights download af3` prints this notice; FoldJet accepts no terms on your behalf.
- **Protenix2**: not a public download; you import weights you are entitled to use.
- **OpenDDE-v2** (`opendde-v2`): the OpenDDE code and the v1 weights (`opendde`) are Apache-2.0, but the v2 weights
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
  them: `foldjet weights download opendde-v2` fetches them from Aureka's repository to your machine and prints these terms.
- **Mol-1**: `mol-1-base.pt`, a public download from the URL in [Mol-1's README](https://github.com/molence/Mol-1). Mol-1's
  repository is Apache-2.0; neither it, its documentation nor its technical report states separate terms for the weights, so check
  with Molence Bio before relying on them for anything the repository licence does not plainly cover. Only the base model is released
  (Mol-1-constraint runs only on Molence's web platform).
- **ESMFold2 / ESMFold2-Fast / ESM-C 6B, Chai-1, Boltz-2, OpenDDE (v1), OpenFold3, RF3, IntelliFold2, Protenix1**: the terms on the
  release pages linked from WEIGHTS.md (Hugging Face model cards, GitHub repositories). Some are gated and need you to accept
  conditions on Hugging Face first.

## Data

The CCD database built by `foldjet ccd download` comes from the wwPDB Chemical Component Dictionary (as redistributed with OpenDDE);
the wwPDB data are free of all copyright restrictions ([wwPDB usage policy](https://www.wwpdb.org/about/usage-policies)).
