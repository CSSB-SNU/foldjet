# Licences and terms of use

Short version: **FoldJet can be used for non-commercial work only.** Its own code is MIT, but every fold runs through code derived
from AlphaFold 3 v3.0.1, which is CC BY-NC-SA 4.0 (non-commercial, share-alike), and each model's weights carry their own terms.

## The code in this repository

The package licence expression is `MIT AND Apache-2.0 AND CC-BY-NC-SA-4.0`. Which file is under which licence, with the upstream
pins: [licenses/THIRD_PARTY_NOTICES.md](../../licenses/THIRD_PARTY_NOTICES.md). In short:

| part | licence |
|---|---|
| FoldJet's own code (root [`LICENSE`](../../LICENSE)) | MIT |
| the dense AF3 graph and AF3 input featurisation, derived from AlphaFold 3 v3.0.1 (24 files under `src/foldjet/`, `third_party/af3-data/`, the AF3 parts of `tests/references/`) | CC BY-NC-SA 4.0: **non-commercial**, share-alike |
| files derived from Protenix, OpenDDE and a Biohub fork of Transformers (ESM-C) | Apache-2.0 |

Every predictor runs through the AF3-derived files, so the non-commercial terms apply to every use of FoldJet. (Upstream moved the
AlphaFold 3 *code* to Apache-2.0 from v3.0.3; FoldJet's files derive from v3.0.1 and keep its licence.)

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
- **ESMFold2 / ESMFold2-Fast / ESM-C 6B, Chai-1, Boltz-2, OpenDDE, OpenFold3, RF3, IntelliFold2, Protenix1**: the terms on the
  release pages linked from WEIGHTS.md (Hugging Face model cards, GitHub repositories). Some are gated and need you to accept
  conditions on Hugging Face first.

## Data

The CCD database built by `foldjet ccd download` comes from the wwPDB Chemical Component Dictionary (as redistributed with OpenDDE);
the wwPDB data are free of all copyright restrictions ([wwPDB usage policy](https://www.wwpdb.org/about/usage-policies)).
