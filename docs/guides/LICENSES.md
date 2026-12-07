# Licences and terms of use

**FoldJet's own code has no licence file yet.** Until one is added, no licence is granted for it; ask the authors
(CSSB, Seoul National University) before reusing or redistributing it. This page lists the third-party terms that already
apply, so that you can check them before you use FoldJet.

## Code shipped in this repository

| path | origin | terms |
|---|---|---|
| `third_party/af3-data/` | the CPU feature and structure-parsing subset of AlphaFold 3 v3.0.1 (`SOURCE.json`: repository and revision) | CC BY-NC-SA 4.0 (`third_party/af3-data/LICENSE`): **non-commercial**, share-alike |
| `tests/references/*.json` | frozen forward-method bodies of the earlier per-model ports (test oracles) | as their upstream code: AF3 CC BY-NC-SA 4.0, Protenix / OpenDDE Apache 2.0 (`tests/references/README.md`; the per-model `UPSTREAM-LICENSE` files it mentions are not in the repository) |

Every AF3-family input is featurised through `third_party/af3-data`, so every fold run uses that CC BY-NC-SA code, whatever
the predictor.

## Dependencies

[foldjet-engine](https://github.com/CSSB-SNU/foldjet-engine) (the kernels and modules) and the PyPI dependencies come with their own
licences; `pip show <package>` prints each one.

## Model weights

FoldJet downloads no weights unless you run `foldjet weights download`, and each model's weights stay under the terms of their
release. The release of every model (link and pinned revision) is in [WEIGHTS.md](WEIGHTS.md#where-each-model-is-installed);
read its terms before using it. In particular:

- **AF3**: the parameters are obtained from Google DeepMind on request and follow its
  [weights terms of use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) and
  [prohibited use policy](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md)
  (copies: `third_party/af3-data/`). Predictions made with them follow the
  [output terms of use](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md). FoldJet accepts no
  terms on your behalf.
- **Protenix2**: not a public download; you import weights you are entitled to use.
- **ESMFold2 / ESMFold2-Fast / ESM-C 6B, Chai-1, Boltz-2, OpenDDE, OpenFold3, RF3, IntelliFold2, Protenix1**: the terms on the
  release pages linked from WEIGHTS.md (Hugging Face model cards, GitHub repositories). Some are gated and need you to accept
  conditions on Hugging Face first.

## Data

The CCD database built by `foldjet ccd download` comes from the wwPDB Chemical Component Dictionary (as redistributed with OpenDDE);
the wwPDB data are free of all copyright restrictions ([wwPDB usage policy](https://www.wwpdb.org/about/usage-policies)).
