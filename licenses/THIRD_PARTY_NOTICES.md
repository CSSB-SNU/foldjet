# Third-party notices

The package licence expression of `foldjet` is `MIT AND Apache-2.0`:

- **MIT** (root `LICENSE`, Copyright (c) 2026 Sanggeun Park): FoldJet's own code, unless a file's header says otherwise. A file's
  own licence header takes precedence over this default.
- **Apache-2.0**: the Protenix-, OpenDDE- and Transformers-derived files, and the data tables taken from the Apache-2.0 AlphaFold 3
  code below.

No AlphaFold 3 code is carried, vendored or imported by the package. Model weights are not part of this repository; each model's
weights follow the terms of its release ([docs/guides/LICENSES.md](../docs/guides/LICENSES.md)).

## AlphaFold 3: what FoldJet no longer carries

Earlier FoldJet versions carried code of AlphaFold 3 v3.0.1 (https://github.com/google-deepmind/alphafold3, revision
`231efc9bb9c13b45cc59e43f7107869084ee9624`, CC BY-NC-SA 4.0): a copied CPU featurisation package (`foldjet-af3-data`, formerly
`third_party/af3-data/`) and PyTorch translations of the model code. Both are gone:

- The input featurisation (`src/foldjet/data/featurise/`: input JSON, structure assembly, tokenisation, MSA, templates, reference
  conformers, bonds, frames, mmCIF reading and writing, CCD parsing) and the sample ranking (`src/foldjet/eval/ranking.py`) are
  written for FoldJet (MIT) and checked against AlphaFold 3's outputs (the features identical; the ranking terms within the
  agreement `benchmarks/foldbench/verify_ranking.py` reports); no AlphaFold 3 source was copied into them. The
  mmCIF writer keeps AlphaFold 3's `_software` record value (`DeepMind Structure Class`) because downstream readers key on it.
- The model code, through xfold (https://github.com/Shenggan/xfold, revision
  `22bdeedfa309ef4ff6f9199910d8403915de69d6`; repository licence Apache-2.0, its AF3-derived files carry DeepMind's CC BY-NC-SA
  header; pin and hashes: `src/foldjet/models/checkpoints/provenance/af3/`). No file under `src/foldjet/` derives from it any
  more: every one was rewritten for FoldJet (MIT, no DeepMind header), keeping the checkpoint parameter names and the numerics:
  `models/architectures/af3.py`, `models/checkpoints/legacy/{attention,haiku,pairformer,primitives,triangle_multiplication}.py`,
  `modules/dense/{atom_cross_attention,confidence,diffusion_head,diffusion_transformer,featurization,head,template,utils}.py`,
  `data/features/{dense,dense_batch,dense_protein}.py`, `utils/atom_layout.py`, the dense-layout part of
  `diffusion/augmentation.py`; `utils/dense_geometry.py` is gone. `data/constants/{atom_types,residue_names}.py` and the index
  tables of `data/features/dense_protein.py` are FoldJet's own, built from wwPDB CCD atom order and the AlphaFold 2 (Apache-2.0)
  residue and atom37 orders; `models/bucketing.py` builds the flat-atom gathers itself.
- The AF3 test oracles (`tests/references/forward_oracles.json`, frozen forward bodies) are gone; the tests compare against
  stored output values (`tests/references/forward_fixtures.pt`, tensors only).

The AlphaFold 3 *model parameters* have their own non-commercial terms, unaffected by any code licence.

## Protenix (Apache-2.0)

Upstream: https://github.com/bytedance/Protenix (pin: `src/foldjet/models/checkpoints/provenance/protenix/SOURCE.json`), Copyright
2024 ByteDance and/or its affiliates. Licence text: `src/foldjet/models/checkpoints/provenance/protenix/UPSTREAM-LICENSE`.
Files: `src/foldjet/diffusion/tensor_layout.py`, `src/foldjet/utils/seed.py` (headers), and Protenix conventions re-implemented in
`src/foldjet/train/`.

## OpenDDE (Apache-2.0)

Upstream: https://github.com/aurekaresearch/OpenDDE (pin: `src/foldjet/models/checkpoints/provenance/opendde/SOURCE.json`), Copyright
2026 Aureka AI Research and 2024 ByteDance. Licence text: `src/foldjet/models/checkpoints/provenance/opendde/UPSTREAM-LICENSE`.
Files: `src/foldjet/guidance/{config,engine,potentials}.py`, `src/foldjet/data/inputs/validation.py`, the OpenDDE part of
`src/foldjet/diffusion/augmentation.py` (headers).

## AlphaFold 3 data tables (Apache-2.0)

Copyright 2024 DeepMind Technologies Limited; Apache-2.0 AlphaFold 3 code, https://github.com/google-deepmind/alphafold3. Plain
data, no code:

`src/foldjet/data/constants/one_letter_codes.json`: the `CCD_NAME_TO_ONE_LETTER` table of
`alphafold3/constants/residue_names.py` (Apache-2.0 AlphaFold 3, google-deepmind/alphafold3 `1540398`), values unchanged, as
data; the checkpoints' MSA query rows follow it and it is not the CCD's own `one_letter_code`.

`src/foldjet/models/config/fourier.py`: the fixed Fourier-embedding constants of `alphafold3/model/network/noise_level_embeddings.py`
(Apache-2.0 AlphaFold 3, google-deepmind/alphafold3 `1540398`), values unchanged; they are needed to read the AF3 checkpoints.

## ESM-C modelling code (Apache-2.0)

`src/foldjet/modules/esmc/` is vendored from a Biohub fork of Hugging Face Transformers (headers: Apache-2.0, Copyright 2026 Biohub).

## ESMFold2 input preparation (MIT)

`src/foldjet/models/checkpoints/provenance/esmfold2/input/`: the pin and licence (`UPSTREAM-LICENSE`, MIT, Chan Zuckerberg Biohub)
of the Biohub ESM code FoldJet's ESMFold2 input preparation follows.

## Not copied

Boltz-2, Chai-1, OpenFold3, RoseTTAFold3 and IntelliFold2 are expressed as differences from the AF3 graph
(`src/foldjet/modules/dense/spec.py`), written for FoldJet; no source file of those releases is carried. The AF3 checkpoint converter
of https://github.com/sokrypton/alphafold3 (Apache-2.0) is imported at conversion time, not copied.

## Data

The CCD database built by `foldjet ccd download` comes from the wwPDB Chemical Component Dictionary (free of copyright restrictions,
https://www.wwpdb.org/about/usage-policies).
