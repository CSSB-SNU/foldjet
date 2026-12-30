# Third-party notices

The package licence expression of `foldjet` is `MIT AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause`:

- **MIT** (root `LICENSE`, Copyright (c) 2026 Sanggeun Park): FoldJet's own code, unless a file's header says otherwise. A file's
  own licence header takes precedence over this default.
- **Apache-2.0**: the Protenix-, OpenDDE- and Transformers-derived files, the ranking code and data tables taken from the Apache-2.0 AlphaFold 3
  code, and the parts built on af3-any-model (the dense family spec and the checkpoint converters), all below.
- **BSD-2-Clause**: the DSSP surface calculation in the sample ranking (below).
- **BSD-3-Clause**: the dihedral-error gradient taken from RoseTTAFold3 (`src/foldjet/models/modules/dense/chirality.py`, below).

No CC BY-NC-SA AlphaFold 3 (v3.0.1) code is carried or vendored, and the package imports no AlphaFold 3; what it takes from the Apache-2.0 AlphaFold 3 code is listed below. Model weights are not part of this repository; each model's
weights follow the terms of its release ([docs/guides/LICENSES.md](../docs/guides/LICENSES.md)).

## AlphaFold 3: what FoldJet no longer carries

Earlier FoldJet versions carried code of AlphaFold 3 v3.0.1 (https://github.com/google-deepmind/alphafold3, revision
`231efc9bb9c13b45cc59e43f7107869084ee9624`, CC BY-NC-SA 4.0): a copied CPU featurisation package (`foldjet-af3-data`, formerly
`third_party/af3-data/`) and PyTorch translations of the model code. Both are gone:

- The input featurisation (`src/foldjet/data/featurise/`: input JSON, structure assembly, tokenisation, MSA, templates, reference
  conformers, bonds, frames, mmCIF reading and writing, CCD parsing) re-implements AlphaFold 3's data pipeline (its design, data
  structures and names) as FoldJet code (MIT), checked bit for bit against AlphaFold 3's features; no AlphaFold 3 v3.0.1 file is
  carried. The sample ranking (`src/foldjet/runtime/eval/ranking.py`) follows the Apache-2.0 AlphaFold 3 code (below) and is checked
  against AlphaFold 3's ranking on FoldBench (`benchmarks/foldbench/verify_ranking.py`).
- The model code, through xfold (https://github.com/Shenggan/xfold, revision
  `22bdeedfa309ef4ff6f9199910d8403915de69d6`; repository licence Apache-2.0, its AF3-derived files carry DeepMind's CC BY-NC-SA
  header; pin and hashes: `src/foldjet/models/checkpoints/provenance/af3/`). No file under `src/foldjet/` derives from it any
  more: every one was rewritten for FoldJet (MIT, no DeepMind header), keeping the checkpoint parameter names and the numerics:
  `models/architectures/af3.py`,
  `models/checkpoints/legacy/{attention,haiku,pairformer,primitives,transformer,triangle_multiplication}.py`,
  `modules/dense/{atom_cross_attention,confidence,diffusion_head,diffusion_transformer,featurization,head,template,utils}.py`,
  `data/features/{dense,dense_batch,dense_protein}.py`, `utils/atom_layout.py`, the dense-layout part of
  `diffusion/augmentation.py`; `utils/dense_geometry.py` is gone. `data/constants/{atom_types,residue_names}.py` and the index
  tables of `data/features/dense_protein.py` are FoldJet's own, built from wwPDB CCD atom order and the AlphaFold 2 (Apache-2.0)
  residue and atom37 orders; `models/bucketing.py` builds the flat-atom gathers itself.
- The AF3 test oracles (`tests/references/forward_oracles.json`, frozen forward bodies) are gone; the tests compare against
  stored output values (`tests/references/forward_fixtures.pt`, tensors only).

AlphaFold 3 v3.0.1 itself stays under CC BY-NC-SA 4.0. DeepMind re-licensed the AlphaFold 3 code to Apache-2.0 in commit
`7b197fe` (2026-06-09, first tag v3.0.3; the weights' terms are unchanged), so the same code is now available under Apache-2.0 from
v3.0.3 on. This does not change what earlier FoldJet versions carried, which came from v3.0.1.

The AlphaFold 3 *model parameters* have their own non-commercial terms, unaffected by any code licence.

## af3-any-model (Apache-2.0)

Upstream: sokrypton/alphafold3, branch `af3-any-model` (https://github.com/sokrypton/alphafold3/tree/af3-any-model), now
continued as sokrypton/colabfold-jax (https://github.com/sokrypton/colabfold-jax); Sergey Ovchinnikov and contributors. Revision
used: `301430b3cbf9122912663c67eb19628fd6feec3e`. Pin, file hashes and licence text:
`src/foldjet/models/checkpoints/provenance/af3-any-model/` (`SOURCE.json`, `UPSTREAM-LICENSE`).

af3-any-model runs many released AlphaFold3-family models on one AlphaFold 3 graph, switched per model by named convention flags,
with converters that bring each release's weights into the AlphaFold 3 parameter layout. FoldJet's multi-model port is built on
that work. What FoldJet takes from it:

- **The design and its names.** One AF3 graph plus a per-model table of conventions (`DenseSpec`,
  `src/foldjet/models/modules/dense/spec.py`) is af3-any-model's structure, and the convention names follow its flags in
  `src/alphafold3/model/model_config.py` (for example `padded_single_cond`, `triangle_mul_divide_by_length`,
  `key_masked_atom_attention`, `template_visibility_by_coverage`, `per_block_pair_layer_norm`, `transposed_column_pair_bias`,
  `ssm_recycle`, `chain_bucket_on_same_chain`).
- **The reference oracle of the port.** While the families were ported (September 2026), their modules were checked against
  af3-any-model's outputs on the same weights and inputs (the module-comparison porting aid added with the RoseTTAFold3 port).
- **Checkpoint conversion.** Until 2026-12-08 FoldJet converted the releases by running af3-any-model's converters
  (`converters/`) at the revision above. FoldJet's own converters (`src/foldjet/models/checkpoints/converters/`) replaced them on
  that date; their key maps follow its converters and they reproduce its parameter layout and record names: at the switch, every
  model's blob was byte-identical to the one af3-any-model's converter had written (`checkpoints.lock`; Chai-1's blob has since
  gained the declared-bond projection and lost the distogram head).
- **Chai-1.** chai-lab publishes only TorchScript archives; how its modules map onto the AF3 graph (the merged bidirectional
  triangle multiplication, the folded triangle-attention output scalers, the grouped outer product mean, the token stream) was
  reconstructed in af3-any-model's `converters/chai1.py`, and FoldJet's Chai-1 graph and converter follow that reconstruction.
  Until 2026-12-08 FoldJet's Chai-1 also loaded the post-hoc distogram head of sokrypton/chai-lab (branch `dgram`, revision
  `849f990db241f4ea400be287ae12e5217bb70d26`); it is no longer used.

No af3-any-model file is vendored and nothing of it is fetched or imported at install, conversion or inference. The files above
that build on it are distributed under Apache-2.0 together with this notice: `src/foldjet/models/modules/dense/spec.py` and
`src/foldjet/models/checkpoints/converters/*.py`.

## Protenix (Apache-2.0)

Upstream: https://github.com/bytedance/Protenix (pin: `src/foldjet/models/checkpoints/provenance/protenix/SOURCE.json`), Copyright
2024 ByteDance and/or its affiliates. Licence text: `src/foldjet/models/checkpoints/provenance/protenix/UPSTREAM-LICENSE`.
Files: `src/foldjet/models/diffusion/tensor_layout.py`, `src/foldjet/runtime/utils/seed.py` (also OpenDDE, below),
`src/foldjet/models/diffusion/guidance/elements.py` (headers). `src/foldjet/train/` follows Protenix's training recipe (its learning-rate schedule,
the confidence head's stop-gradient) in FoldJet's own code (MIT); no Protenix training file is carried. The van der Waals radii of
`guidance/elements.py` are values from RDKit's atomic-data table (https://github.com/rdkit/rdkit, `Code/GraphMol/atomic_data.cpp`,
BSD-3-Clause, Copyright (c) 2006-2015 Greg Landrum and other RDKit contributors), as Protenix carries them.

## OpenDDE (Apache-2.0)

Upstream: https://github.com/aurekaresearch/OpenDDE (pin: `src/foldjet/models/checkpoints/provenance/opendde/SOURCE.json`), Copyright
2026 Aureka AI Research and 2024 ByteDance. Licence text: `src/foldjet/models/checkpoints/provenance/opendde/UPSTREAM-LICENSE`.
Files: `src/foldjet/models/diffusion/guidance/{config,engine,potentials}.py`, `src/foldjet/data/inputs/validation.py`, `src/foldjet/runtime/utils/seed.py`, the OpenDDE part of
`src/foldjet/models/diffusion/augmentation.py` (headers), and the `_OPENDDE` reference-conformer table in
`src/foldjet/data/constants/residue_geometry.py` (coordinates extracted from OpenDDE 1.1.1's precomputed RDKit conformers).

OpenDDE-v2 (`opendde-v2`): the parameter layout of OpenDDE 2.0.0's `opendde_v2` model and its distance-constraint embedder,
read from the Apache-2.0 code at revision `bc9ebfa96f775b882e401cec708200b11ecb9588` (v2.0.0 plus licence-text edits; pin:
`src/foldjet/models/checkpoints/provenance/opendde-v2/SOURCE.json`, licence text:
`src/foldjet/models/checkpoints/provenance/opendde-v2/UPSTREAM-LICENSE`), Copyright 2026 Aureka AI Research and 2024 ByteDance.
Files: the `opendde_v2` path of `src/foldjet/models/checkpoints/converters/opendde.py` and the `OPENDDE_V2` row of
`src/foldjet/models/modules/dense/spec.py`; the distance-constraint embedder in `src/foldjet/models/architectures/af3.py` (FoldJet's own
code) reproduces OpenDDE's `ConstraintEmbedder` (one no-bias projection into z_init). The input front end `src/foldjet/data/features/distance_constraint.py` (YAML block to the five embedder channels) is FoldJet's own code written from the channel definition, not from OpenDDE's featuriser. No file of the OpenDDE package is copied.
The **v2 weights are not Apache-2.0**: they are under the OpenDDE-v2 Community License of Aureka
Biotechnologies, Inc. (copy: `src/foldjet/models/checkpoints/provenance/opendde-v2/LICENSE-OpenDDE-v2.md`), which among other
terms requires prior notice to or a written agreement with Aureka before the model is run as an External Model Service for
third parties. FoldJet carries no v2 weights; users download them from `aurekaresearch/OpenDDE` (revision
`e37b53cd1a703bb96a51daa48981126721768369`, `checkpoints/v2/opendde_v2.pt`) under that licence.

## Mol-1 (Apache-2.0)

Upstream: https://github.com/molence/Mol-1 (pin: `src/foldjet/models/checkpoints/provenance/mol1/SOURCE.json`, revision
`442a4df50f0b299c52dc89d0fd30491cae39f0a8`), Copyright 2026 Molence Bio; its files derive from Protenix (revision
`bd54a05d047b8925a241056f36d619700604068a`, Copyright 2024 ByteDance and/or its affiliates) and carry both notices. Licence text:
`src/foldjet/models/checkpoints/provenance/mol1/UPSTREAM-LICENSE`; Mol-1's own third-party notices (Protenix; OneFlow, FastFold and
OpenFold for its LayerNorm kernels; Anthropic's `opt_core` for its optional FlashPairformer backend; cuEquivariance):
`src/foldjet/models/checkpoints/provenance/mol1/UPSTREAM-NOTICES.md`, unchanged.

No Mol-1 file is vendored and nothing of it is imported at install, conversion or inference. FoldJet re-implements, on
foldjet-engine modules, the parts of Mol-1 that differ from Protenix v2: the PairMixer block (Mol-1's `PairMixerBlock`, a pairformer
block without triangle attention) and the trunk's width adapters (`PairformerWidthAdapter`), as the `pairmixer_layers`,
`trunk_pair_channel` and `trunk_pair_heads` fields and the `MOL1` row of `src/foldjet/models/modules/dense/spec.py` and the trunk of
`src/foldjet/models/architectures/af3.py`; `src/foldjet/models/checkpoints/converters/mol1.py` maps its release's parameter names.
FoldJet uses none of Mol-1's LayerNorm kernels, its FlashPairformer adapter or `opt_core`.

Weights: `mol-1-base.pt` (sha256 `d5b83a86884a...`, from the URL Mol-1's README names). Neither the repository, its documentation nor
its technical report states terms for the weights separate from the repository's Apache-2.0 licence; FoldJet does not redistribute
them. The constraint-conditioned Mol-1-constraint is served only by Molence's web platform; its weights are not released.

## AlphaFold 3 code and data tables (Apache-2.0)

Copyright 2024 DeepMind Technologies Limited; Apache-2.0 AlphaFold 3 code, https://github.com/google-deepmind/alphafold3.

`src/foldjet/runtime/eval/ranking.py`: the ranking score and its terms (`MAX_ACCESSIBLE_SURFACE_AREA`, `windowed_solvent_accessible_area`,
`fraction_disordered`, `has_clash`, `get_ranking_score` and the weights) follow `alphafold3/model/confidences.py` (Apache-2.0
AlphaFold 3); the file's header names the parts. Its DSSP surface calculation is BSD-2-Clause (below), the rest MIT.

Plain data, no code:

`src/foldjet/data/constants/one_letter_codes.json`: the `CCD_NAME_TO_ONE_LETTER` table of
`alphafold3/constants/residue_names.py` (Apache-2.0 AlphaFold 3, google-deepmind/alphafold3 `1540398`), values unchanged, as
data; the checkpoints' MSA query rows follow it and it is not the CCD's own `one_letter_code`.

`src/foldjet/models/config/fourier.py`: the fixed Fourier-embedding constants of `alphafold3/model/network/noise_level_embeddings.py`
(Apache-2.0 AlphaFold 3, google-deepmind/alphafold3 `1540398`), values unchanged; they are needed to read the AF3 checkpoints.

## DSSP (BSD-2-Clause)

`src/foldjet/runtime/eval/ranking.py` (the solvent-accessibility part: `residue_accessibility`) ports the surface calculation of DSSP
4.4.7 (https://github.com/PDB-REDO/dssp, commit `57560472`), and `src/foldjet/runtime/eval/_dssp_dots.py` holds the 401 surface dots
of the compiled DSSP, so that the ranking reproduces AlphaFold 3's, which reads DSSP's accessibility. Licence of DSSP:

```text
BSD-2-Clause License

Copyright (c) 2020 NKI/AVL, Netherlands Cancer Institute
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## ESM-C modelling code (Apache-2.0)

`src/foldjet/models/modules/esmc/` is vendored from the Biohub fork of Hugging Face Transformers (https://github.com/Biohub/transformers,
revision `b435f1f92dd5b4a653be57157d4f4f5ddba4f145`, `src/transformers/models/esmc/`; headers: Apache-2.0, Copyright 2026 Biohub),
modified to run without Transformers (plain config and `nn.Module` classes; task heads, sparse autoencoders and the FlashAttention varlen
path removed; the encoder arithmetic unchanged). Transformers is not a dependency. Hugging Face Transformers itself is Apache-2.0 (Copyright The HuggingFace
Team).

## ESMFold2 input preparation (MIT)

`src/foldjet/models/checkpoints/provenance/esmfold2/input/`: the pin and licence (`UPSTREAM-LICENSE`, MIT, Chan Zuckerberg Biohub)
of the Biohub ESM code FoldJet's ESMFold2 input preparation follows. The `_LANGUAGE_MODEL_FOLDER` reference-conformer table in
`src/foldjet/data/constants/residue_geometry.py` holds coordinates extracted from the conformers of the ESMFold2 release.

## RoseTTAFold3 (BSD-3-Clause)

Upstream: https://github.com/RosettaCommons/foundry, revision `d078b24d6d0e6f8607e9a0311128f4a897f83953`, Copyright (c) 2025,
Institute for Protein Design, University of Washington. Pin, file hash and licence text:
`src/foldjet/models/checkpoints/provenance/rosettafold3/` (`SOURCE.json`, `UPSTREAM-LICENSE`). `dihedral_error_gradient` in
`src/foldjet/models/modules/dense/chirality.py` (header) follows `calc_ddihedralmse_dxyz` of `models/rf3/src/rf3/loss/loss.py`.

## Design models (`src/foldjet/models/design/`)

None of the design models' weights is carried, downloaded or copied by FoldJet: each is the user's own file, given by path, under
the terms of its release (the notice of each is printed on every run that loads it, and the models with restrictive terms need
`--accept-terms`: `src/foldjet/models/design/terms.py`; [docs/guides/LICENSES.md](../docs/guides/LICENSES.md)). What of each upstream's *code*
is in the repository (the code licences are the ones each upstream repository states; the per-model sections of `docs/guides/DESIGN.md` name the repository and revision each model was checked against):

| model | upstream (code licence) | what is in the repository |
|---|---|---|
| AlphaFold-Multimer network of BindCraft / BindCraft2 | OpenFold (Apache-2.0, commit `e938c184a291bf053af3b14c1e3e8bb29aee57e2`), itself derived from DeepMind's AlphaFold 2 (Apache-2.0) | **vendored**, inference subset, with its upstream headers and a list of the edits: `src/foldjet/models/design/af2/_openfold/` (`NOTICE.md`). The AlphaFold-Multimer parameters are the user's own copy (CC BY-NC-SA 4.0; notice printed at load) |
| BindCraft | BindCraft (MIT), ColabDesign (Apache-2.0) | a port of the protocol (losses, stages, validation) in `design/hallucination/`; no upstream file |
| BindCraft2 | Pacesa et al., University of Zurich: "BindCraft2 Source-Available License (Hosting-Restricted)", Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (not MIT, not OSI-approved); AF2 / ColabDesign parts Apache-2.0, ProteinMPNN MIT | a port of the protocol in `design/hallucination/`; no upstream file is carried. The licence permits use, modification, derivative works and redistribution (also commercial); it forbids offering the software, or a service whose material functionality derives from it, to third parties as a hosted / SaaS / API / hosted-platform tool without a separate licence from the Pacesa Lab, and forbids using the name "BindCraft2" for a hosted service or a derivative in a way that implies equivalence or official association (accurate "based on / compatible with BindCraft2" statements are allowed). Any copied portion needs the copyright notice and a notice of modifications |
| BoltzDesign1 | yehlincho/BoltzDesign1 (MIT) | a port of the protocol in `design/hallucination/boltzdesign.py` |
| ef2inv | the ESM cookbook `binder_design.py` (Biohub/esm, MIT) | a port in `design/hallucination/ef2inv.py` |
| Mosaic | escalante-bio/mosaic (MIT) | a port of `simplex_APGM` and of the distogram loss terms (`design/hallucination/optimiser.py`, `losses.py`, row `MOSAIC` of `spec.py`); the Boltz-2 weights are the user's own (boltz-community/boltz-2, MIT) and are not in the repository |
| BoltzGen | HannesStark/boltzgen (MIT) | engine connector over the user's installed `boltzgen`; the training path is FoldJet's own (`design/boltzgen/`) |
| PXDesign | bytedance/PXDesign (Apache-2.0) | engine connector over the user's installed release and FoldJet's own data / training code (`design/pxdesign/`) |
| RFD4-Proteina | NVIDIA `rfd4-proteina` release (code and weights under the licences of that release) | engine connector and FoldJet's own training / data code (`design/rfd4/`) |
| ProteinMPNN, LigandMPNN | dauparas/ProteinMPNN, dauparas/LigandMPNN (MIT) | a port of the models, scoring and sampling (`design/mpnn/`), and FoldJet's own training code |
| ESM-IF1 | facebookresearch/esm (MIT; weights MIT) | a port of the model and its decoding (`design/esmif1/`, module in foldjet-engine) |
| Caliby | ProteinDesignLab/caliby (Apache-2.0; weights on Hugging Face `ProteinDesignLab/caliby-weights`, licence not checked here); Potts layers and the low-complexity penalty after Chroma, Generate Biomedicines (Apache-2.0) | a port of the model, the DLMC sampler and the penalty gradient (`design/caliby/`); the encoder layers are foldjet-engine MPNN modules |
| ESM3 open small | evolutionaryscale/esm, now Biohub/esm (code MIT, "Copyright 2026 Chan Zuckerberg Biohub, Inc." per its `LICENSE.md`, v3.5.1; the weights' model card also says MIT, the earlier Cambrian Non-Commercial history is in `docs/guides/LICENSES.md`) | a port of the model and its generation loop (`design/esm3/`) |
| AlphaProtein Novo | google-deepmind/alphaprotein-novo (code Apache-2.0; the generator parameters are under their own terms of use) | **no upstream code or weights are redistributed**: the denoiser and sampler are FoldJet's own implementations (module in foldjet-engine, `design/apnovo/`), checked against the user's own checkout of upstream by the scripts in `tools/design_measure/apnovo_reference/`, which are drivers, not copies |

## Model families expressed as differences

Boltz-2, Chai-1, OpenFold3, RoseTTAFold3 and IntelliFold2 are expressed as differences from the AF3 graph
(`src/foldjet/models/modules/dense/spec.py`, following af3-any-model above); apart from the RoseTTAFold3 gradient above, no source file
of those releases is carried.

## MiniWorld (MIT, same author)

Some data-loading, input and training files come from MiniWorld, the author's earlier structure-prediction code (MIT, Copyright
(c) Sanggeun Park); file list, revisions and hashes: `src/foldjet/data/MINIWORLD-SOURCE.json`.

## Data

The CCD database `foldjet ccd download` installs is built from the wwPDB Chemical Component Dictionary (free of copyright
restrictions, https://www.wwpdb.org/about/usage-policies). The local build downloads `components.cif` from the copy that OpenDDE
redistributes.

## Benchmarks and evaluation (repository only, not in the package)

The FoldBench benchmark (`benchmarks/foldbench/`, `benchmarks/paper/`) uses FoldBench (https://github.com/BEAM-Labs/FoldBench,
MIT; its target lists and size tables, its evaluator run unchanged, and `benchmarks/paper/F2_foldbench_accuracy/score_tasks.py`,
which re-implements its `task_score_summary.py` aggregation). The evaluator runs OpenStructure (https://openstructure.org,
LGPL-3.0) and DockQ (https://github.com/bjornwallner/DockQ, MIT) as released, in their own container.
