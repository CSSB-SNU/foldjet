# Reference outputs from the released implementations

Every structure under `tests/release_references/<target>/<family>/` was produced by that
family's **own released code and weights**, not by FoldJet. They are the
ground truth FoldJet is judged against: `foldjet validate` folds the same
inputs under the same conditions and reports, per family and target, whether
FoldJet is inside the release's own seed-to-seed variation.

## Layout

```
tests/release_references/
  inputs/<target>/            the same target in every release's input format
    foldjet.yaml  boltz.yaml  intellifold.yaml  protenix.json
    of3.json  rf3.json  chai.fasta  *.fasta
  <target>/<family>/seed<k>/
    sample<i>.cif.gz          the release's i-th diffusion sample for seed k
    manifest.json             source file names and each sample's mean pLDDT
```

## Targets

| target | contents | what it exercises |
|---|---|---|
| `5i28` | one protein chain (127 residues) | the trunk and sampler on a low-confidence, no-MSA fold |
| `3ptb` | trypsin + Ca2+ + benzamidine | ligand bond geometry, ion placement, atomised tokens |
| `1a1k` | two DNA strands + zinc finger + 3 Zn2+ | nucleic acids, identical ions, multi-chain relations |

## Conditions (identical for every family)

No MSA, no template, four trunk passes (Chai-1: its default three), 200
diffusion steps, five samples per seed, seeds 0, 1 and 2. Protenix, OpenDDE
and IntelliFold run at fp32, and `fold_ours.py` folds them at fp32 as well
(`FAMILIES` in `foldjet.runtime.eval.references`); the others fold at af3_default.
Three seeds matter: Protenix flips an MC-dropout coin per seed, so a single
seed cannot represent it.

## Families and the released code used

| family | released implementation |
|---|---|
| `boltz2` | `boltz predict --model boltz2` |
| `chai1` | `chai_lab.chai1.run_inference` (with `rdkit==2024.9.5`) |
| `protenix1` | `protenix pred -n protenix_base_default_v1.0.0` |
| `protenix2` | `protenix pred -n protenix-v2` |
| `openfold3` | OpenFold3 v0.5.0 (OpenBind) `run_openfold.py predict` |
| `openfold3-preview2` | OpenFold3 preview-2 `run_openfold.py predict` |
| `rosettafold3` | RosettaCommons foundry `rf3 fold` |
| `intellifold2` | IntelliFold `runner/intellifold_inference.py --model v2` |
| `opendde` | OpenDDE `runner/batch_inference.py pred -n opendde_v1` |
| `opendde-v2` | OpenDDE 2.0.0 (`aurekaresearch/OpenDDE` `bc9ebfa`) `runner/batch_inference.py pred -n opendde_v2` with `opendde_v2.pt`, fp32 (`5i28`, `3ptb`, `1a1k`, `5i28-msa`; needs Python >= 3.12, torch >= 2.12) |
| `mol1` | Mol-1 (`molence/Mol-1` `442a4df`) `mol.runner.batch_inference` (base model `mol-1-base.pt`; 5i28, 3ptb, 1a1k (seeds 0-5) and 5i28-msa; the release at its default bf16 on 1a1k was run once, outside this tree: mean pLDDT 64.6 against 79.1 at fp32) |
| `esmfold2` | `transformers.ESMFold2Model` + `esm.models.esmfold2` |

The exact commands are `tools/references/run_release.sh`. To regenerate
everything: `sbatch tools/references/generate.sbatch` (each task runs one
family x target x seed and normalises it with `tools/references/collect.py`).

The released environments are too large for the repository. The runner reads
`FJ_RELEASE_ROOT` (default `$FOLDJET_HOME/releases/` at the repo root, gitignored),
which holds `of3-deps`, `rf3-deps`, `if2-deps`, `chai-deps`, `chai-rdkit-deps`,
`chai-msa-deps`, `protenix-root`, `boltz-cache` and
`esmfold2-transformers-fork`, each an isolated `pip install --target` (or copy)
of that release's pinned dependencies, and `FOLDJET_RELEASE_ENVS` (the Boltz,
Protenix and Chai-lab environments).

## Release quirks recorded here

- IntelliFold writes the same pLDDT for every sample of a seed.
- OpenDDE's release cannot featurise any input with a ligand or ion (its
  template featuriser raises `map_to_standard` even with templates off), so it
  has `5i28` alone.
- ESMFold2 loads its ESM-C tower from `$FOLDJET_HOME/checkpoints/esmc-6b`:
  `ESMFold2Model.from_pretrained` otherwise pulls `biohub/ESMC-6B` from the
  Hugging Face cache, whose keys do not match, and leaves every ESM-C weight
  randomly initialised with only a warning. The release still folds, at pLDDT
  ~29 on 5I28 instead of ~92, and its rigid align's SVD fails on some seeds.
  Grep a release log for "newly initialized" before trusting it.
- ESMFold2 runs with the checkpoint's own LM dropout (0.25 per loop);
  `ESMFold2InputBuilder.fold` would impose 0.3, its paper-evaluation value.
- Chai-lab with RDKit >= 2025 fails to tokenise every ligand and folds the
  protein alone without an error; pin `rdkit==2024.9.5`.
- Protenix reads identical ions as separate entities unless they are one entry
  with a count (`"count": 3`), unlike every other release.
- Protenix v1 and v2 apply MC dropout to the pair recycle on ~40% of seeds.

## Validating FoldJet

```
tools/references/validate.sh fast
foldjet validate $FOLDJET_HOME/runs/validate-fast --report docs/validation/fast.md
```

The latest reports are in `docs/validation/`.
