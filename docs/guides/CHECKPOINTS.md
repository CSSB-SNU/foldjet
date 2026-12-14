# Checkpoints: from a release file to a locked blob

For the download CLI, model-by-model setup and offline import, see
[Weight downloads](WEIGHTS.md): `foldjet weights download boltz2 opendde`.

FoldJet runs every family from one converted blob per model
(`<model>.bin.zst`, AF3's record format). That blob is the released layout; at load time FoldJet reads the **miniworld checkpoint format**
(`<model>.miniworld.pt`, [CHECKPOINT-FORMAT.md](CHECKPOINT-FORMAT.md)) converted once from it with `foldjet weights convert <model>`. The blobs are not in git (~17 GB) and
must not be redistributed casually: several releases (AF3 in particular) restrict
sharing their weights. This page is the path from each release's own file to the
exact blob `checkpoints.lock` pins.

## Current qualified conversion releases (2026-10-28)

`foldjet weights download` now supports IntelliFold2, Chai1 and Protenix1
through the reproducible `cpu-v1` profile, without JAX or Haiku. The original
`checkpoints.lock` is preserved; additional validated hashes are recorded in
`conversions.lock`. All three passed the existing release-reference criteria
on 5I28, 3PTB and 1A1K (three seeds, five samples each). The per-model conversion
results below are the historical 2026-09-26 results, not current blockers.
Protenix2 remains an authorized local-weight exception. AF3 is now available
directly from Google; the current official blob has its own separately pinned
hash and is installed without conversion.

## Layout and lookup

Blobs live under `$FOLDJET_HOME/checkpoints/<dir>/` (see `DEFAULT_FILES` in
`src/foldjet/models/checkpoints/__init__.py`), or under
`$FOLDJET_CHECKPOINT_DIR/<dir>/` to keep them on shared or larger storage.
`foldjet checkpoints verify` checks every blob against the lock; loading
refuses a blob whose size is not the locked one.

## Converting

Every model converts in FoldJet: `src/foldjet/models/checkpoints/converters/` holds one module per release family (`boltz2`,
`chai1`, `esmfold2` for `esmfold2` / `esmfold2_fast`, `intellifold2`, `mol1`, `opendde` for `opendde` / `opendde_v2`, `openfold3` for `openfold3` / `openbind0`,
`protenix` for `protenix1` / `protenix2`, `rosettafold3`), listed in its `REGISTRY`. `foldjet weights download` runs it on the
CPU; nothing is fetched besides the release files, and no other repository is needed. The converters' key maps and the parameter
layout they write follow the converters of [af3-any-model](https://github.com/sokrypton/alphafold3/tree/af3-any-model) (now
[sokrypton/colabfold-jax](https://github.com/sokrypton/colabfold-jax), Apache-2.0), which FoldJet ran until 2026-12-08
([THIRD_PARTY_NOTICES](../../licenses/THIRD_PARTY_NOTICES.md#af3-any-model-apache-20)). To convert by hand, and to check a
conversion against the locked blob (records compared one at a time, then the file hash against the lock files):

```bash
source tools/activate_env.sh
python tools/convert_dense_checkpoint.py --model <model> --checkpoint <release file> \
  --out $FOLDJET_HOME/checkpoints/<dir>
python tools/checkpoints/compare_conversion.py <model> --out <scratch dir> [--checkpoint <release file>]
foldjet checkpoints verify
```

Adding a model: write `converters/<family>.py` with `MODELS` and `convert(model, checkpoint, output) -> Path` (built from
`blocks`, `tensors`, `alphabets`, `release`, written by `records.write_blob`), add one `REGISTRY` line, and run
`compare_conversion.py` until its records equal the locked blob.

## Per model

"Reproduces" is the result of converting the listed release file with FoldJet's converter on 2026-12-08
(`tools/checkpoints/compare_conversion.py`) and comparing the produced file with the lock files.

| `--model` | release file (sha256, first 12) | output under `$FOLDJET_HOME/checkpoints/` | reproduces |
|---|---|---|---|
| `esmfold2` | `biohub/ESMFold2` `model.safetensors` (HF), **revision `8fc3ff4710`** (sha256 `138fd435...`, 939,505,228 bytes) | `esmfold2/esmfold2.bin.zst` + `.lm.npz` | byte-identical to `checkpoints.lock` (blob and `.lm.npz`) |
| `esmfold2_fast` | `biohub/ESMFold2-Fast` `model.safetensors` (`60ca19f28981`) | `esmfold2-fast/esmfold2_fast.bin.zst` + `.lm.npz` | byte-identical to `checkpoints.lock` (blob and `.lm.npz`) |
| `opendde` | `opendde.pt` from the OpenDDE release bucket (`7b826620390a`) | `opendde/opendde.bin.zst` | byte-identical to `checkpoints.lock` |
| `opendde_v2` | `checkpoints/v2/opendde_v2.pt`, HF `aurekaresearch/OpenDDE` revision `e37b53cd` (`7befb64c6007`, bf16, OpenDDE-v2 Community License) | `opendde-v2/opendde_v2.bin.zst` (+ `opendde_v2.miniworld.pt`) | converted 2026-12-14 and locked in `checkpoints.lock`; every one of the release's 4,483 tensors read (the two confidence distance-bin buffers checked against FoldJet's bins, tolerance 1e-4 A), 484 records, strict miniworld conversion (4,401 keys) |
| `rosettafold3` | `rf3_foundry_01_24_latest_remapped.ckpt` (`364ef592fd80`) | `rosettafold3/rosettafold3.bin.zst` | byte-identical to `checkpoints.lock` |
| `openfold3` | `of3-p2-155k.pt`, https://openfold.s3.amazonaws.com/staging/of3-p2-155k.pt (`3ae79a701f55`) | `openfold3/openfold3.bin.zst` | byte-identical to `checkpoints.lock` |
| `openbind0` | `of3-ob-2025-06-30-174k.pt` (`bd43301c011d`) | `openfold3/openbind0.bin.zst` | byte-identical to `checkpoints.lock` |
| `boltz2` | `boltz2_conf.ckpt`, `boltz-community/boltz-2` (HF) | `boltz2/boltz2.bin.zst` | byte-identical to `checkpoints.lock` |
| `intellifold2` | `intellifold_v2.pt` (`8ee1c03344a9`) | `intellifold2/intellifold2.bin.zst` | byte-identical to `conversions.lock` |
| `chai1` | chai-lab `models_v2/` (`trunk.pt`, `token_embedder.pt`, `diffusion_module.pt`, `confidence_head.pt`, `feature_embedding.pt`, `bond_loss_input_proj.pt`), official chaiassets.com files only (the release has no distogram head, so FoldJet's Chai-1 has none) | `chai1/chai1.bin.zst` | byte-identical to `checkpoints.lock` and `conversions.lock` (the 2026-12-08 line `6992c99c...`; a `chai1.miniworld.pt` written before it carries a third-party distogram head and is refused at load: `python -m foldjet.models.checkpoints.miniworld chai1-upgrade <file> <release dir>`) |
| `protenix2` | `protenix-v2.pt` (`8f931f9774a3`) | `protenix/protenix2.bin.zst` | byte-identical to `conversions.lock` |
| `protenix1` | `protenix_base_default_v1.0.0.pt` (`2b7d5a8b3049`) | `protenix/protenix1.bin.zst` | byte-identical to `conversions.lock` |
| `mol1` | `mol-1-base.pt`, https://mol-1-release.oss-cn-shanghai.aliyuncs.com/checkpoint/mol-1-base.pt (`d5b83a86884a`) | `mol1/mol1.bin.zst` | the entry `checkpoints.lock` records (2026-12-14, two conversions byte-identical); the trunk splits into a PairMixer and a pairformer stack plus two adapters; `confidence_head.{lower,upper}_bins` (the head's 3.25-50.75 A distance edges, a float `arange` within 2e-5 A of FoldJet's own) are not read |
| AF3 | DeepMind's `af3.bin.zst`, on request | `af3/af3.bin.zst` | the release file itself |

**Pin the Hugging Face revisions.** On 2026-09-14 `biohub/ESMFold2` and `biohub/ESMC-6B` were both restructured (the single
`model.safetensors` was removed from `ESMFold2`'s HEAD; the key names changed in both). The converter and the vendored `ESMCModel`
read the old layout: ESM-C `esmc.embed.weight` / `esmc.transformer.blocks.N.attn...` (revision `45b0fa5d7f`, 2026-06-03; HEAD has
`esmc.embed_tokens.weight` / `esmc.layers.N.input_layernorm...`), ESMFold2 `z_init_1.weight` and friends (revision `8fc3ff4710`).
With HEAD's ESM-C nothing matches, the language model keeps uninitialised weights, its hidden states are all NaN and every ESMFold2
fold ends with `non-finite AF3 coordinates`; with HEAD's ESMFold2 the converter stops at `KeyError: 'z_init_1.weight'`.

ESM-C 6B (`biohub/ESMC-6B`, revision `45b0fa5d7f`) is read directly from its release directory
`$FOLDJET_HOME/checkpoints/esmc-6b/`; do not rely on the Hugging Face cache copy (see
`docs/bug-reports/esmfold2-hf-esmc-random-weights.md`).

The historical mismatches above are handled by the separately qualified CPU
conversion releases described at the top of this page. Use `foldjet weights
download MODEL` and `foldjet checkpoints verify`; do not edit lock entries to
make an unqualified conversion pass.
