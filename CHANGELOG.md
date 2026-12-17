# Changelog

Versions follow `MAJOR.MINOR.PATCH`: PATCH for bug fixes, MINOR for new features, MAJOR for breaking changes.

## Unreleased

- New models: **OpenDDE-v2** (`opendde-v2`: OpenDDE 2.0.0, 512 channels, with the distance-constraint embedder) and **Mol-1** (`mol1`:
  Molence Bio, the Protenix v2 graph with a PairMixer trunk). Both work through every entry point (`foldjet fold`, `fold-batch`,
  `foldjet weights`, the Python API) and are checked against their releases' own code ([validation](docs/validation/newmodels.md); [record](docs/records/opendde-v2-mol1-official-20261217.md)).
  Weight terms: the OpenDDE-v2 weights are under the OpenDDE-v2 Community License (running the model as a service for third parties
  needs notice to Aureka), Mol-1's weights terms are not stated by its authors ([LICENSES.md](docs/guides/LICENSES.md)). Both run on
  foldjet-engine CUDA kernels on H100 with no Triton launches; this needs the kernels added after foldjet-engine 1.0.4 (until that
  release is pinned, the missing shapes run on the engine's Triton / PyTorch fallbacks).
- `engine.unsupported: pytorch`: a module the engine has no CUDA kernel for runs on PyTorch, skipping Triton (`fallback` stays the
  default).
- Mol-1 runs its trunk single-track Transitions on fp32 activations (one outlier channel makes bf16 rounding move the fold by up to
  13 pLDDT).
- Batch scheduling cost rows for `opendde-v2` and `mol1`.
- `distance_constraint` input for OpenDDE-v2 (YAML block with `pair` and `site` entries; chains by index in `chain_letters`, residues by
  number): [INPUTS-AND-OUTPUTS](docs/guides/INPUTS-AND-OUTPUTS.md#distance-constraints-opendde-v2-only). Every other model refuses it.
  Not included: OpenDDE's TFG sampler guidance and the design checkpoint `opendde_v2_co.pt`.
- Mol-1 at bf16 loses about 15 pLDDT points on DNA complexes, as the release does at its default precision (64.6 against 79.1 at
  fp32 on 1A1K); set `precision: fp32` for DNA / RNA inputs ([validation](docs/validation/newmodels.md)).

## [0.2.1] - 2026-12-17

The first release on PyPI (`pip install foldjet`). Runs on foldjet-engine 1.0.4. The package contains no model weights: each model's
weights are downloaded from its own release on first use and converted on your machine.

- `foldjet fold <model> <input>` takes a sequence, FASTA, AlphaFold 3 JSON or FoldJet YAML; `--msa-server` fetches MSAs from the
  ColabFold server; `--out` can be any directory. `foldjet fold-batch` also takes FASTA files.
- Weights and the chemical component database are installed on first use (CLI and Python API). Downloads say their total size,
  report progress (also in log files) and resume after an interruption. After conversion the release files are deleted
  (`--keep-originals` keeps them).
- `foldjet fold` and `foldjet fold-batch` sample with CUDA graphs by default (`--no-cuda-graph` turns them off): faster, same outputs.
- Faster startup: the checkpoint is memory-mapped.
- `foldjet gpu` checks torch, the driver and the GPU; `foldjet fold` checks the machine before downloading anything.
- Transformers is no longer needed: ESMFold2 runs from a plain install.
- The CCD database is downloaded prebuilt, or built from `components.cif` alone (the RDKit pickle and `--rdkit` are gone). Model inputs
  are unchanged; existing databases keep working.
- foldjet-engine 1.0.4: fixes a model computing with a previous model's cached weights in the same process.

## [0.2.0] - 2026-12-13

- Runs on foldjet-engine 1.0.3 (faster A100 inference).
- Atom cross-attention: masks in the activation dtype; the no-grad decoder path gathers token rows directly.
- Design training: MPNN CUDA graphs are captured in thread-local error mode.

## [0.1.0] - 2026-12-09

The release that accompanies the FoldJet bioRxiv preprint. Runs on foldjet-engine 1.0.2.
