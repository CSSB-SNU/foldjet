# Changelog

Versions follow `MAJOR.MINOR.PATCH`: PATCH for bug fixes, MINOR for new features, MAJOR for breaking changes.

## [Unreleased]

- Weights, two ways. `boltz2`, `chai1`, `esmfold2`, `esmfold2-fast`, `intellifold2`, `protenix1` and `rosettafold3` download
  automatically as before, but FoldJet now fetches its converted copy of the release from Hugging Face
  ([PSK1123/foldjet-weights](https://huggingface.co/PSK1123/foldjet-weights), checked by SHA-256): nothing is converted on your
  machine. Chai-1's ESM2 and ESM-C 6B still come from their publishers. (Until the hosted revision is published, the previous
  download-and-convert path is used.)
- `af3`, `opendde`, `openfold3`, `openfold3-preview2` and `protenix2` are no longer downloaded by FoldJet. Get the official file
  yourself and run `foldjet weights register <model> <file>`: the file is identified by SHA-256, converted once and left
  untouched. `foldjet fold <model>` (and `fold-batch`, `foldjet.load_model`, `foldjet.predict`) without registered weights stops
  with the official page, the terms to read and the register command; `foldjet weights register <model>` prints the same.
  FoldJet accepts no terms on your behalf. **Breaking:** `foldjet weights download af3|opendde|openfold3|openfold3-preview2`
  no longer fetches anything (an install made earlier keeps working).
- `foldjet weights download --all` installs the automatic models and lists the others instead of failing; `foldjet weights
  list` shows how each model installs and whether it is installed; `foldjet checkpoints verify` reports an unregistered model
  as "not registered", not as a failure.
- Documentation: README model table, [WEIGHTS.md](docs/guides/WEIGHTS.md) and [LICENSES.md](docs/guides/LICENSES.md) say which
  weights are hosted, under which licence, and how to register the rest.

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
