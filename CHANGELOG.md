# Changelog

Versions follow `MAJOR.MINOR.PATCH`: PATCH for bug fixes, MINOR for new features, MAJOR for breaking changes.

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
