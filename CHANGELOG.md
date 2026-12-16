# Changelog

Versions follow `MAJOR.MINOR.PATCH`: PATCH for bug fixes, MINOR for new features, MAJOR for breaking changes.

## Unreleased

## [0.2.0] - 2026-12-13

- Runs on foldjet-engine 1.0.3 (faster A100 inference).
- Atom cross-attention: masks in the activation dtype; the no-grad decoder path gathers token rows directly.
- Design training: MPNN CUDA graphs are captured in thread-local error mode.

## [0.1.0] - 2026-12-09

The release that accompanies the FoldJet bioRxiv preprint. Runs on foldjet-engine 1.0.2.
