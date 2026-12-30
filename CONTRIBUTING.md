# Contributing to FoldJet

Thanks for your interest in contributing to FoldJet!

## Development setup

```bash
git clone https://github.com/CSSB-SNU/foldjet.git
cd foldjet
pixi install
```

See [docs/guides/DEVELOPING.md](docs/guides/DEVELOPING.md) for architecture boundaries and detailed notes.

## Before opening a pull request

Run the quality and CPU test suite (on a compute node if working on a Slurm cluster):

```bash
ruff check src tests tools scripts
ruff format --check src tests tools scripts
pytest tests -m 'not checkpoints' -q
```

- Keep public imports lightweight (`import foldjet` and `import foldjet.models.design` must stay fast and free of eager CUDA initialization).
- Update `--help` text and docs when adding or changing CLI options or public Python APIs.
- Add unit tests for new behavior or bug fixes.
