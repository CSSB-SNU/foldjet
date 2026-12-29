# Code quality

Run all static checks from an already installed FoldJet environment:

```bash
bash tools/check_quality.sh
```

The script runs Ruff lint, Ruff formatting, and Pyright. It does not change the
CUDA environment or synchronize packages. Install the development group through
the normal environment setup before using it. Optional commit hooks use the same
commands (`pixi run --frozen pre-commit install`).

## Coverage and policy

- Ruff checks every Python file in `src`, `tests`, `tools` and `scripts`, selects
  `ALL`, targets Python 3.12, and uses an 88-character line length. The rule
  families this project answers differently -- annotations on internal helpers,
  boolean flags, magic sizes, function length, `print`, `assert`, `os.path` --
  are listed one by one in `[tool.ruff.lint] ignore`, each with the reason, so
  the gate reports only what we mean to fix. `ruff format` holds the same four
  directories; `ruff check --statistics` on a clean tree reports nothing.
- Pyright checks all of `src/foldjet` with `typeCheckingMode = "standard"` and
  the pixi environment when run locally through `tools/check_quality.sh`. CI runs
  it over the public API only (the eight modules named in its "Public API
  typecheck" step); the full pass is not yet green and is not a merge gate.
- Four source paths are excluded from Ruff, named in `extend-exclude` with the
  reason: vendored ESM C (`modules/esmc`) and vendored OpenFold
  (`design/af2/_openfold`), kept as upstream wrote them, and the two generated
  tables (`structure/_aw_constants.py`, `structure/bg_tables.py`), whose first
  line names their generator. Nothing else under `src/foldjet` is excluded.
  Archived validation outputs, weights and generated runs are data, not source.
- Numerical modules use the same notation/annotation exceptions as the former team-gm
  diffusion and SE(3) code. Ordered chemistry and MSA routines retain explicit
  complexity exceptions while their types and other lint rules remain checked.
- Function-local comments document retained checkpoint keyword names, upstream
  extension hooks, date-only PDB cutoffs, and coherent algorithm/protocol stages.
  These exceptions do not disable checks for newly added functions. An unused
  suppression is itself a Ruff error.
- Heterogeneous configuration, serialized feature trees and provider boundaries
  use explicit `Any` where their schema is dynamic. Tensor and record contracts
  use concrete types; type-error reporting is not disabled globally.

`tools/typings/biotite-stubs` is a partial overlay for the installed Biotite 1.7.1 stubs.
Its README and license describe its provenance and the dynamic atom annotation
API. It does not replace runtime Biotite code. Recheck it when upgrading Biotite.
Pyright's Node runtime is locked with its development dependencies so an old
system Node installation cannot change the checker used by the project.

## Runtime verification

Run `python -m pytest tests -q` on an allocated compute node after static checks.
CPU runs skip the CUDA backend and CUDA graph cases; an allocated GPU run is
needed for those. The versioned numerical oracles are kept unchanged. Test-only
adapters restore their original import namespace and checkpoint policy when
comparing them with shared modules.

Offline ESM2 embedding generation requires fair-esm, which shares an import name
with FoldJet's ESMC package. Use a separate fair-esm environment for that utility;
do not replace the pinned ESMC dependency in the prediction environment.

## Finding dead code

An import scan alone finds entry points as readily as dead code (on 2026-09-23
it flagged a notebook UI and a training library that were documented features).
The cleanup of 2026-09-27 used two stronger kinds of evidence together: the
modules actually loaded by real runs (folds of five families, `validate`,
`checkpoints verify`), unioned with everything statically reachable from every
CLI subcommand, the public API and every script; then definitions whose name
appears nowhere else in FoldJet, team-gm, scripts or tests. Two cautions it
taught: a method a protocol calls implicitly (`seekable`, read by
`io.BufferedReader`) has no textual caller, and a test can keep dead code alive
by reaching it through an import string.

## Tests that need more than the shared environment

- The AF2 design tests (`ml_collections`) and the PXDesign tests (`protenix`) run through a private environment recipe:
  [DESIGN-TEST-ENV.md](DESIGN-TEST-ENV.md) (`tools/design_testenv.sh`).
- The engine's big-plane GPU tests carry `@pytest.mark.gpu_mem(GiB)` (`tests/conftest.py` in foldjet-engine): on a GPU shared with other
  jobs they skip, naming the free and the needed memory, instead of dying with an out-of-memory error.
- `tools/design_measure/**` are operational scripts (printed lines are the record): `pyproject.toml` lists the script idioms they are
  exempt from (`T201`, `ANN`, ...) once, with the reason; line length, formatting, imports and undefined names stay checked, and there are
  no file-level `# ruff: noqa` lines.
