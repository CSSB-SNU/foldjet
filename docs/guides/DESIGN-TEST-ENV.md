# Private test environment for the design tests

Two groups of design tests need packages the shared pixi environment does not carry, and skip or fail to import without them:

| tests | needs | where it is installed |
|---|---|---|
| `tests/design/test_af2.py` (and the AF2 design modules it imports) | `ml_collections` (+ `absl`) | the bc-probe virtualenv, `~/bc-probe/venv` |
| `tests/design/test_pxdesign.py`, `test_pxdesign_train.py` | `protenix` (PXDesign's release of the Protenix code), `pxdbench`, biotite 1.0.1 (the version PXDesign pins; the shared environment has a newer biotite without `PDBX_COVALENT_TYPES`) and their pure-Python dependencies; the `pxdesign` checkout | the pxdesign virtualenv, `~/pxdesign-env`; the checkout `~/pxdesign-upstream/upstream` |

(`test_pxdesign_build_data.py` and `test_pxdesign_pad.py` need neither; they run in the shared environment.)

**Never install into, or run `pixi run` on, the shared pixi environment for this.** The recipe leaves it alone: `tools/design_testenv.sh`
builds a directory of symlinks (`$FJ_TESTENV_DIR`, default `~/fj-design-testenv`) to just the needed packages of the two private
virtualenvs and puts that directory, FoldJet's and the engine's `src`, the PXDesign upstream checkout and
`tools/design_testenv_stubs` on `PYTHONPATH` in front of the pixi environment's interpreter. The two virtualenvs' whole `site-packages`
are not put on the path on purpose: they carry their own numpy / pandas / jax builds that would shadow the pixi environment's.
`tools/design_testenv_stubs/flash_attn/` holds two import-only stubs: Protenix imports `flash_attn.bert_padding` whenever `flash_attn`
is importable, and the shared environment's FlashAttention-4 (`flash_attn.cute`, a namespace package) has no such module; the stubs merge
into that namespace and raise if ever called (the design tests never take the unpadded-FlashAttention route).

```bash
# on an allocated compute node (never the login node), e.g. inside an sbatch script
export FJ_ENGINE_SRC=$HOME/foldjet-engine/src          # the engine tree to test against (default: this one)
source tools/design_testenv.sh
python -m pytest tests/design/test_af2.py tests/design/test_pxdesign*.py
```

Override the locations with `BC_PROBE_VENV`, `PXDESIGN_ENV`, `PXDESIGN_UPSTREAM`, `FJ_TESTENV_DIR` if the virtualenvs live elsewhere.
The two virtualenvs are only read; no weights are involved (the tests build random-initialised modules).
