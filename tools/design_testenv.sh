#!/usr/bin/env bash
# Private test environment for the design tests that need packages the shared pixi env does not carry
# (tests/design/test_af2.py: ml_collections; tests/design/test_pxdesign*.py: protenix). Source it, do not execute it:
#
#   source tools/design_testenv.sh            # on a compute node (never the login node)
#   python -m pytest tests/design/test_af2.py tests/design/test_pxdesign*.py
#
# It never touches the shared pixi env: it builds a directory of symlinks to just the needed pure-python packages of two private
# virtualenvs and puts that directory (not the virtualenvs' whole site-packages: those carry their own numpy / pandas / jax builds
# that would shadow the pixi env's) and the PXDesign upstream checkout on PYTHONPATH, behind FoldJet's and the engine's sources.
# Override the locations with BC_PROBE_VENV, PXDESIGN_ENV, PXDESIGN_UPSTREAM, FJ_TESTENV_DIR.
_pix=${PIXI:-$HOME/foldjet/.pixi/envs/default}
_bc=${BC_PROBE_VENV:-$HOME/bc-probe/venv}/lib/python3.12/site-packages
_px=${PXDESIGN_ENV:-$HOME/pxdesign-env}/lib/python3.12/site-packages
_up=${PXDESIGN_UPSTREAM:-$HOME/pxdesign-upstream/upstream}
_dir=${FJ_TESTENV_DIR:-$HOME/fj-design-testenv}
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

mkdir -p "$_dir"
# ml_collections (+ absl) from the bc-probe venv; protenix and its pure-python dependencies from the pxdesign env
for p in ml_collections absl; do ln -sfn "$_bc/$p" "$_dir/$p"; done
for p in protenix configs optree tree natsort icecream rich hjson biotite msgpack pxdbench; do
  [ -e "$_px/$p" ] && ln -sfn "$_px/$p" "$_dir/$p"
done

export PATH=$_pix/bin:$PATH LD_LIBRARY_PATH=$_pix/lib CUDA_HOME=$_pix PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
# tools/design_testenv_stubs merges two import-only stubs into the flash_attn namespace of the pixi env (Protenix imports them when flash_attn is
# importable; the env carries FlashAttention-4, which has neither module)
export PYTHONPATH=$_here/src:${FJ_ENGINE_SRC:-$HOME/foldjet-engine/src}:$_up:$_dir:$_here/tools/design_testenv_stubs${PYTHONPATH:+:$PYTHONPATH}
