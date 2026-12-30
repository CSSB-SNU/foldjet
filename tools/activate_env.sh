#!/usr/bin/env bash
# Source from Bash before running Python directly; Slurm runners source this too.
# Weights, databases, release envs and runs live outside the checkout.
# as foldjet.runtime.paths.home(): the pre-rename ~/.cache/foldforge while no ~/.cache/foldjet exists
if [[ -z ${FOLDJET_HOME:-} ]]; then
    FOLDJET_HOME=$HOME/.cache/foldjet
    [[ -d $FOLDJET_HOME || ! -d $HOME/.cache/foldforge ]] || FOLDJET_HOME=$HOME/.cache/foldforge
fi
export FOLDJET_HOME
FOLDJET_REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# The pixi environment (`pixi install` at the repository root): ${FOLDJET_ENV:-default}.
FOLDJET_ENV_DIR=${FOLDJET_ENV_DIR:-$FOLDJET_REPO_ROOT/.pixi/envs/${FOLDJET_ENV:-default}}
source "$FOLDJET_ENV_DIR/bin/activate" 2>/dev/null || export PATH="$FOLDJET_ENV_DIR/bin:$PATH"
export CONDA_PREFIX=$FOLDJET_ENV_DIR
# conda-forge's libstdc++ must come first for the engine's JIT-built extensions.
export LD_LIBRARY_PATH="$FOLDJET_ENV_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# JIT compilation uses a CUDA-compatible host compiler on this cluster.
if [[ -x /opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++ ]]; then
    export CC=${CC:-/opt/ohpc/pub/compiler/gcc/12.4.0/bin/gcc}
    export CXX=${CXX:-/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++}
fi
unset PYTHONPATH
