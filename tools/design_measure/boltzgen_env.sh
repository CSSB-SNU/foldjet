#!/bin/bash
# usage: boltzgen_env.sh BOLTZGEN_ENV_DIR NEW_ENV_DIR
# The BoltzGen training / generation environment seen from FoldJet: FoldJet's own Python environment (it has click, rich, rich-click,
# torch, pytest: the dependencies of ``foldjet.cli`` that pyproject.toml declares) with the packages of an existing BoltzGen
# environment (boltzgen itself, rdkit, numba, hydride, ...) added behind it. Nothing is installed or changed in either source
# environment; ``PYTHONPATH`` needs nothing but the FoldJet / engine source trees.
#   FOLDJET_ENV=/path/to/foldjet/env (default $HOME/foldjet/.pixi/envs/default)
set -e
BOLTZGEN_ENV=$1; NEW_ENV=$2; F=${FOLDJET_ENV:-$HOME/foldjet/.pixi/envs/default}
"$F/bin/python" -m venv --system-site-packages "$NEW_ENV"
SITE=$(ls -d "$NEW_ENV"/lib/python3.*/site-packages)
# ``site.addsitedir`` also reads the editable-install .pth files of the BoltzGen environment
echo "import site; site.addsitedir('$(ls -d "$BOLTZGEN_ENV"/lib/python3.*/site-packages)')" > "$SITE/boltzgen_env.pth"
echo "ready: PATH=$NEW_ENV/bin:$F/bin LD_LIBRARY_PATH=$F/lib PYTHONPATH=<FoldJet src>:<engine src>"
