#!/bin/bash
# CPU install job body (run through sbatch, never on the login node):  install_kit.sh colabdesign|mosaic|genie3
# Private install under ~/kitenv/<kit> (kit copy, venv/env, caches, weights; chmod 700); route C of the kit's STOCK.md at the pinned stack
# (all three kits pin CUDA-12 stacks, so the cluster's driver 575 is enough: no deviation).
set -euo pipefail
K=$1; R=$HOME/kitenv; W=$R/$K; SRC=$HOME/foldforge-scratch/anthropic-upm
mkdir -p $W/cache $W/tmp $W/weights; chmod 700 $R $W $W/weights
export XDG_CACHE_HOME=$W/cache UV_CACHE_DIR=$W/cache/uv PIP_CACHE_DIR=$W/cache/pip TMPDIR=$W/tmp PYTHONHASHSEED=0 CFLAGS=-g0 PYTHONNOUSERSITE=1
[ -d $W/common ] || cp -r $SRC/common $W/common
[ -d $W/$K ] || cp -r $SRC/$K $W/$K
UV=$HOME/foldforge-base/envs/af3/.pixi/envs/default/bin/uv
cd $W/$K
case $K in
colabdesign)
  MM=$R/bin/micromamba; mkdir -p $R/bin
  if [ ! -x $MM ]; then
    f=$(mktemp -p $TMPDIR); wget -qO $f https://github.com/mamba-org/micromamba-releases/releases/download/2.1.1-0/micromamba-linux-64
    echo "0d2dd49fb0171f27a63175e2c21941aafabdd6e46f521c498620b4b14ff604d8  $f" | sha256sum -c - && install -m 755 $f $MM
  fi
  export MAMBA_ROOT_PREFIX=$R/micromamba
  [ -d $W/env ] || $MM create -y -p $W/env -f environment/conda-linux-64.lock || true
  set +u; eval "$($MM shell hook -s bash)"; micromamba activate $W/env || true; set -u
  python -m pip install --no-deps -r environment/requirements.lock
  bash run.sh install --weights $W/weights
  ;;
mosaic|genie3)
  PYV=3.12.1; [ $K = genie3 ] && PYV=3.10
  export UV_PYTHON_INSTALL_DIR=$W/uvpython
  [ -d $W/venv ] || $UV venv --seed --managed-python --python $PYV $W/venv
  . $W/venv/bin/activate
  python -m pip install $(grep -E '^(pip|setuptools|wheel)==' environment/requirements.lock)
  if [ $K = mosaic ]; then
    python -m pip install --no-deps -r environment/requirements.lock
    bash run.sh install --weights $W/weights
  else
    grep -v -E '^(#|-e )' environment/requirements.lock > $W/stack.txt; python -m pip install --no-deps -r $W/stack.txt
    python -m pip install --no-deps --no-build-isolation --src $W/src $(grep '^-e ' environment/requirements.lock)
    export GENIE3_ROOT=$W/src/genie3
    bash run.sh install --weights $W/weights
  fi
  ;;
esac
python -m pip freeze --all > $W/freeze_installed.txt
chmod -R go-rwx $W/weights
echo "INSTALL_DONE $K"
