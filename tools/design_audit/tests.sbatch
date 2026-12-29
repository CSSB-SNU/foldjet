#!/bin/bash
#SBATCH -J kaud_test -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:15:00 --cpus-per-task=4 --mem=32G
#SBATCH -o /home/psk6950/kw-aud/logs/%x_%j.log
W=/home/psk6950/kw-aud/foldjet; E=/home/psk6950/kw-aud/engine
PIXI=/home/psk6950/foldjet/.pixi/envs/default
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PATH=$PIXI/bin:/usr/bin:/bin LD_LIBRARY_PATH=$PIXI/lib CUDA_HOME=$PIXI PYTHONPATH=$W/src:$E/src
cd $W && python -m pytest tests/design/test_report.py tests/design/test_rfd4_generate.py -x -q -p no:cacheprovider 2>&1 | tail -25
python -m ruff check src/foldjet/design/shared/report.py src/foldjet/design/models/rfd4/core.py tests/design/test_report.py tools/design_audit 2>&1 | tail -20
