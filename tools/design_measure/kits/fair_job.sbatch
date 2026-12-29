#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:25:00 --cpus-per-task=8 --mem=64G
#SBATCH -o /home/psk6950/kitcmp/logs/%x_%j.log
# usage: sbatch -J k6f_x --export=ALL,SCRIPT=fair_mosaic.py,ARGS="kit --mode fast" fair_job.sbatch   (k6fair; FJ_WT default = kw-k6fair worktree)
set -u
mkdir -p $HOME/kitcmp/logs
W=${FJ_WT:-$HOME/kw-k6fair/foldjet}
echo "node $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader) FJ=$(git -C $W log -1 --format=%h)"
export FJ_WT=$W
exec $HOME/foldjet/.pixi/envs/default/bin/python $W/tools/design_measure/kits/$SCRIPT $ARGS
