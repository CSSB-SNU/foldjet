#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:25:00 --cpus-per-task=3 --mem=64G
#SBATCH -o /home/psk6950/kitcmp/logs/%x_%j.log
# usage: sbatch -J kitC_<kit> --export=ALL,KIT=colabdesign,ARGS="--modes off --n 2 --foldjet" job.sbatch
# Runs tools/design_measure/kits/$KIT.py in this worktree on one H100 (the runner spawns the kit and FoldJet commands itself).
set -u
mkdir -p $HOME/kitcmp/logs
W=${FJ_WT:-$HOME/kw-r5kits/foldjet}
echo "node $(hostname) gpu $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader) FJ=$(git -C $W log -1 --format=%h)"
export FJ_COMMIT=$(git -C $W log -1 --format=%h)
export FJ_SRC=$W/src FJ_WT=$W KIT_TAG=${KIT_TAG:-smoke} FJ_BOLTZ2_WEIGHTS=${FJ_BOLTZ2_WEIGHTS:-$HOME/mosaic-weights/boltz2/boltz2.miniworld.pt}
exec $HOME/foldjet/.pixi/envs/default/bin/python $W/tools/design_measure/kits/$KIT.py $ARGS
