#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:25:00 --cpus-per-task=8 --mem=64G
#SBATCH -o /home/psk6950/kw-aud/logs/%x_%j.log
# sbatch -J kaud_probe [--export=ALL,PROBE_ARGS="--lengths 64,192"] refusal_probe.sbatch
W=/home/psk6950/kw-aud/foldjet; E=/home/psk6950/kw-aud/engine
PIXI=/home/psk6950/foldjet/.pixi/envs/default
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
echo "node $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) FJ=$(git -C $W log -1 --format=%h) E=$(git -C $E log -1 --format=%h)"
env PATH=$PIXI/bin:$PATH LD_LIBRARY_PATH=$PIXI/lib CUDA_HOME=$PIXI PYTHONPATH=$W/src:$E/src \
  python $W/tools/design_audit/refusal_probe.py --out /home/psk6950/kw-aud/logs/probe_$SLURM_JOB_ID.jsonl $PROBE_ARGS
