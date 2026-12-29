#!/bin/bash
#SBATCH -p gpu -N 1 -n 1 -c 8 --mem=64G --time=00:25:00
#SBATCH -o /home/psk6950/mpnn_train/mpnnu/logs/stepu_%j.log
# usage: sbatch --gres=gpu:A5000:1 --export=ALL,TAG=su_ptrain,MODEL=protein,MODE=train stepu.sbatch
nvidia-smi --query-gpu=name --format=csv,noheader
bash "$HOME/mpnn_train/mpnnu/work/bench/row_stepu.sh"
