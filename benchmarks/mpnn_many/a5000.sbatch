#!/bin/bash
#SBATCH -J mpnn4_a5k
#SBATCH -p gpu
#SBATCH -w gpu02
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -o /home/psk6950/mpnn4/logs/%x_%j.out
# usage: sbatch a5000.sbatch "<space separated: model mode case N reps ...;>" e.g. "prot sample batched 64 5;prot sample batched 512 5"
export LIGDEPS=$HOME/mpnn_sample/ligand_deps
export FJ_ENV=$HOME/mpnn4/${ENVFILE:-env.sh} FJ_ENTRY=$HOME/mpnn4/entry.py
export SET_PROT=$HOME/mpnn4/set_all SET_LIG=$HOME/mpnn4/set_lig OUTROOT=$HOME/mpnn4/out
nvidia-smi --query-gpu=name --format=csv,noheader
IFS=';' read -ra CASES <<< "$1"
for c in "${CASES[@]}"; do
  set -- $c
  bash $HOME/mpnn4/fj/benchmarks/mpnn_many/bench.sh A5000 $1 $2 $3 $4 $5 2>&1 | grep -E "RESULT|EVENTS"
done
