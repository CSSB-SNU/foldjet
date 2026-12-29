#!/bin/bash
#SBATCH -J mpnn4_set
#SBATCH -p h100 --qos=cssb_h100 --account=cssb
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o /home/psk6950/mpnn4/logs/%x_%j.out
mkdir -p $HOME/mpnn4/logs
PY=$HOME/foldjet/.pixi/envs/default/bin/python
$PY $HOME/fj-mpnn4/benchmarks/mpnn_many/make_set.py $HOME/mpnn4/set_prot 4200 --workers 4
$PY $HOME/fj-mpnn4/benchmarks/mpnn_many/make_set.py $HOME/mpnn4/set_lig 600 --ligand --workers 4 --seed 1
