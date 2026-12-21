#!/bin/bash
#SBATCH -J m2_ana -p h100 --qos=normal_h100 --gres=none --mem=2G --cpus-per-task=1 --time=00:05:00
#SBATCH -o /home/psk6950/meas2/logs/%x_%j.log
cd /home/psk6950/meas2/logs
/home/psk6950/foldjet/.pixi/envs/default/bin/python -I /home/psk6950/meas2/ana.py m2_apn_*.log m2_if1_L*.log m2_esm3_L*.log m2_bc2_*.log
