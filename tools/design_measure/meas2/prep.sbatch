#!/bin/bash
#SBATCH -J m2_prep -p h100 --qos=normal_h100 --gres=none --mem=4G --cpus-per-task=1 --time=00:05:00
#SBATCH -o /home/psk6950/meas2/logs/%x_%j.log
cd /home/psk6950/meas2
/usr/bin/curl -sS -f -o pdb/1ao6.pdb https://files.rcsb.org/download/1ao6.pdb -w "1ao6 %{http_code}\n"
for L in 256 384 512; do /home/psk6950/foldjet/.pixi/envs/default/bin/python -I crop.py pdb/1ao6.pdb $L pdb/hsa_L$L.pdb; done
grep -c ^ATOM pdb/hsa_L*.pdb
