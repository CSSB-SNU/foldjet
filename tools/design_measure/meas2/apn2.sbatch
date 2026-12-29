#!/bin/bash
#SBATCH -J m2_apn2 -p h100 --qos=normal_h100 --gres=gpu:h100:1 --mem=64G --cpus-per-task=8 --time=00:25:00
#SBATCH -o /home/psk6950/meas2/logs/%x_%j.log
W=/home/psk6950/foldjet-design-wt/foldjet; E=/home/psk6950/foldjet-engine; PIXI=$E/.pixi/envs/default
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PATH=$PIXI/bin:$PATH LD_LIBRARY_PATH=$PIXI/lib CUDA_HOME=$PIXI PYTHONPATH=$W/src:$E/src
R=/home/psk6950/apn-private/refdata_real
echo "node $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) FJ=$(git -C $W log -1 --format=%h) E=$(git -C $E log -1 --format=%h)"
for L in 512 384 256; do for be in pytorch cuda pytorch cuda; do
  echo "--- L=$L backend=$be"; python /home/psk6950/meas2/apnovo_b2.py $R/params.npz 1 $L 8 --repeats 6 --backend $be 2>&1 | grep -E "BACKENDS|BENCH"
done; done
