#!/bin/bash
#SBATCH -J m2_apn3 -p h100 --qos=normal_h100 --gres=gpu:h100:1 --mem=64G --cpus-per-task=8 --time=00:25:00
#SBATCH -o /home/psk6950/meas2/logs/%x_%j.log
W=/home/psk6950/foldjet-design-wt/foldjet; E=/home/psk6950/foldjet-engine; PIXI=$E/.pixi/envs/default
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PATH=$PIXI/bin:$PATH LD_LIBRARY_PATH=$PIXI/lib CUDA_HOME=$PIXI PYTHONPATH=$W/src:$E/src TORCHINDUCTOR_CACHE_DIR=/home/psk6950/apn-private/inductor
R=/home/psk6950/apn-private/refdata_real
echo "node $(hostname) FJ=$(git -C $W log -1 --format=%h) E=$(git -C $E log -1 --format=%h)"
for be in compile cuda compile cuda; do echo "--- L=512 $be"; if [ $be = compile ]; then a="--compile"; else a="--backend cuda"; fi
  python /home/psk6950/meas2/apnovo_b2.py $R/params.npz 1 512 8 --repeats 6 $a 2>&1 | grep -E "BACKENDS|BENCH"; done
