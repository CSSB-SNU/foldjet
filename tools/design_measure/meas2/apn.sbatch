#!/bin/bash
#SBATCH -J m2_apn -p h100 --qos=normal_h100 --gres=gpu:h100:1 --mem=64G --cpus-per-task=8 --time=00:25:00
#SBATCH -o /home/psk6950/meas2/logs/%x_%j.log
W=/home/psk6950/foldjet-design-wt/foldjet; E=/home/psk6950/foldjet-engine
PIXI=$E/.pixi/envs/default
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
R=/home/psk6950/apn-private/refdata_real
echo "node $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader) FJ=$(git -C $W log -1 --format=%h) E=$(git -C $E log -1 --format=%h)"
echo "=== upstream JAX (jit scan, bf16, as released), real params, K=8, B=1, 1000 steps"
for L in 256 384 512; do /home/psk6950/apn-private/jaxenv/bin/python -I /home/psk6950/apn-private/ref/time_upstream.py $R $L 8 2>&1 | grep -E "UPSTREAM|Error|error"; done
echo "=== FoldJet cuda backend, same params, same K, CUDA graph"
PY=$PIXI/bin/python; UTIL=$W/tools/design_measure/util.py; MD=/home/psk6950/meas2/apn_$SLURM_JOB_ID; mkdir -p $MD
export PATH=$PIXI/bin:$PATH LD_LIBRARY_PATH=$PIXI/lib CUDA_HOME=$PIXI PYTHONPATH=$W/src:$E/src TORCHINDUCTOR_CACHE_DIR=/home/psk6950/apn-private/inductor
source $W/tools/design_measure/common.sh
for L in 256 384 512; do
  meas L${L}_r1 $PY /home/psk6950/meas2/apnovo_b2.py $R/params.npz 1 $L 8 --repeats 8
  grep -h "BACKENDS\|BENCH" $MD/L${L}_r1.log
  meas L${L}_r2 $PY /home/psk6950/meas2/apnovo_b2.py $R/params.npz 1 $L 8 --repeats 8
  grep -h "BENCH" $MD/L${L}_r2.log
done
