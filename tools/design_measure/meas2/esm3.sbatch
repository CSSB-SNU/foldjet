#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:25:00 --cpus-per-task=8 --mem=96G
#SBATCH -o /home/psk6950/meas2/logs/%x_%j.log
# sbatch -J m2_esm3_L<L> --export=ALL,L=<L> esm3.sbatch
BASE=/home/psk6950/miniworld-engine/.pixi/envs/default
W=/home/psk6950/foldjet-design-wt/foldjet; ENG=/home/psk6950/foldjet-engine/src; WT=/home/psk6950/esm3-weights
export PATH=/home/psk6950/ef2-venv/bin:$BASE/bin:$PATH LD_LIBRARY_PATH=$BASE/lib:${LD_LIBRARY_PATH:-} CUDA_HOME=$BASE
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
TOOLS=$W/tools/design_measure; PY=$BASE/bin/python; UTIL=$TOOLS/util.py
source $TOOLS/common.sh
MD=/home/psk6950/meas2/esm3_L${L}_$SLURM_JOB_ID; mkdir -p $MD
export STRUCT=/home/psk6950/meas2/pdb/hsa_L$L.pdb
T_JOB0=$(date +%s)
echo "node $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) FJ=$(git -C $W log -1 --format=%h) E=$(git -C /home/psk6950/foldjet-engine log -1 --format=%h) L=$L"
CLI='import sys; from foldjet.cli import console; sys.exit(console())'
fj() { env PATH=$BASE/bin:/usr/bin:/bin PYTHONPATH=$W/src:$ENG:/home/psk6950/foldjet-design-wt/rfd4-mod-run/fjdeps:/home/psk6950/esm3-work/clickdep $BASE/bin/python -c "$CLI" design generate esm3 --weights $WT --accept-terms --structure $STRUCT --chain A --generate sequence --num $1 --seed 0 --batch-size 16 --out $2; }
FJ32() { fj 32 $1; }; FJ256() { fj 256 $1; }
UP32() { PYTHONPATH=$ENG:/home/psk6950/esm3-work/extra python /home/psk6950/meas2/bench_up2.py seq 32 16 $1; }
rep() { local arm=$1 n=$2 last=0
  for k in $(seq 1 $n); do
    el=$(( $(date +%s) - T_JOB0 )); [ $(( el + last*115/100 + 20 )) -gt 1440 ] && { echo "BUDGET: stop $arm at r$k"; break; }
    rm -rf $MD/o_${arm}_r$k; out=$(meas ${arm}_r$k $arm $MD/o_${arm}_r$k); echo "$out"
    last=$(echo "$out" | sed -n "s/.* wall=\([0-9]*\).*/\1/p" | head -1); last=${last:-0}
    [ $k = 1 ] && grep -h -i "backend\|triton" $MD/${arm}_r1.log | head -8
  done; }
rep FJ32 7; rep UP32 7; rep FJ256 4
$PY $TOOLS/summ.py /home/psk6950/meas2/logs/${SLURM_JOB_NAME}_$SLURM_JOB_ID.log
