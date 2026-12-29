#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:25:00 --cpus-per-task=8 --mem=96G
#SBATCH -o /home/psk6950/meas2/logs/%x_%j.log
# sbatch -J m2_bc2_<new|up>_L<L> --export=ALL,WHICH=new|up,BL=<binder>,NUMD=<n>,REPS=<r> bc2.sbatch
BASE=/home/psk6950/foldjet-engine/.pixi/envs/default
W=/home/psk6950/foldjet-design-wt/foldjet; E=/home/psk6950/foldjet-engine
TOOLS=$W/tools/design_measure
PY=/home/psk6950/foldjet/.pixi/envs/default/bin/python; UTIL=$TOOLS/util.py
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
source $TOOLS/common.sh
L=/home/psk6950/meas2; S=/home/psk6950/fj-w-bc2-logs/scripts
MD=$L/bc2_${WHICH}_b${BL}_$SLURM_JOB_ID; mkdir -p $MD
T0=$(date +%s)
TGT=/home/psk6950/ext/bc2/BindCraft2/settings/target/structures/hPDL1.pdb
AFW=/home/psk6950/ext/bc2/weights/alphafold
echo "node $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader) FJ=$(git -C $W log -1 --format=%h) E=$(git -C $E log -1 --format=%h) WHICH $WHICH binder $BL NUMD $NUMD"
new() { PIXI=$BASE
  env PATH=/home/psk6950/bc-probe/venv/bin:$PIXI/bin:$PATH LD_LIBRARY_PATH=$PIXI/lib CUDA_HOME=$PIXI PYTHONPATH=$W/src:$E/src:/home/psk6950/util-audit/idle5/extra XLA_PYTHON_CLIENT_PREALLOCATE=false FOLDJET_CONFIG=$(f=$(mktemp); printf "[design.hallucination]\ntimings = true\n" > $f; echo $f) \
  python -c 'import sys; from foldjet.cli import console; sys.exit(console())' design hallucinate bindcraft2 --target $TGT --chain A --binder-length $BL --hotspots 54,56,66,115 --settings $S/fj_settings.json \
   $(for m in 1 2 3 4 5; do echo --weights $AFW/params_model_${m}_multimer_v3.npz; done) --length-bucket 0 --lanes 1 --out $1 --num-designs $NUMD --seed 0; }
up() { sed "s#PLACEHOLDER#$1/project#; s#\"max_trajectories\": 2#\"max_trajectories\": $NUMD#; s#\"binder_lengths\": \[100, 100\]#\"binder_lengths\": [$BL, $BL]#" $S/up_settings.json > $1.json
  env PYTHONPATH=/home/psk6950/ext/bc2/BindCraft2 PATH=/home/psk6950/ext/bc2/env/venv/bin:$PATH BINDCRAFT_WEIGHTS=/home/psk6950/ext/bc2/weights XLA_PYTHON_CLIENT_PREALLOCATE=false \
  bindcraft design $1.json --core benchmark; }
last=0
for k in $(seq 1 ${REPS:-7}); do
  el=$(( $(date +%s) - T0 ))
  [ $(( el + last*115/100 + 20 )) -gt 1440 ] && { echo "BUDGET: stop at r$k (elapsed $el, last wall $last)"; break; }
  rm -rf $MD/o_r$k; out=$(meas ${WHICH}_r$k $WHICH $MD/o_r$k); echo "$out"; last=$(echo "$out" | sed -n "s/.* wall=\([0-9]*\).*/\1/p" | head -1); last=${last:-0}
  [ "$k" = 1 ] && { grep -h -i "backend\|triton\|designs ->\|design seconds\|timings" $MD/${WHICH}_r1.log | head -20; }
done
