#!/bin/bash
#SBATCH -p h100 --qos=normal_h100 --gres=gpu:h100:1 -c 8 --mem=64G --time=00:25:00
#SBATCH -o /home/psk6950/meas2/logs/%x_%j.log
# sbatch -J m2_if1_L<L> --export=ALL,L=<L> if1.sbatch
ENV=/home/psk6950/foldjet-engine/.pixi/envs/default
W=/home/psk6950/foldjet-design-wt/foldjet; E=/home/psk6950/foldjet-engine
export PATH=$ENV/bin:$PATH PYTHONNOUSERSITE=1
export PYTHONPATH=$E/src:$W/src:/home/psk6950/ext/esmif1-upstream/src:/home/psk6950/ext/esmif1-pkgs
export OMP_NUM_THREADS=8
export CC=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/gcc CXX=/opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++
T=$W/tools/design_measure
export MD=/home/psk6950/meas2/if1_L${L}_$SLURM_JOB_ID PY=python UTIL=$T/util.py
mkdir -p $MD; source $T/common.sh
echo "node $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) FJ=$(git -C $W log -1 --format=%h) E=$(git -C $E log -1 --format=%h) L=$L"
S=/home/psk6950/meas2/pdb/hsa_L$L.pdb; B=/home/psk6950/meas2/esmif1_b2.py
for spec in "upstream 4 7" "ours 4 12" "ours 64 12" "ours 256 12" "ours-bf16 4 12" "ours-bf16 64 20" "ours-bf16 256 20"; do
  set -- $spec; extra="--pipeline"; [ $1 = upstream ] && extra=""
  meas ${1}_$2 python $B $1 $S A $2 $3 $extra
  grep -E "SUMMARY|BACKENDS|READY|Error|error" $MD/${1}_$2.log | tail -n 4
done
