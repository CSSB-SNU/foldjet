#!/bin/bash
#SBATCH -p h100
#SBATCH -A cssb
#SBATCH --qos=cssb_h100
#SBATCH --hint=nomultithread
#SBATCH --gres=gpu:h100:2
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH --time=00:10:00
#SBATCH -J f1-nsys-fp8C
#SBATCH -o /home/psk6950/foldforge-scratch/paper/F1/h100/gpu_idle/nsys_fp8C/logs/%x_%j.log
# FP8, two 1,920-token-bucket targets (8oja 1,860 claims the bucket: compile + capture; 8ic7 1,818 = steady), the FoldBench worker under nsys.
#   A = wt-idle-fp8 as is (graphs released per residue bucket)   C = --release-graphs never + FB_ASYNC=1 FB_DEFER_FINISH=1 (the full-run C)
# Side by side, one srun step (1 GPU, 12 cores) each; MPS off (all targets > 512 tokens, nsys cannot trace MPS clients reliably).
set -uo pipefail
W=/home/psk6950/foldforge-scratch/wt-idle-fp8; D=/home/psk6950/foldforge-scratch/paper/F1/h100/gpu_idle/nsys_fp8C
. $W/benchmarks/paper/common/env.sh
export FFENV=/home/psk6950/foldjet/.pixi/envs/default FF_ALLOW_SIZE_MISMATCH=1
export ENGINE_OVERLAY=$D/flush_overlay
export FOLDJET_ENGINE_FP8=safe FOLDJET_ENGINE_FP8_MODEL=af3 FOLDJET_ENGINE_TRIMUL_FP8_GUARD=lazy FOLDJET_ENGINE_OPM_FP8_GUARD=lazy FOLDJET_ENGINE_PWA_FP8_GUARD=lazy FOLDJET_ENGINE_TRANSITION_FP8_GUARD=lazy
NSYS=/usr/local/cuda-12.9/bin/nsys
COMMON="--recycles 11 --group-max-tokens 512 --small-concurrency 3 --mps off"
for spec in "A|" "C|--release-graphs never"; do
  arm=${spec%%|*}; X=${spec#*|}; ENVX=""; [ $arm = C ] && ENVX="export FB_DEFER_FINISH=1 FB_ASYNC=1;"
  rm -rf $D/$arm; mkdir -p $D/$arm
  srun --exact -n1 -c 12 --gres=gpu:h100:1 --mem=48G bash -c "$ENVX $NSYS profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true -o $D/$arm/prof \
    bash $W/benchmarks/foldbench/run_py.sh $W/benchmarks/foldbench/fb_multi.py af3 $D/targets.txt $FB_SPECS $D/$arm/pred $COMMON $X; \
    $NSYS export --type sqlite --force-overwrite true -o $D/$arm/prof.sqlite $D/$arm/prof.nsys-rep > /dev/null 2>&1; echo EXPORTED" > $D/$arm/run.log 2>&1 &
done
wait
echo "END $(date -Is)"
