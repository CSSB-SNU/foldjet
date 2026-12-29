#!/bin/bash
#SBATCH -J bg4seed
#SBATCH --account=cssb
#SBATCH --partition=h100
#SBATCH --qos=cssb_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:25:00
#SBATCH -o /home/psk6950/fj-bg4-scratch/logs/%x_%j.log
# usage: sbatch seedcheck.sbatch N...   design step only, same --seed, N designs each; then compare design i across runs (seed contract)
O=/home/psk6950/fj-bg4-scratch
BASE=/home/psk6950/miniworld-engine/.pixi/envs/default
ENV=/home/psk6950/boltzgen-env; U=/home/psk6950/boltzgen-upstream/upstream; C=/home/psk6950/boltzgen-cache
FJDEPS=/home/psk6950/foldjet-design-wt/rfd4-mod-run/fjdeps
ENG=/home/psk6950/eng-util/src
export PATH=$ENV/bin:$BASE/bin:$PATH LD_LIBRARY_PATH=$BASE/lib CUDA_HOME=$BASE CUTLASS_PATH=/home/psk6950/cutlass PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=${FJSRC:-/home/psk6950/fj-bg4/src}:$ENG:$FJDEPS FOLDJET_CONFIG=$(f=$(mktemp); printf "[runtime]\noff = [%s]\n" "$(printf "\"%s\", " $(echo "${OFFARM:-}" | tr , " ") | sed "s/, \$//")" > $f; echo $f)
cd $U
for n in "$@"; do
  out=$O/out/seed_${SLURM_JOB_ID}${OFFARM}_N${n}_$((++k)); rm -rf $out
  python /home/psk6950/fj-bg4-scratch/cli_run2.py run $U/example/vanilla_protein/1g13prot.yaml --output $out --cache $C --num_designs $n --diffusion_batch_size 10 --devices 1 --budget 10 --config analysis esmfold2_metrics=false --steps ${STEPS:-design} ${EXTRA:-} > $out.log 2>&1
  echo "N=$n rc=$? designs=$(ls $out/intermediate_designs/*.cif 2>/dev/null | wc -l)"
done
