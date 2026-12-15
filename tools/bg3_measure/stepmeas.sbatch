#!/bin/bash
#SBATCH -J bg4step
#SBATCH --account=cssb
#SBATCH --partition=h100
#SBATCH --qos=cssb_h100
#SBATCH --gres=gpu:h100:1
#SBATCH -w node01
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:25:00
#SBATCH -o /home/psk6950/fj-bg4-scratch/logs/%x_%j.log
# usage: sbatch stepmeas.sbatch SRC_OUTDIR STEP ARM...   like ifstep.sbatch for any one step (folding, design_folding, inverse_folding), stack samples WITH line numbers
O=/home/psk6950/fj-bg4-scratch
BASE=/home/psk6950/miniworld-engine/.pixi/envs/default
ENV=/home/psk6950/boltzgen-env; U=/home/psk6950/boltzgen-upstream/upstream; C=/home/psk6950/boltzgen-cache
FJDEPS=/home/psk6950/foldjet-design-wt/rfd4-mod-run/fjdeps
ENG=/home/psk6950/eng-util/src
export PATH=$ENV/bin:$BASE/bin:$PATH LD_LIBRARY_PATH=$BASE/lib CUDA_HOME=$BASE CUTLASS_PATH=/home/psk6950/cutlass PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=${FJSRC:-/home/psk6950/fj-bg4/src}:$ENG:$FJDEPS
SRC=$1; STEP=$2; shift 2
N=$(ls $SRC/intermediate_designs/*.cif | wc -l)
k=0
for arm in "$@"; do
  k=$((k+1)); out=$O/out/${STEP}_${arm}_${SLURM_JOB_ID}_$k; rm -rf $out; cp -r $SRC $out; rm -rf $out/${STEP_CLEAN:-nothing}
  export FOLDJET_OFF=; export FOLDJET_WRITERS=2; export FOLDJET_IF_WORKERS=4; case $arm in nograph) export FOLDJET_OFF=ifgraph;; noacpu) export FOLDJET_OFF=analysiscpus;; nobn) export FOLDJET_OFF=batchednoise;; w[0-9]*) export FOLDJET_WRITERS=${arm#w};; if[0-9]*) export FOLDJET_IF_WORKERS=${arm#if};; esac
  cd $U
  nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader,nounits -lms 100 > $O/out/${STEP}_${arm}_${SLURM_JOB_ID}_$k.smi & SM=$!
  a=$(date +%s.%N)
  PYTHONPATH=/home/psk6950/fj-bg3-scratch:$PYTHONPATH STAMPS=$out.jsonl STAMP_HOOKS="boltzgen.task.predict.predict:Predict.run=predict_run;boltzgen.task.predict.predict_solublempnn:PredictSolubleMPNN.run=mpnn_run" STAMP_SAMPLER=$out.samp python /home/psk6950/fj-bg4/tools/bg3_measure/stamp_lines.py /home/psk6950/fj-bg3-scratch/cli_run.py run $U/example/vanilla_protein/1g13prot.yaml --output $out --cache $C --num_designs $N --diffusion_batch_size 10 --devices 1 --budget 10 --config analysis esmfold2_metrics=false --steps $STEP > $out.log 2>&1
  rc=$?; b=$(date +%s.%N); kill $SM
  echo "arm=$arm run=$k rc=$rc wall=$(awk "BEGIN{print $b-$a}") designs=$N"
  grep -h IFCHECK $out.log
  awk -F, '{n++; s+=100-$2; if($2<=5)z++} END{print "smi samples",n,"mean idle % (100-util)", s/n, "samples at <=5%:", 100*z/n}' $O/out/${STEP}_${arm}_${SLURM_JOB_ID}_$k.smi
done
