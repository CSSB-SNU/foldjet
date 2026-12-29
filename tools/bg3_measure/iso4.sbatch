#!/bin/bash
#SBATCH -J bg4iso
#SBATCH --account=cssb
#SBATCH --partition=h100
#SBATCH --qos=cssb_h100
#SBATCH --gres=gpu:h100:1
#SBATCH -w node01
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:25:00
#SBATCH -o /home/psk6950/fj-bg4-scratch/logs/%x_%j.log
# usage: sbatch iso.sbatch SRC_OUTDIR STEP [OFF]   nsys-profile ONE step on a copy of a finished run (no earlier forks in the process)
O=/home/psk6950/fj-bg4-scratch
BASE=/home/psk6950/miniworld-engine/.pixi/envs/default
ENV=/home/psk6950/boltzgen-env; U=/home/psk6950/boltzgen-upstream/upstream; C=/home/psk6950/boltzgen-cache
FJDEPS=/home/psk6950/foldjet-design-wt/rfd4-mod-run/fjdeps
ENG=/home/psk6950/eng-util/src
export PATH=$ENV/bin:$BASE/bin:$PATH LD_LIBRARY_PATH=$BASE/lib CUDA_HOME=$BASE CUTLASS_PATH=/home/psk6950/cutlass PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=/home/psk6950/fj-bg4/src:$ENG:$FJDEPS FOLDJET_CONFIG=$(f=$(mktemp); printf "[runtime]\noff = [%s]\n" "$(printf "\"%s\", " $(echo "${3:-}" | tr , " ") | sed "s/, \$//")" > $f; echo $f)
UH="boltzgen.task.predict.predict:Predict.run=predict_run;boltzgen.task.predict.predict_solublempnn:PredictSolubleMPNN.run=mpnn_run;boltzgen.task.analyze.analyze:Analyze.run=analyze_run;boltzgen.model.models.boltz:Boltz.predict_step=compute"
out=$O/out/iso_$2_$SLURM_JOB_ID; cp -r $1 $out
D=$out/intermediate_designs_inverse_folded
case $2 in folding) rm -rf $D/fold_out_npz $D/refold_cif;; design_folding) rm -rf $D/fold_out_design_npz $D/refold_design_cif;; esac
cd $U
nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader,nounits -lms 100 > $O/nsys/iso_$2.smi & SM=$!
UTIL_HOOKS="$UH" nsys profile -o $O/nsys/iso_$2 --force-overwrite true -t cuda,nvtx --cuda-graph-trace=graph --cuda-event-trace=false --sample=none --cpuctxsw=none --export=sqlite python /home/psk6950/util-audit/launch.py script $O/cli_run.py run $U/example/vanilla_protein/1g13prot.yaml --output $out --cache $C --num_designs 30 --diffusion_batch_size 10 --devices 1 --budget 10 --config analysis esmfold2_metrics=false --steps $2 > $O/nsys/iso_$2.log 2>&1
echo rc=$?; kill $SM
