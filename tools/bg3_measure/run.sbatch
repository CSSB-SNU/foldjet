#!/bin/bash
#SBATCH -J bg3
#SBATCH --account=cssb
#SBATCH --partition=h100
#SBATCH --qos=cssb_h100
#SBATCH --gres=gpu:h100:1
#SBATCH -w node01
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:25:00
#SBATCH -o /home/psk6950/fj-bg3-scratch/logs/%x_%j.log
# usage: sbatch run.sbatch MODE CELL...    MODE plain|stamp|nsys ; CELL = N:ARM  (ARM = a worktree key: base|new, or a runtime.off list after "off=")
# env FJ_base / FJ_new = src dirs
O=/home/psk6950/fj-bg3-scratch
BASE=/home/psk6950/miniworld-engine/.pixi/envs/default
ENV=/home/psk6950/boltzgen-env; U=/home/psk6950/boltzgen-upstream/upstream; C=/home/psk6950/boltzgen-cache
FJDEPS=/home/psk6950/foldjet-design-wt/rfd4-mod-run/fjdeps
ENG=/home/psk6950/eng-util/src
export PATH=$ENV/bin:$BASE/bin:$PATH LD_LIBRARY_PATH=$BASE/lib CUDA_HOME=$BASE CUTLASS_PATH=/home/psk6950/cutlass PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
MODE=$1; shift
UH="boltzgen.task.predict.predict:Predict.run=predict_run;boltzgen.task.predict.predict_solublempnn:PredictSolubleMPNN.run=mpnn_run;boltzgen.task.analyze.analyze:Analyze.run=analyze_run;boltzgen.task.filter.filter:Filter.run=filter_run;boltzgen.model.models.boltz:Boltz.predict_step=compute;boltzgen.task.predict.writer:DesignWriter.write_on_batch_end=writer;boltzgen.task.predict.writer:FoldingWriter.write_on_batch_end=writer_fold;boltzgen.cli.boltzgen:configure_command=configure"
HOOKS="foldjet.design.generation.driver:generate=generate;boltzgen.cli.boltzgen:configure_command=configure;boltzgen.cli.boltzgen:execute_command=execute;boltzgen.task.predict.predict:Predict.run=predict_run;boltzgen.task.predict.predict_solublempnn:PredictSolubleMPNN.run=mpnn_run;boltzgen.task.analyze.analyze:Analyze.run=analyze_run;boltzgen.task.filter.filter:Filter.run=filter_run;boltzgen.model.models.boltz:Boltz.load_from_checkpoint=load_ckpt;boltzgen.model.models.boltz:Boltz.predict_step=predict_step;foldjet.design.models.boltzgen:connect=connect;foldjet.design.models.boltzgen:_Graphed._capture=capture;pytorch_lightning:Trainer.predict=trainer_predict;hydra.utils:instantiate=instantiate;boltzgen.task.predict.writer:DesignWriter.write_on_batch_end=w_design;boltzgen.task.predict.writer:FoldingWriter.write_on_batch_end=w_fold"
for c in "$@"; do
  n=${c%%:*}; arm=${c#*:}; k=$((k+1))
  fjv=FJ_${arm%%+*}; FJSRC=${!fjv:-/home/psk6950/fj-bg3/src}
  off=""; case $arm in *+off=*) off=${arm#*+off=};; esac
  name=${MODE}_${arm//[^a-zA-Z0-9]/_}_N${n}_r$k
  out=$O/out/$name-$SLURM_JOB_ID; rm -rf $out
  export PYTHONPATH=$FJSRC:$ENG:$FJDEPS FOLDJET_CONFIG=$(f=$(mktemp); printf "[runtime]\noff = [%s]\n" "$(printf "\"%s\", " $(echo "${off:-}" | tr , " ") | sed "s/, \$//")" > $f; echo $f)
  cd $U
  args="run $U/example/vanilla_protein/1g13prot.yaml --output $out --cache $C --num_designs $n --diffusion_batch_size 10 --devices 1 --budget 10 --config analysis esmfold2_metrics=false --steps design inverse_folding design_folding folding analysis"
  nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader,nounits -lms 100 > $O/nsys/$name.smi & SM=$!
  sa=$(date '+%Y/%m/%d %H:%M:%S.%3N'); a=$(date +%s.%N)
  unset BUSY_OUT; [ -n "$BUSY" ] && export BUSY_OUT=$O/stamps/$name.busy
  case $MODE in
   plain) timeout 1500 python $O/cli_run.py $args > $O/nsys/$name.log 2>&1;;
   stamp) PYTHONPATH=$O:$PYTHONPATH STAMPS=$O/stamps/$name.jsonl STAMP_HOOKS="$HOOKS" STAMP_SAMPLER=$O/stamps/$name.samp timeout 1500 python $O/stamp.py $O/cli_run.py $args > $O/nsys/$name.log 2>&1;;
   nsys) UTIL_HOOKS="$UH" timeout 1500 nsys profile $NSYS_EXTRA -o $O/nsys/$name --force-overwrite true -t cuda,nvtx --cuda-graph-trace=${GT:-graph} --cuda-event-trace=false --sample=none --cpuctxsw=none --export=sqlite python /home/psk6950/util-audit/launch.py script $O/cli_run.py $args > $O/nsys/$name.log 2>&1;;
  esac
  rc=$?; b=$(date +%s.%N); sb=$(date '+%Y/%m/%d %H:%M:%S.%3N'); kill $SM
  python - $O/nsys/$name.smi "$sa" "$sb" <<'PY'
import sys
f,a,b=sys.argv[1:]
v=[int(l.split(',')[1]) for l in open(f) if ',' in l and a<=l.split(',')[0].strip()<=b]
print("SMI util mean %.1f%% n=%d idle %.1f%%"%(sum(v)/max(len(v),1),len(v),100-sum(v)/max(len(v),1)))
PY
  echo "RESULT $name rc=$rc wall=$(python -c "print(round($b-$a,2))") files=$(find $out -type f | wc -l) empty=$(find $out -type f -empty | wc -l) cifs=$(find $out -name '*.cif' | wc -l)"
done
echo ALLDONE
