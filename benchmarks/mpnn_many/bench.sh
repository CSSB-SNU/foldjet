#!/bin/bash
# Real-scale timing of `foldjet design sample|score` on one card (RTX 5090 box or A5000 node).
#   bench.sh CARD MODEL MODE CASE N REPS
#     CARD  tag for the output lines (5090 | A5000)
#     MODEL prot | lig         MODE sample | score
#     CASE  batched | single | orig | origmulti       N backbones (the first N of the set, sorted by name)
# Each repetition prints   RESULT card model mode case N rep wall_s s_per_backbone gpu_util_pct files
# gpu_util_pct = mean of nvidia-smi utilization.gpu at 100 ms over the repetition (kernel-busy fraction);
# for `batched` the command's own CUDA-event busy time is printed as well (EVENTS line).
# Needs: FJ_ENV (sourced env: python, PYTHONPATH, $W $LW $MPNN $LIGMPNN), SET_PROT, SET_LIG, OUTROOT.
set -u
CARD=$1 MODEL=$2 MODE=$3 CASE=$4 N=$5 REPS=$6
. "$FJ_ENV"
SET=$SET_PROT; CK=$W
[ "$MODEL" = lig ] && { SET=$SET_LIG; CK=$LW; }
OUT=$OUTROOT/$CARD-$MODEL-$MODE-$CASE-$N
mkdir -p $OUT
ls $SET/*.pdb | sort | head -n $N > $OUT/list.txt
NUM=8; [ "$MODEL" = lig ] && NUM=10
ENTRY=$FJ_ENTRY

util_start() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 100 > $OUT/util.txt 2>/dev/null & UPID=$!; }
util_stop() { kill $UPID 2>/dev/null; wait $UPID 2>/dev/null; awk '{s+=$1;n++} END{printf "%.1f", n?s/n:0}' $OUT/util.txt; }

one_original() {  # one structure per process, the original's own runner
  local f=$1
  if [ "$MODEL" = prot ]; then
    if [ "$MODE" = sample ]; then
      python $MPNN/protein_mpnn_run.py --pdb_path $f --out_folder $OUT/o --num_seq_per_target $NUM --batch_size $NUM --sampling_temp 0.1 --seed 37 --path_to_model_weights $MPNN/vanilla_model_weights --suppress_print 1 > /dev/null 2>&1
    else
      python $MPNN/protein_mpnn_run.py --pdb_path $f --out_folder $OUT/o --score_only 1 --save_score 1 --path_to_fasta "" --num_seq_per_target 1 --batch_size 1 --seed 37 --path_to_model_weights $MPNN/vanilla_model_weights --suppress_print 1 > /dev/null 2>&1
    fi
  else
    if [ "$MODE" = sample ]; then
      PYTHONPATH=$PYTHONPATH:${LIGDEPS:-/nonexistent} python $LIGMPNN/run.py --model_type ligand_mpnn --checkpoint_ligand_mpnn $LW --pdb_path $f --out_folder $OUT/o --number_of_batches 1 --batch_size $NUM --temperature 0.1 --seed 37 > /dev/null 2>&1
    else
      PYTHONPATH=$PYTHONPATH:${LIGDEPS:-/nonexistent} python $LIGMPNN/score.py --model_type ligand_mpnn --checkpoint_ligand_mpnn $LW --pdb_path $f --out_folder $OUT/o --autoregressive_score 1 --single_aa_score 0 --seed 37 > /dev/null 2>&1
    fi
  fi
}

for rep in $(seq 1 $REPS); do
  rm -rf $OUT/o $OUT/b; mkdir -p $OUT/o $OUT/b
  util_start
  t0=$(date +%s.%N)
  case $CASE in
    batched)
      python $ENTRY design $MODE --list $OUT/list.txt --out-dir $OUT/b --checkpoint $CK --seed 0 \
        $( [ "$MODE" = sample ] && echo "--num $NUM" ) > $OUT/run.json 2> $OUT/run.err ;;
    single)
      while read -r f; do
        n=$(basename $f .pdb)
        if [ "$MODE" = sample ]; then
          python $ENTRY design sample $f --checkpoint $CK --num $NUM --seed 0 --out $OUT/b/$n.fa > /dev/null 2>> $OUT/run.err
        else
          python $ENTRY design score $f --checkpoint $CK --seed 0 --out $OUT/b/$n.npz > /dev/null 2>> $OUT/run.err
        fi
      done < $OUT/list.txt ;;
    orig)
      while read -r f; do one_original $f; done < $OUT/list.txt ;;
    origmulti)  # the original's own many-backbone mode (one process, no batching across backbones)
      if [ "$MODEL" = prot ]; then
        rm -rf $OUT/sub; mkdir -p $OUT/sub; while read -r f; do ln -s $f $OUT/sub/; done < $OUT/list.txt
        python $MPNN/helper_scripts/parse_multiple_chains.py --input_path $OUT/sub --output_path $OUT/parsed.jsonl > /dev/null 2>&1
        python $MPNN/protein_mpnn_run.py --jsonl_path $OUT/parsed.jsonl --out_folder $OUT/o --num_seq_per_target $NUM --batch_size $NUM --sampling_temp 0.1 --seed 37 --path_to_model_weights $MPNN/vanilla_model_weights --suppress_print 1 > /dev/null 2>&1
      else
        python - "$OUT/list.txt" "$OUT/multi.json" <<'PY'
import json, sys
json.dump({l.strip(): "" for l in open(sys.argv[1])}, open(sys.argv[2], "w"))
PY
        PYTHONPATH=$PYTHONPATH:${LIGDEPS:-/nonexistent} python $LIGMPNN/run.py --model_type ligand_mpnn --checkpoint_ligand_mpnn $LW --pdb_path_multi $OUT/multi.json --out_folder $OUT/o --number_of_batches 1 --batch_size $NUM --temperature 0.1 --seed 37 > /dev/null 2>&1
      fi ;;
  esac
  t1=$(date +%s.%N)
  util=$(util_stop)
  wall=$(awk -v a=$t1 -v b=$t0 'BEGIN{printf "%.3f", a-b}')
  files=$(find $OUT/b $OUT/o -type f \( -name '*.fa' -o -name '*.npz' -o -name '*.pt' \) 2>/dev/null | wc -l)
  echo "RESULT $CARD $MODEL $MODE $CASE $N $rep $wall $(awk -v w=$wall -v n=$N 'BEGIN{printf "%.4f", w/n}') $util $files" | tee -a $OUTROOT/results.txt
  if [ $CASE = batched ] && [ -s $OUT/run.json ]; then
    echo "EVENTS $CARD $MODEL $MODE $N $rep $(tr -d '\n ' < $OUT/run.json | grep -o '"timing":{[^}]*}')"
  fi
done
