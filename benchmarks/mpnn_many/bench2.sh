#!/bin/bash
# bench2.sh CARD MODEL MODE CASE N REPS      (same arguments as bench.sh; CASE adds batched_fp32, origmulti_bf16)
#   RESULT card model mode case N rep wall_s s_per_backbone util_whole util_steady files
# util = nvidia-smi utilization.gpu every 100 ms: util_whole over the whole command, util_steady over the samples from
# 3 s after the start to 0.3 s before the end ("n/a" for a command shorter than 7 s).
# origmulti prints PARSE (the original's separate parse step, NOT in wall) and the files it produced.
# Needs FJ_ENV FJ_ENTRY SET_PROT SET_LIG OUTROOT; optional LIST_LIG (files the original parser accepts), LIGDEPS.
set -u
CARD=$1 MODEL=$2 MODE=$3 CASE=$4 N=$5 REPS=$6
. "$FJ_ENV"
SET=$SET_PROT; CK=$W
[ "$MODEL" = lig ] && { SET=$SET_LIG; CK=$LW; }
OUT=$OUTROOT/$CARD-$MODEL-$MODE-$CASE-$N
mkdir -p $OUT
if [ "$MODEL" = lig ] && [ -n "${LIST_LIG:-}" ]; then head -n $N $LIST_LIG > $OUT/list.txt; else find $SET -name "*.pdb" | sort | head -n $N > $OUT/list.txt; fi
NUM=8; [ "$MODEL" = lig ] && NUM=10
HERE=$(dirname $0)
BF=""; case $CASE in *bf16) BF="python $HERE/bf16_run.py";; *) BF="python";; esac
LP=$PYTHONPATH; [ "$MODEL" = lig ] && LP=$PYTHONPATH:${LIGDEPS:-/nonexistent}

util_start() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 100 > $OUT/util.txt 2>/dev/null & UPID=$!; }
util_stop() { kill $UPID 2>/dev/null; wait $UPID 2>/dev/null
  UW=$(awk '{s+=$1;n++} END{printf "%.1f", n?s/n:0}' $OUT/util.txt)
  US=$(awk '{v[NR]=$1} END{n=0;s=0;for(i=31;i<=NR-3;i++){s+=v[i];n++} if(NR<70)printf "n/a"; else printf "%.1f", s/n}' $OUT/util.txt); }

orig_one() {
  local f=$1
  if [ "$MODEL" = prot ]; then
    if [ "$MODE" = sample ]; then
      python $MPNN/protein_mpnn_run.py --pdb_path $f --out_folder $OUT/o --num_seq_per_target $NUM --batch_size $NUM --sampling_temp 0.1 --seed 37 --path_to_model_weights $MPNN/vanilla_model_weights --suppress_print 1 > /dev/null 2>&1
    else
      python $MPNN/protein_mpnn_run.py --pdb_path $f --out_folder $OUT/o --score_only 1 --save_score 1 --num_seq_per_target 1 --batch_size 1 --seed 37 --path_to_model_weights $MPNN/vanilla_model_weights --suppress_print 1 > /dev/null 2>&1
    fi
  else
    if [ "$MODE" = sample ]; then
      PYTHONPATH=$LP python $LIGMPNN/run.py --model_type ligand_mpnn --checkpoint_ligand_mpnn $LW --pdb_path $f --out_folder $OUT/o --number_of_batches 1 --batch_size $NUM --temperature 0.1 --seed 37 > /dev/null 2>&1
    else
      PYTHONPATH=$LP python $LIGMPNN/score.py --model_type ligand_mpnn --checkpoint_ligand_mpnn $LW --pdb_path $f --out_folder $OUT/o --autoregressive_score 1 --single_aa_score 0 --seed 37 > /dev/null 2>&1
    fi
  fi
}

for rep in $(seq 1 $REPS); do
  rm -rf $OUT/o $OUT/b; mkdir -p $OUT/o $OUT/b
  PARSE=""
  if [[ $CASE == origmulti* ]]; then  # the original's parse step is its own command: timed apart, not in wall
    p0=$(date +%s.%N)
    if [ "$MODEL" = prot ]; then
      rm -rf $OUT/sub; mkdir -p $OUT/sub; while read -r f; do ln -s $f $OUT/sub/; done < $OUT/list.txt
      python $MPNN/helper_scripts/parse_multiple_chains.py --input_path $OUT/sub --output_path $OUT/parsed.jsonl > /dev/null 2>&1
    else
      python - "$OUT/list.txt" "$OUT/multi.json" <<'PY'
import json, sys
json.dump({l.strip(): "" for l in open(sys.argv[1])}, open(sys.argv[2], "w"))
PY
    fi
    PARSE=$(awk -v a=$(date +%s.%N) -v b=$p0 'BEGIN{printf "%.1f", a-b}')
  fi
  util_start
  t0=$(date +%s.%N)
  case $CASE in
    batched)
      python $FJ_ENTRY design $MODE --list $OUT/list.txt --out-dir $OUT/b --checkpoint $CK --seed 0 ${FJ_EXTRA:-} \
        $( [ "$MODE" = sample ] && echo "--num $NUM" ) > $OUT/run.json 2> $OUT/run.err ;;
    batched_fp32)  # this package at the original's precision: the PyTorch backend, no autocast
      python $FJ_ENTRY design sample --list $OUT/list.txt --out-dir $OUT/b --checkpoint $CK --seed 0 --num $NUM \
        --backend pytorch --precision fp32 > $OUT/run.json 2> $OUT/run.err ;;
    single)
      while read -r f; do n=$(basename $f .pdb)
        if [ "$MODE" = sample ]; then python $FJ_ENTRY design sample $f --checkpoint $CK --num $NUM --seed 0 --out $OUT/b/$n.fa > /dev/null 2>> $OUT/run.err
        else python $FJ_ENTRY design score $f --checkpoint $CK --seed 0 --out $OUT/b/$n.npz > /dev/null 2>> $OUT/run.err; fi
      done < $OUT/list.txt ;;
    orig) while read -r f; do orig_one $f; done < $OUT/list.txt ;;
    origmulti|origmulti_bf16)
      if [ "$MODEL" = prot ]; then
        if [ "$MODE" = sample ]; then
          $BF $MPNN/protein_mpnn_run.py --jsonl_path $OUT/parsed.jsonl --out_folder $OUT/o --num_seq_per_target $NUM --batch_size $NUM --sampling_temp 0.1 --seed 37 --path_to_model_weights $MPNN/vanilla_model_weights --suppress_print 1 > $OUT/orig.out 2>&1
        else
          $BF $MPNN/protein_mpnn_run.py --jsonl_path $OUT/parsed.jsonl --out_folder $OUT/o --score_only 1 --save_score 1 --num_seq_per_target 1 --batch_size 1 --seed 37 --path_to_model_weights $MPNN/vanilla_model_weights --suppress_print 1 > $OUT/orig.out 2>&1
        fi
      else
        if [ "$MODE" = sample ]; then
          PYTHONPATH=$LP $BF $LIGMPNN/run.py --model_type ligand_mpnn --checkpoint_ligand_mpnn $LW --pdb_path_multi $OUT/multi.json --out_folder $OUT/o --number_of_batches 1 --batch_size $NUM --temperature 0.1 --seed 37 > $OUT/orig.out 2>&1
        else
          PYTHONPATH=$LP $BF $LIGMPNN/score.py --model_type ligand_mpnn --checkpoint_ligand_mpnn $LW --pdb_path_multi $OUT/multi.json --out_folder $OUT/o --autoregressive_score 1 --single_aa_score 0 --seed 37 > $OUT/orig.out 2>&1
        fi
      fi ;;
  esac
  t1=$(date +%s.%N)
  util_stop
  wall=$(awk -v a=$t1 -v b=$t0 'BEGIN{printf "%.3f", a-b}')
  files=$(find $OUT/b $OUT/o -type f \( -name '*.fa' -o -name '*.npz' -o -name '*.pt' -o -name '*.npy' \) 2>/dev/null | wc -l)
  [ -s $OUT/b/summary.tsv ] && files=$(awk -F'\t' 'NR>1&&$4=="ok"' $OUT/b/summary.tsv | wc -l)
  echo "RESULT $CARD $MODEL $MODE $CASE $N $rep $wall $(awk -v w=$wall -v n=$N 'BEGIN{printf "%.4f", w/n}') $UW $US $files parse=${PARSE:--}" | tee -a $OUTROOT/results2.txt
  if [[ $CASE == batched* ]] && [ -s $OUT/run.json ]; then
    echo "EVENTS $CARD $MODEL $MODE $CASE $N $rep $(tr -d '\n ' < $OUT/run.json | grep -o '"timing":{[^}]*}')" | tee -a $OUTROOT/events2.txt
  fi
done
