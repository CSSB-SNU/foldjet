#!/bin/bash
# repro2.sh MODEL MODE   (needs FJ_ENV FJ_ENTRY SET_PROT SET_LIG OUTROOT, optional LIST_LIG)
# Runs the first 1, 2, 8 and 64 backbones (same --seed) and compares, byte for byte, every backbone's
# output file (.fa / .npz) with the one of the 64-backbone run; plus the same --seed twice (8 backbones).
set -u
MODEL=$1 MODE=$2
. "$FJ_ENV"
SET=$SET_PROT; CK=$W; NUM=8
[ "$MODEL" = lig ] && { SET=$SET_LIG; CK=$LW; NUM=10; }
OUT=$OUTROOT/repro2-$MODEL-$MODE; rm -rf $OUT; mkdir -p $OUT
if [ "$MODEL" = lig ] && [ -n "${LIST_LIG:-}" ]; then head -n 64 $LIST_LIG > $OUT/all.txt; else ls $SET/*.pdb | sort | head -n 64 > $OUT/all.txt; fi
extra=""; [ "$MODE" = sample ] && extra="--num $NUM"
run() { n=$1 l=$2; python $FJ_ENTRY design $MODE --list $l --out-dir $OUT/$n --tables-dir $OUT/$n/t --checkpoint $CK --seed 0 $extra > $OUT/$n.json 2> $OUT/$n.err; }
for n in 1 2 8 64; do head -n $n $OUT/all.txt > $OUT/l$n.txt; run n$n $OUT/l$n.txt; done
run rep8 $OUT/l8.txt
files() { for b in $(cat $1); do n=$(basename $b); echo ${n%.*}; done; }
cmpset() {  # run-dir list-of-names
  same=0; tot=0
  for n in $(files $2); do
    for g in $n.fa t/$n.npz; do
      [ -e $OUT/n64/$g ] || continue
      tot=$((tot+1)); cmp -s $OUT/$1/$g $OUT/n64/$g && same=$((same+1))
    done
  done; echo "$same/$tot files identical to the 64-run"
}
for n in 1 2 8; do echo "REPRO2 $MODEL $MODE $n backbones vs 64: $(cmpset n$n $OUT/l$n.txt)"; done
echo "REPRO2 $MODEL $MODE seed twice (8): $(cmpset rep8 $OUT/l8.txt | sed 's/ to the 64-run//')"
