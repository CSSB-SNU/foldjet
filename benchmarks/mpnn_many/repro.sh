#!/bin/bash
# repro.sh MODEL MODE      MODEL = prot | lig, MODE = sample | score   (needs FJ_ENV FJ_ENTRY SET_PROT SET_LIG OUTROOT, optional LIST_LIG)
# 1) the same --seed twice on 8 backbones gives byte-identical outputs
# 2) 1 backbone alone vs the same backbone first in a batch of 8 (default batching; and --exact)
set -u
MODEL=$1 MODE=$2
. "$FJ_ENV"
SET=$SET_PROT; CK=$W; NUM=8
[ "$MODEL" = lig ] && { SET=$SET_LIG; CK=$LW; NUM=10; }
OUT=$OUTROOT/repro-$MODEL-$MODE; rm -rf $OUT; mkdir -p $OUT
if [ "$MODEL" = lig ] && [ -n "${LIST_LIG:-}" ]; then head -n 8 $LIST_LIG > $OUT/l8.txt; else ls $SET/*.pdb | sort | head -n 8 > $OUT/l8.txt; fi
head -n 1 $OUT/l8.txt > $OUT/l1.txt
extra=""; [ "$MODE" = sample ] && extra="--num $NUM"
run() {  # name list [flags]
  n=$1 l=$2; shift 2
  python $FJ_ENTRY design $MODE --list $l --out-dir $OUT/$n --tables-dir $OUT/$n/t --checkpoint $CK --seed 0 $extra "$@" > $OUT/$n.json 2> $OUT/$n.err
}
run a1 $OUT/l8.txt; run a2 $OUT/l8.txt; run one $OUT/l1.txt; run ex8 $OUT/l8.txt --exact
first=$(basename $(head -n 1 $OUT/l8.txt)); first=${first%.*}
if [ "$MODE" = sample ]; then f=$first.fa; else f=t/$first.npz; fi
same() { cmp -s $1 $2 && echo identical || echo DIFFERENT; }
echo "REPRO $MODEL $MODE seed-twice(8 backbones, all files): $( diff -rq $OUT/a1 $OUT/a2 -x summary.tsv > /dev/null && echo identical || echo DIFFERENT )"
echo "REPRO $MODEL $MODE first-backbone alone vs first of 8 (default batching): $(same $OUT/one/$f $OUT/a1/$f)"
echo "REPRO $MODEL $MODE first-backbone alone vs first of 8 (--exact): $(same $OUT/one/$f $OUT/ex8/$f)"
echo "REPRO $MODEL $MODE all 8 default vs --exact: $(for b in $(cat $OUT/l8.txt); do n=$(basename $b); n=${n%.*}; g=$n.fa; [ $MODE = score ] && g=t/$n.npz; cmp -s $OUT/a1/$g $OUT/ex8/$g && echo 1 || echo 0; done | awk '{s+=$1} END{print s "/" NR " backbones identical"}')"
