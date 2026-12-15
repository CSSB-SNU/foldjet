#!/bin/bash
# startup.sh MODEL   -- where the seconds of a one-backbone `design score` go (needs FJ_ENV FJ_ENTRY SET_PROT SET_LIG)
set -u
MODEL=$1
. "$FJ_ENV"
SET=$SET_PROT; CK=$W; [ "$MODEL" = lig ] && { SET=$SET_LIG; CK=$LW; }
f=$(ls $SET/*.pdb | head -1); O=${OUTROOT:-/tmp}/startup-$MODEL; mkdir -p $O
now() { date +%s.%N; }
t0=$(now); python -c pass; t1=$(now); echo "STARTUP python-only $(echo "$t1 - $t0" | bc)"
t0=$(now); python $FJ_ENTRY --help > /dev/null 2>&1; t1=$(now); echo "STARTUP cli-import(--help) $(echo "$t1 - $t0" | bc)"
python -X importtime $FJ_ENTRY --help 2> $O/importtime.txt > /dev/null
echo "STARTUP top imports (self+children us):"; sort -t'|' -k2 -n -r $O/importtime.txt | head -8
for i in 1 2; do
  t0=$(now); python $FJ_ENTRY design score $f --checkpoint $CK --seed 0 --out $O/x.npz > $O/run$i.json 2> $O/err$i.txt; t1=$(now)
  echo "STARTUP score-1-backbone run$i wall $(echo "$t1 - $t0" | bc)"
done
echo "STARTUP triton cache: $(du -sh ${TRITON_CACHE_DIR:-/nonexistent} 2>/dev/null | cut -f1)"
echo $f > $O/l1.txt
for i in 1 2; do
  t0=$(now); python $FJ_ENTRY design score --list $O/l1.txt --out-dir $O/b$i --checkpoint $CK --seed 0 > $O/many$i.json 2> $O/manyerr$i.txt; t1=$(now)
  echo "STARTUP many-1-backbone run$i wall $(echo "$t1 - $t0" | bc) inside-command $(grep -o '"seconds": [0-9.]*' $O/many$i.json | head -1) model-load $(grep -o '"model_load_seconds": [0-9.]*' $O/many$i.json) captures $(grep -o '"captures": [0-9]*' $O/many$i.json)"
done
