#!/bin/bash
# usage: TAG=su_ptrain MODEL=protein MODE=train row_stepu.sh   (7 reps x L in 256 384 512, 20 s loop each)
TAG=${TAG:?}
. "$(dirname "$0")/lib.sh"
: > "$LOGS/$TAG.times"
cd "$M/work"
declare -A B=([256]=39 [384]=26 [512]=20)
start_smi
for i in $(seq 0 6); do
  for L in 256 384 512; do
    run L$L "$i" python "$(dirname "$0")/stepu.py" --model "$MODEL" --mode "$MODE" --length $L --samples ${B[$L]} --seconds ${SECONDS_LOOP:-20}
  done
done
stop_smi
echo "${TAG}_DONE"
