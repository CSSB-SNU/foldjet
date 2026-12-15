#!/bin/bash
# The body of a cssb GPU job.   card_job.sh CARD GPUKEY STAGE "cases"
#   CARD    tag in the output (A5000 | A6000)       GPUKEY  table name (a5000_sm86 | a6000_sm86)
#   STAGE   tune+measure | measure    ("tune+measure": pretune the 256-residue shapes, take the new keys, then run the cases)
#   cases   "model mode case N reps;..." (bench2.sh arguments)
set -u
CARD=$1 GPUKEY=$2 STAGE=$3 CASES=$4
D=$HOME/mpnn4
. $D/env5.sh
export LIGDEPS=$HOME/mpnn_sample/ligand_deps
cd $D
nvidia-smi --query-gpu=name --format=csv,noheader
if [ "$STAGE" = "tune+measure" ]; then
  rm -rf pt_$CARD; mkdir -p pt_$CARD/prot pt_$CARD/lig
  python fj/benchmarks/mpnn_many/pretune_many.py pt_$CARD/prot $W set_p256 mpnn-many-prot 2>&1 | grep -E "new keys|Error|Traceback"
  python fj/benchmarks/mpnn_many/pretune_many.py pt_$CARD/lig $LW set_l256 mpnn-many-lig 2>&1 | grep -E "new keys|Error|Traceback"
  rm -rf eng5m; cp -r eng5 eng5m
  PYTHONPATH=$D/fj/src:$D/eng5m/src:$HOME/mpnn_sample/ligand_deps python -m foldjet_engine.kernels._pretune --merge --run pt_$CARD/prot --run pt_$CARD/lig 2>&1 | tail -3
  python fj/benchmarks/mpnn_many/add_only.py $D/eng5m/src/foldjet_engine/kernels $D/eng5/src/foldjet_engine/kernels $GPUKEY | tail -3
  tar czf $D/tables_$CARD.tgz -C $D/eng5/src/foldjet_engine/kernels $(cd $D/eng5/src/foldjet_engine/kernels; ls -d */configs/$GPUKEY.json)
fi
python fj/benchmarks/mpnn_many/lig_ok.py set_l256 lig_ok256.txt 2>&1 | tail -1
export LIST_LIG=$D/lig_ok256.txt
export FJ_ENV=$D/env5.sh FJ_ENTRY=$D/entry.py SET_PROT=$D/set_p256 SET_LIG=$D/set_l256 OUTROOT=$D/out/$CARD
mkdir -p $OUTROOT
IFS=';' read -ra LIST <<< "$CASES"
for c in "${LIST[@]}"; do set -- $c; bash $D/fj/benchmarks/mpnn_many/bench2.sh $CARD $1 $2 $3 $4 $5 > /dev/null 2>&1; done
if [ "$STAGE" = "tune+measure" ]; then
  echo "== refcheck prot"; python fj/benchmarks/mpnn_many/refcheck.py set_p256 $W 64 32 2>&1 | grep -E "rms|NLL|dNLL"
  echo "== refcheck lig";  python fj/benchmarks/mpnn_many/refcheck.py set_l256 $LW 64 24 2>&1 | grep -E "rms|NLL|dNLL"
fi
cat $OUTROOT/results2.txt
cat $OUTROOT/events2.txt 2>/dev/null
echo finished
