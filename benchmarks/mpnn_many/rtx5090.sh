#!/bin/bash
# usage (on the 5090 box, foreground ssh):  rtx5090.sh "prot sample batched 64 5;prot sample single 64 5"
# every case runs inside one GPU window (~/mwe/gpu.sh: lock + 16 GB cap).
cd ~/mwe/design/many
export LIGDEPS=$HOME/mwe/design/ligand_deps
export FJ_ENV=$PWD/${ENVFILE:-env.sh} FJ_ENTRY=$PWD/entry.py SET_PROT=$PWD/set_all SET_LIG=$PWD/set_lig OUTROOT=$PWD/out/bench
mkdir -p $OUTROOT
IFS=';' read -ra CASES <<< "$1"
for c in "${CASES[@]}"; do
  set -- $c
  ~/mwe/gpu.sh ${WINDOW:-1500} bash fj/benchmarks/mpnn_many/bench.sh 5090 $1 $2 $3 $4 $5 2>&1 | grep -E "RESULT|EVENTS"
done
