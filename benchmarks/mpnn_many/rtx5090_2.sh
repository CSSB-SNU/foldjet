#!/bin/bash
# usage: rtx5090_2.sh "prot sample batched 512 5;..."  (one GPU window per case; results in out/bench/results2.txt)
cd ~/mwe/design/many
export LIGDEPS=$HOME/mwe/design/ligand_deps
export FJ_ENV=$PWD/${ENVFILE:-env5.sh} FJ_ENTRY=$PWD/entry.py SET_PROT=$PWD/set_all SET_LIG=$PWD/set_lig OUTROOT=${OUTROOT:-$PWD/out/bench}
[ -s $PWD/lig_ok.txt ] && export LIST_LIG=$PWD/lig_ok.txt
IFS=';' read -ra CASES <<< "$1"
for c in "${CASES[@]}"; do set -- $c; ~/mwe/gpu.sh ${WINDOW:-3000} bash ${FJDIR:-fj}/benchmarks/mpnn_many/bench2.sh 5090 $1 $2 $3 $4 $5 > /dev/null 2>&1; done
echo finished
