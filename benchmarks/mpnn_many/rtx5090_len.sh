#!/bin/bash
# usage: rtx5090_len.sh LEN "prot sample batched 64 5;..."   LEN = 256 | 512: the N=64 sets of that length (set_p$LEN, set_l$LEN)
cd ~/mwe/design/many
export LIGDEPS=$HOME/mwe/design/ligand_deps
export FJ_ENV=$PWD/env5.sh FJ_ENTRY=$PWD/entry.py SET_PROT=$PWD/set_p$1 SET_LIG=$PWD/set_l$1 OUTROOT=$PWD/out/len$1
mkdir -p $OUTROOT
unset LIST_LIG
IFS=';' read -ra CASES <<< "$2"
for c in "${CASES[@]}"; do set -- $c; ~/mwe/gpu.sh ${WINDOW:-3000} bash fj/benchmarks/mpnn_many/bench2.sh 5090 $1 $2 $3 $4 $5 > /dev/null 2>&1; done
echo finished
