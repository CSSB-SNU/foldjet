#!/bin/bash
#SBATCH -J kaud_hall -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:25:00 --cpus-per-task=8 --mem=96G
#SBATCH -o /home/psk6950/kw-aud/logs/%x_%j.log
# Backend census of the three FoldJet-native hallucination commands on an H100: the unified backend line ("<model>: backends: ...")
# and every "refuses a call" warning (a cuda refusal that the engine ladder serves from Triton or pytorch), over the first minutes of
# one design each. The run is killed by timeout once the first steps have run; only the startup lines are read.
W=/home/psk6950/kw-aud/foldjet; E=/home/psk6950/kw-aud/engine
PIXI=/home/psk6950/foldjet/.pixi/envs/default
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
CK=/home/psk6950/.cache/foldforge/checkpoints
FJCFG=$(mktemp); printf "[paths]\ncheckpoint_dir = \"%s\"\n" "$CK" > $FJCFG; export FOLDJET_CONFIG=$FJCFG
export PATH=$PIXI/bin:/usr/bin:/bin LD_LIBRARY_PATH=$PIXI/lib CUDA_HOME=$PIXI
L=/home/psk6950/kw-aud/logs/census_$SLURM_JOB_ID; mkdir -p $L
echo "node $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) FJ=$(git -C $W log -1 --format=%h) E=$(git -C $E log -1 --format=%h)"
CLI='import sys; from foldjet.cli import console; sys.exit(console())'
PYTHONPATH=$W/src:$E/src:/home/psk6950/bd1-upstream/upstream:/home/psk6950/util-audit/idle5/extra timeout 420 python -c "$CLI" design hallucinate boltzdesign1 \
  --target /home/psk6950/util-audit/idle5/pdl1.yaml --binder-length 100 --weights /home/psk6950/.cache/foldforge/checkpoints/boltz2/boltz2.miniworld.pt --ccd /home/psk6950/bd1-cache/ccd.pkl \
  --out $L/bd1 --num-designs 1 --seed 0 --recycles 0 > $L/bd1.log 2>&1
echo "bd1 rc=$?"
[ -n "$ONLY_BD1" ] && { grep -E "backends:|refuses a call|riton" $L/bd1.log | cut -c1-600 | sort | uniq -c; exit 0; }
PYTHONPATH=$W/src:$E/src timeout 420 python -c "$CLI" design hallucinate ef2inv --target /home/psk6950/pxdesign-upstream/upstream/examples/5o45.cif --chain A \
  --binder-length 60 --weights $CK/esmfold2-fast/esmfold2_fast.miniworld.pt --esmc /home/psk6950/esmc-6b --ccd /home/psk6950/ef2-release/ccd.pkl \
  --out $L/ef2 --num-designs 1 --seed 0 > $L/ef2.log 2>&1
echo "ef2 rc=$?"
for f in bd1 ef2; do echo "== $f"; grep -E "backends:|refuses a call|Triton|triton" $L/$f.log | cut -c1-600 | sort | uniq -c | head -40; done
