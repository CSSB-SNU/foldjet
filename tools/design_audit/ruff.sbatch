#!/bin/bash
#SBATCH -J kaud_ruff -p h100 --qos=normal_h100 --gres=gpu:h100:1 --time=00:05:00 --cpus-per-task=2 --mem=8G
#SBATCH -o /home/psk6950/kw-aud/logs/%x_%j.log
# ruff error counts of the audited files: the HEAD copy (BASE dir, `git show HEAD:<file>`) against the worktree's, same config
PY=/home/psk6950/foldjet/.pixi/envs/default/bin/python; W=/home/psk6950/kw-aud/foldjet
cd $W
for f in rfd4/core.py report.py; do
  n=$(basename $f); cp $BASE/$n src/foldjet/design/${n%.py}_base.py
  echo "$f base: $($PY -m ruff check src/foldjet/design/${n%.py}_base.py 2>&1 | grep -E 'Found|All checks') | now: $($PY -m ruff check src/foldjet/design/$f 2>&1 | grep -E 'Found|All checks')"
  rm -f src/foldjet/design/${n%.py}_base.py
done
