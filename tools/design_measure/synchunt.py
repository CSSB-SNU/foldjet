"""Where does a BoltzGen training micro-batch synchronise with the host?
torch.cuda.set_sync_debug_mode over 3 warm micro-batches, counted by python call site.
python synchunt.py run_train.py ..."""

import collections
import os
import runpy
import sys
import traceback
import warnings

import torch
from boltzgen.model.models import boltz as B

START, N = 40, 3
cnt = [0]
sites = collections.Counter()


def show(message, category, filename, lineno, file=None, line=None):
    st = traceback.extract_stack()
    fr = [
        f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}"
        for f in st
        if "site-packages/torch/" not in f.filename
        and "pytorch_lightning" not in f.filename
    ][-3:]
    sites[(str(message)[:60], " < ".join(reversed(fr)))] += 1


warnings.showwarning = show
orig = B.Boltz.training_step


def step(self, batch, batch_idx):
    cnt[0] += 1
    on = START <= cnt[0] < START + N
    if cnt[0] == START:
        warnings.simplefilter("always")
        torch.cuda.synchronize()
    if on:
        torch.cuda.set_sync_debug_mode("warn")
    try:
        return orig(self, batch, batch_idx)
    finally:
        torch.cuda.set_sync_debug_mode("default")
        if cnt[0] == START + N - 1:
            for (m, s), c in sorted(sites.items(), key=lambda x: -x[1])[:40]:
                print(f"SYNC {c / N:6.1f}/mb  {m}  {s}", flush=True)


B.Boltz.training_step = step
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
