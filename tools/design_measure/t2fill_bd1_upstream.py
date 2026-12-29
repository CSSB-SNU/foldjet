"""Upstream BoltzDesign1 (Boltz-1, fp32) real command, design stage only, with get_distogram timed per call.
step time = time between successive get_distogram call starts (the loop host-syncs every step via .item())."""

import atexit
import os
import runpy
import statistics
import sys
import time

import torch

sys.path.insert(0, "/home/psk6950/bd1-upstream/upstream/boltz/src")
import itertools

from boltz.model.model import Boltz1

starts = []
_orig = Boltz1.get_distogram


def wrapped(self, *a, **k):
    torch.cuda.synchronize()
    starts.append(time.time())
    return _orig(self, *a, **k)


Boltz1.get_distogram = wrapped
BL = os.environ["BL"]


def report(tag):
    d = [b - a for a, b in itertools.pairwise(starts)][2:]
    pk = torch.cuda.max_memory_allocated() / 2**30
    tot = torch.cuda.get_device_properties(0).total_memory / 2**30
    if d:
        print(
            f"RESULT {tag} binder={BL} steps={len(d)} ms/step median {1e3 * statistics.median(d):.1f} spread {1e3 * (max(d) - min(d)):.1f} p10-p90 {1e3 * sorted(d)[len(d) // 10]:.1f}-{1e3 * sorted(d)[-1 - len(d) // 10]:.1f} peak_GiB {pk:.1f} limit_GiB {tot:.1f}",
            flush=True,
        )
    else:
        print(
            f"RESULT {tag} binder={BL} no completed warm steps ({len(starts)} calls) peak_GiB {pk:.1f} limit_GiB {tot:.1f} reserved_GiB {torch.cuda.max_memory_reserved() / 2**30:.1f}",
            flush=True,
        )


atexit.register(report, "exit")
sys.argv = ["boltzdesign.py"] + sys.argv[1:]
os.chdir("/home/psk6950/bd1-upstream/upstream")
sys.path.insert(0, os.getcwd())
try:
    runpy.run_path(
        "/home/psk6950/bd1-upstream/upstream/boltzdesign.py", run_name="__main__"
    )
except BaseException as e:
    print("EXC", type(e).__name__, str(e)[:300], flush=True)
