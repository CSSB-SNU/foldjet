"""cal_sync.py STRUCTURE [--q 8]: every host<->device synchronisation inside one Caliby ``generate`` call (torch's sync debug mode), by source line.

Random-init weights; the first call (graph capture) is run unrecorded. Prints each distinct sync with its call chain's innermost foldjet frames and
how often it fired, so the part of a call that blocks the host before the next backbone's work is enqueued can be seen."""

import argparse
import collections
import traceback
import warnings

import torch

from foldjet.models.design.models.caliby import generate
from foldjet.models.design.shared.structure import read_structure

p = argparse.ArgumentParser()
p.add_argument("structure")
p.add_argument("--q", type=int, default=8)
a = p.parse_args()
structure = read_structure(a.structure)
model = generate.load_model(None, device="cuda", precision="fp32", random_seed=0)
generate.generate(model, structure, sequences=a.q, seed=0)
torch.cuda.synchronize()
seen: collections.Counter = collections.Counter()


def hook(message, category, filename, lineno, file=None, line=None):
    frames = [
        f
        for f in traceback.extract_stack()
        if "foldjet" in f.filename and "cal_sync" not in f.filename
    ]
    seen[
        " <- ".join(
            f"{f.filename.split('foldjet/')[-1]}:{f.lineno}"
            for f in reversed(frames[-3:])
        )
    ] += 1


warnings.showwarning = hook
warnings.simplefilter("always")
torch.cuda.set_sync_debug_mode("warn")
generate.generate(model, structure, sequences=a.q, seed=1)
torch.cuda.set_sync_debug_mode(0)
torch.cuda.synchronize()
for k, n in seen.most_common():
    print(f"{n:4d}  {k}")
