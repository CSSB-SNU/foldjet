"""t2fill_step.py KIND(mosaic|boltzdesign1) BINDER_LEN : CUDA-graph step of the shared hallucination loop at the
command's own defaults (design token bucket), 8 reps x 10 steps, cold + 2nd dropped, median + spread + peak memory.
Real weights are read in place (FJ_BOLTZ2_WEIGHTS); nothing is copied."""

import dataclasses
import os
import statistics
import sys
import time
from pathlib import Path

import torch

from foldjet.design.hallucination import targets

kind, bl = sys.argv[1], int(sys.argv[2])
reps, per = 8, 10
dev = torch.device("cuda")
ckpt = Path(os.environ["FJ_BOLTZ2_WEIGHTS"])
data = Path(os.environ.get("T2_DATA", "data"))
torch.cuda.reset_peak_memory_stats()
if kind == "mosaic":
    s = targets.mosaic_setup(
        target=data / "PDL1.pdb",
        chain="A",
        binder_length=bl,
        checkpoint=ckpt,
        seed=0,
        device=dev,
        graph=False,
    )
else:
    s = targets.boltzdesign1_setup(
        target=data / "pdl1.yaml",
        binder_length=bl,
        checkpoint=ckpt,
        ccd=Path("/dev/null"),
        seed=0,
        device=dev,
        graph=False,
    )
stage = dataclasses.replace(s.stages[0], iters=10_000)
s.loop.capture(stage, stage.values(0))
s.loop.restart(0)
for i in range(3):
    s.loop.gradient_step(stage, stage.values(i))
s.loop.flush()
print("losses", [round(r.loss, 5) for r in s.loop.log], flush=True)
T = []
for _ in range(reps):
    torch.cuda.synchronize()
    t = time.time()
    for i in range(per):
        s.loop.gradient_step(stage, stage.values(10 + i), defer=True)
    s.loop.flush()
    torch.cuda.synchronize()
    T.append((time.time() - t) / per)
T = T[2:]
print(
    f"RESULT {kind} binder={bl} ms/step median {1e3 * statistics.median(T):.2f} spread {1e3 * (max(T) - min(T)):.2f} "
    f"reps {[round(1e3 * x, 2) for x in T]} peak_alloc_GiB {torch.cuda.max_memory_allocated() / 2**30:.1f} "
    f"total_GiB {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}"
)
