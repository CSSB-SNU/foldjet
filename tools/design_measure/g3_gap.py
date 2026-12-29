"""g3_gap.py [PRECISION] [BATCHES]: where a Genie 3 batch spends host time between two graph runs (the idle gap the utilisation window sees)."""

import sys
import time
from pathlib import Path

import torch

from foldjet.design.generation.native import DesignTask
from foldjet.design.models.genie3 import backend as be
from foldjet.design.models.genie3 import sampler as sp

prec = sys.argv[1] if len(sys.argv) > 1 else "bf16"
nb = int(sys.argv[2]) if len(sys.argv) > 2 else 5
dev = torch.device("cuda")
b = be.NativeGenie3Backend()
b.load(Path.home() / "kitenv/genie3/weights/pretrained/v1", dev)
marks: dict[str, float] = {}


def timed(obj, name, label):
    fn = getattr(obj, name)

    def wrap(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        marks[label] = marks.get(label, 0.0) + (time.perf_counter() - t) * 1e3
        return out

    setattr(obj, name, wrap)


timed(be, "build_static", "build_static")
timed(sp.Run, "load", "run.load")
timed(sp.Run, "sample", "run.sample (GPU)")
timed(be, "sample_streams", "sample_streams (generator creation, lazy)")
task = DesignTask(
    name="g",
    model="genie3",
    weights=Path("."),
    out_dir=Path("."),
    num_designs=16,
    num_steps=100,
    seed=0,
    binder_min_len=100,
    binder_max_len=100,
    extra={"precision": prec},
)
for i in range(nb):
    marks.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = b.sample_batch(
        task,
        design_indices=list(range(16 * i, 16 * i + 16)),
        binder_len=100,
        bucket_len=128,
        device=dev,
        binder_lens=[100] * 16,
    )
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) * 1e3
    gpu = marks.get("run.sample (GPU)", 0.0)
    print(
        f"batch {i}: wall {wall:.0f} ms, sampling {gpu:.0f} ms, host outside sampling {wall - gpu:.0f} ms; "
        + ", ".join(f"{k} {v:.0f}" for k, v in marks.items() if "GPU" not in k),
        flush=True,
    )
