"""cal_pipe_ab.py DIR [--q 1 2 8 16] [--reps 7] [--ckpt CKPT] [--limit N]: the run loop of ``design sample --model caliby`` over the structures of DIR,
same process, alternating the two loops: one backbone at a time (``Plan.overlap=False``: the former behaviour) and the next backbone enqueued before the
previous is waited for (``overlap=True``). Times the loop only (files are written to a scratch directory); first rep (graph captures) and second dropped.
Also checks that both write the same FASTA files."""

import argparse
import hashlib
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from foldjet.models.design.models.caliby import generate
from foldjet.models.design.models.caliby import run as caliby_run
from foldjet.models.design.shared.inputs import Options
from foldjet.models.design.shared.structure import read_structure

p = argparse.ArgumentParser()
p.add_argument("directory")
p.add_argument("--q", type=int, nargs="+", default=[1, 2, 8, 16])
p.add_argument("--reps", type=int, default=7)
p.add_argument("--ckpt", default=None)
p.add_argument("--limit", type=int, default=0)
a = p.parse_args()
files = sorted(Path(a.directory).glob("*.pdb"))
files = files[: a.limit] if a.limit else files
structures = [(f.stem, read_structure(f)) for f in files]
model = generate.load_model(
    a.ckpt, device="cuda", precision="fp32", random_seed=0 if a.ckpt is None else None
)
print(
    f"{a.directory}: {len(structures)} backbones {sorted({len(s.sequence) for _, s in structures})} residues, {torch.cuda.get_device_name()}",
    flush=True,
)


class Table:
    def add(self, row: dict) -> None:
        pass


def loop(q: int, overlap: bool, out: Path) -> float:
    plan = caliby_run.Plan(seed=37, num=q, overlap=overlap)
    writer = ThreadPoolExecutor(1)
    sink = caliby_run.Sink(Table(), writer, out, plan, 0)
    pipe = caliby_run.Overlap(model, plan, (), sink)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for index, (name, structure) in enumerate(structures):
        pipe.submit(index, name, name, structure, Options())
    pipe.flush()
    sink.wait()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    writer.shutdown()
    return wall


def digest(out: Path) -> str:
    return hashlib.sha256(
        b"".join(f.read_bytes() for f in sorted(out.glob("*.fa")))
    ).hexdigest()[:12]


for q in a.q:
    times: dict[bool, list[float]] = {False: [], True: []}
    same = True
    for rep in range(a.reps):
        sums = {}
        for overlap in (False, True):
            with tempfile.TemporaryDirectory() as d:
                times[overlap].append(loop(q, overlap, Path(d)))
                sums[overlap] = digest(Path(d))
        same &= sums[False] == sums[True]
    s, o = times[False][2:], times[True][2:]
    print(
        f"Q={q:<3} serial {statistics.median(s):.3f} s [{min(s):.3f}-{max(s):.3f}]  overlap {statistics.median(o):.3f} s [{min(o):.3f}-{max(o):.3f}]  "
        f"overlap/serial {statistics.median(s) / statistics.median(o):.3f}x  identical files {same}  ({len(s)} warm reps)",
        flush=True,
    )
