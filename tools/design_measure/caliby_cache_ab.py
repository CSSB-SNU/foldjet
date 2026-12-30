"""caliby_cache_ab.py STRUCTURE [--q 1 2 8 32] [--calls 6] [--reps 7] [--ckpt CKPT]: Caliby graph reuse across calls, same process, alternating.

A session of ``--calls`` consecutive ``generate`` calls on one structure (different seeds, so different samples, the same shape) under three policies:
``eager`` (graph=False), ``capture`` (a graph captured by every call, the former behaviour: ``GRAPH_CACHE`` off, every Q) and ``cache`` (kept graphs: the
first call of a shape captures, later calls bind their model into the kept block). Reps alternate the policies; the cache policy's cache is cleared before
rep 0 only, so rep 0 is its cold session and reps 2+ the warm ones (a long design run). Also checks that cache == capture == eager draw the same sequences."""

import argparse
import statistics
import time

import torch

from foldjet.models.design.models.caliby import generate, sampler
from foldjet.models.design.shared.structure import read_structure

p = argparse.ArgumentParser()
p.add_argument("structure")
p.add_argument("--q", type=int, nargs="+", default=[1, 2, 8, 32])
p.add_argument("--calls", type=int, default=6)
p.add_argument("--reps", type=int, default=7)
p.add_argument("--ckpt", default=None)
a = p.parse_args()
structure = read_structure(a.structure)
model = (
    generate.load_model(a.ckpt, device="cuda", precision="fp32", random_seed=0)
    if a.ckpt is None
    else generate.load_model(a.ckpt, device="cuda", precision="fp32")
)
generate.graph_limit = lambda device: (
    10**9
)  # the policies are forced by the flags below, not by the limit
print(
    f"{a.structure}: {len(structure.sequence)} residues, {torch.cuda.get_device_name()}",
    flush=True,
)


def session(q: int, policy: str) -> tuple[float, list[str]]:
    sampler.GRAPH_CACHE = policy == "cache"
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    seqs = []
    for c in range(a.calls):
        seqs += [
            d.sequence
            for d in generate.generate(
                model, structure, sequences=q, seed=c, graph=policy != "eager"
            )
        ]
    torch.cuda.synchronize()
    return time.perf_counter() - t0, seqs


for q in a.q:
    sampler.clear_graph_cache()
    times: dict[str, list[float]] = {"eager": [], "capture": [], "cache": []}
    out: dict[str, list[str]] = {}
    for rep in range(a.reps):
        for policy in ("eager", "capture", "cache"):
            t, out[policy] = session(q, policy)
            times[policy].append(t)
    same = out["eager"] == out["capture"] == out["cache"]
    row = [f"Q={q:<3} {a.calls} calls/session  identical sequences {same}"]
    for policy in ("eager", "capture", "cache"):
        w = times[policy][2:]
        row.append(f"{policy} {statistics.median(w):.3f} s [{min(w):.3f}-{max(w):.3f}]")
    cold = times["cache"][0]
    row.append(f"cache cold session {cold:.3f} s")
    e, c, k = (statistics.median(times[x][2:]) for x in ("eager", "capture", "cache"))
    row.append(f"cache/eager {e / k:.2f}x cache/capture {c / k:.2f}x")
    print("  ".join(row), flush=True)
