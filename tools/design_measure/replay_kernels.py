"""replay_kernels.py ARGS...: any design command (``foldjet ARGS``); every CUDA-graph capture made through
``foldjet.models.execution.capture_graph`` is replayed under torch.profiler (CUDA kernels only) as soon as it is captured and the kernels one replay
runs are printed grouped by name (count / device time per replay, wall time per replay), so a replay that re-runs weight packs (``token_pack_vector``),
pair-bias builds (``pair_bias_tc_k``) or per-call constants can be seen. Generalises px_replay_kernels.py.

env: RK_REPLAYS (5), RK_TOP (40), RK_MIN (kernels per replay a capture needs to be reported, 20), RK_STOP (exit after this many reported captures, 1),
RK_PAT (regex of kernel names to flag, default the engine's per-call builders).
The profiled replays mutate the sampler's buffers: the process exits (os._exit) after the report, never use the output of the command."""

import contextlib
import os
import re
import sys

import torch
from torch.profiler import ProfilerActivity, profile

import foldjet.models.execution as execution

REPLAYS = int(os.environ.get("RK_REPLAYS", "5"))
TOP = int(os.environ.get("RK_TOP", "40"))
MIN = int(os.environ.get("RK_MIN", "20"))
STOP = int(os.environ.get("RK_STOP", "1"))
PAT = re.compile(
    os.environ.get(
        "RK_PAT", r"pack|pair_bias|bias_tc|h_pair_bias|pre90|cond_rows|table"
    )
)
reported = [0]
orig = execution.capture_graph


@contextlib.contextmanager
def capture_graph(*args, **kwargs):
    with orig(*args, **kwargs) as graph:
        yield graph
    torch.cuda.synchronize()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(20):
        graph.replay()
    b.record()
    torch.cuda.synchronize()
    wall = a.elapsed_time(b) / 20 * 1e3
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(REPLAYS):
            graph.replay()
        torch.cuda.synchronize()
    agg: dict[str, list] = {}
    tot, nk = 0.0, 0
    for e in p.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        d = agg.setdefault(e.name[:110], [0, 0.0])
        d[0] += 1
        d[1] += e.device_time
        tot += e.device_time
        nk += 1
    if nk / REPLAYS < MIN:
        print(f"RK (capture of {nk / REPLAYS:.0f} kernels/replay skipped)", flush=True)
        return
    flagged = sum(t for n, (c, t) in agg.items() if PAT.search(n))
    nflag = sum(c for n, (c, t) in agg.items() if PAT.search(n))
    print(
        f"RK graph wall {wall:.1f} us/replay; kernel time {tot / REPLAYS:.1f} us/replay; {nk / REPLAYS:.0f} kernels/replay; "
        f"flagged builders {nflag / REPLAYS:.0f} kernels {flagged / REPLAYS:.1f} us = {100 * flagged / max(tot, 1):.1f} %",
        flush=True,
    )
    for name, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:TOP]:
        print(
            f"RK {t / REPLAYS:9.1f} us {100 * t / tot:5.1f}% n={c / REPLAYS:6.1f} {'*' if PAT.search(name) else ' '} {name}",
            flush=True,
        )
    reported[0] += 1
    if reported[0] >= STOP:
        os._exit(0)


execution.capture_graph = capture_graph
import foldjet.models.design.shared.graphs as graphs

graphs.capture_graph = capture_graph
for name in ("foldjet.models.design.generation.rfd4_native",):
    try:
        __import__(name).capture_graph = capture_graph
    except Exception as exc:
        print(f"RK note: {name}: {exc}", flush=True)
if sys.argv[1].endswith(".py"):
    import runpy

    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    sys.exit(0)
sys.argv = ["foldjet", *sys.argv[1:]]
from foldjet.cli import console

sys.exit(console())
