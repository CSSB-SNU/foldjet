"""static_ab.py ARGS...: the real command (``foldjet ARGS``, or ``script.py ARGS`` for a bench script); at the AB_NTH-th step capture made through
``foldjet.models.design.shared.graphs.capture_step`` the SAME step is captured twice -- ``static="inputs"`` (the shared engine scopes, the shipped default) and
``static=None`` (before) -- and the two graphs are replayed alternating in this process: AB_ALT alternations (default 11) x AB_REPS replays (20),
256 MiB L2 flush before every block, the first two alternations dropped; prints the median and min-max per replay and the ratio off/on. Then
exits (the replays mutate the sampler's buffers; never use the output of the command).
env: AB_NAME (label), AB_NTH (1), AB_ALT (11), AB_REPS (20), AB_STATIC (``inputs`` or ``weights``: what the "on" graph is captured under)."""

import os
import statistics
import sys

import torch

import foldjet.models.design.shared.graphs as graphs

ALT = int(os.environ.get("AB_ALT", "11"))
REPS = int(os.environ.get("AB_REPS", "20"))
NAME = os.environ.get("AB_NAME", "step")
ON = os.environ.get("AB_STATIC", "inputs")
orig = graphs.capture_step
seen = [0]


def ab(on, off) -> None:
    flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")

    def block(graph) -> float:
        flush.fill_(1)
        torch.cuda.synchronize()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(REPS):
            graph.replay()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / REPS * 1e3

    for g in (on, off):
        for _ in range(3):
            g.replay()
    torch.cuda.synchronize()
    t = {"on": [], "off": []}
    for i in range(ALT):
        order = (("off", off), ("on", on)) if i % 2 == 0 else (("on", on), ("off", off))
        for key, g in order:
            t[key].append(block(g))
    out = {}
    for key in t:
        kept = t[key][2:]
        out[key] = (statistics.median(kept), min(kept), max(kept))
        print(
            f"AB {NAME} {key}: {out[key][0]:.1f} us/replay (min {out[key][1]:.1f}, max {out[key][2]:.1f}), n={len(kept)}",
            flush=True,
        )
    print(f"AB {NAME} off/on = {out['off'][0] / out['on'][0]:.4f}", flush=True)


def capture_step(body, **kwargs):
    kwargs.pop("static", None)
    model = kwargs.get("model", "")
    on_graph, on_out = orig(body, static=ON, **kwargs)
    off_graph, _ = orig(body, static=None, **kwargs)
    seen[0] += 1
    if seen[0] == int(os.environ.get("AB_NTH", "1")):
        print(
            f"AB model={model!r} static_tables={getattr(on_graph, 'static_tables', None)!r}",
            flush=True,
        )
        ab(on_graph, off_graph)
        os._exit(0)
    return on_graph, on_out


graphs.capture_step = capture_step
if sys.argv[1].endswith(".py"):
    import runpy

    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    sys.exit(0)
sys.argv = ["foldjet", *sys.argv[1:]]
from foldjet.cli import console

sys.exit(console())
