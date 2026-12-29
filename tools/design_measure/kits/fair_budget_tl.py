"""Kernel budget of warm replayed ef2inv steps: profiler (CUDA only) armed on CUDAGraph.replay calls START..START+N (a short window), per-kernel-name table dumped to BUDGET_OUT json.

Env: BUDGET_START (default 40), BUDGET_N (default 4) replays profiled; design 0 only."""

from __future__ import annotations

import collections
import json
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

START = int(os.environ.get("BUDGET_START", "40"))
NREP = int(os.environ.get("BUDGET_N", "4"))
_state = {"n": 0, "prof": None, "t0": None, "t1": None}
_orig_replay = torch.cuda.CUDAGraph.replay


def replay(self):
    n = _state["n"]
    _state["n"] += 1
    if n == START:
        torch.cuda.synchronize()
        _state["prof"] = profile(activities=[ProfilerActivity.CUDA])
        _state["prof"].__enter__()
        _state["t0"] = time.perf_counter()
    r = _orig_replay(self)
    if n == START + NREP - 1 and _state["prof"] is not None:
        torch.cuda.synchronize()
        _state["t1"] = time.perf_counter()
        _state["prof"].__exit__(None, None, None)
        fam: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
        for e in _state["prof"].events():
            if e.device_type != torch.autograd.DeviceType.CUDA:
                continue
            f = fam[e.name[:200]]
            f[0] += 1
            f[1] += e.device_time_total / 1e3
        iv = sorted(
            (e.time_range.start, e.time_range.end, e.name[:60])
            for e in _state["prof"].events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        )
        gaps, cur, covered = [], iv[0][1], 0.0
        last = iv[0]
        for s, t, nm in iv[1:]:
            if s > cur:
                gaps.append((s - cur, last[2], nm))
            covered += max(0.0, t - max(s, cur)) if s <= cur else 0.0
            if t > cur:
                cur, last = t, (s, t, nm)
        span = iv[-1][1] - iv[0][0]
        gaps.sort(reverse=True)
        order = [
            (
                e.time_range.start,
                e.time_range.end,
                e.name[:70],
                e.device_index if hasattr(e, "device_index") else 0,
            )
            for e in _state["prof"].events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        order.sort()
        first = next(
            (
                i
                for i, o in enumerate(order)
                if "k1wb_d256_dplpipe_unpad" in o[2] and i > len(order) // 3
            ),
            0,
        )
        window = [
            (round(o[0] - order[first][0], 1), round(o[1] - o[0], 1), o[2])
            for o in order[max(0, first - 12) : first + 40]
        ]
        pairs: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
        for g, a, b in gaps:
            p = pairs[a + " -> " + b]
            p[0] += 1
            p[1] += g
        pairs = dict(sorted(pairs.items(), key=lambda kv: -kv[1][1])[:50])
        res = {
            "window": window,
            "gaps": gaps[:30],
            "gap_pairs": pairs,
            "gap_total_us": sum(g[0] for g in gaps),
            "span_us": span,
            "ngaps": len(gaps),
            "replays": NREP,
            "wall_s": _state["t1"] - _state["t0"],
            "kernels": dict(fam),
            "order": [
                (round(o[0] - order[0][0], 1), round(o[1] - o[0], 1), o[2][:48])
                for o in order
            ],
        }
        json.dump(res, open(os.environ["BUDGET_OUT"], "w"))
        print(
            f"PROFTOT kernel_ms_total={sum(v[1] for v in fam.values()):.2f} replays={NREP} wall_s={res['wall_s']:.4f}",
            flush=True,
        )
        _state["prof"] = None
    return r


torch.cuda.CUDAGraph.replay = replay
from foldjet.cli import console

sys.exit(console())
