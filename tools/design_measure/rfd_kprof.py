"""rfd_kprof.py ARGS...: the foldjet CLI (RFD4 inference) with torch.profiler around
RFD_KP_COUNT calls of the denoising
network after RFD_KP_START calls (warm, steady state), strictly outside any graph
capture.  Exports the chrome trace,
attributes every GPU kernel to the innermost python frame of foldjet / foldjet_engine /
rfproteina that launched it (with_stack)
and prints rankings, then exits.  Eager mode = run with --no-graph and
config runtime.off = ["hostfree", "aegraph"] (FOLDJET_CONFIG=<toml>) (graph replays leave no stacks)."""

import collections
import json
import os
import re
import sys

import torch
from torch.profiler import ProfilerActivity, profile

START = int(os.environ.get("RFD_KP_START", "30"))
COUNT = int(os.environ.get("RFD_KP_COUNT", "6"))
OUT = os.environ.get("RFD_KP_OUT", os.path.expanduser("~/kw-rfd2/logs/kp"))
state = {"n": 0, "prof": None}


def analyse(path):
    d = json.load(open(path))
    ev = d["traceEvents"]
    kernels = [
        e
        for e in ev
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e
    ]
    runtime = {}
    cpu_by_tid = collections.defaultdict(list)
    for e in ev:
        c = e.get("cat")
        if c in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
            runtime[e["args"]["correlation"]] = e
        elif c == "cpu_op" and e.get("args", {}).get("Call stack"):
            cpu_by_tid[(e["pid"], e["tid"])].append(e)
    for v in cpu_by_tid.values():
        v.sort(key=lambda e: (e["ts"], -e["dur"]))
    import bisect

    starts = {k: [e["ts"] for e in v] for k, v in cpu_by_tid.items()}

    def site(ts, key):
        lst = cpu_by_tid.get(key)
        if not lst:
            return None, None
        i = bisect.bisect_right(starts[key], ts) - 1
        best = None
        while i >= 0 and i > len(lst) - 20000:
            e = lst[i]
            if e["ts"] <= ts <= e["ts"] + e["dur"]:
                # keep scanning: ties go to the earliest start = outermost; we want
                # innermost = the latest
                best = e
                break
            i -= 1
        if best is None:
            return None, None
        stack = best["args"]["Call stack"].split(";")
        mine = [
            s
            for s in stack
            if re.search(
                r"foldjet|rfproteina|foldjet_engine|torch/_inductor/runtime|triton", s
            )
        ]
        return best["name"], (mine[0] if mine else stack[0]).strip()

    def short(n):
        n = re.sub(r"<.*", "", n)
        return n[:110]

    tot = sum(k["dur"] for k in kernels)
    byk = collections.defaultdict(lambda: [0.0, 0])
    bysite = collections.defaultdict(lambda: [0.0, 0])
    byfam = collections.defaultdict(float)
    seq = []
    for k in kernels:
        n = short(k["name"])
        r = runtime.get(k.get("args", {}).get("correlation"))
        op, st = (None, None)
        if r is not None:
            op, st = site(r["ts"], (r["pid"], r["tid"]))
        a = byk[n]
        a[0] += k["dur"]
        a[1] += 1
        s = bysite[(st or "-", op or "-", n)]
        s[0] += k["dur"]
        s[1] += 1
        l = n.lower()
        fam = "other"
        for key, f in (
            ("triton", "TRITON/inductor"),
            ("at::native", "ATEN"),
            ("nvjet", "gemm-nvjet"),
            ("cutlass", "cutlass"),
            ("gemm", "gemm"),
            ("memcpy", "memcpy"),
            ("memset", "memset"),
        ):
            if key in l or k.get("cat") == "gpu_" + key:
                fam = f
                break
        else:
            fam = "ENGINE/custom"
        byfam[fam] += k["dur"]
        seq.append((k["ts"], n, st, k["dur"]))
    print(
        f"KP kernels={len(kernels)} total {tot / 1e3:.2f} ms over {COUNT} network calls"
    )
    for f, t in sorted(byfam.items(), key=lambda x: -x[1]):
        print(f"KP family {f:18s} {t / 1e3:9.2f} ms {100 * t / tot:5.1f} %")
    for n, (t, c) in sorted(byk.items(), key=lambda x: -x[1][0])[:70]:
        print(
            f"KP kern {t / 1e3:8.2f} ms {100 * t / tot:5.1f} % n={c:6d} "
            f"avg={t / c:7.1f} us {n}"
        )
    for (st, op, n), (t, c) in sorted(bysite.items(), key=lambda x: -x[1][0])[:90]:
        print(
            f"KP site {t / 1e3:8.2f} ms {100 * t / tot:5.1f} % n={c:6d} "
            f"avg={t / c:6.1f}us | {st[:110]} | {op[:30]} | {n[:70]}"
        )
    # kernel sequence of the first 400 kernels of one stream order (for chain finding)
    seq.sort()
    with open(path + ".seq.txt", "w") as f:
        for ts, n, st, dur in seq:
            f.write(f"{ts:.1f}\t{dur:.1f}\t{n}\t{st}\n")
    print("KP seq written", path + ".seq.txt", len(seq))


def wrap():
    """The native backend's sampling step starts with ``_sinusoidal_time_emb``: it is
    the step counter.
    Profile steps START .. START+COUNT-1 (default: the whole 2nd design). RFD_KP_EAGER=1
    runs the trunk eagerly
    instead of replaying its graph (kernel stacks inside the trunk)."""
    from foldjet.design.generation import rfd4_native as R

    orig = R._sinusoidal_time_emb
    orig_pre = R.step_glue.step_pre

    def emb(*a, **k):
        return counted(orig, *a, **k)

    def pre(*a, **k):
        return counted(orig_pre, *a, **k)

    def counted(orig, *a, **k):
        state["n"] += 1
        n = state["n"]
        if n == START:
            torch.cuda.synchronize()
            state["prof"] = profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                with_stack=True,
            )
            state["prof"].start()
        if n == START + COUNT:
            torch.cuda.synchronize()
            state["prof"].stop()
            os.makedirs(os.path.dirname(OUT), exist_ok=True)
            path = OUT + ".json"
            state["prof"].export_chrome_trace(path)
            print(f"KP exported {path} at step call {n}", flush=True)
            analyse(path)
            sys.stdout.flush()
            os._exit(0)
        return orig(*a, **k)

    R._sinusoidal_time_emb = emb
    R.step_glue.step_pre = pre  # the fused step (engine rfd4_step_glue) has no time-embedding call: its step_pre is the counter
    if os.environ.get("RFD_KP_EAGER"):
        init = R._TrunkGraph.__init__

        def init2(self, trunk, *a, **k):
            self._trunk = trunk
            init(self, trunk, *a, **k)

        def replay(self, s, z, c, mask):
            return self._trunk(s, self.z_in if z is None else z, c, mask)

        R._TrunkGraph.__init__ = init2
        R._TrunkGraph.replay = replay


wrap()
sys.argv = ["foldjet"] + sys.argv[1:]
from foldjet.cli import console

sys.exit(console())
