"""af2_kprof.py <foldjet design hallucinate bindcraft2 ... args>: site attribution of
the AF2 design step's GPU kernels.
At the first ``Hallucination.capture`` (the connector is then open: the engine's modules
are the connected ones) it runs
AF2_KP_WARM eager gradient steps and profiles AF2_KP_N eager steps with torch.profiler
(with_stack, strictly outside any graph
capture).  Every kernel is attributed to the innermost foldjet / foldjet_engine python
frames that launched it; kernels of the
backward pass (autograd thread, no python stack) go to the forward op that made the node
(chrome-trace fwdbwd flow).
Prints: family table, kernel names, sites (frame, kernel), and chains (consecutive
elementwise/copy kernels of one site).
Eager kernels are the kernels of the CUDA graph replay (same ops)."""

import bisect
import collections
import json
import os
import re
import sys

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.design.hallucination import loop as L

N = int(os.environ.get("AF2_KP_N", "2"))
WARM = int(os.environ.get("AF2_KP_WARM", "2"))
OUT = os.environ.get("AF2_KP_OUT", os.path.expanduser("~/kw-af3/logs/kp.json"))
MINE = re.compile(r"foldjet|_openfold")
ATEN = re.compile(
    r"at::native|elementwise|vectorized|copy|reduce_kernel|CatArray|fill|Memcpy|Memset|index|gather|scatter",
    re.IGNORECASE,
)


def short(n):
    return re.sub(r"<.*", "", n)[:90]


def analyse(path):
    ev = json.load(open(path))["traceEvents"]
    kernels = [
        e
        for e in ev
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e
    ]
    runtime, cpu = {}, collections.defaultdict(list)
    flow_s, flow_f = {}, collections.defaultdict(list)
    for e in ev:
        c = e.get("cat")
        if c in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
            runtime[e["args"]["correlation"]] = e
        elif c == "cpu_op":
            cpu[(e["pid"], e["tid"])].append(e)
        elif c == "fwdbwd":
            if e["ph"] == "s":
                flow_s[e["id"]] = e
            elif e["ph"] == "f":
                flow_f[(e["pid"], e["tid"])].append(e)
    for v in cpu.values():
        v.sort(key=lambda e: (e["ts"], -e["dur"]))
    cstart = {k: [e["ts"] for e in v] for k, v in cpu.items()}
    for v in flow_f.values():
        v.sort(key=lambda e: e["ts"])
    fstart = {k: [e["ts"] for e in v] for k, v in flow_f.items()}

    def enclosing(key, ts, stack_only=True):
        lst = cpu.get(key)
        if not lst:
            return None
        i = bisect.bisect_right(cstart[key], ts) - 1
        n = 0
        while i >= 0 and n < 400:
            e = lst[i]
            if e["ts"] <= ts <= e["ts"] + e["dur"] and (
                not stack_only or e.get("args", {}).get("Call stack")
            ):
                return e
            i -= 1
            n += 1
        return None

    def frames(e):
        st = [s.strip() for s in e["args"]["Call stack"].split(";")]
        return [s for s in st if MINE.search(s)]

    def site(k):
        r = runtime.get(k.get("args", {}).get("correlation"))
        if r is None:
            return "-", "-", False
        key = (r["pid"], r["tid"])
        e = enclosing(key, r["ts"])
        bwd = False
        if e is None and key in flow_f:
            i = bisect.bisect_right(fstart[key], r["ts"]) - 1
            if i >= 0:
                s = flow_s.get(flow_f[key][i]["id"])
                if s is not None:
                    e = enclosing((s["pid"], s["tid"]), s["ts"])
                    bwd = True
        if e is None:
            return "-", "-", bwd
        fr = frames(e)

        def f1(s):
            return re.sub(r"^.*(foldjet_engine|foldjet|_openfold)/", "", s)

        return (f1(fr[0]) if fr else "-"), (f1(fr[1]) if len(fr) > 1 else "-"), bwd

    tot = sum(k["dur"] for k in kernels)
    byk = collections.defaultdict(lambda: [0.0, 0])
    bys = collections.defaultdict(lambda: [0.0, 0])
    bys2 = collections.defaultdict(lambda: [0.0, 0])
    byfam = collections.defaultdict(float)
    for k in kernels:
        n = short(k["name"])
        s1, s2, bwd = site(k)
        a = byk[n]
        a[0] += k["dur"]
        a[1] += 1
        b = bys[(s1, "bwd" if bwd else "fwd")]
        b[0] += k["dur"]
        b[1] += 1
        c = bys2[(s1, s2, "bwd" if bwd else "fwd", n)]
        c[0] += k["dur"]
        c[1] += 1
        byfam[
            "ATEN-elementwise/copy/reduce" if ATEN.search(n) else "engine/gemm/other"
        ] += k["dur"]
    print(f"KP kernels={len(kernels)} total {tot / 1e3 / N:.2f} ms per step (N={N})")
    for f, t in byfam.items():
        print(f"KP family {f:32s} {t / 1e3 / N:9.2f} ms {100 * t / tot:5.1f} %")
    for n, (t, c) in sorted(byk.items(), key=lambda x: -x[1][0])[:40]:
        print(
            f"KP kern {t / 1e3 / N:8.2f} ms {100 * t / tot:5.1f} % n={c / N:7.1f} "
            f"avg={t / c:7.1f} us {n}"
        )
    for (s1, d), (t, c) in sorted(bys.items(), key=lambda x: -x[1][0])[:70]:
        print(
            f"KP site {t / 1e3 / N:8.2f} ms {100 * t / tot:5.1f} % n={c / N:7.1f} | "
            f"{d} | {s1[:120]}"
        )
    ela = {k: v for k, v in bys2.items() if ATEN.search(k[3])}
    et = sum(v[0] for v in ela.values())
    print(
        f"KP elementwise-class kernels total {et / 1e3 / N:.2f} ms "
        f"{100 * et / tot:.1f} %"
    )
    for (s1, s2, d, n), (t, c) in sorted(ela.items(), key=lambda x: -x[1][0])[:80]:
        print(
            f"KP esite {t / 1e3 / N:8.2f} ms {100 * t / tot:5.1f} % n={c / N:6.1f} | "
            f"{d} | {s1[:90]} < {s2[:60]} | {n[:60]}"
        )
    sys.stdout.flush()


orig_capture = L.Hallucination.capture


def capture(self, stage, values, **kw):
    if os.environ.get("AF2_WGRAD"):
        self.model.requires_grad_(True)  # BASE: weights require grad as before
    orig_capture(self, stage, values, **kw)
    models = [0]
    self.dropout = False

    def step():
        params = self.params.detach().requires_grad_(True)
        seq = self.sequence(params, values)
        with self.grad_scope():
            out = self.forward(seq["pseudo"], models=models, hard=seq["hard"])
            tot = L.weighted_total(
                self.losses(out, seq, values.temp), self.spec.weights
            )
            torch.autograd.grad(tot, params)

    for _ in range(WARM):
        step()
    torch.cuda.synchronize()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True
    ) as p:
        for _ in range(N):
            step()
        torch.cuda.synchronize()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    p.export_chrome_trace(OUT)
    print("KP exported", OUT, flush=True)
    analyse(OUT)
    os._exit(0)


L.Hallucination.capture = capture
from foldjet.cli import console

sys.argv = ["foldjet"] + sys.argv[1:]
sys.exit(console())
