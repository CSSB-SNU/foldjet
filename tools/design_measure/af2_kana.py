"""af2_kana.py TRACE.json [N]: site attribution of a torch.profiler chrome trace taken
with with_stack (af2_kprof.py).
Kernels are attributed to the innermost foldjet / foldjet_engine / _openfold python
frames (python_function events) enclosing the
launch; backward kernels (autograd thread) go to the forward op that made the node
(fwdbwd flow).  Pure stdlib."""

import bisect
import collections
import json
import re
import sys

path = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MINE = re.compile(r"foldjet|_openfold")
ATEN = re.compile(
    r"at::native|elementwise|vectorized|copy|reduce_kernel|CatArray|fill|Memcpy|Memset|index|gather|scatter|splitK",
    re.IGNORECASE,
)


def short(n):
    return re.sub(r"<.*", "", n)[:90]


def f1(s):
    return re.sub(r"^.*(foldjet_engine|foldjet|_openfold)/", "", s)


ev = json.load(open(path))["traceEvents"]
kernels = [
    e
    for e in ev
    if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e
]
runtime, flow_s, flow_f, pyf = (
    {},
    {},
    collections.defaultdict(list),
    collections.defaultdict(list),
)
cpuop = collections.defaultdict(list)
for e in ev:
    c = e.get("cat")
    if c in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
        runtime[e["args"]["correlation"]] = e
    elif c == "python_function" and "dur" in e and MINE.search(e["name"]):
        pyf[(e["pid"], e["tid"])].append(e)
    elif c == "cpu_op" and "dur" in e:
        cpuop[(e["pid"], e["tid"])].append(e)
    elif c == "fwdbwd":
        if e["ph"] == "s":
            flow_s[e["id"]] = e
        elif e["ph"] == "f":
            flow_f[(e["pid"], e["tid"])].append(e)
del ev
for v in pyf.values():
    v.sort(key=lambda e: (e["ts"], -e["dur"]))
for v in flow_f.values():
    v.sort(key=lambda e: e["ts"])
fstart = {k: [e["ts"] for e in v] for k, v in flow_f.items()}
res = {}


def sweep(qs):
    by = collections.defaultdict(set)
    for key, ts in qs:
        by[key].add(ts)
    for key, tss in by.items():
        lst = pyf.get(key, [])
        stack = []
        j = 0
        for ts in sorted(tss):
            while j < len(lst) and lst[j]["ts"] <= ts:
                stack.append(lst[j])
                j += 1
            while stack and stack[-1]["ts"] + stack[-1]["dur"] < ts:
                stack.pop()
            res[(key, ts)] = [
                e["name"] for e in reversed(stack) if e["ts"] + e["dur"] >= ts
            ][:3]


launch = []
for k in kernels:
    r = runtime.get(k.get("args", {}).get("correlation"))
    launch.append(None if r is None else ((r["pid"], r["tid"]), r["ts"]))
sweep([q for q in launch if q])
opname = {}
_by = collections.defaultdict(set)
for q in launch:
    if q:
        _by[q[0]].add(q[1])
for key, tss in _by.items():
    lst = sorted(cpuop.get(key, []), key=lambda e: (e["ts"], -e["dur"]))
    stack = []
    j = 0
    for ts in sorted(tss):
        while j < len(lst) and lst[j]["ts"] <= ts:
            stack.append(lst[j])
            j += 1
        while stack and stack[-1]["ts"] + stack[-1]["dur"] < ts:
            stack.pop()
        live = next((e for e in reversed(stack) if e["ts"] + e["dur"] >= ts), None)
        opname[(key, ts)] = live["name"] if live else "-"
plan = []
second = []
for q in launch:
    if q is None:
        plan.append((None, False))
        continue
    if res.get(q):
        plan.append((q, False))
        continue
    key, ts = q
    i = bisect.bisect_right(fstart.get(key, []), ts) - 1
    s = flow_s.get(flow_f[key][i]["id"]) if (i >= 0 and key in flow_f) else None
    if s is None:
        plan.append((q, False))
        continue
    q2 = ((s["pid"], s["tid"]), s["ts"])
    second.append(q2)
    plan.append((q2, True))
sweep(second)
tot = sum(k["dur"] for k in kernels)
byk = collections.defaultdict(lambda: [0.0, 0])
bys = collections.defaultdict(lambda: [0.0, 0])
bys2 = collections.defaultdict(lambda: [0.0, 0])
byfam = collections.defaultdict(float)
for kidx, (k, (q, bwd)) in enumerate(zip(kernels, plan)):
    n = short(k["name"])
    fr = res.get(q, []) if q else []
    s1 = f1(fr[0]) if fr else "-"
    s2 = f1(fr[1]) if len(fr) > 1 else "-"
    d = "bwd" if bwd else "fwd"
    a = byk[n]
    a[0] += k["dur"]
    a[1] += 1
    b = bys[(s1, d)]
    b[0] += k["dur"]
    b[1] += 1
    lq = launch[kidx]
    c = bys2[(s1, s2, d, n + " <" + opname.get(lq, "-") + ">")]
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
for (s1, d), (t, c) in sorted(bys.items(), key=lambda x: -x[1][0])[:90]:
    print(
        f"KP site {t / 1e3 / N:8.2f} ms {100 * t / tot:5.1f} % n={c / N:7.1f} | {d} "
        f"| {s1[:120]}"
    )
ela = {k: v for k, v in bys2.items() if ATEN.search(k[3])}
et = sum(v[0] for v in ela.values())
print(
    f"KP elementwise-class kernels total {et / 1e3 / N:.2f} ms {100 * et / tot:.1f} %"
)
for (s1, s2, d, n), (t, c) in sorted(ela.items(), key=lambda x: -x[1][0])[:120]:
    print(
        f"KP esite {t / 1e3 / N:8.2f} ms {100 * t / tot:5.1f} % n={c / N:6.1f} | {d} "
        f"| {s1[:90]} < {s2[:60]} | {n[:60]}"
    )
es = collections.defaultdict(lambda: [0.0, 0, collections.Counter()])
for (s1, s2, d, n), (t, c) in ela.items():
    a = es[(s1, d)]
    a[0] += t
    a[1] += c
    a[2][n.replace("void at::native::", "")[:60]] += t
for (s1, d), (t, c, cn) in sorted(es.items(), key=lambda x: -x[1][0])[:45]:
    print(
        f"KP esum {t / 1e3 / N:7.2f} ms {100 * t / tot:5.1f} % n={c / N:7.1f} | {d} "
        f"| {s1[:100]} | "
        + "; ".join(f"{k} {v / 1e3 / N:.2f}" for k, v in cn.most_common(4))
    )
