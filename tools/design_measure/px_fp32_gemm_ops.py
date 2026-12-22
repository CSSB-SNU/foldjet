# ruff: noqa
"""px_fp32_gemm_ops.py ARGS...: foldjet CLI with the PXDesign step graph OFF under torch.profiler (CPU+CUDA, shapes).

Every nn.Module forward is wrapped in a ``record_function`` named by the stack of module class names (a global forward hook), so the
chrome trace attributes each aten op to its enclosing modules. Prints which aten ops launched kernels matching env GEMM_PAT (default
the exact-fp32 FFMA cuBLAS GEMM) grouped by (op, input shapes, module stack): count and device time. env GEMM_TRACE = trace path."""

import atexit
import bisect
import collections
import json
import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from foldjet.design.pxdesign import core

core._GraphedStep._usable = lambda self, varying: False  # noqa: ARG005, SLF001  -- eager step: the profiler names the ops

pat = os.environ.get("GEMM_PAT", "f32f32_f32f32_f32")
p = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True)
p.__enter__()

_names: list[str] = []
_open: list = []


def _pre(module, args):  # noqa: ANN001, ARG001, ANN202
    _names.append(type(module).__name__)
    rf = record_function("MOD:" + ">".join(_names[-6:]))
    rf.__enter__()
    _open.append(rf)


def _post(module, args, out):  # noqa: ANN001, ARG001, ANN202
    _open.pop().__exit__(None, None, None)
    _names.pop()


torch.nn.modules.module.register_module_forward_pre_hook(_pre)
torch.nn.modules.module.register_module_forward_hook(_post)


def done() -> None:
    torch.cuda.synchronize()
    p.__exit__(None, None, None)
    path = os.environ.get("GEMM_TRACE", "/tmp/gemm_trace.json")
    p.export_chrome_trace(path)
    with open(path, "rb") as fh:
        ev = json.loads(fh.read().decode("utf-8", errors="replace"))["traceEvents"]
    os.remove(path)
    cpu, by_corr, kernels = {}, {}, []
    ann = collections.defaultdict(list)  # tid -> [(ts, end, name)]
    for e in ev:
        a = e.get("args", {})
        cat = e.get("cat")
        if cat == "cpu_op" and "External id" in a:
            cpu[a["External id"]] = e
        elif cat == "cuda_runtime" and "correlation" in a:
            by_corr[a["correlation"]] = a.get("External id")
        elif cat == "kernel":
            kernels.append(e)
        elif cat == "user_annotation" and str(e["name"]).startswith("MOD:"):
            ann[e["tid"]].append((e["ts"], e["ts"] + e["dur"], e["name"][4:]))
    for v in ann.values():
        v.sort()
    starts = {t: [x[0] for x in v] for t, v in ann.items()}

    def enclosing(tid, ts):  # innermost: the latest start that still contains ts
        v = ann.get(tid, [])
        i = bisect.bisect_right(starts.get(tid, []), ts) - 1
        n = 0
        while i >= 0 and n < 4000:
            if v[i][1] >= ts:
                return v[i][2]
            i -= 1
            n += 1
        return ""

    allk = collections.defaultdict(lambda: [0, 0.0])
    groups = collections.defaultdict(lambda: [0, 0.0])
    for k in kernels:
        allk[k["name"][:90]][0] += 1
        allk[k["name"][:90]][1] += k["dur"]
        if pat not in k["name"]:
            continue
        op = cpu.get(by_corr.get(k["args"].get("correlation")))
        if op is None:
            key = ("?", "", "")
        else:
            key = (op["name"], str(op["args"].get("Input Dims"))[:150], enclosing(op["tid"], op["ts"]))
        groups[key][0] += 1
        groups[key][1] += k["dur"]
    tot = sum(v[1] for v in allk.values())
    print(f"GEMMOPS total kernel us {tot:.0f}")
    for k, (c, t) in sorted(allk.items(), key=lambda x: -x[1][1])[: int(os.environ.get("GEMM_TOP", "10"))]:
        print(f"GEMMOPS kern {t / 1e3:8.2f} ms n={c:6d} {k}")
    for (op, shp, st), (c, t) in sorted(groups.items(), key=lambda x: -x[1][1])[: int(os.environ.get("GEMM_TOP", "10")) * 3]:
        print(f"GEMMOPS {t / 1e3:8.2f} ms n={c:5d} {op} {shp} @ {st}")


atexit.register(done)
sys.argv = ["foldjet", *sys.argv[1:]]
from foldjet.cli import console  # noqa: E402

sys.exit(console())
