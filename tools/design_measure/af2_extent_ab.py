"""af2_extent_ab.py <foldjet design hallucinate colabdesign|bindcraft|bindcraft2 ... args>: same-process alternating A/B of the AF2 design step at
different row extents (``--length-bucket`` arms) and engine route flags, CUDA graph replay only.

AF2_ARMS="new:64;old:64+notight+nofine+norowpad;b16f:16+fine"   name:bucket[+flag...]  (default "b64:64;b8:8;b16:16")
  flags: fine       FJE_TRIATTN_FINE (granule-16 TriAttn kernels, and the design layer's 16-row bucket)
         fused128   FJE_TRIATTN_AF2_FUSED_128

         notight    design.tight_extent off for the arm (the legacy 64 bucket)
         ckpt0 / ckpt1  force activation checkpointing off / on (default: the setup's rule, ``checkpoint_blocks(padded)``)
AF2_REPS (default 7, first two dropped; per arm median + spread), AF2_N (replays per rep, default 20).
Every arm is captured once (the flags are module constants of the engine, set around its capture) and replayed in a rotating order.
Prints ``ABSTEP name padded ms median spread`` and ``ABRATIO base/name``; exits.
"""

import contextlib
import importlib
import os
import sys

import torch

from foldjet.design.hallucination import loop as L

orig_capture = L.Hallucination.capture


def _flags(flags):
    from foldjet_engine import _switches
    from foldjet_engine.kernels.integrations import trimul_h100 as tm
    from foldjet_engine.kernels.triangle_attention.cuda import h100_up64 as up

    saved = (
        up.FINE if ("fine" in flags or "nofine" in flags) else None,
        up.AF2_FUSED_128,
        tm.ROWPAD_AF2,
    )
    sw = {}
    if "fine" in flags:
        up.FINE = 1
    elif "nofine" in flags:
        up.FINE = 0
    up.AF2_FUSED_128 = "fused128" in flags
    tm.ROWPAD_AF2 = "norowpad" not in flags
    if "fine" in flags:
        sw["FJE_TRIATTN_FINE"] = "1"
    elif "nofine" in flags:
        sw["FJE_TRIATTN_FINE"] = "0"
    if "fused128" in flags:
        sw["FJE_TRIATTN_AF2_FUSED_128"] = "1"
    if "norowpad" in flags:
        sw["FJE_TRIMUL_ROWPAD_AF2"] = "0"
    return saved, _switches.override(**sw) if sw else contextlib.nullcontext()


def _restore(saved):
    from foldjet_engine.kernels.integrations import trimul_h100 as tm
    from foldjet_engine.kernels.triangle_attention.cuda import h100_up64 as up

    if (
        saved[0] is not None
    ):  # only an arm that set FINE itself puts it back: the connector (entered by the FIRST capture, held to the end of the run) owns it otherwise
        up.FINE = saved[0]
    up.AF2_FUSED_128, tm.ROWPAD_AF2 = saved[1], saved[2]


def prof_table(self, stage, values, key, graphs, names, padded_of):
    """kernel time per step (ms) of every arm, one table: rows = kernel names, columns = arms (count per step in brackets)."""
    import collections
    import re

    from torch.profiler import ProfilerActivity, profile

    per = {}
    for name in names:
        self.graphs[key] = graphs[name]
        for _ in range(3):
            self.gradient_step(stage, values)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            for _ in range(3):
                self.gradient_step(stage, values)
            torch.cuda.synchronize()
        d = collections.defaultdict(float)
        cnt = collections.defaultdict(float)
        for ev in pr.key_averages():
            t = getattr(ev, "self_device_time_total", 0) or getattr(
                ev, "self_cuda_time_total", 0
            )
            if t and ev.count:
                k = re.sub(r"\(.*|<.*", "", ev.key)[:80]
                d[k] += t / 3e3
                cnt[k] += ev.count / 3
        per[name] = (d, cnt)
    keys = sorted(
        {k for d, _ in per.values() for k in d},
        key=lambda k: -max(d.get(k, 0) for d, _ in per.values()),
    )
    print("PROFHDR " + " ".join(f"{n}({padded_of[n]})" for n in names), flush=True)
    for n in names:
        print(
            f"PROFTOT {n} {sum(per[n][0].values()):.2f} ms kernel time/step", flush=True
        )
    for k in keys[: int(os.environ.get("AF2_PROF_N", "45"))]:
        print(
            "PROFROW "
            + " ".join(
                f"{per[n][0].get(k, 0):7.2f}({per[n][1].get(k, 0):4.0f})" for n in names
            )
            + "  "
            + k,
            flush=True,
        )


_ORIG = {}


def _count_routes():
    import collections

    from foldjet_engine.kernels.integrations import trimul_h100 as tm

    counts = collections.Counter()
    for fn in (
        "af2_update_rowpadded",
        "af2_update_padded",
        "af2_update",
        "af2_update_inference",
    ):
        _ORIG[fn] = getattr(tm, fn)

        def wrap(*a, _f=_ORIG[fn], _n=fn, **k):
            counts[_n] += 1
            return _f(*a, **k)

        setattr(tm, fn, wrap)
    return counts


def _uncount_routes():
    from foldjet_engine.kernels.integrations import trimul_h100 as tm

    for fn, f in _ORIG.items():
        setattr(tm, fn, f)
    _ORIG.clear()


def capture(self, stage, values, **kw):
    targets = importlib.import_module("foldjet.design.hallucination.targets")
    arms = {}
    for part in os.environ.get("AF2_ARMS", "b64:64;b8:8;b16:16").split(";"):
        name, spec = part.split(":")
        bucket, *flags = spec.split("+")
        arms[name] = (int(bucket), flags)
    key = None
    graphs, padded_of = {}, {}
    real = (
        int(self.feats["seq_mask"].shape[-1])
        if hasattr(self, "feats") and "seq_mask" in self.feats
        else 0
    )
    for name, (bucket, flags) in arms.items():
        self.model.length_bucket = bucket
        saved, ctx = _flags(flags)
        conn = importlib.import_module("foldjet.design.shared.connector")
        tight0 = conn.tight_extent_on
        if (
            "notight" in flags
        ):  # the legacy arm: design.tight_extent off (the 64 bucket as before)
            conn.tight_extent_on = lambda: False
        eff = conn.af2_extent(bucket) if bucket > 1 else bucket
        padded = -(-real // eff) * eff if eff > 1 and real else real
        self.model.length_bucket = bucket
        padded_of[name] = padded
        blocks = targets.checkpoint_blocks(padded)
        if "ckpt0" in flags:
            blocks = None
        if "ckpt1" in flags:
            blocks = 1
        self.model.set_activation_checkpointing(blocks)
        counts = _count_routes()
        try:
            with ctx:
                orig_capture(self, stage, values, **kw)
        finally:
            _restore(saved)
            _uncount_routes()
            conn.tight_extent_on = tight0
        print(f"ROUTES {name} padded {padded} {dict(counts)}", flush=True)
        key = self._graph_key()
        graphs[name] = self.graphs[key]
        torch.cuda.synchronize()
    names = list(arms)
    reps = int(os.environ.get("AF2_REPS", "7"))
    n = int(os.environ.get("AF2_N", "20"))
    res = {a: [] for a in names}
    for rep in range(reps + 2):
        order = names[rep % len(names) :] + names[: rep % len(names)]
        for name in order:
            self.graphs[key] = graphs[name]
            for _ in range(5):
                self.gradient_step(stage, values)
            torch.cuda.synchronize()
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(n):
                self.gradient_step(stage, values)
            b.record()
            torch.cuda.synchronize()
            res[name].append(a.elapsed_time(b) / n)
    med = {}
    for name, runs in res.items():
        t = sorted(runs[2:])
        med[name] = t[len(t) // 2]
        print(
            f"ABSTEP {name} real {real} padded {padded_of[name]} median {med[name]:.3f} ms spread {t[0]:.3f}-{t[-1]:.3f} ({100 * (t[-1] - t[0]) / t[0]:.1f} %)",
            flush=True,
        )
    if os.environ.get("AF2_PROF"):
        prof_table(self, stage, values, key, graphs, names, padded_of)
    base = names[0]
    for name in names[1:]:
        print(f"ABRATIO {base}/{name} {med[base] / med[name]:.4f}", flush=True)
    os._exit(0)


L.Hallucination.capture = capture
from foldjet.cli import console

sys.argv = ["foldjet", *sys.argv[1:]]
sys.exit(console())
