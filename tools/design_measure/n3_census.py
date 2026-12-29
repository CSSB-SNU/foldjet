"""pad_census.py cli ARGS... | pad_census.py SCRIPT.py ARGS...: runs the foldjet CLI (or a script) with a global forward pre-hook on the engine's pair / token modules and prints, at exit,
one ``CENSUS`` JSON line per module class: calls, the token extent the module ran at (first tensor argument's token axis), the real token count (largest number of True entries in a [B, L]
bool mask argument, when the call has one) and the pair rows (extent squared). Run eager or captured: the shapes are the same. Use ``PAD_REAL=n`` to state the real length when no mask reaches the module."""

import atexit
import collections
import json
import re
import runpy
import sys

_OPT = {"switch": {}, "tight": 0, "steps": False, "prof": 0, "real": 0, "eager": 0}
while len(sys.argv) > 1 and sys.argv[1].startswith("--"):
    _a = sys.argv.pop(1)
    if _a == "--switch":
        _k, _v = sys.argv.pop(1).split("=", 1)
        _OPT["switch"][_k] = _v
    elif _a == "--steps":
        _OPT["steps"] = True
    elif _a in ("--tight", "--prof", "--real", "--eager"):
        _OPT[_a[2:]] = int(sys.argv.pop(1))
    else:
        raise SystemExit("n3_census: unknown option " + _a)
if _OPT["switch"]:
    from foldjet_engine import _switches

    for _k, _v in _OPT["switch"].items():
        _switches.set(_k, _v)

import torch

CLASSES = re.compile(
    r"Triangle|Transition|OuterProduct|AttentionPairBias|DiT|PairWeighted|Pairformer|AtomAttention|IPA|InvariantPoint"
)
rec: dict = collections.defaultdict(
    lambda: {"calls": 0, "ext": collections.Counter(), "real": 0, "shape": None}
)


def pre(mod, args, kwargs=None):
    cls = type(mod)
    if not cls.__module__.startswith("foldjet_engine") or not CLASSES.search(
        cls.__name__
    ):
        return
    r = rec[cls.__name__]
    r["calls"] += 1
    tens = [a for a in list(args) + list((kwargs or {}).values()) if torch.is_tensor(a)]
    if tens:
        t = tens[0]
        r["shape"] = list(t.shape)
        r["ext"][int(t.shape[1]) if t.dim() >= 3 else int(t.shape[-2])] += 1
    for a in tens[1:]:
        if (
            a.dtype == torch.bool
            and a.dim() == 2
            and a.numel() < 1 << 20
            and not torch.cuda.is_current_stream_capturing()
        ):
            r["real"] = max(r["real"], int(a.sum(-1).max()))


torch.nn.modules.module.register_module_forward_pre_hook(lambda m, a: pre(m, a))


def report() -> None:
    from foldjet_engine import _switches as _s

    from foldjet.design.shared import connector as _c

    print("N3DBG", _s.snapshot(), _c.fine_bucket(), _c.tight_extent_on(), flush=True)
    for k, r in sorted(rec.items()):
        print(
            "CENSUS "
            + json.dumps(
                {
                    "module": k,
                    "calls": r["calls"],
                    "extents": dict(r["ext"]),
                    "real": r["real"] or int(_OPT["real"]),
                    "first_shape": r["shape"],
                }
            ),
            flush=True,
        )


atexit.register(report)

# --- PAD_STEPS=1: wall time of every replayed hallucination step (sync before and after), one STEPMS line at exit -------------------
# --- PAD_TIGHT=n: the design token bucket and the boltz-family trunk bucket become n (the near-padding-free arm of the A/B); the AF2 models take --length-bucket n ---
steps_ms: dict[str, list[float]] = {}
if _OPT["steps"]:
    import importlib
    import time

    def _timed(cls, name, tag):
        orig = getattr(cls, name)
        store = steps_ms.setdefault(tag, [])

        def wrapped(self, *a, **k):
            if (
                _OPT["prof"] and tag == "STEPMS" and len(store) == _OPT["prof"]
            ):  # profile three replays of the captured step: kernel names + times
                from torch.profiler import ProfilerActivity, profile

                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA]) as pr:
                    for _ in range(3):
                        orig(self, *a, **k)
                    torch.cuda.synchronize()
                tot = 0.0
                rows = []
                for ev in pr.key_averages():
                    t = getattr(ev, "self_device_time_total", 0) or getattr(
                        ev, "self_cuda_time_total", 0
                    )
                    if t and ev.count:
                        rows.append((t, ev.count, ev.key))
                        tot += t
                rows.sort(reverse=True)
                print(
                    "PROFTOT "
                    + json.dumps({"kernel_ms_per_step": round(tot / 3e3, 3)}),
                    flush=True,
                )
                for t, c, key in rows[:200]:
                    print(
                        "PROF "
                        + json.dumps(
                            {
                                "ms_per_step": round(t / 3e3, 4),
                                "calls_per_step": c / 3,
                                "kernel": key[:300],
                            }
                        ),
                        flush=True,
                    )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig(self, *a, **k)
            torch.cuda.synchronize()
            store.append((time.perf_counter() - t0) * 1e3)
            return out

        setattr(cls, name, wrapped)

    if _OPT[
        "eager"
    ]:  # --eager N: profile the N-th eager call of the step body (a warm-up) with stacks: aten ops grouped by their python stack, device time
        from foldjet.design.hallucination import graph as _g

        _orig_run = _g.CapturedStep._run
        _cnt = {"n": 0}

        def _run_prof(self):
            _cnt["n"] += 1
            if _cnt["n"] != _OPT["eager"]:
                return _orig_run(self)
            import traceback

            from torch.utils._python_dispatch import TorchDispatchMode

            agg = collections.Counter()

            class _Log(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    name = str(func)
                    if any(
                        s in name
                        for s in (
                            "fill_",
                            "zero_",
                            "copy_",
                            "aten.clone",
                            "aten.cat",
                            "aten.mul",
                            "aten.add",
                            "aten.to",
                            "aten._to_copy",
                            "aten.contiguous",
                        )
                    ):
                        t = next((a for a in args if torch.is_tensor(a)), None)
                        fr = [
                            f"{f.filename.split(chr(47))[-1]}:{f.lineno}"
                            for f in traceback.extract_stack()[-9:-1]
                        ]
                        agg[
                            (
                                name,
                                tuple(t.shape) if t is not None else (),
                                str(t.dtype) if t is not None else "",
                                " < ".join(reversed(fr[-6:])),
                            )
                        ] += 1
                    return func(*args, **(kwargs or {}))

            with _Log():
                out = _orig_run(self)
            for (nm, sh, dt, st), n in agg.most_common(120):
                print(
                    "TRC "
                    + json.dumps({"n": n, "op": nm, "shape": sh, "dt": dt, "at": st}),
                    flush=True,
                )
            return out

        _g.CapturedStep._run = _run_prof
    for _mod, _cls, _fn, _tag in (
        ("foldjet.design.hallucination.graph", "CapturedStep", "step", "STEPMS"),
        ("foldjet.design.generation.rfd4_native", "_TrunkGraph", "replay", "TRUNKMS"),
    ):
        try:
            _timed(getattr(importlib.import_module(_mod), _cls), _fn, _tag)
        except Exception as _e:
            print("pad_census: no timer for", _tag, type(_e).__name__, flush=True)

    def _report_steps() -> None:
        for tag, vals in steps_ms.items():
            s = sorted(vals[3:])  # drop the first replays
            if s:
                print(
                    tag
                    + " "
                    + json.dumps(
                        {
                            "n": len(s),
                            "median_ms": round(s[len(s) // 2], 3),
                            "p10_ms": round(s[len(s) // 10], 3),
                            "p90_ms": round(s[(9 * len(s)) // 10], 3),
                        }
                    ),
                    flush=True,
                )

    atexit.register(_report_steps)
if _OPT["tight"]:
    _n = _OPT["tight"]
    from foldjet.design.shared import connector as _connector
    from foldjet.models import bucketing as _bucketing

    _connector.BUCKET = _n
    _bucketing.design_token_bucket = lambda size, _n=_n: -(-size // _n) * _n
    try:
        from foldjet.design.hallucination import boltzdesign as _bd

        _bd.BUCKET = _n
    except ImportError:
        pass
    try:  # generate-style models (RFD4 ...): the bucket the plan groups designs into
        from foldjet.design.generation import native as _native

        _plan = _native.plan_designs
        _native.plan_designs = lambda **kw: _plan(**{**kw, "bucket_size": _n})
    except ImportError:
        pass
if sys.argv[1] == "cli":
    from foldjet.cli import console

    sys.argv = ["foldjet", *sys.argv[2:]]
    raise SystemExit(console())
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
