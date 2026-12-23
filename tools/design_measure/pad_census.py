# ruff: noqa: E501, T201
"""pad_census.py cli ARGS... | pad_census.py SCRIPT.py ARGS...: runs the foldjet CLI (or a script) with a global forward pre-hook on the engine's pair / token modules and prints, at exit,
one ``CENSUS`` JSON line per module class: calls, the token extent the module ran at (first tensor argument's token axis), the real token count (largest number of True entries in a [B, L]
bool mask argument, when the call has one) and the pair rows (extent squared). Run eager or captured: the shapes are the same. Use ``PAD_REAL=n`` to state the real length when no mask reaches the module."""
import atexit
import collections
import json
import os
import re
import runpy
import sys

import torch

CLASSES = re.compile(r"Triangle|Transition|OuterProduct|AttentionPairBias|DiT|PairWeighted|Pairformer|AtomAttention|IPA|InvariantPoint")
rec: dict = collections.defaultdict(lambda: {"calls": 0, "ext": collections.Counter(), "real": 0, "shape": None})


def pre(mod, args, kwargs=None):  # noqa: ANN001, ANN202
    cls = type(mod)
    if not cls.__module__.startswith("foldjet_engine") or not CLASSES.search(cls.__name__):
        return
    r = rec[cls.__name__]
    r["calls"] += 1
    tens = [a for a in list(args) + list((kwargs or {}).values()) if torch.is_tensor(a)]
    if tens:
        t = tens[0]
        r["shape"] = list(t.shape)
        r["ext"][int(t.shape[1]) if t.dim() >= 3 else int(t.shape[-2])] += 1
    for a in tens[1:]:
        if a.dtype == torch.bool and a.dim() == 2 and a.numel() < 1 << 20 and not torch.cuda.is_current_stream_capturing():
            r["real"] = max(r["real"], int(a.sum(-1).max()))


torch.nn.modules.module.register_module_forward_pre_hook(lambda m, a, k: pre(m, a, k), with_kwargs=True)


def report() -> None:
    for k, r in sorted(rec.items()):
        print("CENSUS " + json.dumps({"module": k, "calls": r["calls"], "extents": dict(r["ext"]), "real": r["real"] or int(os.environ.get("PAD_REAL", 0)), "first_shape": r["shape"]}), flush=True)


atexit.register(report)
if sys.argv[1] == "cli":
    from foldjet.cli import console

    sys.argv = ["foldjet", *sys.argv[2:]]
    raise SystemExit(console())
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
