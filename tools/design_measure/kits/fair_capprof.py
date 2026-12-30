"""Which python lines launch the glue kernels of the ef2inv graph: CPU-only torch profiler (record_shapes, with_stack) around Hallucination.capture (one step's launches), aten leaf ops grouped by (op, shapes, caller frame); CAPPROF_OUT json."""

from __future__ import annotations

import collections
import json
import os
import sys

from torch.profiler import ProfilerActivity, profile

from foldjet.models.design.hallucination import loop

_orig = loop.Hallucination.capture
LEAF = (
    "aten::copy_",
    "aten::fill_",
    "aten::zero_",
    "aten::cat",
    "aten::add",
    "aten::mul",
    "aten::mul_",
    "aten::add_",
    "aten::sub",
    "aten::div",
    "aten::clamp",
    "aten::to",
    "aten::bitwise_and",
    "aten::__and__",
    "aten::masked_fill",
    "aten::where",
    "aten::eq",
    "aten::lt",
    "aten::ne",
    "aten::gt",
    "aten::ge",
    "aten::le",
    "aten::sum",
    "aten::mean",
    "aten::index_select",
    "aten::gather",
    "aten::empty",
    "aten::clone",
    "aten::contiguous",
    "aten::pad",
    "aten::constant_pad_nd",
    "aten::softmax",
    "aten::exp",
    "aten::sigmoid",
    "aten::neg",
    "aten::rsub",
    "aten::cumsum",
    "aten::sort",
    "aten::argmax",
    "aten::mm",
    "aten::bmm",
    "aten::addmm",
    "aten::matmul",
    "aten::linear",
    "aten::layer_norm",
)


def capture(self, *a, **k):
    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True,
        with_stack=True,
        with_modules=True,
    ) as prof:
        out = _orig(self, *a, **k)
    agg = collections.defaultdict(int)
    for e in prof.events():
        if e.name not in LEAF:
            continue
        raw = list(e.stack or [])
        st = [s for s in raw if "torch/" not in s and "profiler" not in s][:4]
        if not st and raw:
            st = raw[:2]
        agg[
            (
                e.name,
                str(e.input_shapes)[:160],
                " < ".join(s.split("site-packages/")[-1][-90:] for s in st),
            )
        ] += 1
    rows = sorted(agg.items(), key=lambda kv: -kv[1])
    json.dump(
        [{"op": k[0], "shapes": k[1], "stack": k[2], "n": v} for k, v in rows],
        open(os.environ["CAPPROF_OUT"], "w"),
    )
    print(f"CAPPROF ops={sum(agg.values())} groups={len(agg)}", flush=True)
    return out


loop.Hallucination.capture = capture
from foldjet.cli import console

sys.exit(console())
