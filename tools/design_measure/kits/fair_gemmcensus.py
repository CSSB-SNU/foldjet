"""Census of the TriMul rect contraction GEMMs (`_h100_bmm_rect._gemm`) of one ef2inv capture: (shape, strides) of both operands and the output, counted; CAPPROF_OUT json."""

from __future__ import annotations

import collections
import json
import os
import sys

from foldjet_engine.kernels.trimul_inproj.cuda import _h100_bmm_rect as R

from foldjet.models.design.hallucination import loop

HITS: collections.Counter = collections.Counter()
_orig_gemm = R._gemm


def gemm(a, b, out):
    HITS[
        (
            tuple(a.shape),
            tuple(a.stride()),
            tuple(b.shape),
            tuple(b.stride()),
            tuple(out.stride()),
        )
    ] += 1
    return _orig_gemm(a, b, out)


R._gemm = gemm
_cap = loop.Hallucination.capture


def capture(self, *a, **k):
    HITS.clear()
    out = _cap(self, *a, **k)
    json.dump(
        [
            {"n": v, "a": k[0:2], "b": k[2:4], "out": k[4]}
            for k, v in HITS.most_common()
        ],
        open(os.environ["CAPPROF_OUT"], "w"),
    )
    print(f"GEMMCENSUS groups={len(HITS)} calls={sum(HITS.values())}", flush=True)
    return out


loop.Hallucination.capture = capture
from foldjet.cli import console

sys.exit(console())
