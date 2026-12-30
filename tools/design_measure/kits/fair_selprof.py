"""Who indexes a 4-D pair [1,R,R,D] with [0] (autograd: select_backward = zeros + copy, 3 pair-sized passes) during Hallucination.capture: caller frames, counted."""

from __future__ import annotations

import collections
import json
import os
import sys
import traceback

import torch

from foldjet.models.design.hallucination import loop

_orig = loop.Hallucination.capture
_get = torch.Tensor.__getitem__
HITS: collections.Counter = collections.Counter()
ON = [False]


def getitem(self, key):
    if (
        ON[0]
        and self.ndim == 4
        and self.shape[0] == 1
        and self.shape[-1] in (256, 128)
        and self.shape[1] > 100
        and self.requires_grad
    ):
        fr = [
            f"{f.filename.split('/src/')[-1]}:{f.lineno}:{f.name}"
            for f in traceback.extract_stack()[:-1]
            if "/src/" in f.filename
        ][-4:]
        HITS[(str(tuple(self.shape)), str(key)[:40], " < ".join(fr))] += 1
    return _get(self, key)


def capture(self, *a, **k):
    torch.Tensor.__getitem__ = getitem
    ON[0] = True
    try:
        return _orig(self, *a, **k)
    finally:
        ON[0] = False
        torch.Tensor.__getitem__ = _get
        json.dump(
            [
                {"n": v, "shape": k[0], "key": k[1], "stack": k[2]}
                for k, v in HITS.most_common()
            ],
            open(os.environ["CAPPROF_OUT"], "w"),
        )
        print(f"SELPROF groups={len(HITS)}", flush=True)


loop.Hallucination.capture = capture
from foldjet.cli import console

sys.exit(console())
