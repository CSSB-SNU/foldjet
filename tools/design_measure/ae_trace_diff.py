"""usage: ae_trace_diff.py A.jsonl B.jsonl -- the first step where two traces of ae_trace.py differ, field by field."""

from __future__ import annotations

import json
import sys


def _tensors(x: dict, y: dict, vector: str, names: list[str]) -> str:
    bad = [
        i for i, (p, q) in enumerate(zip(x[vector], y[vector], strict=True)) if p != q
    ]
    shown = ", ".join(
        f"{names[i]} ({float.fromhex(x[vector][i]):.9g} vs {float.fromhex(y[vector][i]):.9g})"
        for i in bad[:6]
    )
    return f" {len(bad)} tensors differ: {shown}"


def main(a_path: str, b_path: str) -> None:
    a = [json.loads(line) for line in open(a_path)]
    b = [json.loads(line) for line in open(b_path)]
    names = a[0].get("names") or []
    print(f"steps {len(a)} / {len(b)}")
    fields = tuple(
        f for f in ("batch", "params_before", "loss", "grad_md5") if f in a[0]
    )
    first: dict[str, int] = {}
    for x, y in zip(a, b, strict=False):
        for f in fields:
            if f not in first and x[f] != y[f]:
                first[f] = x["step"]
                extra = ""
                if f == "batch":
                    extra = " parts: " + ", ".join(
                        k
                        for k in x["batch_parts"]
                        if x["batch_parts"][k] != y["batch_parts"].get(k)
                    )
                if f == "loss":
                    extra = f" {float.fromhex(x['loss']):.9g} vs {float.fromhex(y['loss']):.9g}"
                if f == "grad_md5":
                    extra = (
                        f" grad_norm {x['grad_norm']!r} vs {y['grad_norm']!r};"
                        + _tensors(x, y, "grad_vec", names)
                    )
                if f == "params_before":
                    extra = _tensors(x, y, "before_vec", names)
                print(f"first {f} difference at step {x['step']}{extra}")
    if not first:
        print("identical")
    rel = [
        abs(float.fromhex(x["loss"]) - float.fromhex(y["loss"]))
        / max(abs(float.fromhex(x["loss"])), 1e-30)
        for x, y in zip(a, b, strict=False)
        if x["loss"]
    ]
    if rel:
        print(
            f"max relative loss difference {max(rel):.3e} at step {rel.index(max(rel))}; steps differing: {sum(r > 0 for r in rel)}"
        )


main(*sys.argv[1:3])
