"""Aggregate ~/kit-results/fair_k6/{genie3,esm_if1}.jsonl into per-arm warm medians (raw table on stdout, JSON summary to $OUT_JSON). Stdlib only (run in an sbatch job)."""

import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

H = Path.home() / "kit-results/fair_k6"


def rows(name):
    return [json.loads(x) for x in (H / name).read_text().splitlines() if x.strip()]


def summarise(items):
    """items: [(tag, rep, value, steady, whole)] -> drop first 2 reps (by order) when >= 5 reps; median / min / max over the kept per-rep values."""
    vals = [i for i in items if i[2] is not None]
    kept = vals[2:] if len(vals) >= 5 else vals[1:] if len(vals) >= 3 else vals
    v = [i[2] for i in kept]
    st = [i[3] for i in kept if i[3] is not None]
    wh = [i[4] for i in kept if i[4] is not None]
    return {
        "reps": len(vals),
        "kept": len(kept),
        "median": statistics.median(v) if v else None,
        "min": min(v) if v else None,
        "max": max(v) if v else None,
        "steady": statistics.median(st) if st else None,
        "whole": statistics.median(wh) if wh else None,
        "per_rep": [round(i[2], 4) for i in vals],
    }


out = {}
g = defaultdict(list)
for r in rows("genie3.jsonl"):
    n = json.loads(r["notes"])
    if n.get("tag") == "smoke" or n.get("rc") != 0:
        continue
    w = n.get("warm") or []
    if not w:
        continue
    g[(r["mode"], r["length"])].append(
        (n["tag"], n["rep"], statistics.median(w), r["steady"], r["whole"])
    )
    if "warm_with_featurise" in n:
        g[(r["mode"] + "+feat", r["length"])].append(
            (
                n["tag"],
                n["rep"],
                statistics.median(n["warm_with_featurise"]),
                r["steady"],
                r["whole"],
            )
        )
    g[(r["mode"] + "|wall", r["length"])].append(
        (n["tag"], n["rep"], r["wall_s"], r["steady"], r["whole"])
    )
for k, v in sorted(g.items()):
    out[f"g3|{k[0]}|L{k[1]}"] = summarise(v)
f = defaultdict(list)
for r in rows("esm_if1.jsonl"):
    n = json.loads(r["notes"])
    if n.get("tag") == "smoke" or n.get("rc") != 0:
        continue
    w = n.get("warm") or []
    if not w:
        continue
    f[(r["mode"], n["batch"])].append(
        (n["tag"], n["rep"], statistics.median(w), r["steady"], r["whole"])
    )
    f[(r["mode"] + "|wall", n["batch"])].append(
        (n["tag"], n["rep"], r["wall_s"], r["steady"], r["whole"])
    )
for k, v in sorted(f.items()):
    out[f"if1|{k[0]}|b{k[1]}"] = summarise(v)
for k, v in out.items():
    print(k, json.dumps(v))
if os.environ.get("OUT_JSON"):
    Path(os.environ["OUT_JSON"]).write_text(json.dumps(out, indent=1))
