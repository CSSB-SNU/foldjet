"""Merge the FINAL rows of every kit runner into ONE English markdown table (stdlib only; run it inside a CPU sbatch job).

    python aggregate.py [--results DIR ...] [--out FILE]

Reads ``<dir>/<kit>.jsonl`` of each ``--results`` dir (default ``~/kit-results``, ``~/kit-results/5090``, ``~/kit-results/a5000``), keeps rows whose
tag is ``final`` (top-level ``tag`` key, a ``"tag": "final"`` entry in a JSON ``notes``, or ``FINAL`` in a text note), groups them per (kit, card, mode), takes
the warm median (cold + 2nd repeat dropped at >= 5 reps, only the cold one at 3-4) and prints one table: wall, the per-kit comparable time, steady / whole
util, ACTIVE / backend line, plus the speedup of FoldJet against every kit mode (kit time / FoldJet time). A cell with no result says ``unmeasured``.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
from pathlib import Path

HOME = Path.home()
ORDER = {"off": 0, "exact": 1, "exact_nohybrid": 2, "fast": 3, "big": 4, "foldjet": 9}


def load(dirs: list[Path]) -> list[dict]:
    rows = []
    for d in dirs:
        card = {"5090": "RTX 5090", "a5000": "A5000"}.get(d.name, "H100")
        for f in sorted(glob.glob(str(d / "*.jsonl"))):
            if ".attempt" in f:
                continue
            for line in Path(f).read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                r["_card"] = card
                r["_kit"] = r.get("kit") or Path(f).stem
                if r["_kit"] == "esmc" and r.get("model"):
                    r["_kit"] = "esmc " + str(r["model"]).replace("ESMC-", "")
                rows.append(r)
    return rows


def notes_json(r: dict) -> dict:
    n = r.get("notes")
    if isinstance(n, dict):
        return n
    if isinstance(n, str) and n.startswith("{"):
        try:
            return json.loads(n)
        except ValueError:
            return {}
    return {}


def is_final(r: dict) -> bool:
    if str(r.get("tag", "")).lower() == "final":
        return True
    nj = notes_json(r)
    if str(nj.get("tag", "")).lower() == "final":
        return True
    return isinstance(r.get("notes"), str) and "FINAL" in r["notes"]


def warm(vals: list[float]) -> float | None:
    v = [x for x in vals if x is not None]
    if not v:
        return None
    k = 2 if len(v) >= 5 else 1 if len(v) >= 3 else 0
    w = v[k:] or v
    return statistics.median(w)


def fmt(x, nd=2):
    return "unmeasured" if x is None else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        nargs="*",
        default=[
            str(HOME / "kit-results"),
            str(HOME / "kit-results/5090"),
            str(HOME / "kit-results/a5000"),
        ],
    )
    ap.add_argument("--out", default=str(HOME / "kit-results/FINAL_TABLE.md"))
    a = ap.parse_args()
    rows = [r for r in load([Path(p) for p in a.results]) if is_final(r)]
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(
            (r["_kit"], r["_card"], r.get("arm", "kit"), r.get("mode", "?")), []
        ).append(r)
    cells: dict[tuple, dict] = {}
    for (kit, card, arm, mode), rs in groups.items():
        ok = [r for r in rs if r.get("rc", 0) == 0 and r.get("wall_s") is not None]
        # per-rep rows (rep int) vs summary rows (rep == "summary"/absent: wall_s is already a warm median of the runner)
        per_rep = [r for r in ok if isinstance(r.get("rep"), int)]
        summ = [r for r in ok if not isinstance(r.get("rep"), int)]
        c: dict = {
            "kit": kit,
            "card": card,
            "arm": arm,
            "mode": mode,
            "n_rows": len(rs),
            "failed": len(rs) - len(ok),
        }
        src = per_rep or summ
        if per_rep:
            c["reps"] = len(per_rep)
            c["wall"] = warm([r["wall_s"] for r in per_rep])
            c["per"] = warm([r.get("per_design_s") for r in per_rep])
            c["steady"] = warm([r.get("steady") for r in per_rep])
            c["whole"] = warm([r.get("whole") for r in per_rep])
            c["sps"] = warm(
                [
                    (
                        r.get("kit_steady_s_per_step", r.get("loop_per_step_s"))
                        if arm == "kit"
                        else r.get("loop_per_step_s")
                    )
                    or notes_json(r).get("steady_s_per_step")
                    for r in per_rep
                ]
            )
        elif summ:
            summ.sort(
                key=lambda x: int(
                    (re.search(r"reps=(\d+)", str(x.get("notes"))) or [0, 0])[1]
                )
            )
            s = summ[-1]
            m_reps = re.search(r"reps=(\d+)", str(s.get("notes")))
            c.update(
                reps=int(m_reps[1]) if m_reps else len(summ),
                wall=s.get("wall_s"),
                per=s.get("per_design_s"),
                steady=s.get("steady"),
                whole=s.get("whole"),
            )
            nj = notes_json(s)
            if nj.get("s_per_step"):  # colabdesign summary rows: lists per repeat
                lst = [x for x in nj["s_per_step"] if isinstance(x, (int, float))]
                c["sps"] = warm(lst)
                c["reps"] = len(nj.get("rcs", lst))
                if nj.get("per_rep_total_s"):
                    c["per"] = warm(nj["per_rep_total_s"])
                if nj.get("wall_per_rep_s"):
                    c["wall"] = warm(nj["wall_per_rep_s"])
        else:
            c.update(reps=0)
        c["backend"] = (src[-1].get("backend_line") or "") if src else ""
        if not src:
            c["why"] = (rs[-1].get("notes") or "")[:160]
        cells[(kit, card, mode)] = c
    out = [
        "| kit / model | card | arm / mode | reps | wall s | per design s (comparable time) | s per step | steady util % | whole util % | speedup FoldJet vs this | backend / ACTIVE line |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for kit, card in sorted({(k, c) for k, c, _ in cells}):
        fj = cells.get((kit, card, "foldjet"))
        for mode in sorted(
            {m for k, c, m in cells if (k, c) == (kit, card)},
            key=lambda m: ORDER.get(m, 5),
        ):
            c = cells[(kit, card, mode)]
            sp = "-"
            if fj and mode != "foldjet" and c.get("per") and fj.get("per"):
                sp = f"{c['per'] / fj['per']:.2f}x"
            if fj and mode != "foldjet" and c.get("sps") and fj.get("sps"):
                sp += f" (s/step {c['sps'] / fj['sps']:.2f}x)"
            tag = "FoldJet" if mode == "foldjet" else f"kit {mode}"
            if c["reps"] == 0:
                out.append(
                    f"| {kit} | {card} | {tag} | 0 | unmeasured | unmeasured | | | | | {c.get('why', '')} |"
                )
                continue
            out.append(
                f"| {kit} | {card} | {tag} | {c['reps']} | {fmt(c.get('wall'), 1)} | {fmt(c.get('per'), 3 if (c.get('per') or 1) >= 0.05 else 5)} | {fmt(c.get('sps'), 4) if c.get('sps') else '-'} | "
                f"{fmt(c.get('steady'), 1) if c.get('steady') is not None else 'n/a'} | {fmt(c.get('whole'), 1) if c.get('whole') is not None else 'n/a'} | {sp} | "
                f"{(c.get('backend') or '')[:150].replace('|', '/')} |"
            )
    text = "\n".join(out)
    Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
