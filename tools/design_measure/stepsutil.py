# ruff: noqa: PLR2004, T201, PTH123, SIM115
"""Per-pipeline-step GPU util: stepsutil.py SMI.csv STAMPED.log

STAMPED.log lines are ``<epoch> <text>`` (see stamp()); steps start at 'Pipeline step N of M: name'
and the last one ends at the last line. Prints mean util, idle seconds and 1 s bins below 50 % per step.
"""

from __future__ import annotations

import itertools
import re
import sys

from util import read


def main(smi: str, log: str) -> None:
    rows = read(smi)
    marks: list[tuple[float, str]] = []
    last = 0.0
    for line in open(log, errors="replace"):
        head, _, text = line.partition(" ")
        try:
            t = float(head)
        except ValueError:
            continue
        last = t
        m = re.search(r"Pipeline step (\d+) of \d+: (\w+)", text)
        if m:
            marks.append((t, m.group(2)))
    marks.append((last, "end"))
    for (t0, name), (t1, _) in itertools.pairwise(marks):
        sel = [u for s, u in rows if t0 <= s < t1]
        if not sel:
            continue
        low = sum(1 for u in sel if u < 50) / 10
        bins = [sel[i:i + 10] for i in range(0, len(sel), 10)]
        print("   bins(1s %):", " ".join(f"{sum(b) / len(b):.0f}" for b in bins))
        print(f"{name:16s} wall={t1 - t0:6.1f}s util={sum(sel) / len(sel):5.1f}% samples<50%={low:5.1f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
