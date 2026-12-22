"""Summarise ``MEAS`` lines: per arm (``ARM_rK``), drop the cold and the 2nd run, median
and spread.

usage: summ.py JOBLOG [ARM ...]
"""

from __future__ import annotations

import re
import statistics as st
import sys


def main(path: str, arms: list[str]) -> None:
    runs: dict[str, list[dict[str, float]]] = {}
    for line in open(path):
        m = re.match(r"MEAS (\w+?)_r(\d+) rc=(\d+) (.*)", line)
        if not m:
            continue
        kv = dict(re.findall(r"(\w+)=([-\d.na]+)", m.group(4)))
        kv["rc"] = m.group(3)
        runs.setdefault(m.group(1), []).append(
            {k: float(v) for k, v in kv.items() if v != "nan"}
        )
    for arm, rs in runs.items():
        if arms and arm not in arms:
            continue
        ok = [r for r in rs if r["rc"] == 0]
        warm = ok[2:]
        print(
            f"ARM {arm}: runs={len(rs)} rc0={len(ok)} warm(after dropping "
            f"cold+2nd)={len(warm)}"
        )
        for key in (
            "wall",
            "whole",
            "steady",
            "steady_s",
            "steady10",
            "idle10",
            "window_s",
            "wsteady",
            "min1s",
            "idle",
            "tail50",
        ):
            vals = [r[key] for r in warm if key in r]
            if vals:
                print(
                    f"  {key}: median={st.median(vals):.2f} min={min(vals):.2f} "
                    f"max={max(vals):.2f}"
                )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
