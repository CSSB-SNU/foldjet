"""GPU utilisation of one command from an ``nvidia-smi`` 100 ms sampling log (stdlib
only).

usage: util.py SMI.csv T0 T1      (T0, T1: epoch seconds of the command's start and end)

Whole util: mean of the samples inside [T0, T1] (process start to end, zeros included).
Steady util: mean over the window from the first to the last 1 s bin whose mean is >= 50
%.
Steady10 util: the same span with its first and last 10 % cut (the ramp and the tail of
a command), and ``idle`` = the share of its samples below 50 %.
Prints ``whole=<pct> steady=<pct> steady_s=<seconds> steady10=<pct> idle10=<pct>
wall=<seconds> n=<samples>``.
"""

from __future__ import annotations

import datetime as dt
import sys


def read(path: str) -> list[tuple[float, float]]:
    rows = []
    for line in open(path):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            stamp = dt.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((stamp, float(parts[1])))
        except ValueError:
            continue
    return rows


def main(path: str, t0: float, t1: float) -> None:
    rows = [r for r in read(path) if t0 <= r[0] <= t1]
    if not rows:
        print("whole=nan steady=nan steady_s=0 wall=0 n=0")
        return
    whole = sum(u for _, u in rows) / len(rows)
    bins: dict[int, list[float]] = {}
    for stamp, util in rows:
        bins.setdefault(int(stamp - t0), []).append(util)
    busy = sorted(b for b, v in bins.items() if sum(v) / len(v) >= 50)
    if busy:
        lo, hi = busy[0], busy[-1]
        win = [u for stamp, u in rows if lo <= int(stamp - t0) <= hi]
        steady, span = sum(win) / len(win), hi - lo + 1
        half = [u for stamp, u in rows if lo + 0.5 * span <= stamp - t0 <= hi + 1]
        tail50 = sum(half) / len(half)
        cut = 0.1 * span
        core = [u for stamp, u in rows if lo + cut <= stamp - t0 <= hi + 1 - cut]
        steady10 = sum(core) / len(core) if core else float("nan")
        idle10 = 100.0 * sum(u < 50 for u in core) / len(core) if core else float("nan")
    else:
        steady, span, steady10, idle10, tail50 = (
            0.0,
            0,
            float("nan"),
            float("nan"),
            float("nan"),
        )
    print(
        f"whole={whole:.1f} steady={steady:.1f} steady_s={span} "
        f"steady10={steady10:.1f} idle10={idle10:.1f} tail50={tail50:.1f}"
        f" wall={t1 - t0:.1f} n={len(rows)}"
    )


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
