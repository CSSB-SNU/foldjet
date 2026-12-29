# ruff: noqa: DTZ007, PLR2004, T201, PTH123, SIM115
"""The one steady window of every row: first to last busy 100 ms sample, nothing cut inside.

usage: window.py smi SMI.csv T0 T1          (``nvidia-smi`` 100 ms log, T0/T1 epoch seconds of the command)
       window.py nsys ae.sqlite             (kernel/memcpy/memset union of an ``nsys --cuda-graph-trace=graph`` run, same rule)
       window.py nsys ae.sqlite --gaps 1.0  (also lists the idle gaps >= 1.0 ms inside the window)

Definition (identical for both sources; 100 ms samples of the device-wide utilisation, all processes):
a *busy run* is >= 5 consecutive samples (0.5 s) that are each >= 90 %. The window starts at the first sample of the
first busy run and ends after the last sample of the last busy run. Before it: process start, imports, model build,
warm-up and graph capture; after it: teardown. Nothing inside is trimmed, so every gap between designs, steps or
sub-steps counts. Prints ``window_s``, ``steady`` (mean over the window), ``whole`` (T0..T1, smi only), ``min1s`` (worst
1 s bin inside) and ``idle`` (share of samples below 50 %).
"""

from __future__ import annotations

import sys

from util import read

BIN = 0.1
THRESHOLD = (
    90.0  # a busy sample: the card was running something for >= 90 % of the 100 ms
)
RUN = 5


def window(samples: list[float]) -> tuple[int, int] | None:
    """Index range [lo, hi) of the first sample of the first busy run to the last sample of the last busy run."""
    runs, start = [], None
    for i, u in enumerate([*samples, -1.0]):
        if u >= THRESHOLD and start is None:
            start = i
        elif u < THRESHOLD and start is not None:
            if i - start >= RUN:
                runs.append((start, i))
            start = None
    return (runs[0][0], runs[-1][1]) if runs else None


def report(samples: list[float], whole: float | None = None) -> str:
    w = window(samples)
    if w is None:
        return "window_s=0 steady=nan"
    lo, hi = w
    win = samples[lo:hi]
    bins = [win[i : i + 10] for i in range(0, len(win) - 9, 10)]
    worst = min(sum(b) / len(b) for b in bins) if bins else float("nan")
    idle = 100.0 * sum(u < 50 for u in win) / len(win)
    out = f"window_s={len(win) * BIN:.2f} steady={sum(win) / len(win):.2f} min1s={worst:.1f} idle={idle:.2f}"
    return out + (f" whole={whole:.1f}" if whole is not None else "")


def smi_series(path: str, t0: float, t1: float) -> tuple[list[float], float]:
    rows = [r for r in read(path) if t0 <= r[0] <= t1]
    whole = sum(u for _, u in rows) / len(rows) if rows else float("nan")
    return [u for _, u in rows], whole


def merged_intervals(path: str) -> list[list[int]]:
    import sqlite3

    db = sqlite3.connect(path)
    names = [
        r[0] for r in db.execute("select name from sqlite_master where type='table'")
    ]
    iv: list[tuple[int, int]] = []
    for t in names:
        if t.startswith("CUPTI_ACTIVITY_KIND_") and any(
            k in t for k in ("KERNEL", "MEMCPY", "MEMSET", "GRAPH_TRACE")
        ):
            iv += db.execute(f"select start, end from {t}").fetchall()
    iv.sort()
    merged: list[list[int]] = []
    for s, e in iv:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def nsys_series(merged: list[list[int]]) -> tuple[list[float], int]:
    t0 = merged[0][0]
    n = (merged[-1][1] - t0) // int(BIN * 1e9) + 1
    busy = [0.0] * n
    step = int(BIN * 1e9)
    for s, e in merged:
        b = (s - t0) // step
        while True:
            lo, hi = t0 + b * step, t0 + (b + 1) * step
            busy[b] += min(e, hi) - max(s, lo)
            if e <= hi:
                break
            b += 1
    return [100.0 * x / step for x in busy], t0


def main() -> None:
    if sys.argv[1] == "smi":
        series, whole = smi_series(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
        print(report(series, whole))
        return
    merged = merged_intervals(sys.argv[2])
    series, t0 = nsys_series(merged)
    print("nsys " + report(series))
    if "--bins" in sys.argv:
        print(
            "1 s bins (kernel-union busy %):",
            " ".join(
                f"{sum(series[i : i + 10]) / len(series[i : i + 10]):.0f}"
                for i in range(0, len(series), 10)
            ),
        )
    if "--gaps" in sys.argv:
        floor = float(sys.argv[sys.argv.index("--gaps") + 1]) * 1e6
        w = window(series)
        if w is None:
            return
        a, b = t0 + int(w[0] * BIN * 1e9), t0 + int(w[1] * BIN * 1e9)
        gaps = [
            (merged[i][1], merged[i + 1][0] - merged[i][1])
            for i in range(len(merged) - 1)
            if a <= merged[i][1] <= b and merged[i + 1][0] - merged[i][1] >= floor
        ]
        busy = sum(min(e, b) - max(s, a) for s, e in merged if e > a and s < b)
        print(
            f"kernel-union busy in window = {100 * busy / (b - a):.2f} % ; gaps >= {floor / 1e6:g} ms: n={len(gaps)} total={sum(g for _, g in gaps) / 1e6:.1f} ms"
        )
        every = [
            merged[i + 1][0] - merged[i][1]
            for i in range(len(merged) - 1)
            if a <= merged[i][1] <= b
        ]
        edges = (0, 5e3, 20e3, 100e3, 300e3, 1e6, 5e6, 1e12)
        print("idle by gap size (all gaps in the window):")
        for lo, hi in zip(edges, edges[1:], strict=False):
            sel = [g for g in every if lo <= g < hi]
            print(
                f"  [{lo / 1e3:g}, {hi / 1e3:g}) us: n={len(sel)} total={sum(sel) / 1e6:.1f} ms"
            )
        if "--list" in sys.argv:
            for g0, gl in gaps:
                print(f"  t={(g0 - a) / 1e9:8.3f} s  gap={gl / 1e6:8.2f} ms")


if __name__ == "__main__":
    main()
