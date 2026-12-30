"""Bucket-affine work scheduler of a batch run: pure logic (no CUDA, no IO), shared by the parent process (`foldjet.runtime.batch.runner`) and
the `simulate` dry run.

Targets are grouped by their exact FoldJet size bucket (BucketShape.select(tokens, atoms, 1): token bucket, atom bucket). Inside a bucket the targets
are ordered by estimated cost, largest first. A worker asks for its next target with `pick(worker)`:
  (a) affinity: the next target of the bucket the worker holds (its CUDA graphs stay warm);
  (b) claim:    that bucket is empty -> the unclaimed bucket (no live holder) with the largest priority (`order`: "total" = remaining summed cost,
                "largest" = largest single remaining target) -> big work first, the tail is small targets;
  (c) steal:    no unclaimed bucket is left -> share the bucket with the largest remaining cost with its holder(s).
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from pathlib import Path


class Scheduler:
    def __init__(self, items: list[dict], order: str = "total", first=None):
        """items: dicts with t (name), bucket (tuple), cost (est. seconds), tokens, atoms. first(bucket) -> bool: such buckets are claimed / stolen
        before all others whatever their priority (small concurrency: large buckets before the small ones the extra slots can share).
        """
        self.first = first
        self.order = order
        self.info = {it["t"]: it for it in items}
        by = defaultdict(list)
        for it in items:
            by[it["bucket"]].append(it)
        # order=input (ablation): no size ordering, every pick takes the earliest-listed unassigned target (its bucket only labels its graphs)
        key = (
            (lambda x: x["idx"])
            if order == "input"
            else (lambda x: (-x["cost"], x["t"]))
        )
        self.queues = {b: deque(sorted(v, key=key)) for b, v in by.items()}
        self.holders: dict = defaultdict(set)  # bucket -> workers currently holding it
        self.wbucket: dict = {}  # worker -> bucket it holds

    # ---- queries
    def remaining_cost(self, b) -> float:
        return sum(x["cost"] for x in self.queues.get(b, ()))

    def _prio(self, b) -> float:
        q = self.queues[b]
        return (
            self.remaining_cost(b)
            if self.order == "total"
            else max(x["cost"] for x in q)
        )

    def unassigned(self, allow=None) -> int:
        return sum(len(q) for b, q in self.queues.items() if allow is None or allow(b))

    # ---- mutations
    def _hold(self, w, b) -> None:
        old = self.wbucket.get(w)
        if old is not None:
            self.holders[old].discard(w)
        self.wbucket[w] = b
        self.holders[b].add(w)

    def pick(self, w, allow=None):
        """-> (item, how) with how in {affinity, claim, steal}, or None when nothing is unassigned (among the buckets `allow(bucket)` accepts,
        when given: a small-concurrency slot only takes small buckets).
        """
        b = self.wbucket.get(w)
        if self.order == "input":
            live = [
                x for x, q in self.queues.items() if q and (allow is None or allow(x))
            ]
            if not live:
                if b is not None:
                    self.holders[b].discard(w)
                    self.wbucket.pop(w, None)
                return None
            best = min(live, key=lambda x: self.queues[x][0]["idx"])
            how = "affinity" if best == b else "claim"
            self._hold(w, best)
            return self.queues[best].popleft(), how
        if b is not None and self.queues.get(b) and (allow is None or allow(b)):
            return self.queues[b].popleft(), "affinity"
        live = [x for x, q in self.queues.items() if q and (allow is None or allow(x))]
        if not live:
            if b is not None:
                self.holders[b].discard(w)
                self.wbucket.pop(w, None)
            return None
        free = [x for x in live if not (self.holders[x] - {w})]
        how = "claim" if free else "steal"
        best = max(
            free or live,
            key=lambda x: (bool(self.first and self.first(x)), self._prio(x), x),
        )
        self._hold(w, best)
        return self.queues[best].popleft(), how

    def requeue(self, t: str) -> None:
        """Back to the front of its bucket (a dead worker's in-flight target, a retry)."""
        it = self.info[t]
        q = self.queues.setdefault(it["bucket"], deque())
        if it not in q:
            q.appendleft(it)

    def remove(self, t: str) -> None:
        it = self.info[t]
        q = self.queues.get(it["bucket"])
        if q and it in q:
            q.remove(it)

    def drop_worker(self, w) -> None:
        b = self.wbucket.pop(w, None)
        if b is not None:
            self.holders[b].discard(w)

    def adopt(self, w, t: str) -> None:
        """Worker w got target t outside pick() (a revoked lookahead target): it now holds t's bucket."""
        self._hold(w, self.info[t]["bucket"])


# ---- cost model ------------------------------------------------------------------------------------------------------------------------------------


def cost_model(
    per_target_tsv: Path | None,
    run_dirs=(),
    sizes: dict | None = None,
    fit_min_tokens: int = 256,
):
    """est(t, tokens) -> seconds. Measured per-target seconds when known: `run_dirs` (earlier FoldBench outputs, `<dir>/<t>/run.json` total_s,
    read-only) first, then `per_target_tsv` (target, af3_tokens, seconds; foldbench_cost_s.tsv: the measured FoldJet seconds per target of the
    2026-11-16/17 FoldBench runs). Otherwise a log-log least-squares fit
    sec = a * tokens^b over the measured targets with >= `fit_min_tokens` tokens (the unmeasured ones are the large ones); tokens^2.5 without data.
    """
    import json

    measured: dict[str, float] = {}
    toks: dict[str, float] = {}
    if per_target_tsv is not None and Path(per_target_tsv).exists():
        for line in Path(per_target_tsv).read_text().splitlines()[1:]:
            f = line.split("\t")
            try:
                tok, sec = float(f[1]), float(f[2])
            except (IndexError, ValueError):
                continue
            if tok > 0 and sec > 0:
                measured[f[0]], toks[f[0]] = sec, tok
    for d in run_dirs:
        for rj in Path(d).glob("*/run.json"):
            t = rj.parent.name
            try:
                sec = float(json.loads(rj.read_text())["total_s"])
            except Exception:  # a partial file
                continue
            if sec > 0 and (rj.parent / "done").exists():
                measured[t] = sec
                if sizes and t in sizes:
                    toks[t] = float(sizes[t])
    pts = [
        (math.log(toks[t]), math.log(s))
        for t, s in measured.items()
        if toks.get(t, 0) >= fit_min_tokens
    ]
    if len(pts) >= 10:
        n = len(pts)
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum(
            (p[0] - mx) ** 2 for p in pts
        )
        a = math.exp(my - b * mx)
    else:
        a, b = 2.0 / 128**2.5, 2.5
    desc = f"measured for {len(measured)} targets, else {a:.3g} * tokens^{b:.2f}"

    def est(t: str, tokens: int) -> float:
        return measured.get(t, a * max(tokens, 1) ** b)

    return est, desc


# The log-log fit of benchmarks/foldbench/foldbench_cost_s.tsv (1,067 targets with >= 256 tokens; H100, af3 bf16, compile + CUDA graphs,
# 5 trunk seeds x 5 samples, 200 steps, 11 recycles) and the mean of the smaller ones: the cost scale of a batch without measurements.
FIT_A, FIT_B, FIT_FLOOR_S, FIT_RUNS = 9.19e-4, 1.566, 4.3, 5


#: Per-model warm seconds of ONE trunk seed: max(floor, a * tokens^b), (a, b, floor). Measured on H100 with
#: docs/examples/inference/graph-buckets-bf16.yaml and each model's default recycles / steps / samples, on a FoldBench size ladder
#: (2 targets in each of the 256 / 384 / 768 / 1152 token buckets; the second target of a bucket is warm): floor = the warm 256-bucket target,
#: (a, b) = log-log fit of the warm targets >= 300 tokens. On 16 other FoldBench targets (129-364 tokens) the median estimate error is
#: 1.04-1.27x (the AF3 fit alone: 1.8-3.9x, too low). Models not listed use the AF3 fit (rosettafold3: per-target times too uneven to fit).
#: `mol1` and `opendde-v2` (2026-12-17, engine newshapes, 1 seed): the same ladder with ONE warm target per bucket (7uba 256, 7fu2 384, 8w4b 768, 8q1k 1154
#: tokens), so (a, b) is a fit through three points and has not been checked on other targets.
MODEL_COST: dict[str, tuple[float, float, float]] = {
    "af3": (3.52e-3, 1.161, 3.10),
    "boltz2": (4.50e-3, 1.154, 3.54),
    "chai1": (7.44e-4, 1.463, 3.46),
    "esmfold2": (1.39e-3, 1.281, 2.00),
    "intellifold2": (8.68e-5, 1.889, 3.32),
    "opendde": (1.07e-4, 1.861, 3.42),
    "opendde-v2": (7.53e-5, 1.927, 3.55),
    "mol1": (7.98e-6, 2.148, 1.74),
    "openfold3": (4.32e-3, 1.135, 2.77),
    "openfold3-preview2": (5.70e-3, 1.091, 3.19),
    "protenix1": (5.52e-3, 1.097, 2.77),
    "protenix2": (3.38e-4, 1.572, 2.85),
}


def default_cost(tokens: int, runs: int = FIT_RUNS, model: str | None = None) -> float:
    """Estimated seconds of one target with `runs` trunk seeds, from its token count alone (only the ordering and the small-target
    threshold of the scheduler use it: a wrong scale costs time, never a result). ``model``: its row of `MODEL_COST`, else the AF3 fit.
    """
    if model in MODEL_COST:
        a, b, floor = MODEL_COST[model]
        return runs * max(floor, a * max(tokens, 1) ** b)
    return runs / FIT_RUNS * max(FIT_FLOOR_S, FIT_A * max(tokens, 1) ** FIT_B)


# ---- dry run ---------------------------------------------------------------------------------------------------------------------------------------


def simulate(
    items: list[dict], n_workers: int, order: str, switch_s: float = 0.0
) -> dict:
    """Event simulation with the estimated costs (no lookahead, no failures): makespan, per-worker busy, finish spread, picks by kind."""
    s = Scheduler(items, order)
    clock = [0.0] * n_workers
    last_b = [None] * n_workers
    hows: dict = defaultdict(int)
    busy = [0.0] * n_workers
    active = set(range(n_workers))
    while active:
        w = min(active, key=lambda k: clock[k])
        r = s.pick(w)
        if r is None:
            active.discard(w)
            continue
        it, how = r
        hows[how] += 1
        dt = it["cost"] + (switch_s if it["bucket"] != last_b[w] else 0.0)
        last_b[w] = it["bucket"]
        clock[w] += dt
        busy[w] += dt
    return {
        "order": order,
        "makespan_s": max(clock),
        "finish_s": clock,
        "spread_s": max(clock) - min(clock),
        "busy_s": busy,
        "picks": dict(hows),
        "ideal_s": sum(busy) / n_workers,
    }
