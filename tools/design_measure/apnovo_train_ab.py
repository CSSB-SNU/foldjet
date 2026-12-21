# ruff: noqa: T201 - the printed lines are the record
"""AlphaProtein Novo training step: A/B of the engine's fused training ops.

usage: apnovo_train_ab.py [--batch B] [--blocks N] [--reps R] [--steps S]
                          [--variants a,b,...] [--ref SPEC]

Same process, alternating: both sides are the captured step (CUDA graph: zero,
forward, backward, clip, AdamW, EMA), same batch, random init. A side is ``off``
(no fused op) or a ``+`` list of the engine's switches (``dense``, ``ada``:
``foldjet_engine.modules.apnovo.model._TRAIN_FUSE``). The reference side stays
resident; each variant is built, alternated with it ``R`` times (``S`` replays per
timing, events) and freed. The first two repetitions (cold, second) are dropped.
One ``AB`` line per variant: median step times of both sides, the median of the
per-pair ratios (reference / variant), their min / max, and the peak memory.
"""

from __future__ import annotations

import argparse
import statistics

import torch
from foldjet_engine.modules.apnovo import model as engine_model

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D

SWITCHES = tuple(engine_model._TRAIN_FUSE)  # noqa: SLF001
DROPPED = 2  # repetitions dropped: cold and second


def build(cfg: T.TrainConfig, spec: str, batch: dict) -> T.Stepper:
    on = set() if spec == "off" else set(spec.split("+"))
    unknown = on - set(SWITCHES)
    if unknown:
        message = f"unknown switch {sorted(unknown)}: {SWITCHES}"
        raise SystemExit(message)
    engine_model._TRAIN_FUSE.update({k: k in on for k in SWITCHES})  # noqa: SLF001
    stepper = T.Stepper(T.build_model(cfg), cfg)
    stepper.precapture(batch)
    for _ in range(3):
        stepper(batch)
    torch.cuda.synchronize()
    return stepper


def timed(stepper: T.Stepper, batch: dict, steps: int) -> float:
    start, stop = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(steps):
        stepper(batch)
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--variants", default="dense,ada,dense+ada")
    parser.add_argument(
        "--ref", default="off", help="the resident side: off or a + list of switches"
    )
    args = parser.parse_args()
    cfg = T.TrainConfig(out="", batch=args.batch, blocks=args.blocks)
    batch = D.Batches(D.SyntheticSource(8, 128, 0), D.DataConfig(), args.batch, 0).make(
        1
    )
    batch["self_cond"] = torch.tensor(0.0)
    ref = build(cfg, args.ref, batch)
    for name in args.variants.split(","):
        print(f"-- {name} against {args.ref}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        var = build(cfg, name, batch)
        a, b, ratios = [], [], []
        for rep in range(args.reps):
            ta, tb = timed(ref, batch, args.steps), timed(var, batch, args.steps)
            if rep >= DROPPED:
                a.append(ta)
                b.append(tb)
                ratios.append(ta / tb)
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(
            f"AB {name}: ref {statistics.median(a):.2f} ms  "
            f"var {statistics.median(b):.2f} ms  "
            f"ratio median {statistics.median(ratios):.3f}x  min {min(ratios):.3f}  "
            f"max {max(ratios):.3f}  n={len(ratios)}  peak {peak:.1f} GB",
            flush=True,
        )
        del var
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
