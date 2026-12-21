# ruff: noqa: T201 - the printed lines are the record
"""AlphaProtein Novo training step: same-process alternating A/B of the fused training ops against the unfused step.

usage: apnovo_train_ab.py [--batch B] [--blocks N] [--reps R] [--steps S] [--variants a,b,...]

Both sides are the captured step (CUDA graph: zero, forward, backward, clip, AdamW, EMA), same batch, random init. The reference (all training ops
off, ``grads_none`` off) stays resident; each variant is built, alternated with it ``R`` times (``S`` replays per timing, events), and freed.
The first two repetitions (cold, second) are dropped. One ``AB`` line per variant: median step times of both sides, the median of the per-pair
ratios, the min / max ratio, and the peak memory.
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics

import torch
from foldjet_engine.modules.apnovo import model as engine_model

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D

OFF = {"dense": False, "ada": False, "gate": False, "swiglu": False, "res": False}
VARIANTS: dict[str, tuple[dict[str, bool], bool]] = {
    "grads_none": (OFF, True),
    "dense": ({**OFF, "dense": True}, False),
    "ada": ({**OFF, "ada": True}, False),
    "gate": ({**OFF, "gate": True}, False),
    "swiglu": ({**OFF, "swiglu": True}, False),
    "res (with ada)": ({**OFF, "ada": True, "res": True}, False),
    "all": ({k: True for k in OFF}, True),
    **{f"all-{k}": ({**dict.fromkeys(OFF, True), k: False}, True) for k in OFF},
    "all-ada-res": ({**dict.fromkeys(OFF, True), "ada": False, "res": False}, True),
    "all-grads_none": (dict.fromkeys(OFF, True), False),
}


def spec(name: str) -> tuple[dict[str, bool], bool]:
    """A variant by name, or a ``+`` list of switches (``dense+ada+gate``, ``grads_none`` among them)."""
    if name in VARIANTS:
        return VARIANTS[name]
    tokens = set(name.split("+"))
    return {k: k in tokens for k in OFF}, "grads_none" in tokens


def build(
    cfg0: T.TrainConfig, fuse: dict[str, bool], grads_none: bool, batch: dict
) -> T.Stepper:
    engine_model._TRAIN_FUSE.update(fuse)  # noqa: SLF001
    cfg = dataclasses.replace(cfg0, grads_none=grads_none)
    stepper = T.Stepper(T.build_model(cfg), cfg)
    stepper.precapture(batch)
    for _ in range(3):
        stepper(batch)
    torch.cuda.synchronize()
    return stepper


def timed(stepper: T.Stepper, batch: dict, steps: int) -> float:
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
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
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--ref", default="off", help="the resident side: off (nothing fused) or any variant name")
    args = parser.parse_args()
    cfg0 = T.TrainConfig(out="", batch=args.batch, blocks=args.blocks)
    maker = D.Batches(D.SyntheticSource(8, 128, 0), D.DataConfig(), args.batch, 0)
    batch = maker.make(1)
    batch["self_cond"] = torch.tensor(0.0)
    ref = build(cfg0, *({"off": (OFF, False)}.get(args.ref) or spec(args.ref)), batch)
    for name in args.variants.split(","):
        fuse, gnone = spec(name)
        print(f"-- {name} against {args.ref}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        var = build(cfg0, fuse, gnone, batch)
        a, b, ratios = [], [], []
        for rep in range(args.reps):
            ta, tb = timed(ref, batch, args.steps), timed(var, batch, args.steps)
            if rep >= 2:  # cold and second repetition dropped
                a.append(ta)
                b.append(tb)
                ratios.append(ta / tb)
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(
            f"AB {name}: ref {statistics.median(a):.2f} ms  var {statistics.median(b):.2f} ms  "
            f"ratio median {statistics.median(ratios):.3f}x  min {min(ratios):.3f}  "
            f"max {max(ratios):.3f}  n={len(ratios)}  peak {peak:.1f} GB",
            flush=True,
        )
        del var
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
