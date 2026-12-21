# ruff: noqa: T201, E501, SLF001, PLC0415 - the printed lines are the record
"""Kernel profile of the captured AlphaProtein Novo training step (random init, synthetic batches).

usage: apnovo_train_profile.py [--batch B] [--blocks N] [--steps N] [--sc 0|1]
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--sc", type=int, default=0)
    args = parser.parse_args()
    cfg = T.TrainConfig(out="", batch=args.batch, blocks=args.blocks)
    maker = D.Batches(D.SyntheticSource(8, 128, 0), D.DataConfig(), args.batch, 0)
    batches = [maker.make(i) for i in range(4)]
    for b in batches:
        b["self_cond"] = bool(args.sc)
    model = T.build_model(cfg)
    stepper = T.Stepper(model, cfg)
    stepper.precapture(batches[0])
    for i in range(5):
        stepper(batches[i % 4])
    torch.cuda.synchronize()
    t = time.time()
    for i in range(args.steps):
        stepper(batches[i % 4])
    torch.cuda.synchronize()
    print(f"MS_PER_STEP {(time.time() - t) / args.steps * 1e3:.2f} sc={args.sc}", flush=True)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(args.steps):
            stepper(batches[i % 4])
        torch.cuda.synchronize()
    rows = [e for e in prof.key_averages() if e.device_time_total > 0 and e.device_type.name == "CUDA"]
    rows.sort(key=lambda e: -e.device_time_total)
    total = sum(e.device_time_total for e in rows)
    print(f"total kernel ms/step {total / 1e3 / args.steps:.3f}")
    for e in rows[:40]:
        print(f"{e.device_time_total / args.steps:9.1f} us/step n/step={e.count / args.steps:6.1f} {e.key[:120]}")


if __name__ == "__main__":
    main()
