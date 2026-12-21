# ruff: noqa: T201 - the printed lines are the record
"""AlphaProtein Novo training step: top kernels of one eager step, by CUDA time.

usage: apnovo_train_profile.py [--batch B] [--blocks N] [--top N] [--bf16]

Random init, torch profiler.
"""

from __future__ import annotations

import argparse

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    cfg = T.TrainConfig(
        out="",
        batch=args.batch,
        blocks=args.blocks,
        graph=False,
        attn_dtype="bf16" if args.bf16 else "fp32",
    )
    source = D.SyntheticSource(8, 128, 0)
    batch = D.Batches(source, D.DataConfig(), args.batch, 0).make(0)
    batch["self_cond"] = torch.tensor(0.0)
    stepper = T.Stepper(T.build_model(cfg), cfg)
    for _ in range(3):
        stepper(batch)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        stepper(batch)
        torch.cuda.synchronize()
    table = prof.key_averages().table(
        sort_by="cuda_time_total", row_limit=args.top, max_name_column_width=90
    )
    print(table)


if __name__ == "__main__":
    main()
