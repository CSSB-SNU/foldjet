# ruff: noqa: E501, D102, D103, C408, PT018, CPY001, T201, PLC0415, FBT001, SLF001, PLR2004, PLR0913, ANN001, ANN202, ANN204, D101, D107, ERA001
"""AlphaProtein Novo training step: the top kernels of one eager step (torch profiler, random init), by CUDA time.

usage: apnovo_train_profile.py [--batch B] [--blocks N] [--top N]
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
    batch = D.Batches(D.SyntheticSource(8, 128, 0), D.DataConfig(), args.batch, 0).make(
        0
    )
    batch["self_cond"] = torch.tensor(0.0)
    stepper = T.Stepper(T.build_model(cfg), cfg)
    for _ in range(3):
        stepper(batch)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        stepper(batch)
        torch.cuda.synchronize()
    print(
        prof.key_averages().table(
            sort_by="cuda_time_total", row_limit=args.top, max_name_column_width=90
        )
    )


if __name__ == "__main__":
    main()
