"""Eager profile of the AlphaProtein Novo training step by aten op and input shapes
(random init)."""

from __future__ import annotations

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet.design.models.apnovo import train as T
from foldjet.design.models.apnovo import train_data as D


def main() -> None:
    cfg = T.TrainConfig(out="", blocks=32, graph=False)
    maker = D.Batches(D.SyntheticSource(8, 128, 0), D.DataConfig(), 16, 0)
    batches = [maker.make(i) for i in range(4)]
    for b in batches:
        b["self_cond"] = False
    model = T.build_model(cfg)
    stepper = T.Stepper(model, cfg)
    for i in range(3):
        stepper(batches[i])
    torch.cuda.synchronize()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
    ) as prof:
        stepper(batches[0])
        torch.cuda.synchronize()
    print(
        prof.key_averages(group_by_input_shape=True).table(
            sort_by="cuda_time_total",
            row_limit=400,
            max_name_column_width=40,
            max_shapes_column_width=70,
        )
    )


if __name__ == "__main__":
    main()
