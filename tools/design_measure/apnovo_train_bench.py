# ruff: noqa: E501, D102, D103, C408, PT018, CPY001, T201, PLC0415, FBT001, SLF001, PLR2004, PLR0913, ANN001, ANN202, ANN204, D101, D107, ERA001
"""AlphaProtein Novo training step time: the captured step (zero, forward, backward, clip, AdamW, EMA) of variants, same process, same batch, random init.

usage: apnovo_train_bench.py [--batch B] [--blocks N] [--steps N] [--variant NAME ...]

Prints ``BENCH <variant>: ms_per_step=... peak_gb=...`` (warm replays only: the capture and the first replays are not timed).
"""

from __future__ import annotations

import argparse
import dataclasses
import time

import torch
from foldjet_engine.modules.apnovo import model as engine_model

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D

VARIANTS = {
    "base (fp32 attention, fp32 backward GEMMs, explicit LN)": dict(
        cfg=dict(tf32_backward=False), torch_ln=False
    ),
    "tf32 backward GEMMs": dict(cfg=dict(tf32_backward=True), torch_ln=False),
    "tf32 backward + F.layer_norm": dict(cfg=dict(tf32_backward=True), torch_ln=True),
    "tf32 backward + F.layer_norm + bf16 attention (opt-in)": dict(
        cfg=dict(tf32_backward=True, attn_dtype="bf16"), torch_ln=True
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="the variants are run this many times, interleaved; the best round of each is reported",
    )
    args = parser.parse_args()
    cfg0 = T.TrainConfig(out="", batch=args.batch, blocks=args.blocks)
    maker = D.Batches(D.SyntheticSource(8, 128, 0), D.DataConfig(), args.batch, 0)
    batches = [maker.make(i) for i in range(4)]
    best: dict[str, float] = {}
    for _ in range(args.rounds):
        for name, spec in VARIANTS.items():
            cfg = dataclasses.replace(cfg0, **spec["cfg"])
            engine_model._TORCH_LN_GRAD[0] = spec["torch_ln"]
            torch.cuda.reset_peak_memory_stats()
            model = T.build_model(cfg)
            stepper = T.Stepper(model, cfg)
            stepper.precapture(batches[0])
            for i in range(5):
                stepper(batches[i % 4])
            torch.cuda.synchronize()
            began = time.time()
            for i in range(args.steps):
                stepper(batches[i % 4])
            torch.cuda.synchronize()
            ms = 1000 * (time.time() - began) / args.steps
            best[name] = min(best.get(name, 1e9), ms)
            print(
                f"  {name}: {ms:.2f} ms  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
                flush=True,
            )
            del stepper, model
            torch.cuda.empty_cache()
    base = best[next(iter(best))]
    for name, ms in best.items():
        print(
            f"BENCH {name}: ms_per_step={ms:.2f} speedup={base / ms:.3f}x", flush=True
        )


if __name__ == "__main__":
    main()
