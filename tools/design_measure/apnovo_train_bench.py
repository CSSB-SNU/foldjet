# ruff: noqa: T201 - the printed lines are the record
"""AlphaProtein Novo training step time: the captured step, variants, one process.

usage: apnovo_train_bench.py [--batch B] [--blocks N] [--steps N] [--rounds R]

The captured step (zero, forward, backward, clip, AdamW, EMA), same batch, random
init. Prints ``BENCH <variant>: ms_per_step=... speedup=...`` (warm replays only: the
capture and the first replays are not timed; the variants run interleaved and the
best round of each is reported).
"""

from __future__ import annotations

import argparse
import dataclasses
import time

import torch
from foldjet_engine.modules.apnovo import model as engine_model

from foldjet.design.apnovo import train as T
from foldjet.design.apnovo import train_data as D

WARMUP = 2  # rounds dropped before the median (the cold one and the second)
WARMUP = 2  # rounds dropped before the median (the cold one and the second)
VARIANTS = {
    "default cuBLAS": ({"blas": "cublas"}, True),
    "preferred_blas_library cublaslt": ({"blas": "cublaslt"}, True),
}
OLD_VARIANTS = {
    "base (fp32 attention, fp32 backward GEMMs, explicit LN)": (
        {"tf32_backward": False},
        False,
    ),
    "tf32 backward GEMMs": ({"tf32_backward": True}, False),
    "tf32 backward + F.layer_norm": ({"tf32_backward": True}, True),
    "tf32 backward + F.layer_norm + bf16 attention (opt-in)": (
        {"tf32_backward": True, "attn_dtype": "bf16"},
        True,
    ),
}


def time_variant(
    cfg: T.TrainConfig, batches: list[dict[str, torch.Tensor]], steps: int
) -> tuple[float, float]:
    """``(ms per step, peak GB)`` of the captured step of ``cfg``."""
    torch.cuda.reset_peak_memory_stats()
    model = T.build_model(cfg)
    stepper = T.Stepper(model, cfg)
    stepper.precapture(batches[0])
    for i in range(5):
        stepper(batches[i % 4])
    torch.cuda.synchronize()
    began = time.time()
    for i in range(steps):
        stepper(batches[i % 4])
    torch.cuda.synchronize()
    ms = 1000 * (time.time() - began) / steps
    peak = torch.cuda.max_memory_allocated() / 2**30
    del stepper, model
    torch.cuda.empty_cache()
    return ms, peak


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--off",
        default="",
        help="A/B: _TRAIN_FUSE switch(es) (comma separated), off in A, on in B",
    )
    args = parser.parse_args()
    variants = VARIANTS
    if args.off:
        off = args.off.split(",")
        variants = {
            f"A: {args.off} off": ({"off": off}, True),
            f"B: {args.off} on": ({}, True),
        }
    cfg0 = T.TrainConfig(out="", batch=args.batch, blocks=args.blocks)
    maker = D.Batches(D.SyntheticSource(8, 128, 0), D.DataConfig(), args.batch, 0)
    batches = [maker.make(i) for i in range(4)]
    rounds: dict[str, list[float]] = {}
    for _ in range(args.rounds):
        for name, (changes, torch_ln) in variants.items():
            engine_model._TORCH_LN_GRAD[0] = torch_ln  # noqa: SLF001
            opts = dict(changes)
            disabled = opts.pop("off", [])
            for key in engine_model._TRAIN_FUSE:  # noqa: SLF001
                engine_model._TRAIN_FUSE[key] = key not in disabled  # noqa: SLF001
            torch.backends.cuda.preferred_blas_library(opts.pop("blas", "cublas"))
            cfg = dataclasses.replace(cfg0, **opts)
            ms, peak = time_variant(cfg, batches, args.steps)
            rounds.setdefault(name, []).append(ms)
            print(f"  {name}: {ms:.2f} ms  peak {peak:.1f} GB", flush=True)
    # the cold and the second round are dropped; the median of the rest
    kept = {n: r[WARMUP:] if len(r) > WARMUP + 1 else r for n, r in rounds.items()}
    med = {n: sorted(r)[len(r) // 2] for n, r in kept.items()}
    base = med[next(iter(med))]
    for name, ms in med.items():
        lo, hi = min(kept[name]), max(kept[name])
        print(
            f"BENCH {name}: ms_per_step={ms:.2f} (min {lo:.2f} max {hi:.2f}) "
            f"speedup={base / ms:.3f}x"
        )


if __name__ == "__main__":
    main()
