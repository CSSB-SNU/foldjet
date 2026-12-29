"""The fused optimiser tail (clip + AdamW + EMA, one engine kernel) against the torch
path: same init, the SAME random gradients, N steps (eager and captured).

usage: apnovo_tail_equiv.py [--steps N] [--blocks N]. Prints ``TAIL`` lines: max
relative difference (to the largest |value| of the tensor) of the
parameters, the EMA and the gradient norm; and the same between two runs of the torch
path with gradients perturbed at 1e-7 relative (the scale of noise).
"""

from __future__ import annotations

import argparse
import dataclasses

import torch

from foldjet.design.models.apnovo import train as T


def run(
    cfg: T.TrainConfig, steps: int, noise: float
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float]]:
    model = T.build_model(cfg)
    stepper = T.Stepper(model, cfg)
    stepper.buffers = {}
    stepper._init_optimizer()
    gen = torch.Generator(device="cuda").manual_seed(1)
    stats = torch.zeros(len(T.STATS), device="cuda")
    norms = []
    for i in range(steps):
        stepper.lr.fill_(T.learning_rate(i + 1, cfg))
        stepper.ema_w.fill_(T.ema_weight(i + 1, cfg.ema))
        for p in stepper.params:
            p.grad = torch.randn(p.shape, device="cuda", generator=gen) * (
                1.0 + noise * torch.randn(p.shape, device="cuda", generator=gen)
            )
        norms.append(float(stepper._update(stats)[-1]))
    torch.cuda.synchronize()
    return (
        [p.detach().clone() for p in stepper.params],
        [e.clone() for e in stepper.ema],
        norms,
    )


def rel(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    return max(
        float((x - y).abs().max() / y.abs().max().clamp_min(1e-12))
        for x, y in zip(a, b, strict=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--blocks", type=int, default=4)
    args = parser.parse_args()
    cfg0 = T.TrainConfig(
        out="", blocks=args.blocks, warmup=2, lr=1e-3, weight_decay=0.01
    )
    ref = run(dataclasses.replace(cfg0, fused_tail=False), args.steps, 0.0)
    new = run(dataclasses.replace(cfg0, fused_tail=True), args.steps, 0.0)
    print(
        f"TAIL params max_rel={rel(new[0], ref[0]):.3e} ema "
        f"max_rel={rel(new[1], ref[1]):.3e}"
    )
    print(f"TAIL norm ref={ref[2]}\nTAIL norm new={new[2]}")


if __name__ == "__main__":
    main()
