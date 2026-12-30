"""Genie's DDIM sampler as one captured CUDA-graph step.

The release's ``DDIMSampler`` (``eta`` 1, 100 of the 1000 training steps, ``direction_scale`` 0.8 for chains up to 300 residues and 0.0
above)::

    z   = x_s - f(x_s, s)                                  the model's output is the noisy input minus the noise it predicts
    x0  = (x_s - sqrt(1 - abar_s) z) / sqrt(abar_s)
    x_t = sqrt(abar_t) x0 + direction_scale sqrt(1 - abar_t - sigma^2) z + noise_scale sigma eps,   sigma = eta sqrt((1-abar_t)/(1-abar_s) (1 - abar_s/abar_t))

with ``t = s - 10``; the last step (``s = 1``) returns ``x0``. Every per-step number is a table row read by a step counter on the card, and
the noise of every step is drawn ahead (per sample, from its own stream) into one buffer, so a replay is the step and nothing else.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from foldjet.models.design.generation.sampler_base import StepGraph
from foldjet.models.design.models.genie3.model import Genie3Denoiser, Static

__all__ = ["DDIMConfig", "Run", "Tables", "betas", "make_tables"]


@dataclass(frozen=True)
class DDIMConfig:
    """The sampler's settings (``generation/config/diffusion/sampler/ddim.py``); its ``direction_scale`` (a per-sample number: 0.8 up to 300 residues, 0.0 above, says the README) is a buffer of the run, see :meth:`Run.set_direction_scale`."""

    n_sample_step: int = 100
    noise_scale: float = 1.0
    eta: float = 1.0
    n_timestep: int = 1000

    @property
    def step_size(self) -> int:
        return self.n_timestep // self.n_sample_step

    @property
    def steps(self) -> int:
        """The number of steps the loop takes: the release walks ``range(1, n_timestep + 1, step_size)``."""
        return len(range(1, self.n_timestep + 1, self.step_size))


@dataclass
class Tables:
    """Per-step rows (index ``k`` = 0 is the first step, timestep ``s = n_timestep - step_size + 1``)."""

    timestep_index: torch.Tensor  # [S] long: index into the model's timestep table, (s / 1000 * 1000) truncated as the release does
    sqrt_abar: torch.Tensor  # [S, 1, 1]
    sqrt_one_minus_abar: torch.Tensor
    next_sqrt_abar: torch.Tensor  # sqrt(abar_t); 1 on the last step (which returns x0)
    direction: torch.Tensor  # sqrt(1 - abar_t - sigma^2); 0 on the last step
    noise: torch.Tensor  # noise_scale * sigma; 0 on the last step


def betas(n_timestep: int, device: torch.device | str) -> torch.Tensor:
    """The release's cosine schedule (``diffusion/schedule.py``): ``n_timestep + 1`` values, the first (step 0) zero."""
    steps = n_timestep + 1
    x = torch.linspace(0, n_timestep, steps)
    abar = torch.cos((x / steps) * math.pi * 0.5) ** 2
    abar = abar / abar[0]
    b = 1 - (abar[1:] / abar[:-1])
    return torch.concat([torch.zeros((1,)), torch.clip(b, 0, 0.999)]).to(device)


def make_tables(cfg: DDIMConfig, device: torch.device | str) -> Tables:
    b = betas(cfg.n_timestep, device)
    abar = torch.cumprod(1.0 - b, 0)
    one_minus = 1.0 - abar
    s = (
        torch.arange(1, cfg.n_timestep + 1, cfg.step_size, device=device).flip(0).int()
    )  # n - step + 1, ..., 11, 1
    t = s - cfg.step_size
    last = t <= 0
    t_safe = torch.where(last, torch.ones_like(t), t).long()
    sigma = (
        torch.sqrt(
            (one_minus[t_safe] / one_minus[s.long()])
            * (1.0 - abar[s.long()] / abar[t_safe])
        )
        * cfg.eta
    )
    direction = torch.sqrt(1 - abar[t_safe] - sigma**2)
    zero, one = torch.zeros_like(sigma), torch.ones_like(sigma)
    fshape = (-1, 1, 1)
    return Tables(
        timestep_index=((s / cfg.n_timestep) * cfg.n_timestep).to(torch.long),
        sqrt_abar=torch.sqrt(abar[s.long()]).view(fshape),
        sqrt_one_minus_abar=torch.sqrt(1.0 - abar[s.long()]).view(fshape),
        next_sqrt_abar=torch.where(last, one, torch.sqrt(abar[t_safe])).view(fshape),
        direction=torch.where(last, zero, direction).view(fshape),
        noise=torch.where(last, zero, cfg.noise_scale * sigma).view(fshape),
    )


class Run:
    """``B`` chains padded to ``N`` tokens: the state, the noise buffer and the captured step. Reused by every batch of the same ``(B, N)``."""

    def __init__(
        self,
        model: Genie3Denoiser,
        static: Static,
        cfg: DDIMConfig,
        *,
        graph: bool = True,
    ) -> None:
        self.model, self.static, self.cfg = model, static, cfg
        device = static.single.device
        self.device = device
        b, n = static.token_mask.shape
        self.tab = make_tables(cfg, device)
        self.x = torch.zeros(b, n, 3, device=device)
        self.noise = torch.zeros(cfg.steps, b, n, 3, device=device)
        self.dscale = torch.full((b, 1, 1), 0.8, device=device)
        self.k = torch.zeros((), dtype=torch.long, device=device)
        self.mask = static.token_mask[..., None].to(torch.get_default_dtype())
        self.loop = StepGraph(self._body, device=device, graph=graph, model="genie3")

    def load(self, static: Static) -> None:
        """Make this run's buffers hold ``static`` (in place: the captured step reads them)."""
        for name in (
            "token_mask",
            "frame_c",
            "frame_l",
            "frame_r",
            "single",
            "pair",
            "pair_mask",
        ):
            getattr(self.static, name).copy_(getattr(static, name))
        self.mask.copy_(static.token_mask[..., None].to(torch.get_default_dtype()))

    def set_direction_scale(self, scales: list[float]) -> None:
        self.dscale.copy_(
            torch.tensor(scales, dtype=torch.get_default_dtype()).view(-1, 1, 1)
        )

    def _body(self) -> None:
        k = self.k.view(1)
        tab = self.tab
        x = self.x
        tidx = tab.timestep_index.index_select(0, k)[0]
        out = self.model(self.static, x, tidx)
        zs = x - out
        x0 = (
            (x - tab.sqrt_one_minus_abar.index_select(0, k) * zs)
            / tab.sqrt_abar.index_select(0, k)
        ) * self.mask
        eps = self.noise.index_select(0, k)[0]
        new = (
            tab.next_sqrt_abar.index_select(0, k) * x0
            + self.dscale * (tab.direction.index_select(0, k) * zs)
            + tab.noise.index_select(0, k) * eps
        )
        self.x.copy_(new * self.mask)
        self.k.add_(1)

    def sample(self, x_init: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """``x_init`` ``[B, N, 3]`` (the first noisy state), ``noise`` ``[S, B, N, 3]`` (one draw per step) -> the final positions ``[B, N, 3]``."""
        with torch.no_grad():
            self.loop.settle(lambda: self._start(x_init, noise))
            self.loop.run(self.cfg.steps)
        return self.x.clone()

    def _start(self, x_init: torch.Tensor, noise: torch.Tensor) -> None:
        self.x.copy_(x_init * self.mask)
        self.noise.copy_(noise)
        self.k.zero_()
