# ruff: noqa: E501
"""A batch of designs of one padded shape, one captured CUDA-graph step replayed ``num_timesteps`` times."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from foldjet.design.apnovo.sampler import (
    MASK_TOKEN,
    SamplingConfig,
    State,
    Static,
    Tables,
    draw_noise,
    final_denoise,
    make_tables,
    sequence_alpha,
    step,
)
from foldjet.models.execution import capture_graph
from foldjet_engine.modules.apnovo import APNovoDenoiser


@dataclass
class Result:
    coords: torch.Tensor  # [B, L, A, 3] super-all-atom coordinates, motif atoms put back
    aatype_logits: torch.Tensor  # [B, L, 65]
    aatype: torch.Tensor  # [B, L] the discrete track's residue types
    start_step: int


class Run:
    """``B`` designs of ``L`` rows (a multiple of the design bucket) and ``K`` unindexed-motif rows. Construct once, call :meth:`sample` per batch."""

    def __init__(self, model: APNovoDenoiser, cfg: SamplingConfig, static: Static, *, graph: bool = True) -> None:
        self.model, self.cfg, self.static = model, cfg, static
        self.device = static.atom_mask.device
        self.tab: Tables = make_tables(cfg, self.device)
        b, length, atoms = static.atom_mask.shape[:3]
        self.b, self.length, self.atoms = b, length, atoms
        self.use_graph = graph and self.device.type == "cuda"
        self._graph: torch.cuda.CUDAGraph | None = None
        n = cfg.num_timesteps
        t0 = 0 if cfg.num_partial_diffusion_steps is None else n - cfg.num_partial_diffusion_steps
        self.t0 = t0
        steps = n - t0
        f32 = {"device": self.device, "dtype": torch.float32}
        self.xt = torch.zeros(b, length, atoms, 3, **f32)
        self.aatype = torch.zeros(b, length, dtype=torch.long, device=self.device)
        self.self_cond = torch.zeros(b, length, atoms, 3, **f32)
        self.t = torch.zeros((), dtype=torch.long, device=self.device)
        self.nx = torch.zeros(b, steps, length, atoms, 3, **f32)
        self.nc = torch.zeros_like(self.nx)
        self.gu = torch.zeros(b, steps, length, 21, **f32)

    def _body(self) -> None:
        i = (self.t - self.t0).view(1)
        nx = self.nx.index_select(1, i).squeeze(1)
        nc = self.nc.index_select(1, i).squeeze(1)
        gu = self.gu.index_select(1, i).squeeze(1)
        out = step(self.model, self.static, self.tab, State(self.xt, self.aatype, self.self_cond), self.t, nx, nc, gu)
        self.xt.copy_(out.xt)
        self.aatype.copy_(out.aatype)
        self.self_cond.copy_(out.self_cond)
        self.t.add_(1)

    def _prepare(self) -> None:
        """Warm up eagerly (cuBLAS handles, lazy kernels) and capture the step; buffers are restored by ``sample``."""
        with torch.no_grad():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._body()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with capture_graph(self._graph):
                self._body()

    def sample(self, seed: int, indices: list[int], initial_positions: torch.Tensor, initial_aatype: torch.Tensor) -> Result:
        """``initial_positions`` ``[B, L, A, 3]``: what upstream's ``preprocess_diffusion_input`` hands to ``_init_sampling`` (zeros but the motif for a de novo run,
        the input structure for partial diffusion); ``initial_aatype`` ``[B, L]``: the input residue types (used by partial diffusion only)."""
        cfg, tab = self.cfg, self.tab
        init, nx, nc, gu = draw_noise(seed, indices, self.t0, cfg, self.length, self.atoms, self.device)
        with torch.no_grad():
            sigma0 = tab.struct_t[self.t0]
            xt0 = initial_positions + sigma0 * init
            if cfg.num_partial_diffusion_steps is None:
                aatype0 = torch.full_like(initial_aatype, MASK_TOKEN)
            else:
                p = sequence_alpha(tab.seq_t[self.t0], cfg)
                keep = torch.stack([torch.rand(self.length, generator=_gen(seed, i, self.device), device=self.device) < p for i in indices])
                aatype0 = torch.where(keep, initial_aatype, torch.full_like(initial_aatype, MASK_TOKEN))
            aatype0 = aatype0 * self.static.sequence_mask.long()
            aatype0 = torch.where(self.static.fixed_seq_mask > 0, self.static.crop_cond_aatype, aatype0)
            if self.use_graph and self._graph is None:
                self.nx.copy_(nx), self.nc.copy_(nc), self.gu.copy_(gu)
                self.xt.copy_(xt0), self.aatype.copy_(aatype0), self.self_cond.zero_(), self.t.fill_(self.t0)
                self._prepare()
            self.nx.copy_(nx), self.nc.copy_(nc), self.gu.copy_(gu)
            self.xt.copy_(xt0), self.aatype.copy_(aatype0), self.self_cond.zero_(), self.t.fill_(self.t0)
            for _ in range(self.t0, cfg.num_timesteps):
                if self._graph is not None:
                    self._graph.replay()
                else:
                    self._body()
            coords, logits = final_denoise(self.model, self.static, tab, State(self.xt, self.aatype, self.self_cond))
        return Result(coords, logits, self.aatype.clone(), self.t0)


def _gen(seed: int, index: int, device: torch.device) -> torch.Generator:
    from foldjet.utils import seed as seeding  # noqa: PLC0415

    return seeding.sample_generator(seed, index, device, stream="apnovo-init")
