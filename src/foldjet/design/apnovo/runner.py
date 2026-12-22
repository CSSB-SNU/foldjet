# ruff: noqa: E501
"""A batch of designs of one padded shape, one captured CUDA-graph step replayed ``num_timesteps`` times."""

from __future__ import annotations

import dataclasses
import threading
from dataclasses import dataclass

import torch

from foldjet.design.apnovo.sampler import (
    MASK_TOKEN,
    SamplingConfig,
    State,
    Static,
    Tables,
    _model_input,
    draw_noise,
    final_denoise,
    make_tables,
    sequence_alpha,
    step,
)
from foldjet.design.generation.sampler_base import StepGraph, sample_streams
from foldjet_engine.modules.apnovo import APNovoDenoiser



#: The model's switches (TF32 flags, the engine LayerNorm switch) are process-wide: what runs the model while another thread may too -- the motif binding of the next batch
#: (prepared beside the card), a warm-up or a capture, the final denoise -- holds this. The replays of the 500 steps never do.
MODEL = threading.RLock()


@dataclass
class Staged:
    """What the host side of a batch has drawn and uploaded (asynchronously) ahead of its replays: the noise of every step and the initial state."""

    nx: torch.Tensor
    nc: torch.Tensor
    gu: torch.Tensor
    xt0: torch.Tensor
    aatype0: torch.Tensor


@dataclass
class Result:
    coords: torch.Tensor  # [B, L, A, 3] super-all-atom coordinates, motif atoms put back
    aatype_logits: torch.Tensor  # [B, L, 65]
    aatype: torch.Tensor  # [B, L] the discrete track's residue types
    start_step: int


def _like(a: object, b: object) -> bool:
    """Whether ``b`` has the structure of ``a`` with tensors of the same shapes and dtypes (what an in-place :func:`_assign` needs)."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and a.stride() == b.stride()
    if isinstance(a, (tuple, list)):
        return isinstance(b, type(a)) and len(a) == len(b) and all(_like(x, y) for x, y in zip(a, b, strict=True))
    if dataclasses.is_dataclass(a):
        return type(a) is type(b) and all(_like(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a) if f.name != "sig")
    return True


def _assign(dst: object, src: object) -> None:
    """Copy every tensor of ``src`` into the tensor of ``dst`` at the same place, in place (a captured graph reads ``dst``'s memory). An expanded view (stride 0) is written through its base."""
    if isinstance(dst, torch.Tensor):
        if any(st == 0 and sz > 1 for st, sz in zip(dst.stride(), dst.shape, strict=True)):
            dst, src = dst._base, src._base  # noqa: SLF001
        dst.copy_(src)
    elif isinstance(dst, (tuple, list)):
        for x, y in zip(dst, src, strict=True):
            _assign(x, y)
    elif dataclasses.is_dataclass(dst):
        for f in dataclasses.fields(dst):
            if f.name != "sig":
                _assign(getattr(dst, f.name), getattr(src, f.name))


class Run:
    """``B`` designs of ``L`` rows (a multiple of the design bucket) and ``K`` unindexed-motif rows: the buffers, the captured step and the batch's inputs.

    Call :meth:`sample` per batch of one ``Run``, or -- the generate command -- build the next batch's ``Run`` with ``reuse=`` the previous one while that one
    replays: when the shapes are the same the new ``Run`` is only the new batch's inputs (its uploaded tensors and the motif side the model binds); its
    :meth:`replay` copies them into the previous ``Run``'s memory, in place, and replays the graph that is captured already. A batch then costs no capture
    (about a tenth of a second, in which the card idles) and the card goes from one batch to the next without a gap.
    """

    def __init__(self, model: APNovoDenoiser, cfg: SamplingConfig, static: Static, *, graph: bool = True, reuse: Run | None = None) -> None:
        self.model, self.cfg, self.static = model, cfg, static
        self.device = static.atom_mask.device
        b, length, atoms = static.atom_mask.shape[:3]
        self.b, self.length, self.atoms = b, length, atoms
        n = cfg.num_timesteps
        self.t0 = 0 if cfg.num_partial_diffusion_steps is None else n - cfg.num_partial_diffusion_steps
        base = reuse.base if reuse is not None and reuse.base.fits(static, cfg, graph) else None
        self.tab: Tables = base.tab if base is not None else make_tables(cfg, self.device)
        if base is None:
            self._allocate()
        # the motif rows do not change over the steps: their side of the forward is built once (engine ``bind_static``; models without it ignore this)
        bind = getattr(model, "bind_static", None)
        self.bound = bind is not None
        self.keys = None
        if bind is not None:
            shapes = base if base is not None else self
            with MODEL:
                bind(_model_input(static, State(shapes.xt, shapes.aatype, shapes.self_cond), self.tab.struct_t[:1], self.tab.seq_t[:1]))
                self.keys = getattr(model, "_static", None)  # what this batch's forwards read: the model holds one slot, the next batch's Run (built beside the card) overwrites it
        if base is not None and not _like(base.keys, self.keys):
            base = None
            self._allocate()
        self.base: Run = base if base is not None else self
        if base is None:
            self.loop = StepGraph(self._body, device=self.device, graph=graph)

    def _allocate(self) -> None:
        b, length, atoms = self.b, self.length, self.atoms
        f32 = {"device": self.device, "dtype": torch.float32}
        steps = self.cfg.num_timesteps - self.t0
        self.xt = torch.zeros(b, length, atoms, 3, **f32)
        self.aatype = torch.zeros(b, length, dtype=torch.long, device=self.device)
        self.self_cond = torch.zeros(b, length, atoms, 3, **f32)
        self.t = torch.zeros((), dtype=torch.long, device=self.device)
        self.nx = torch.zeros(b, steps, length, atoms, 3, **f32)
        self.nc = torch.zeros_like(self.nx)
        self.gu = torch.zeros(b, steps, length, 21, **f32)

    def fits(self, static: Static, cfg: SamplingConfig, graph: bool) -> bool:  # noqa: FBT001
        """Whether a batch of ``static`` and ``cfg`` can replay this ``Run``'s captured graph: the same configuration and the same shapes everywhere."""
        return (
            graph
            and self.loop.enabled
            and cfg == self.cfg
            and all(
                getattr(static, f.name).shape == getattr(self.static, f.name).shape and getattr(static, f.name).dtype == getattr(self.static, f.name).dtype
                for f in dataclasses.fields(Static)
            )
        )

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

    def stage(self, seed: int, indices: list[int], initial_positions: torch.Tensor, initial_aatype: torch.Tensor) -> Staged:
        """Draw the host side of a batch: the noise of every step and the initial state, all enqueued (nothing waits for the card), so it can run while the previous batch replays.

        ``initial_positions`` ``[B, L, A, 3]``: what upstream's ``preprocess_diffusion_input`` hands to ``_init_sampling`` (zeros but the motif for a de novo run,
        the input structure for partial diffusion); ``initial_aatype`` ``[B, L]``: the input residue types (used by partial diffusion only).
        """
        cfg, tab = self.cfg, self.tab
        init, nx, nc, gu = draw_noise(seed, indices, self.t0, cfg, self.length, self.atoms, self.device)
        with torch.no_grad():
            sigma0 = tab.struct_t[self.t0]
            xt0 = initial_positions + sigma0 * init
            if cfg.num_partial_diffusion_steps is None:
                aatype0 = torch.full_like(initial_aatype, MASK_TOKEN)
            else:
                p = sequence_alpha(tab.seq_t[self.t0], cfg)
                keep = torch.stack([torch.rand(self.length, generator=g, device=self.device) < p for g in sample_streams(seed, indices, self.device, "apnovo-init")])
                aatype0 = torch.where(keep, initial_aatype, torch.full_like(initial_aatype, MASK_TOKEN))
            aatype0 = aatype0 * self.static.sequence_mask.long()
            aatype0 = torch.where(self.static.fixed_seq_mask > 0, self.static.crop_cond_aatype, aatype0)
        return Staged(nx, nc, gu, xt0, aatype0)

    def _own_keys(self) -> None:
        if self.bound:
            self.model._static = self.keys  # noqa: SLF001

    def _load(self, s: Staged) -> None:
        self.nx.copy_(s.nx), self.nc.copy_(s.nc), self.gu.copy_(s.gu)
        self.xt.copy_(s.xt0), self.aatype.copy_(s.aatype0), self.self_cond.zero_(), self.t.fill_(self.t0)

    def _take(self, new: Run) -> None:
        """Make this ``Run``'s memory hold ``new``'s batch: its inputs and its motif side, in place (stream-ordered after the replays already enqueued)."""
        for f in dataclasses.fields(Static):
            getattr(self.static, f.name).copy_(getattr(new.static, f.name))
        if self.bound and self.keys is not None:
            _assign(self.keys, new.keys)
            state = State(self.xt, self.aatype, self.self_cond)
            self.keys.sig = self.model._static_signature(_model_input(self.static, state, self.tab.struct_t[:1], self.tab.seq_t[:1]))  # noqa: SLF001

    def replay(self, s: Staged) -> Result:
        """Run the batch: load what :meth:`stage` drew, capture the step on the first batch of a ``Run``, replay it ``num_timesteps`` times, denoise the last state."""
        return self.base._replay(self, s)  # noqa: SLF001

    def _replay(self, new: Run, s: Staged) -> Result:
        with torch.no_grad():
            with MODEL:
                if new is not self:
                    self._take(new)
                self._own_keys()
                if self.loop.enabled and not self.loop.captured:
                    self._load(s)
                    self.loop.prepare()
                self._load(s)
            self.loop.run(self.cfg.num_timesteps - self.t0)
            with MODEL:
                self._own_keys()
                coords, logits = final_denoise(self.model, self.static, self.tab, State(self.xt, self.aatype, self.self_cond))
        return Result(coords, logits, self.aatype.clone(), self.t0)

    def sample(self, seed: int, indices: list[int], initial_positions: torch.Tensor, initial_aatype: torch.Tensor) -> Result:
        """:meth:`stage` and :meth:`replay` of one batch."""
        return self.replay(self.stage(seed, indices, initial_positions, initial_aatype))
