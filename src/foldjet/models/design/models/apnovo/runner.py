"""A batch of designs of one padded shape, one captured CUDA-graph step replayed ``num_timesteps`` times."""

from __future__ import annotations

import dataclasses
import threading
from dataclasses import dataclass

import torch
from foldjet_engine.modules.apnovo import APNovoDenoiser

from foldjet.models.design.generation.sampler_base import StepGraph, sample_streams
from foldjet.models.design.models.apnovo.sampler import (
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

#: The model's switches (TF32 flags, the engine LayerNorm switch) are process-wide: what runs the model while another thread may too -- the motif binding of the next batch
#: (prepared beside the card), a warm-up or a capture, the final denoise -- holds this. The replays of the 500 steps never do.
MODEL = threading.RLock()


@dataclass
class Staged:
    """What the host side of a batch has drawn and uploaded (asynchronously) ahead of its replays: the noise of every step and the initial state.

    ``nx``, ``nc`` and ``gu`` are ``None`` when the noise was drawn straight into the memory of the ``Run`` that replays it (``stage(..., in_place=True)``).
    """

    nx: torch.Tensor | None
    nc: torch.Tensor | None
    gu: torch.Tensor | None
    xt0: torch.Tensor
    aatype0: torch.Tensor


@dataclass
class Result:
    coords: (
        torch.Tensor
    )  # [B, L, A, 3] super-all-atom coordinates, motif atoms put back
    aatype_logits: torch.Tensor  # [B, L, 65]
    aatype: torch.Tensor  # [B, L] the discrete track's residue types
    start_step: int


def _same_side(a: object, b: object) -> bool:
    """Whether two batches' motif sides (:meth:`bind_static`'s results) can share one captured graph: both absent, or the engine's ``compatible``."""
    return (a is None and b is None) or (
        a is not None and b is not None and a.compatible(b)
    )  # type: ignore[attr-defined]


class Run:
    """``B`` designs of ``L`` rows (a multiple of 8, or of the design bucket with the tight extent off) and ``K`` unindexed-motif rows: the buffers, the captured step and the batch's inputs.

    Call :meth:`sample` per batch of one ``Run``, or -- the generate command -- build the next batch's ``Run`` with ``reuse=`` the previous one while that one
    replays: when the shapes are the same the new ``Run`` is only the new batch's inputs (its uploaded tensors and the motif side the model binds); its
    :meth:`replay` copies them into the previous ``Run``'s memory, in place, and replays the graph that is captured already. A batch then costs no capture
    (about a tenth of a second, in which the card idles) and the card goes from one batch to the next without a gap.
    """

    def __init__(
        self,
        model: APNovoDenoiser,
        cfg: SamplingConfig,
        static: Static,
        *,
        graph: bool = True,
        reuse: Run | None = None,
    ) -> None:
        self.model, self.cfg, self.static = model, cfg, static
        self.device = static.atom_mask.device
        b, length, atoms = static.atom_mask.shape[:3]
        self.b, self.length, self.atoms = b, length, atoms
        n = cfg.num_timesteps
        self.t0 = (
            0
            if cfg.num_partial_diffusion_steps is None
            else n - cfg.num_partial_diffusion_steps
        )
        base = (
            reuse.base
            if reuse is not None and reuse.base.fits(static, cfg, graph)
            else None
        )
        self.tab: Tables = (
            base.tab if base is not None else make_tables(cfg, self.device)
        )
        if base is None:
            self._allocate()
        # the motif rows do not change over the steps: their side of the forward is built once (engine ``bind_static``; models without it ignore this)
        bind = getattr(model, "bind_static", None)
        self.bound = bind is not None
        self.keys = None
        if bind is not None:
            shapes = base if base is not None else self
            with MODEL:
                # what this batch's forwards read: the model holds one slot, the next batch's Run (built beside the card) overwrites it, so each Run keeps its own
                self.keys = bind(
                    _model_input(
                        static,
                        State(shapes.xt, shapes.aatype, shapes.self_cond),
                        self.tab.struct_t[:1],
                        self.tab.seq_t[:1],
                    )
                )
        if base is not None and not _same_side(base.keys, self.keys):
            base = None
            self._allocate()
        self.base: Run = base if base is not None else self
        if base is None:
            self.loop = StepGraph(
                self._body, device=self.device, graph=graph, model="apnovo"
            )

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

    def fits(self, static: Static, cfg: SamplingConfig, graph: bool) -> bool:
        """Whether a batch of ``static`` and ``cfg`` can replay this ``Run``'s captured graph: the same configuration and the same shapes everywhere."""
        return (
            graph
            and self.loop.enabled
            and cfg == self.cfg
            and all(
                getattr(static, f.name).shape == getattr(self.static, f.name).shape
                and getattr(static, f.name).dtype == getattr(self.static, f.name).dtype
                for f in dataclasses.fields(Static)
            )
        )

    def _body(self) -> None:
        i = (self.t - self.t0).view(1)
        nx = self.nx.index_select(1, i).squeeze(1)
        nc = self.nc.index_select(1, i).squeeze(1)
        gu = self.gu.index_select(1, i).squeeze(1)
        out = step(
            self.model,
            self.static,
            self.tab,
            State(self.xt, self.aatype, self.self_cond),
            self.t,
            nx,
            nc,
            gu,
        )
        self.xt.copy_(out.xt)
        self.aatype.copy_(out.aatype)
        self.self_cond.copy_(out.self_cond)
        self.t.add_(1)

    def stage(
        self,
        seed: int,
        indices: list[int],
        initial_positions: torch.Tensor,
        initial_aatype: torch.Tensor,
        *,
        in_place: bool = False,
    ) -> Staged:
        """Draw the host side of a batch: the noise of every step and the initial state, all enqueued (nothing waits for the card), so it can run while the previous batch replays.

        ``initial_positions`` ``[B, L, A, 3]``: what upstream's ``preprocess_diffusion_input`` hands to ``_init_sampling`` (zeros but the motif for a de novo run,
        the input structure for partial diffusion); ``initial_aatype`` ``[B, L]``: the input residue types (used by partial diffusion only).

        ``in_place``: draw the noise straight into the memory the replays read (the ``Run``'s own buffers, written one design at a time) instead of into a batch of its own that
        :meth:`replay` copies over: the noise then exists once, not three times (the buffers, the staged copy, the per-design draws), for a card without the memory for that. The
        caller must not call it until the previous batch of this ``Run`` is *enqueued* in full (stream order then keeps the writes behind its replays): no lookahead.
        """
        cfg, tab = self.cfg, self.tab
        buffers = self.base
        out = (
            (buffers.nx, buffers.nc, buffers.gu)
            if in_place
            else tuple(
                torch.empty_like(t) for t in (buffers.nx, buffers.nc, buffers.gu)
            )
        )
        init = draw_noise(
            seed, indices, self.t0, cfg, self.length, self.atoms, self.device, out=out
        )[0]
        with torch.no_grad():
            sigma0 = tab.struct_t[self.t0]
            xt0 = initial_positions + sigma0 * init
            if cfg.num_partial_diffusion_steps is None:
                aatype0 = torch.full_like(initial_aatype, MASK_TOKEN)
            else:
                p = sequence_alpha(tab.seq_t[self.t0], cfg)
                keep = torch.stack(
                    [
                        torch.rand(self.length, generator=g, device=self.device) < p
                        for g in sample_streams(
                            seed, indices, self.device, "apnovo-init"
                        )
                    ]
                )
                aatype0 = torch.where(
                    keep, initial_aatype, torch.full_like(initial_aatype, MASK_TOKEN)
                )
            aatype0 = aatype0 * self.static.sequence_mask.long()
            aatype0 = torch.where(
                self.static.fixed_seq_mask > 0, self.static.crop_cond_aatype, aatype0
            )
        return (
            Staged(None, None, None, xt0, aatype0)
            if in_place
            else Staged(*out, xt0, aatype0)
        )

    def _own_keys(self) -> None:
        if self.bound:
            self.model.use_static(self.keys)

    def _load(self, s: Staged) -> None:
        if s.nx is not None:
            self.nx.copy_(s.nx), self.nc.copy_(s.nc), self.gu.copy_(s.gu)
        (
            self.xt.copy_(s.xt0),
            self.aatype.copy_(s.aatype0),
            self.self_cond.zero_(),
            self.t.fill_(self.t0),
        )

    def _take(self, new: Run) -> None:
        """Make this ``Run``'s memory hold ``new``'s batch: its inputs and its motif side, in place (stream-ordered after the replays already enqueued)."""
        for f in dataclasses.fields(Static):
            getattr(self.static, f.name).copy_(getattr(new.static, f.name))
        if self.bound and self.keys is not None:
            state = State(self.xt, self.aatype, self.self_cond)
            self.model.rebind_static(
                self.keys,
                new.keys,
                _model_input(
                    self.static, state, self.tab.struct_t[:1], self.tab.seq_t[:1]
                ),
            )

    def replay(self, s: Staged) -> Result:
        """Run the batch: load what :meth:`stage` drew, capture the step on the first batch of a ``Run``, replay it ``num_timesteps`` times, denoise the last state."""
        return self.base._replay(self, s)

    def _replay(self, new: Run, s: Staged) -> Result:
        with torch.no_grad():
            with MODEL:
                if new is not self:
                    self._take(new)
                self._own_keys()
                self.loop.settle(lambda: self._load(s))
            self.loop.run(self.cfg.num_timesteps - self.t0)
            with MODEL:
                self._own_keys()
                coords, logits = final_denoise(
                    self.model,
                    self.static,
                    self.tab,
                    State(self.xt, self.aatype, self.self_cond),
                )
        return Result(coords, logits, self.aatype.clone(), self.t0)

    def sample(
        self,
        seed: int,
        indices: list[int],
        initial_positions: torch.Tensor,
        initial_aatype: torch.Tensor,
    ) -> Result:
        """:meth:`stage` and :meth:`replay` of one batch."""
        return self.replay(self.stage(seed, indices, initial_positions, initial_aatype))


#: Memory the replays and the capture of a batch need beyond the noise buffers (the captured graph's pool, the model's workspaces): lookahead is chosen only when this much stays free after the next batch's noise.
RESERVE = 3 << 30


def free_memory(device: torch.device) -> int:
    """Bytes a new allocation on ``device`` can still get: the driver's free memory plus what PyTorch's allocator holds cached but unused."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + max(
        torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device), 0
    )


def lookahead_bytes(run: Run) -> int:
    """What staging the next batch beside this ``Run``'s replays takes: its noise once more, plus one design's draw."""
    buffers = run.base
    noise = sum(
        t.numel() * t.element_size() for t in (buffers.nx, buffers.nc, buffers.gu)
    )
    return noise + noise // max(run.b, 1)


def use_lookahead(
    mode: str, run: Run, free: int | None = None, reserve: int = RESERVE
) -> bool:
    """Whether the next batch's noise is staged beside the replays (``True``) or drawn into the ``Run``'s own buffers after the previous batch is enqueued (``False``: a single noise buffer, no lookahead).

    ``mode``: ``ahead`` / ``single`` force it; ``auto`` (the default) takes lookahead while ``free`` (default: :func:`free_memory`) keeps ``reserve`` bytes free after it.
    """
    if mode not in ("auto", "ahead", "single"):
        msg = f"noise mode {mode!r}: auto, ahead or single"
        raise ValueError(msg)
    if mode != "auto" or run.device.type != "cuda":
        return mode != "single"
    return (free_memory(run.device) if free is None else free) >= lookahead_bytes(
        run
    ) + reserve
