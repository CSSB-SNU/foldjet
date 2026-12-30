"""Sampling sequences from a Potts model: Caliby's discrete-Langevin (DLMC) sweeps, the low-complexity penalty, all on the card.

The model is the one :mod:`foldjet.models.design.models.caliby.core` writes: fields ``h_i(a)`` and couplings ``J_ij(a, b)`` over 22 states on a ``K``-neighbour
graph; the energy of a sequence is ``U(S) = sum_i h_i(S_i) + 1/2 sum_ij J_ij(S_i, S_j)``. A sweep updates every position at once (Sun et al.,
*Discrete Langevin Samplers via Wasserstein Gradient Flow*, 2023, the ``sigmoid`` balancing function, ``dt = 0.1``, with Chroma's
local-composition-perplexity penalty added to the proposal), 500 sweeps with a temperature that falls linearly from 1 to the target over the
first 80 % of them.

What differs from the original, deliberately:

* the original is one Python iteration per sweep with two host reads in it (the sweep counter and a graph-colouring test) and one sequence at a
  time. Here ``Q`` sequences are one batch over the shared model, a block of sweeps is one CUDA graph
  (:func:`foldjet.models.execution.capture_graph`) replayed 500 / block times, and nothing is read back until the end;
* the penalty's proposal gradient is evaluated in closed form. The original builds, for every position and window neighbour, the 22 window
  composition vectors that result from putting each state at the position, takes their entropies and differentiates a surrogate to read the
  gradient back; the entropies of those vectors differ from the current window's in two bins, so their ``n log n`` sums are updated instead
  of recomputed (22 times fewer entropy terms). The value is the original's up to the 1e-11 floor inside its logarithm;
* the draws come from one CUDA generator per sample (:func:`foldjet.runtime.utils.seed.sample_generator`) as Gumbel noise handed to the graph in a buffer,
  so a sample is a function of ``(seed, index)`` and not of the batch it was drawn in. The original's stream is not reproduced.

Only the DLMC proposal is here (the original's default); the chromatic Gibbs proposal with its stochastic graph colouring is not.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from foldjet.runtime.utils import seed as seeds

N_STATES = 22
ENTROPY_MIN = 2.32
WINDOW = 30
MIN_COVERAGE = 0.9
DT = 0.1
_ENTROPY_EPS = 1e-11
#: Sweeps per captured graph; a run of 500 sweeps replays it 10 times.
SWEEPS_PER_GRAPH = 50
#: Captured blocks are kept between calls (the data they read is copied into their own buffers): a call of the same shape (residues, neighbours, samples,
#: sweeps per graph, penalty) replays a graph instead of capturing one. ``False``: every call captures its own (the A/B reference of the cache).
GRAPH_CACHE = True
#: Blocks kept at most (the oldest is dropped first); each holds its model copy (``L * K * 22 * 22`` floats) and its noise buffer.
GRAPH_CACHE_SIZE = 6
_BLOCKS: dict[tuple, _Block] = {}


def clear_graph_cache() -> None:
    """Drop every kept block (and with it its captured graph)."""
    _BLOCKS.clear()


def energies(
    field: torch.Tensor,
    coupling_rows: torch.Tensor,
    neighbor_indices: torch.Tensor,
    tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(U [Q], U_i [Q, L, 22])``: the energy of each sequence and every position's local energy (``h_i(a) + sum_j J_ij(a, S_j)``).

    ``coupling_rows [L * K * 22, 22]`` is ``coupling_t`` flattened (row ``(i * K + k) * 22 + s_j``, entry ``a``). ``U`` counts each
    coupling once: ``sum_i U_i(S_i) - 1/2 sum_i J_i(S_i)``.
    """
    length, k = neighbor_indices.shape
    base = (torch.arange(length * k, device=tokens.device) * N_STATES).view(length, k)
    at_neighbors = tokens.index_select(1, neighbor_indices.reshape(-1)).view(
        tokens.shape[0], length, k
    )
    picked = coupling_rows.index_select(0, (base + at_neighbors).reshape(-1)).view(
        tokens.shape[0], length, k, N_STATES
    )
    coupling = picked.sum(2)
    local = field + coupling
    index = tokens.unsqueeze(-1)
    total = (local.gather(-1, index) - 0.5 * coupling.gather(-1, index)).sum((1, 2))
    return total, local


@dataclass(frozen=True)
class Windows:
    """The static tables of the penalty for one chain layout: for each position, the window positions that count and their weights."""

    index: torch.Tensor  # [L, w] long, clamped
    weight: (
        torch.Tensor
    )  # [L, w] 0 / 1: inside the sequence, not residue 0, same chain, both present
    chain: torch.Tensor  # [L] long, 0 where absent
    size: int

    @classmethod
    def build(cls, chain: torch.Tensor, dtype: torch.dtype) -> Windows:
        """``chain [L]``: the chain number of each position (1 and up), 0 for a position that does not exist."""
        length = chain.shape[0]
        size = min(WINDOW, length)
        offsets = torch.arange(size, device=chain.device) - size // 2
        raw = torch.arange(length, device=chain.device).unsqueeze(1) + offsets
        inside = (raw > 0) & (
            raw < length
        )  # position 0 is never in a window (the original's ``edge_idx > 0``)
        index = raw.clamp(0, length - 1)
        weight = (
            inside
            & (chain[index] == chain.unsqueeze(1))
            & (chain.unsqueeze(1) > 0)
            & (chain[index] > 0)
        )
        return cls(index, weight.to(dtype), chain, size)


def complexity_gradient(tokens: torch.Tensor, windows: Windows) -> torch.Tensor:
    """``[Q, L, 22]``: the gradient of the low-complexity penalty (Chroma's ``complexity_lcp``, entropy of the 30-residue window compositions
    below ``exp(entropy_min)``, squared) that the original reads from its surrogate.

    ``grad[q, i, a] = mask_i * sum_k w[i, k] * cov[j] * U(window j with the residue at i replaced by a)`` for the windows ``j = i + offset_k``
    that count, where the replaced composition is ``n_j - e_{S_i} + e_a`` (floored at 0), ``U(n) = min(exp(H(n)) - exp(2.32), 0)^2`` and ``cov``
    marks the windows with more than 90 % coverage. Entropies come from ``H(n) = log T - sum_c n_c log n_c / T``.
    """
    dtype = windows.weight.dtype
    one_hot = F.one_hot(tokens, N_STATES).to(dtype)
    present = (windows.chain > 0).to(dtype)
    counted = one_hot * present[None, :, None]
    counts = (windows.weight[None, :, :, None] * counted[:, windows.index]).sum(
        2
    )  # [Q, L, 22]
    total = counts.sum(-1)
    row = ((total > 0) & (windows.chain > 0)).to(dtype)  # [Q, L]
    covered = (total > int(MIN_COVERAGE * windows.size)).to(dtype)
    neighbors = counts[:, windows.index]  # [Q, L, w, 22]
    own = neighbors.gather(-1, tokens[:, :, None, None].expand(-1, -1, windows.size, 1))
    sizes = neighbors.sum(-1, keepdim=True)
    n_log_n = torch.special.xlogy(neighbors, neighbors)
    own_after = (own - 1).clamp(min=0)
    size_after = sizes - own + own_after + 1
    replaced = (
        n_log_n.sum(-1, keepdim=True)
        - torch.special.xlogy(own, own)
        - n_log_n
        + torch.special.xlogy(own_after, own_after)
        + torch.special.xlogy(neighbors + 1, neighbors + 1)
    )
    entropy = torch.log(size_after + _ENTROPY_EPS) - replaced / (
        size_after + _ENTROPY_EPS
    )
    unchanged = torch.log(sizes + _ENTROPY_EPS) - n_log_n.sum(-1, keepdim=True) / (
        sizes + _ENTROPY_EPS
    )
    entropy = torch.where(one_hot.bool().unsqueeze(2), unchanged, entropy)
    penalty = (torch.exp(entropy) - math.exp(ENTROPY_MIN)).clamp(max=0).square()
    weight = row.unsqueeze(-1) * windows.weight[None] * covered[:, windows.index]
    return row.unsqueeze(-1) * (weight.unsqueeze(-1) * penalty).sum(2)


def temperatures(
    sweeps: int, final: float, initial: float = 1.0, annealing_fraction: float = 0.8
) -> np.ndarray:
    """The original's schedule: linear from ``initial`` to ``final`` over the first ``annealing_fraction`` of the sweeps, then ``final``."""
    annealed = int(annealing_fraction * sweeps)
    return np.concatenate(
        [np.linspace(initial, final, annealed), np.full(sweeps - annealed, final)]
    )


_SCHEDULES: dict[tuple, torch.Tensor] = {}


def _schedule(
    sweeps: int, final: float, initial: float, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """:func:`temperatures` on ``device`` (kept: a run of many backbones uses one, and an upload from pageable memory would wait for the card)."""
    key = (sweeps, final, initial, dtype, device)
    if key not in _SCHEDULES:
        _SCHEDULES[key] = torch.as_tensor(
            temperatures(sweeps, final, initial), dtype=dtype, device=device
        )
    return _SCHEDULES[key]


class PottsSampler:
    """DLMC sampling of ``Q`` sequences from one Potts model on one device.

    ``field [L, 22]``, ``coupling_t [L, K, 22, 22]`` (``coupling_t[i, k, s_j, s_i] = J_ij(s_i, s_j)``, already masked), ``neighbor_indices [L, K]``;
    ``chain [L]`` the chain numbers of the penalty (1 and up, 0 where absent).
    """

    def __init__(
        self,
        field: torch.Tensor,
        coupling_t: torch.Tensor,
        neighbor_indices: torch.Tensor,
        chain: torch.Tensor,
    ) -> None:
        self.field = field
        self.neighbor_indices = neighbor_indices
        self.coupling_rows = coupling_t.reshape(-1, N_STATES).contiguous()
        self.chain = chain
        self.length = field.shape[0]
        self.windows = Windows.build(chain, field.dtype)

    # -- the model -------------------------------------------------------------------------------------------------------------------

    def energy(self, tokens: torch.Tensor) -> torch.Tensor:
        """``[Q]`` Potts energies of ``tokens [Q, L]`` (reduced indices)."""
        return energies(self.field, self.coupling_rows, self.neighbor_indices, tokens)[
            0
        ]

    # -- one sweep -------------------------------------------------------------------------------------------------------------------

    def sweep(
        self,
        tokens: torch.Tensor,
        temperature: torch.Tensor,
        noise: torch.Tensor,
        field: torch.Tensor,
        mutable: torch.Tensor,
        *,
        penalty: bool,
    ) -> torch.Tensor:
        """One DLMC step of every sequence: the new ``tokens [Q, L]``.

        ``noise [Q, L, 22]`` is Gumbel noise (``argmax(logits + noise)`` is a draw from ``softmax(logits)``), ``field`` the model's fields with
        the forbidden states raised, ``mutable [L]`` the positions that may change.
        """
        _, local = energies(field, self.coupling_rows, self.neighbor_indices, tokens)
        if penalty:
            gradient = complexity_gradient(tokens, self.windows)
            local = local + gradient - gradient.gather(-1, tokens.unsqueeze(-1))
        index = tokens.unsqueeze(-1)
        log_p = torch.log_softmax(-local / temperature, -1)
        log_here = log_p.gather(-1, index)
        rate = torch.exp(F.logsigmoid(log_p - log_here) - log_p)
        log_move = log_p + torch.log(-torch.expm1(-DT * rate))
        away = 1.0 - F.one_hot(tokens, N_STATES).to(log_p.dtype)
        p_flip = (away * torch.exp(log_move)).sum(-1, keepdim=True)
        log_stay = torch.log((1.0 - p_flip).clamp(min=1e-5))
        logits = away * log_move + (1.0 - away) * log_stay
        proposed = torch.argmax(logits + noise, dim=-1)
        return torch.where(mutable, proposed, tokens)

    # -- a run -----------------------------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def sample(
        self,
        tokens: torch.Tensor,
        allowed: torch.Tensor,
        *,
        sweeps: int = 500,
        temperature: float = 0.01,
        temperature_initial: float = 1.0,
        penalty: bool = True,
        seed: int = 0,
        indices: list[int] | None = None,
        graph: bool = True,
        per_graph: int = SWEEPS_PER_GRAPH,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(tokens [Q, L], U [Q])``.

        ``tokens [L]``: the residue at every position (the fixed ones are kept), ``allowed [L, 22]`` bool: the states each position may take (a
        fixed position allows only its own). ``indices`` are the samples' numbers (default ``range(Q)`` with ``Q = len(indices)``): sample ``s``
        draws from ``foldjet.runtime.utils.seed.sample_generator(seed, s)`` alone.
        """
        device = self.field.device
        dtype = self.field.dtype
        indices = list(range(1)) if indices is None else list(indices)
        count = len(indices)
        # a position that allows nothing keeps its own state (a ``where``, not a masked assignment: that would read the mask back to the host)
        allowed = torch.where(
            (allowed.sum(-1) == 0)[:, None], F.one_hot(tokens, N_STATES).bool(), allowed
        )
        mutable = allowed.sum(-1) > 1
        # the initial draw: from softmax(-h) over the allowed states, where a position may change
        start = torch.empty(count, self.length, dtype=torch.long, device=device)
        init_logits = 1000.0 * allowed.to(dtype) - self.field
        for row, index in enumerate(indices):
            generator = seeds.sample_generator(
                seed, index, device, stream="caliby-init"
            )
            drawn = torch.argmax(
                init_logits
                + _gumbel((self.length, N_STATES), generator, device, dtype),
                dim=-1,
            )
            start[row] = torch.where(mutable, drawn, tokens)
        forbidden = self.field.max() + 1e3 * max(1.0, temperature)
        field = torch.where(allowed, self.field, forbidden)
        schedule = _schedule(sweeps, temperature, temperature_initial, dtype, device)

        generators = [
            seeds.sample_generator(seed, index, device, stream="caliby-sweeps")
            for index in indices
        ]
        state = start.clone()
        position = 0
        runs: dict[int, _Block] = {}
        while position < sweeps:
            size = min(per_graph, sweeps - position)
            block = runs.get(size)
            if block is None:
                block = runs[size] = self._block(
                    size, count, field, mutable, penalty=penalty, graph=graph
                )
            block.run(state, schedule[position : position + size], generators)
            position += size
        return state, self.energy(state)

    def _key(self, size: int, count: int, penalty: bool) -> tuple:
        return (
            self.field.device,
            self.field.dtype,
            self.length,
            self.neighbor_indices.shape[1],
            self.windows.size,
            size,
            count,
            penalty,
        )

    def _block(
        self,
        size: int,
        count: int,
        field: torch.Tensor,
        mutable: torch.Tensor,
        *,
        penalty: bool,
        graph: bool,
    ) -> _Block:
        """The block of ``size`` sweeps for this model: a kept one bound to this model's data, else a new one (kept when it is a graph)."""
        key = self._key(size, count, penalty)
        block = _BLOCKS.get(key) if GRAPH_CACHE and graph else None
        if block is None:
            block = _Block(
                self,
                size,
                count,
                field.dtype,
                field.device,
                field,
                mutable,
                penalty=penalty,
                graph=graph,
            )
            if GRAPH_CACHE and graph and block.graph is not None:
                _BLOCKS[key] = block
                while len(_BLOCKS) > GRAPH_CACHE_SIZE:
                    _BLOCKS.pop(next(iter(_BLOCKS)))
        else:
            block.bind(self, field, mutable)
        return block


class _Block:
    """``size`` sweeps as one function of static buffers, captured once as a CUDA graph (eager on the CPU or with ``graph=False``)."""

    def __init__(
        self,
        sampler: PottsSampler,
        size: int,
        count: int,
        dtype: torch.dtype,
        device: torch.device,
        field: torch.Tensor,
        mutable: torch.Tensor,
        *,
        penalty: bool,
        graph: bool,
    ) -> None:
        # a private copy of the model's tensors: the captured graph reads THESE, a later call of the same shape copies its model in (``bind``)
        windows = sampler.windows
        sampler = copy.copy(sampler)
        sampler.field = sampler.field.clone()
        sampler.coupling_rows = sampler.coupling_rows.clone()
        sampler.neighbor_indices = sampler.neighbor_indices.clone()
        sampler.chain = sampler.chain.clone()
        sampler.windows = Windows(
            windows.index.clone(),
            windows.weight.clone(),
            windows.chain.clone(),
            windows.size,
        )
        self.sampler, self.size, self.penalty = sampler, size, penalty
        self.field, self.mutable = field.clone(), mutable.clone()
        self.tokens = torch.zeros(
            count, sampler.length, dtype=torch.long, device=device
        )
        self.temperature = torch.ones(size, dtype=dtype, device=device)
        self.noise = torch.zeros(
            size, count, sampler.length, N_STATES, dtype=dtype, device=device
        )
        self.graph = None
        if graph and device.type == "cuda":
            from foldjet.models.design.shared.graphs import capture_step

            saved = self.tokens.clone()
            # one warm-up (allocator, kernels) on a side stream, the tokens put back; no engine static scopes (the buffers are this block's own)
            self.graph, _ = capture_step(
                self._body,
                warmup=1,
                reset=lambda: self.tokens.copy_(saved),
                static=None,
            )

    def bind(
        self, sampler: PottsSampler, field: torch.Tensor, mutable: torch.Tensor
    ) -> None:
        """Make this block's buffers hold ``sampler``'s model (in place: the captured graph reads them)."""
        mine = self.sampler
        mine.field.copy_(sampler.field)
        mine.coupling_rows.copy_(sampler.coupling_rows)
        mine.neighbor_indices.copy_(sampler.neighbor_indices)
        mine.chain.copy_(sampler.chain)
        mine.windows.index.copy_(sampler.windows.index)
        mine.windows.weight.copy_(sampler.windows.weight)
        mine.windows.chain.copy_(sampler.windows.chain)
        self.field.copy_(field)
        self.mutable.copy_(mutable)

    def _body(self) -> None:
        tokens = self.tokens
        for step in range(self.size):
            tokens = self.sampler.sweep(
                tokens,
                self.temperature[step],
                self.noise[step],
                self.field,
                self.mutable,
                penalty=self.penalty,
            )
        self.tokens.copy_(tokens)

    def run(
        self,
        state: torch.Tensor,
        temperature: torch.Tensor,
        generators: list[torch.Generator],
    ) -> None:
        """Advance ``state`` by this block's sweeps in place: noise from each sample's generator, then one replay."""
        self.tokens.copy_(state)
        self.temperature.copy_(temperature)
        for row, generator in enumerate(generators):
            self.noise[:, row] = _gumbel(
                (self.size, self.sampler.length, N_STATES),
                generator,
                state.device,
                self.noise.dtype,
            )
        if self.graph is not None:
            self.graph.replay()
        else:
            self._body()
        state.copy_(self.tokens)


def _gumbel(
    shape: tuple[int, ...],
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Gumbel(0, 1) noise drawn on ``device`` from ``generator`` (no host read)."""
    uniform = torch.rand(shape, generator=generator, device=device, dtype=dtype).clamp_(
        1e-10, 1 - 1e-7
    )
    return -torch.log(-torch.log(uniform))
