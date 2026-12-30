"""PXDesign (ByteDance, Apache-2.0) with its diffusion transformers on the engine.

PXDesign designs a binder by diffusion alone: its release holds no trunk, only the
condition embedder (1.2 M parameters, once a design) and a Protenix diffusion module
(137.8 M), which the sampler runs ``N_step`` times for every batch of samples. Measured
on an H100 at the quick-start target (196 tokens, 1,250 atoms, 16 samples), one call of
that module takes 58.1 ms: the token transformer 28.0 ms (48 %), the atom attention
encoder 15.1 and the decoder 12.8 (of which their atom transformers are 12.8 and 12.8),
the conditioning 1.9.

The connector puts all three transformers on the engine's stacks -- the same blocks the
engine runs for Protenix folding, with its kernels:

* :func:`engine_token_transformer`: the 16 token blocks on
  ``TokenDiTStack("protenix", ...)``, the pair the sampler broadcasts over the samples
  taken once and its bias hoisted over them;
* :func:`engine_atom_transformer`: the 3 + 3 atom blocks of the encoder and the decoder
  on ``AtomDiTStack("protenix", ...)``, over the trunked atom pair the encoder builds
  (``[n_window, 32, 128, 16]``, the clipped 128-key window: ``AtomDiTProtenix``'s own),
  the one pair of the samples hoisted over them (:func:`_one_trunked_pair`).

The blocks share upstream's parameters (no copy), so the release's weights are what they
run, and :func:`connect` only replaces the modules' ``forward``: upstream's data
pipeline, pair construction, sampler and output files are untouched.

Two things that are not blocks and are measured in ``docs/guides/DESIGN.md``:

* :func:`_hoisted_conditioning` (the ``conditioning`` part): upstream's own
  ``DiffusionConditioning``, with the branch the noise level cannot reach computed once
  a sampler call instead of once a step. Bit-equal to upstream, 3.25 -> 1.87 ms a call;
* :func:`drawn_by_torch`: upstream draws all 137.8 M weights through OpenFold's
  ``trunc_normal_init_``, which asks SciPy for ``truncnorm.rvs`` -- 21.4 s, and the
  largest single item in a PXDesign command once the transformers are on the engine,
  for values ``load_checkpoint`` overwrites. The same draw from torch takes seconds.

The tying, the backend choice, the bucket and the ``connect`` contextmanager itself are
:mod:`foldjet.models.design.shared.connector`, the contract every design connector shares; what is
here is PXDesign's own: the leaf maps, the sample axis the sampler broadcasts over, and
the trunked atom pair.
"""

from __future__ import annotations

import contextlib
import math
import os
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from foldjet.config import get_config
from foldjet.models.design.generation import sampler_base
from foldjet.models.design.shared import connector, loading
from foldjet.runtime.utils import seed as seed_utils

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

#: One block's parameters: PXDesign's own leaf names (Protenix's
#: ``DiffusionTransformerBlock``) and the engine block's (``TokenDiTProtenix``). The
#: adaptive LayerNorms keep their three parts (the cond LayerNorm, the scale with its
#: bias, the shift); ``linear_a_last`` and the transition's ``linear_s`` are the
#: sigmoid output gates.
_ATTENTION = {
    # the adaptive LayerNorm on the single input
    "layernorm_a.layernorm_s.weight": "ada_ln_in.ln_cond.weight",
    "layernorm_a.linear_s.weight": "ada_ln_in.to_scale.weight",
    "layernorm_a.linear_s.bias": "ada_ln_in.to_scale.bias",
    "layernorm_a.linear_nobias_s.weight": "ada_ln_in.to_bias.weight",
    # the projections
    "attention.linear_q.weight": "to_query.weight",
    "attention.linear_q.bias": "to_query.bias",
    "attention.linear_k.weight": "to_key.weight",
    "attention.linear_v.weight": "to_value.weight",
    "attention.linear_g.weight": "to_gate.weight",
    "attention.linear_o.weight": "to_out.weight",
    # this block's own pair bias, and the output gate from the conditioning
    "layernorm_z.weight": "ln_pair.weight",
    "linear_nobias_z.weight": "to_bias.weight",
    "linear_a_last.weight": "to_scale.weight",
    "linear_a_last.bias": "to_scale.bias",
}

#: An atom block's second adaptive LayerNorm, on the keys and values. Protenix chains it
#: after the query's (``kv = layernorm_kv(a=layernorm_a(a, s), s)``), which is what
#: ``AtomDiTProtenix`` does (``kv_norm = "chained"``).
_ATTENTION_KV = {
    "layernorm_kv.layernorm_s.weight": "ada_ln_kv.ln_cond.weight",
    "layernorm_kv.linear_s.weight": "ada_ln_kv.to_scale.weight",
    "layernorm_kv.linear_s.bias": "ada_ln_kv.to_scale.bias",
    "layernorm_kv.linear_nobias_s.weight": "ada_ln_kv.to_bias.weight",
}

_TRANSITION = {
    "adaln.layernorm_s.weight": "ada_ln_in.ln_cond.weight",
    "adaln.linear_s.weight": "ada_ln_in.to_scale.weight",
    "adaln.linear_s.bias": "ada_ln_in.to_scale.bias",
    "adaln.linear_nobias_s.weight": "ada_ln_in.to_bias.weight",
    "linear_nobias_a1.weight": "expand_a.weight",
    "linear_nobias_a2.weight": "expand_b.weight",
    "linear_nobias_b.weight": "squeeze.weight",
    "linear_s.weight": "to_scale.weight",
    "linear_s.bias": "to_scale.bias",
}


def _block_map(attention: Mapping[str, str]) -> dict[str, str]:
    return {
        **connector.under("attention_pair_bias", attention, "attention"),
        **connector.under("conditioned_transition_block", _TRANSITION, "transition"),
    }


#: The token block's leaves (``DiffusionTransformerBlock``, self attention).
TOKEN_BLOCK = _block_map(_ATTENTION)

#: The atom block's leaves: the token block's, and the K / V AdaLN that
#: ``cross_attention_mode`` adds.
ATOM_BLOCK = _block_map({**_ATTENTION, **_ATTENTION_KV})


#: What this package pads a shape to: the design bucket
#: (:data:`foldjet.models.design.shared.connector.BUCKET`, 64), as every design model here.
BUCKET = connector.BUCKET

#: Backend -> the tile that backend's own token kernels need, where it is more than
#: :data:`BUCKET`. A ``cuda`` block off the engine's H100 tile is not served more
#: slowly, it is
#: refused (``BackendUnsupported``, no torch fallback under it:
#: ``docs/guides/DESIGN.md``, "The
#: bucket and the tile"), so the token path pads to the tile inside
#: :func:`_engine_forward` and
#: masks the rest, and the bucket this module publishes is the design bucket. The tile
#: is the
#: card's: the fused H100 inference block runs 128-query tiles whose last one may hold
#: 64 real
#: rows (the cores mask it), so on an H100 :func:`token_tile` reads 64 off the engine
#: (``foldjet_engine.kernels.integrations.token_dit.length_tile``, bf16 and fp32); this
#: table
#: is the 128 of any other ``cuda`` card. The ``triton`` blocks compute the token stack
#: in
#: torch (``TokenDiTProtenix._forward_triton``), which tiles nothing, so they take the
#: bucket
#: as it is.
_TOKEN_TILES = {"cuda": 128}

#: The real positions of a padded call: ``{"token": bool [L], "atom": bool [N]}`` (set by :func:`padding_masks`, until the next call; training buckets
#: pad tokens to a multiple of 64 and atoms to a fixed capacity). The engine stacks take them as key masks, so a real position's
#: output and gradient are those of the unpadded call.
_PADDING: dict[str, torch.Tensor | None] = {"token": None, "atom": None}


def padding_masks(token: torch.Tensor | None, atom: torch.Tensor | None) -> None:
    """From now on the engine stacks mask every ``False`` token / atom out of the keys (sticky: a checkpointed block is recomputed inside ``backward()``)."""
    _PADDING.update(token=token, atom=atom)


#: What a pair holds without a leading sample axis: ``(L, L, d_pair)``.
_PAIR_DIMS = 3


#: What the trunked atom pair holds without a leading sample axis:
#: ``(n_window, 32, 128, d_pair)``.
_ATOM_PAIR_DIMS = 4

#: The atom blocks' window: 32 queries attending to 128 keys.
QUERIES, KEYS = 32, 128


def _shape(module: torch.nn.Module) -> tuple[int, int, int, int, int]:
    """``(n_blocks, d_single, d_cond, d_pair, n_head)`` read off upstream's blocks."""
    blocks = list(module.blocks)
    first = blocks[0]
    bias = first.attention_pair_bias.linear_nobias_z.weight  # [n_head, d_pair]
    query = first.attention_pair_bias.attention.linear_q.weight  # [d_single, d_single]
    cond = first.attention_pair_bias.layernorm_a.linear_s.weight  # [d_single, d_cond]
    return len(blocks), query.shape[0], cond.shape[1], bias.shape[1], bias.shape[0]


#: CUDA capability -> the engine backend of the blocks: the diffusion models' one table
#: (:data:`foldjet.models.design.shared.connector.GENERATIVE_BACKENDS`), the cards these blocks were measured on.
_BACKENDS = connector.GENERATIVE_BACKENDS


def backend_for_this_gpu() -> str:
    """The engine backend measured for the visible card (H100, RTX 5090)."""
    return connector.backend_for_gpu(
        _BACKENDS, blocks="diffusion transformers", kind="diffusion transformer"
    )


def _backend(backend: str) -> str:
    """``backend``, with ``"auto"`` this card's (:func:`backend_for_this_gpu`)."""
    return backend_for_this_gpu() if backend == "auto" else backend


def engine_token_transformer(
    module: torch.nn.Module, *, backend: str = "auto"
) -> torch.nn.Module:
    """The engine stack for upstream's ``DiffusionTransformer``, sharing its parameters.

    ``module``: PXDesign's ``diffusion_module.diffusion_transformer``. Every parameter
    of the returned stack IS upstream's parameter object, so the release's weights are
    what runs and nothing is copied; a leaf either module has and the other does not
    raises. ``backend``: ``"auto"`` is :func:`backend_for_this_gpu`, else an engine
    backend.
    """
    from foldjet_engine.modules.dit_stack import TokenDiTStack

    n_blocks, d_single, d_cond, d_pair, n_head = _shape(module)
    stack = connector.on_meta(
        lambda: TokenDiTStack(
            "protenix",
            n_blocks,
            d_single=d_single,
            d_cond=d_cond,
            d_pair=d_pair,
            n_head=n_head,
            backend=_backend(backend),
        )
    )
    connector.tie(
        stack.blocks,
        module.blocks,
        connector.Leaves(TOKEN_BLOCK),
        upstream_is="PXDesign's token block",
        engine_is="token",
    )
    return _maybe_checkpointed(connector.real(stack, "token"))


#: Whether the engine stacks built next run each block under activation checkpointing (training only; set by
#: :func:`checkpointed_blocks`). Upstream's training config checkpoints every block (``blocks_per_ckpt = 1``); the engine's
#: blocks replace that code, so the stacks have to do it themselves to keep the same memory.
_CHECKPOINT_BLOCKS = False


@contextlib.contextmanager
def checkpointed_blocks(enabled: bool = True) -> Iterator[None]:
    """Build the engine stacks inside this block with every block under ``torch.utils.checkpoint`` (one block per segment)."""
    global _CHECKPOINT_BLOCKS  # noqa: PLW0603
    held, _CHECKPOINT_BLOCKS = _CHECKPOINT_BLOCKS, enabled
    try:
        yield
    finally:
        _CHECKPOINT_BLOCKS = held


def _maybe_checkpointed(stack: torch.nn.Module) -> torch.nn.Module:
    """``stack`` with each block's forward checkpointed when :data:`_CHECKPOINT_BLOCKS` is set (no RNG to preserve: no dropout)."""
    if not _CHECKPOINT_BLOCKS:
        return stack
    from torch.utils.checkpoint import checkpoint

    for block in stack.blocks:
        run = block.forward

        def forward(*args, _run=run, **kwargs):
            if not torch.is_grad_enabled():
                return _run(*args, **kwargs)
            return checkpoint(
                _run, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )

        block.forward = forward
    return stack


def engine_atom_transformer(
    module: torch.nn.Module, *, backend: str = "auto"
) -> torch.nn.Module:
    """The engine stack for upstream's ``AtomTransformer``, sharing its parameters.

    ``module``: the ``atom_transformer`` of PXDesign's atom attention encoder or
    decoder. Its window must be Protenix's 32 x 128, which is what the engine's
    ``AtomDiTProtenix`` block has (with its clipped key window, ``key_window="pad"``).
    As in :func:`engine_token_transformer`, the stack runs upstream's own parameters.
    """
    from foldjet_engine.modules.dit_stack import AtomDiTStack

    if (module.n_queries, module.n_keys) != (QUERIES, KEYS):
        msg = (
            f"the engine atom blocks take a {QUERIES} x {KEYS} window, upstream's is "
            f"{module.n_queries} x {module.n_keys}"
        )
        raise ValueError(msg)
    inner = module.diffusion_transformer
    n_blocks, d_single, d_cond, d_pair, n_head = _shape(inner)
    stack = connector.on_meta(
        lambda: AtomDiTStack(
            "protenix",
            n_blocks,
            d_single=d_single,
            d_cond=d_cond,
            d_pair=d_pair,
            n_head=n_head,
            backend=_backend(backend),
        )
    )
    connector.tie(
        stack.blocks,
        inner.blocks,
        connector.Leaves(ATOM_BLOCK),
        upstream_is="PXDesign's atom block",
        engine_is="atom",
    )
    return _maybe_checkpointed(connector.real(stack, "atom"))


def token_tile(
    stack: torch.nn.Module,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> int:
    """Return the multiple ``stack``'s own kernels need, never below :data:`BUCKET`.

    :data:`BUCKET` for a backend that tiles nothing, its tile for one that does
    (:data:`_TOKEN_TILES`). The fused H100 block serves bf16 and fp32 at a multiple of
    64 (its last 128-row tile may hold 64 real rows),
    so with the call's ``dtype`` and ``device`` the engine's own :func:`length_tile`
    answers: the design bucket itself.
    """
    tile = _TOKEN_TILES.get(stack.backend, BUCKET)
    tight = (
        connector.tight_extent_on() and not torch.is_grad_enabled()
    )  # (the training block keeps its granule)
    if (
        stack.backend == "cuda"
        and dtype is not None
        and device is not None
        and device.type == "cuda"
    ):
        from foldjet_engine.kernels.integrations.token_dit import (
            length_tile,
            tight_tile,
        )

        # the tight extent: the finest row count the fused block serves (16 on an H100 in bf16, ``tight_tile``), not the bucket; the rows past
        # the real tokens are masked in every operation (``design.tight_extent=0``: the whole bucket)
        tile = tight_tile(dtype, device) if tight else length_tile(dtype, device)
        return tile if tight else max(BUCKET, tile)
    return max(BUCKET, tile)


#: The padded trunk pair and key mask of a call, kept between the calls of one design (the eager steps, the capture): the engine's hoists (the pair's bias, the
#: weight packs) are keyed on the pair / mask tensors, so a pair padded afresh per call is never the eager steps' entry and a captured step would re-make every
#: block's bias on each replay. The trunk pair is fixed for the life of a design's graph (the key of :class:`_GraphedStep`), so the cache is valid.
_PAD_KEEP = 4
_PADDED_PAIRS: dict[tuple, tuple[Any, torch.Tensor]] = {}
_PADDED_MASKS: dict[tuple, tuple[Any, torch.Tensor]] = {}


#: The last value made for each (store, slot): what a step graph captured from this design reads, so a refill writes the new call's value into it.
_LATEST: dict[tuple, torch.Tensor] = {}


def _kept(
    store: dict, key: tuple, source: torch.Tensor | None, make, slot: tuple = ()
) -> torch.Tensor:
    if (
        source is not None
    ):  # the tensor the call's view comes from (a view is made afresh per call; its base lives as long as the design's trunk pair)
        while source._base is not None:
            source = source._base
    hit = store.get(key)
    if hit is not None and (source is None or hit[0]() is source):
        return hit[1]
    value = make()
    if slot:
        old = _LATEST.get((id(store), slot))
        if _REFILL[0] and old is not None and _same_layout(old, value):
            # a captured step reads `old`: it takes this call's values
            old.copy_(value)
            value = old
        _LATEST[(id(store), slot)] = value
    if len(store) >= _PAD_KEEP:
        store.pop(next(iter(store)))
    store[key] = ((lambda: source) if source is None else weakref.ref(source), value)
    return value


def _padded_pair(pair: torch.Tensor, padded: int) -> torch.Tensor:
    key = (pair.data_ptr(), pair._version, tuple(pair.shape), pair.dtype, padded)
    return _kept(
        _PADDED_PAIRS,
        key,
        pair,
        lambda: torch.nn.functional.pad(pair, (0, 0, 0, padded, 0, padded)),
        slot=(tuple(pair.shape), pair.dtype, padded),
    )


def _padded_mask(
    mask: torch.Tensor | None, length: int, padded: int, device: torch.device
) -> torch.Tensor:
    key = (
        None if mask is None else (mask.data_ptr(), mask._version),
        length,
        padded,
        device,
    )

    def make() -> torch.Tensor:
        head = (
            torch.ones(1, length, dtype=torch.bool, device=device)
            if mask is None
            else mask
        )
        return torch.cat(
            [head, torch.zeros(1, padded, dtype=torch.bool, device=device)], dim=1
        )

    return _kept(_PADDED_MASKS, key, mask, make, slot=(length, padded, device))


def _engine_forward(stack: torch.nn.Module, upstream: torch.nn.Module):
    """Upstream's ``forward(a, s, z, ...)`` on the engine's ``(single, cond, pair)``."""

    def forward(a, s, z, *args, **kwargs):
        del args, kwargs  # chunking and in-place flags are the torch path's own
        # the sampler hands every sample the same pair, as a broadcast view (stride 0
        # over the sample axes, or an axis of one sample, which upstream's expand to a
        # single sample leaves written): the engine's blocks take that one pair and
        # hoist its bias over the samples, which is what makes them worth the swap
        while z.dim() > _PAIR_DIMS:
            if z.shape[0] != 1 and z.stride(0) != 0:
                msg = (
                    "the engine stack takes one pair for all samples; this call's pair "
                    f"{tuple(z.shape)} is not a broadcast of one ({z.stride()})"
                )
                raise ValueError(msg)
            z = z[0]
        if a.shape[-2] != z.shape[0] or z.shape[0] != z.shape[1]:
            msg = f"pair {tuple(z.shape)} does not match the single {tuple(a.shape)}"
            raise ValueError(msg)
        lead, length, width = a.shape[:-2], a.shape[-2], a.shape[-1]
        single = a.reshape(-1, 1, length, width)  # [A, B=1, L, d]
        cond = s.expand(*a.shape[:-1], s.shape[-1]).reshape(-1, 1, length, s.shape[-1])
        pair = z.unsqueeze(0)
        padded = connector.pad_to(
            length, token_tile(stack, single.dtype, single.device)
        )
        mask = None
        real = _PADDING["token"]
        if real is not None:
            mask = real.reshape(1, length)
        if padded:
            # the fused blocks run whole tiles: the tokens are padded up to a tile
            # (:func:`token_tile`, the design bucket where the backend tiles nothing)
            # and the padding masked out of the keys, as the folding path pads buckets
            single = torch.nn.functional.pad(single, (0, 0, 0, padded))
            if (
                cond.shape[0] > 1 and cond.stride(0) == 0
            ):  # one conditioning shared by every sample (stride 0): padded once and expanded again, so the engine's shared-cond GEMMs (L rows, not A x L) still serve it
                cond = torch.nn.functional.pad(cond[:1], (0, 0, 0, padded)).expand(
                    cond.shape[0], -1, -1, -1
                )
            else:
                cond = torch.nn.functional.pad(cond, (0, 0, 0, padded))
            pair = _padded_pair(pair, padded)
            mask = _padded_mask(mask, length, padded, single.device)
        out = stack(single, cond, pair, mask)
        return out[:, 0, :length].reshape(*lead, length, width)

    del upstream
    return forward


#: How far apart, in units of the pair's own rounding (ULPs), the samples' trunked pairs
#: may be and still count as the one pair. Upstream's own arithmetic is not bit-equal
#: across the samples of a large chunk: at ``--sample_diffusion_chunk_size 32`` one row
#: of 32 came out one ULP from the rest (the GEMM over the chunk splits its work by the
#: chunk's size). A pair that really differed between samples would be whole parts away,
#: not a rounding.
_SAMPLE_ULPS = 8


def _one_trunked_pair(
    pair: torch.Tensor, seen: set[tuple] | None = None
) -> torch.Tensor:
    """The one ``[1, n_window, 32, 128, d_pair]`` the samples of a call share.

    Upstream builds the trunked atom pair from the reference features, the trunk single
    and the trunk pair, all of which the sampler expands over the samples: the pair that
    comes out repeats over them, but as a written tensor, not as a broadcast view, and
    only to its own rounding (:data:`_SAMPLE_ULPS`). The engine's blocks hoist one
    pair's bias for all the samples, so the repetition is checked rather than assumed.

    **Once a shape, not once a call.** The comparison ends in a Python ``float``, which
    is a device-to-host read: on the sampler's per-step path that drains the launch
    queue twice a step (the encoder's call and the decoder's), which is most of what
    makes a 1-4 design run launch-bound, and a CUDA graph cannot capture a read at all.
    ``seen`` is the shapes already answered for. What the check guards against is a
    release whose encoder writes genuinely different values per sample -- a property of
    how that pair is built, which does not change from one step of a call to the next --
    so answering it at the first call of each shape keeps the guard and pays for it
    once. With ``encoder_pair`` connected the question does not arise: the pair comes
    out with one sample and the first branch returns.
    """
    if pair.shape[0] == 1 or pair.stride(0) == 0:
        return pair[:1]
    one = pair[:1]
    key = (tuple(pair.shape), pair.dtype, pair.device)
    if seen is not None and key in seen:
        return one
    tolerance = _SAMPLE_ULPS * torch.finfo(pair.dtype).eps
    apart = (pair - one).abs().amax()
    scale = one.abs().amax()
    if float(apart) > tolerance * float(scale):
        msg = (
            "the engine atom blocks hoist one pair bias for all the samples, and this "
            f"call's trunked pair {tuple(pair.shape)} differs between them by "
            f"{float(apart):.3e}, past the {tolerance * float(scale):.3e} that is "
            f"rounding on {float(scale):.3e}"
        )
        raise ValueError(msg)
    if seen is not None:
        seen.add(key)
    return one


def _engine_atom_forward(stack: torch.nn.Module, upstream: torch.nn.Module):
    """Upstream's ``AtomTransformer.forward(q, c, p)`` on the engine's atom stack.

    The samples are the engine's augmentation axis ``A`` over one fold, whose trunked
    pair is :func:`_one_trunked_pair`. The atoms need no padding (the blocks window
    them themselves, ``n_window = ceil(N / 32)``), and the keys a window's clip leaves
    out are off without a mask, as upstream's local bias has them.

    The pair check is answered once a shape (:func:`_one_trunked_pair`), in ``seen``,
    because it ends in a host read and this forward is on the sampler's per-step path.
    """
    seen: set[tuple] = set()

    def forward(q, c, p, *args, **kwargs):
        del args, kwargs  # chunking and in-place flags are the torch path's own
        if p.dim() != q.dim() + _PAIR_DIMS - 1:
            msg = (
                f"the trunked atom pair {tuple(p.shape)} does not go with the atoms "
                f"{tuple(q.shape)}"
            )
            raise ValueError(msg)
        lead, atoms, width = q.shape[:-2], q.shape[-2], q.shape[-1]
        windows = -(-atoms // QUERIES)
        if tuple(p.shape[-_ATOM_PAIR_DIMS:-1]) != (windows, QUERIES, KEYS):
            msg = (
                f"the trunked atom pair must be [..., {windows}, {QUERIES}, {KEYS}, "
                f"d_pair] for {atoms} atoms, got {tuple(p.shape)}"
            )
            raise ValueError(msg)
        pair = _one_trunked_pair(p.reshape(-1, *p.shape[-_ATOM_PAIR_DIMS:]), seen)
        single = q.reshape(-1, 1, atoms, width)  # [A=sample, B=1, N, d]
        cond = c.expand(*q.shape[:-1], c.shape[-1])
        cond = cond.reshape(-1, 1, atoms, cond.shape[-1])
        real = _PADDING["atom"]
        out = (
            stack(single, cond, pair)
            if real is None
            else stack(single, cond, pair, real.reshape(1, atoms))
        )
        return out[:, 0].reshape(*lead, atoms, width)

    del upstream
    return forward


def _one_sample_encoder(encoder: torch.nn.Module):
    """Upstream's atom attention encoder over ONE sample's trunk single and pair.

    The sampler hands the encoder the trunk single and pair expanded over the samples
    (``expand_at_dim``: a stride-0 view), and the encoder then norms, projects and
    broadcasts them into the atom pair once per sample -- the same values written
    ``N_sample`` times. At 64 designs a call that was 14.6 ms of a 56 ms step, over a
    2.4 GiB read of the same pair.

    Taking the one sample back out of those two inputs computes them once. What comes
    out keeps the samples wherever they differ: the token representation and the atom
    single are built from the noisy coordinates, which are per sample. The atom
    conditioning and the trunked atom pair come back with one sample, which is what the
    engine's atom blocks take (:func:`_one_trunked_pair`) -- so this part needs
    ``encoder_atom`` and ``decoder_atom``, the two that read them.
    """
    inner = encoder.forward
    kept: dict[str, Any] = {}

    def forward(input_feature_dict, r_l=None, s=None, z=None, *args, **kwargs):
        one_s, one_z = (
            _one_sample(s, "the trunk single"),
            _one_sample(z, "the trunk pair"),
        )
        if not (_encoder_once() and _encoder_reusable(encoder, r_l, s, z)):
            kept.clear()
            return inner(input_feature_dict, r_l, one_s, one_z, *args, **kwargs)
        # The atom conditioning ``c_l`` and the trunked atom pair ``p_lm`` are built from
        # the reference features and the trunk single / pair only (Algorithm 5 lines 1-6,
        # 9-10, and the pair's MLP): neither the noisy coordinates nor the noise level
        # reaches them, so they are the same at every step of a call. The first step
        # runs upstream's whole encoder and keeps what it hands the atom transformer;
        # the others run what is left of it (the noisy positions, the transformer, the
        # aggregation) on the kept tensors. Same ops on the same values.
        from protenix.model.utils import aggregate_atom_to_token

        key = (*_storage_key(s), *_storage_key(z))
        hit = (
            kept.get("key") == key
            and kept["dict"] is input_feature_dict
            and kept["c"]._version == kept["c_version"]
            and kept["p"]._version == kept["p_version"]
        )
        chunk_size = kwargs.get("chunk_size", args[1] if len(args) > 1 else None)
        if not hit:
            if torch.cuda.is_current_stream_capturing():
                # a capture must not own the tensors a later replay reads
                return inner(input_feature_dict, r_l, one_s, one_z, *args, **kwargs)
            old = dict(kept) if _REFILL[0] else {}
            kept.clear()
            seen: list[torch.Tensor] = []

            def record(module, call_args):
                seen.extend(call_args[1:3])

            handle = encoder.atom_transformer.register_forward_pre_hook(record)
            try:
                out = inner(input_feature_dict, r_l, one_s, one_z, *args, **kwargs)
            finally:
                handle.remove()
            if len(seen) == 2 and seen[0] is out[2] and seen[1] is out[3]:
                if (
                    old
                    and _same_layout(old["c"], seen[0])
                    and _same_layout(old["p"], seen[1])
                ):
                    # a graph reads the kept tensors: this call's values go into them
                    old["c"].copy_(seen[0])
                    old["p"].copy_(seen[1])
                    seen[:] = [old["c"], old["p"]]
                kept.update(
                    key=key,
                    dict=input_feature_dict,
                    held=(
                        s,
                        z,
                    ),  # their storage stays allocated: the key's address names it
                    c=seen[0],
                    p=seen[1],
                    c_version=seen[0]._version,
                    p_version=seen[1]._version,
                )
            return out
        c_l, p_lm = kept["c"], kept["p"]
        q_l = c_l + encoder.linear_no_bias_r(r_l)
        q_l = encoder.atom_transformer(q_l, c_l, p_lm, chunk_size=chunk_size)
        a = aggregate_atom_to_token(
            x_atom=torch.nn.functional.relu(encoder.linear_no_bias_q(q_l)),
            atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
            n_token=s.size(-2),
            reduce="mean",
        )
        if a.shape[-2] > _EMPTY_CACHE_TOKENS or q_l.shape[-2] > _EMPTY_CACHE_ATOMS:
            torch.cuda.empty_cache()  # upstream's own, at upstream's thresholds
        return a, q_l, c_l, p_lm

    return forward


#: Whether the atom encoder builds its noise-independent atom conditioning and trunked
#: pair once a call (config ``design.pxdesign.encoder_once = false``: at every step, as upstream;
#: the A/B tools set it with ``scoped_config``).
def _encoder_once() -> bool:
    return bool(get_config().design.pxdesign.encoder_once)


#: Upstream's own empty-cache threshold of the encoder, in atoms.
_EMPTY_CACHE_ATOMS = 20000


def _storage_key(x: torch.Tensor | None) -> tuple:
    """What names the data of ``x`` across the fresh views the sampler makes of it every step:
    its storage, layout and version (views share their base's version counter).
    """
    if x is None:
        return (None,)
    return (
        x.untyped_storage().data_ptr(),
        x.storage_offset(),
        tuple(x.shape),
        tuple(x.stride()),
        x.dtype,
        x._version,
    )


def _encoder_reusable(
    encoder: torch.nn.Module,
    r_l: torch.Tensor | None,
    s: torch.Tensor | None,
    z: torch.Tensor | None,
) -> bool:
    """Inference with coordinates, on the card, outside torch.compile: the encoder's tail can run on kept tensors."""
    return (
        not encoder.training
        and not torch.is_grad_enabled()
        and getattr(encoder, "has_coords", False)
        and all(isinstance(t, torch.Tensor) for t in (r_l, s, z))
        and r_l.is_cuda  # pyright: ignore[reportOptionalMemberAccess]
        and not torch.compiler.is_compiling()
    )


def _one_sample(x: torch.Tensor | None, what: str) -> torch.Tensor | None:
    """``x`` with its sample axis narrowed to one, if the samples share it."""
    if x is None or x.dim() < _PAIR_DIMS or x.shape[0] == 1:
        return x
    if x.stride(0) != 0:
        msg = (
            f"{what} {tuple(x.shape)} is not one broadcast over the samples "
            f"({x.stride()}): the encoder cannot build its pair once for them"
        )
        raise ValueError(msg)
    return x[:1]


def _same_call(held: tuple, inputs: tuple) -> bool:
    """Whether ``inputs`` are the very tensors ``held`` was built from, unwritten.

    Identity, not equality: the sampler hands the same objects to every step of one
    call, so ``is`` answers the question without reading a byte, and the tensors are
    held (not their ``id``) so that a freed address cannot be mistaken for a hit. The
    version counter catches an in-place write into one of them between steps.
    """
    return len(held) == len(inputs) and all(
        was is now
        and (not isinstance(now, torch.Tensor) or was_version == now._version)
        for (was, was_version), now in zip(held, inputs, strict=True)
    )


#: Set by :class:`_GraphedStep` around the eager pass that refills a kept graph's inputs: the hoists
#: (:func:`_hoisted_conditioning`, :func:`_one_sample_encoder`) then write what they rebuild into the tensors
#: they kept (which the graph reads) instead of keeping new ones.
_REFILL = [False]


def _same_layout(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and a.stride() == b.stride()
        and a.device == b.device
    )


def _zero_dims(t: torch.Tensor) -> tuple[int, ...]:
    """The dims over which ``t`` is one broadcast value (stride 0, size > 1)."""
    return tuple(d for d in range(t.dim()) if t.stride(d) == 0 and t.shape[d] > 1)


def _one_of(t: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    """``t`` with each of ``dims`` narrowed to its first row (a view)."""
    return t[tuple(slice(0, 1) if d in dims else slice(None) for d in range(t.dim()))]


def _static_copy(value: Any) -> Any:
    """A copy of ``value`` (dicts / lists / tuples of tensors and plain scalars) whose tensors are fresh storage.

    A broadcast tensor (the stride-0 trunk of the samples) stays one broadcast of one row, so the layout the
    code below keys on survives. ``NotImplementedError`` for anything else: the graph is then not reusable.
    """
    if isinstance(value, torch.Tensor):
        dims = _zero_dims(value)
        return _one_of(value, dims).detach().clone().expand(value.shape)
    if isinstance(value, dict):
        return {k: _static_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_static_copy(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise NotImplementedError(type(value).__name__)


def _refill_from(static: Any, live: Any) -> bool:
    """Write ``live`` into ``static`` in place; False (and nothing promised) if they are not the same structure."""
    if isinstance(static, torch.Tensor):
        if (
            not isinstance(live, torch.Tensor)
            or static.shape != live.shape
            or static.dtype != live.dtype
        ):
            return False
        dims = _zero_dims(static)
        if any(live.stride(d) != 0 for d in dims):
            return False
        _one_of(static, dims).copy_(_one_of(live, dims))
        return True
    if isinstance(static, dict):
        return (
            isinstance(live, dict)
            and static.keys() == live.keys()
            and all(_refill_from(v, live[k]) for k, v in static.items())
        )
    if isinstance(static, (list, tuple)):
        return (
            isinstance(live, type(static))
            and len(live) == len(static)
            and all(_refill_from(s, v) for s, v in zip(static, live, strict=True))
        )
    return type(static) is type(live) and static == live


def _structure_ok(static: Any, live: Any) -> bool:
    """Whether ``live`` has ``static``'s structure, shapes, dtypes, broadcast dims and plain values (nothing is written)."""
    if isinstance(static, torch.Tensor):
        return (
            isinstance(live, torch.Tensor)
            and static.shape == live.shape
            and static.dtype == live.dtype
            and all(live.stride(d) == 0 for d in _zero_dims(static))
        )
    if isinstance(static, dict):
        return (
            isinstance(live, dict)
            and static.keys() == live.keys()
            and all(_structure_ok(v, live[k]) for k, v in static.items())
        )
    if isinstance(static, (list, tuple)):
        return (
            isinstance(live, type(static))
            and len(live) == len(static)
            and all(_structure_ok(s, v) for s, v in zip(static, live, strict=True))
        )
    return type(static) is type(live) and static == live


def _held(inputs: tuple) -> tuple:
    """Pair each of ``inputs`` with the version it has, for :func:`_same_call`."""
    return tuple(
        (x, x._version if isinstance(x, torch.Tensor) else None) for x in inputs
    )


def _hoisted_conditioning(
    module: torch.nn.Module,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Upstream's ``DiffusionConditioning``, computed once a call where it can be.

    Protenix's conditioning (AF3 Algorithm 21) runs inside ``f_forward``, so the
    sampler pays it once a **step**. Most of it does not depend on the step: the whole
    pair branch is the trunk pair and the relative position encoding, and the single
    branch's first projection is the trunk single and the input single. Only the noise
    embedding and what follows it see ``t_hat_noise_level``. Measured on an H100 at
    the quick-start target, 64 designs in one call, the conditioning was 3.0 ms of a
    34 ms connected step; what that splits into is in ``docs/guides/DESIGN.md``.

    So this keeps the one result of the branch the noise level cannot reach for as
    long as the sampler hands in the same trunk, and recomputes only the rest. Nothing
    is approximated: the kept tensors are the ones upstream's own modules produced, in
    upstream's order, and a new call -- or an in-place write into any input
    (:func:`_same_call`) -- builds them again. ``use_conditioning=False`` is left to
    upstream, which zeroes the trunk there and may do it in place.
    """
    inner = module.forward
    kept: dict[str, tuple] = {}

    def forward(
        t_hat_noise_level,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk,
        inplace_safe=False,
        use_conditioning=True,
    ):
        if not use_conditioning:
            kept.clear()
            return inner(
                t_hat_noise_level=t_hat_noise_level,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                inplace_safe=inplace_safe,
                use_conditioning=use_conditioning,
            )
        inputs = (input_feature_dict, s_inputs, s_trunk, z_trunk)
        if "from" not in kept or not _same_call(kept["from"], inputs):
            # drop the last call's before building this one's: a trunk pair is
            # [N_token, N_token, c_z] and two of them at once is a peak upstream
            # does not have
            old = (kept.get("pair"), kept.get("single")) if _REFILL[0] else (None, None)
            kept.clear()
            pair = torch.cat([z_trunk, module.relpe(input_feature_dict)], dim=-1)
            pair = module.linear_no_bias_z(module.layernorm_z(pair))
            pair = pair + module.transition_z1(pair)
            pair = pair + module.transition_z2(pair)
            single = module.linear_no_bias_s(
                module.layernorm_s(torch.cat([s_trunk, s_inputs], dim=-1))
            )
            if (
                old[0] is not None
                and _same_layout(old[0], pair)
                and _same_layout(old[1], single)
            ):
                # a graph reads the kept tensors: this call's values go into them
                old[0].copy_(pair)
                old[1].copy_(single)
                pair, single = old
            kept["from"], kept["pair"], kept["single"] = _held(inputs), pair, single
        pair, single = kept["pair"], kept["single"]
        # the sampler hands every sample of a step the one noise level (an expand
        # of a scalar), so the single conditioning the noise reaches is the same
        # for all of them: its transitions and the token embedding run on one
        # sample row and the consumers broadcast it (:func:`_same_noise_level`)
        level = t_hat_noise_level
        if _SAME_NOISE_LEVEL and _one_noise_row():
            level = level[..., :1]
        noise = module.fourier_embedding(
            t_hat_noise_level=torch.log(input=level / module.sigma_data) / 4
        ).to(single.dtype)
        single = single.unsqueeze(dim=-3) + module.linear_no_bias_n(
            module.layernorm_n(noise)
        ).unsqueeze(dim=-2)
        # the add above already made a tensor of this step's own, so upstream's
        # in-place branch writes into that one and never into what is kept
        if inplace_safe:
            single += module.transition_s1(single)
            single += module.transition_s2(single)
        else:
            single = single + module.transition_s1(single)
            single = single + module.transition_s2(single)
        if not module.training and pair.shape[-2] > _EMPTY_CACHE_TOKENS:
            torch.cuda.empty_cache()  # upstream's own, at upstream's threshold
        return single, pair

    return forward


#: Whether the conditioning computes its noise-dependent single once for the
#: samples of a step when the sampler says they share one noise level
#: (config ``design.pxdesign.one_noise = false``: per sample, as upstream; the A/B tools set it).
def _one_noise_row() -> bool:
    return bool(get_config().design.pxdesign.one_noise)


#: Whether the step graph is captured under the engine's ``static_weights`` + ``static_inputs``
#: (the weight packs and the pair's bias come from the eager steps; config ``design.pxdesign.hoist_static = false``: a
#: replay re-makes them, as before; the A/B tools set it).
def _hoist_static() -> bool:
    return bool(get_config().design.pxdesign.hoist_static)


def config_reuse() -> bool:
    return bool(get_config().design.pxdesign.graph_reuse)


#: Set by :func:`_same_noise_level` while the sampler runs a step: every row of
#: ``t_hat_noise_level`` is the same number.
_SAME_NOISE_LEVEL = False


@contextlib.contextmanager
def _same_noise_level() -> Iterator[None]:
    """Around the sampler's denoiser call: ``t_hat_noise_level`` is one scalar
    expanded over the sample axis (the sampler builds it so).
    """
    global _SAME_NOISE_LEVEL  # noqa: PLW0603
    held, _SAME_NOISE_LEVEL = _SAME_NOISE_LEVEL, True
    try:
        yield
    finally:
        _SAME_NOISE_LEVEL = held


#: Upstream frees its cache inside the conditioning past this many tokens.
_EMPTY_CACHE_TOKENS = 2000

#: Steps of a shape to run eagerly before the step is captured. A capture costs
#: :data:`_STEP_WARMUPS` + 1 steps and a loop is ``N_step`` of them (200 by default),
#: so it pays for itself at once. Zero: every sampler call captures at its first step (each
#: seed is a new call -- its reference conformer, so its atom pair, differs -- and an eager
#: step is ~15 ms of host with the card idle, three of them were 45 ms of every seed's start).
STEP_CAPTURE_AFTER = 0

#: Warm-up passes on the capture stream before capturing a step. One: the warm-up pass makes the engine's hoists (weight packs, the pair's bias) that the capture then reads.
_STEP_WARMUPS = 1


class _GraphedStep:
    """One diffusion step replayed from a CUDA graph.

    PXDesign has no graph of its own: its sampler calls the diffusion module once a
    step, ``N_step`` times, and at 1-4 designs there is not enough work in a step to
    cover the launches -- which is exactly what a graph removes. Only the module call
    is captured. Every random draw of the sampler (the centring augmentation, the
    noise) stays in upstream's loop, outside the capture, so a replay is the same
    kernels on the same data: the arithmetic is the eager call's, and the designs of a
    seed are the same designs.

    A step's varying inputs are the noisy coordinates and the noise level; everything
    else -- the input features, the two trunk tensors and the input single -- is the
    same object for every step of a call, which is what the key checks (by identity
    and version, :func:`_same_call`, so a new sampler call re-captures rather than
    replaying a graph that points at a freed trunk). A capture that fails turns the
    graphs off and the module runs eagerly.
    """

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module
        self.graph: torch.cuda.CUDAGraph | None = None
        self.statics: tuple[torch.Tensor, ...] = ()
        self.out: torch.Tensor | None = None
        self.held: tuple = ()
        self.key: tuple | None = None
        self.hits = 0
        self.captured = 0
        #: Why the graphs are off, once a capture has failed.
        self.off: str = ""
        self.stream: torch.cuda.Stream | None = None
        #: The engine's handle of the hoisted tables the graph reads (:func:`_hoist_static`).
        self.tables: Any = None
        #: The static copy of the call's fixed inputs that the graph reads (``None``: it reads the call's own
        #: tensors, so a new call captures again).
        self.fixed: tuple | None = None
        self.refills = 0
        #: The sampler's step program (state, tables) whose arithmetic the graph holds around the module call (:func:`_StepProgram`), or ``None``.
        self.program: Any = None
        #: With :attr:`pair`: the second chunk's step program, captured in the same graph on a side stream (the two chunks of a seed run concurrently).
        self.program_b: Any = None
        #: A capture of two chunks in one graph failed (memory): the chunks run one after the other from here.
        self.pair_off = False

    def __repr__(self) -> str:
        state = f"off ({self.off})" if self.off else f"{self.captured} captures"
        return f"<{type(self).__name__} {state}>"

    def _usable(self, varying: tuple[torch.Tensor, ...]) -> bool:
        return (
            not self.off
            and not self.module.training
            and not torch.is_grad_enabled()
            # a step whose noise level is a plain float has nothing to copy into a
            # static buffer: that call goes to upstream's own forward, eagerly
            and all(isinstance(held, torch.Tensor) for held in varying)
            and varying[0].is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
        )

    def __call__(self, varying: tuple, fixed: tuple, run) -> torch.Tensor:
        """``run()`` eagerly, or a replay of it once the step has settled."""
        if not self._usable(varying):
            return run()
        key = (
            *(((*t.shape,), t.dtype) for t in varying),
            *fixed[len(fixed) - 3 :],
            _SAME_NOISE_LEVEL and _one_noise_row(),
        )
        same = key == self.key and _same_call(self.held, fixed[: len(fixed) - 3])
        if not same and key == self.key and self._refill(fixed[: len(fixed) - 3], run):
            same = True
        if not same:
            self.graph, self.out, self.statics, self.tables, self.fixed = (
                None,
                None,
                (),
                None,
                None,
            )
            self.program = None
            self.key, self.held, self.hits = key, _held(fixed[: len(fixed) - 3]), 0
        if self.graph is None:
            self.hits += 1
            if self.hits <= STEP_CAPTURE_AFTER or not self._capture(
                varying, run, fixed[: len(fixed) - 3]
            ):
                return run()
        for static, live in zip(self.statics, varying, strict=True):
            static.copy_(live)
        self.graph.replay()  # pyright: ignore[reportOptionalMemberAccess]
        return self.out.clone()  # pyright: ignore[reportOptionalMemberAccess]

    def step_program(
        self,
        varying: tuple,
        fixed: tuple,
        run,
        factory,
        signature: tuple,
        pair: bool = False,
    ):
        """The step program whose graph holds the sampler's own arithmetic as well (:class:`_StepProgram`), or ``None``.

        Same settling as :meth:`__call__` (a new call of the same shape is refilled in place, a new shape captures); the
        graph reads and writes the program's static state, so one replay is a whole step and the sampler launches nothing
        else. ``None``: the graph is off or the call is not capturable and the caller steps as before.
        """
        if pair and self.pair_off:
            return None
        if not self._usable(varying):
            return None
        key = (
            *(((*t.shape,), t.dtype) for t in varying),
            *fixed[len(fixed) - 3 :],
            _SAME_NOISE_LEVEL and _one_noise_row(),
            signature,
            pair,
        )
        live = fixed[: len(fixed) - 3]
        same = key == self.key and _same_call(self.held, live)
        if not same and key == self.key and self._refill(live, run):
            same = True
        if not same:
            self.graph, self.out, self.statics, self.tables, self.fixed = (
                None,
                None,
                (),
                None,
                None,
            )
            self.program = self.program_b = None
            self.key, self.held, self.hits = key, _held(live), 0
        if self.graph is None and not self._capture(
            varying, run, live, factory, pair=pair
        ):
            return None
        return (self.program, self.program_b) if pair else self.program

    def _refill(self, live: tuple, run) -> bool:
        """A new call of the same shape: write its inputs into the ones the graph reads and remake what is derived from them.

        The graph reads a static copy of the trunk tensors and the input features. The hoists made from them (the
        conditioning's pair and single, the atom encoder's conditioning and pair, the engine's hoisted tables) are
        rebuilt in place by one eager pass over the copy (:data:`_REFILL`) and the engine's ``refresh``.
        Nothing is captured again: ~60 ms of host with the card idle per seed.
        """
        if self.graph is None or self.fixed is None or not config_reuse():
            return False
        if _PADDING["token"] is not None or _PADDING["atom"] is not None:
            return False
        if not _structure_ok(self.fixed, live):
            return False
        for static, source in zip(self.fixed, live, strict=True):
            _refill_from(static, source)
        _REFILL[0] = True
        try:
            run(self.statics, self.fixed)
        finally:
            _REFILL[0] = False
        if self.tables is not None and hasattr(self.tables, "refresh"):
            self.tables.refresh()
        self.held = _held(live)
        self.refills += 1
        return True

    def _capture(
        self, varying: tuple, run, live: tuple = (), factory=None, *, pair: bool = False
    ) -> bool:
        statics = tuple(t.clone() for t in varying)
        fixed4 = None
        if config_reuse():
            try:
                fixed4 = tuple(_static_copy(t) for t in live[:4])
            except NotImplementedError:
                fixed4 = None
        program = factory(statics) if factory is not None else None
        statics_b = tuple(t.clone() for t in varying) if pair else ()
        program_b = factory(statics_b) if pair and factory is not None else None
        if self.stream is None or self.stream.device != statics[0].device:
            self.stream = torch.cuda.Stream(device=statics[0].device)
        try:
            from foldjet.models.execution import (
                _static_inputs,
                capture_graph,
            )

            # the engine's hoists (weight packs, the pair's bias) are made by the eager
            # steps and read by the capture, so a replay re-runs none of them: the
            # weights and the trunk pair are fixed for the life of the graph (the key
            # of :meth:`__call__` re-captures on a new call), and a tensor of the step
            # itself (the conditioning) is never served from an eager entry (the engine
            # checks the storage of its input)
            with _static_inputs(_hoist_static()) as tables:
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    for _ in range(_STEP_WARMUPS):
                        run(statics, fixed4)
                    if pair:
                        run(statics_b, fixed4)
                torch.cuda.current_stream().wait_stream(self.stream)
                torch.cuda.synchronize()
                # thread_local for the same reason the BoltzGen connector needs it: a
                # global capture mode fails any other thread's CUDA call for the duration
                with capture_graph(stream=self.stream) as graph:
                    if pair and program_b is not None:
                        # the seed's second chunk: its own statics and program, a branch of the same graph on a side stream (the two chunks
                        # fill each other's gaps between dependent kernels)
                        side = torch.cuda.Stream(device=statics[0].device)
                        side.wait_stream(self.stream)
                        with torch.cuda.stream(side):
                            program_b.pre()
                            out_b = run(statics_b, fixed4)
                            program_b.post(out_b)
                    if program is not None:
                        program.pre()
                    out = run(statics, fixed4)
                    if program is not None:
                        program.post(out)
                    if pair and program_b is not None:
                        self.stream.wait_stream(side)
            self.tables = tables  # the graph reads what the handle holds
        except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            if pair:
                # two chunks in one graph did not fit (or capture): the caller runs the chunks one after the other, the graphs stay on
                self.graph = None
                self.pair_off = True
                return False
            # eager from here: a replay is an optimisation, never the arithmetic
            self.off = f"{type(exc).__name__}: {exc}"
            return False
        self.graph, self.statics, self.out, self.fixed = graph, statics, out, fixed4
        if program is not None:
            program.graph = graph
        if program_b is not None:
            program_b.graph = graph
        self.program_b = program_b
        self.program = program
        self.captured += 1
        return True


def _graphed_step(module: torch.nn.Module) -> Callable[..., torch.Tensor]:
    """Upstream's ``DiffusionModule.forward``, replayed once the loop has settled."""
    inner = module.forward
    cache = _GraphedStep(module)

    def runner(
        x_noisy,
        t_hat_noise_level,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk,
        inplace_safe,
        chunk_size,
        use_conditioning,
    ):
        def run(statics: tuple | None = None, fixed4: tuple | None = None):
            live = (x_noisy, t_hat_noise_level)
            noisy, level = statics if statics is not None else live
            features, single_in, single_trunk, pair_trunk = (
                fixed4
                if fixed4 is not None
                else (input_feature_dict, s_inputs, s_trunk, z_trunk)
            )
            return inner(
                x_noisy=noisy,
                t_hat_noise_level=level,
                input_feature_dict=features,
                s_inputs=single_in,
                s_trunk=single_trunk,
                z_trunk=pair_trunk,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                use_conditioning=use_conditioning,
            )

        return run

    def forward(
        x_noisy,
        t_hat_noise_level,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk,
        inplace_safe=False,
        chunk_size=None,
        use_conditioning=True,
    ):
        run = runner(
            x_noisy,
            t_hat_noise_level,
            input_feature_dict,
            s_inputs,
            s_trunk,
            z_trunk,
            inplace_safe,
            chunk_size,
            use_conditioning,
        )
        return cache(
            (x_noisy, t_hat_noise_level),
            (
                input_feature_dict,
                s_inputs,
                s_trunk,
                z_trunk,
                inplace_safe,
                chunk_size,
                use_conditioning,
            ),
            run,
        )

    def step_program(
        x_noisy,
        t_hat_noise_level,
        input_feature_dict,
        s_inputs,
        s_trunk,
        z_trunk,
        factory,
        signature,
        inplace_safe=False,
        chunk_size=None,
        pair=False,
        use_conditioning=True,
    ):
        """The sampler's step program of this module (:meth:`_GraphedStep.step_program`); ``x_noisy`` and ``t_hat_noise_level`` give the statics' shapes."""
        run = runner(
            x_noisy,
            t_hat_noise_level,
            input_feature_dict,
            s_inputs,
            s_trunk,
            z_trunk,
            inplace_safe,
            chunk_size,
            use_conditioning,
        )
        return cache.step_program(
            (x_noisy, t_hat_noise_level),
            (
                input_feature_dict,
                s_inputs,
                s_trunk,
                z_trunk,
                inplace_safe,
                chunk_size,
                use_conditioning,
            ),
            run,
            factory,
            signature,
            pair,
        )

    forward.engine_step_program = step_program
    forward.engine_runner = cache
    return forward


#: The transformers :func:`connect` moves, under the diffusion module. ``encoder_pair``
#: and ``conditioning`` have no stack of their own: the first is upstream's own encoder
#: over one sample of the trunk, the second upstream's own conditioning with the branch
#: the noise level cannot reach kept between the steps of a call.
_PARTS = (
    connector.Part(
        "token",
        ("diffusion_transformer",),
        engine_token_transformer,
        _engine_forward,
    ),
    connector.Part(
        "encoder_atom",
        ("atom_attention_encoder", "atom_transformer"),
        engine_atom_transformer,
        _engine_atom_forward,
    ),
    connector.Part(
        "decoder_atom",
        ("atom_attention_decoder", "atom_transformer"),
        engine_atom_transformer,
        _engine_atom_forward,
    ),
    connector.Part(
        "encoder_pair",
        ("atom_attention_encoder",),
        None,
        _one_sample_encoder,
        needs=("encoder_atom", "decoder_atom"),
    ),
    connector.Part(
        "conditioning",
        ("diffusion_conditioning",),
        None,
        _hoisted_conditioning,
    ),
    # last: the capture has to contain whatever the parts above installed
    connector.Part("graph", (), None, _graphed_step),
)

#: The names :func:`connect` takes.
PARTS = connector.names(_PARTS)


def connect(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
) -> contextlib.AbstractContextManager[dict[str, int]]:
    """Run ``model``'s diffusion transformers on the engine for the duration.

    ``model``: PXDesign's ``ProtenixDesign``. ``parts``: which of :data:`PARTS` to move
    (all of them by default). Yields ``{part: blocks moved}``, 0 for a part that moves
    no blocks (``encoder_pair``, ``conditioning``). The module objects stay upstream's
    (their parameters, their place in the model): only the ``forward`` the sampler
    calls is the engine's, so upstream's sampler and dumper are untouched.
    """
    return connector.connected(
        model,
        _PARTS,
        parts=parts,
        backend=backend,
        upstream="PXDesign",
        root=("diffusion_module",),
        # every release builds all three transformers: a model missing one is a
        # release this connector has not seen, not a part to skip
        optional=False,
    )


#: The standard deviation of a standard normal truncated to [-2, 2], which is what
#: ``trunc_normal_init_`` divides by (SciPy's ``truncnorm.std(a=-2, b=2)``). Written
#: out so that nothing here needs SciPy to say what SciPy's number is:
#: ``Var = 1 - 2 b phi(b) / (Phi(b) - Phi(-b))``.
_TRUNCATED_STD = math.sqrt(
    1.0
    - 2.0
    * 2.0
    * (math.exp(-2.0) / math.sqrt(2.0 * math.pi))
    / math.erf(2.0 / math.sqrt(2.0))
)

#: Where Protenix keeps ``trunc_normal_init_``: its own module, and the one that
#: imported the name (``Linear._init_params`` calls it through that second binding).
_INIT_HOMES = (
    "protenix.openfold_local.model.primitives",
    "protenix.model.modules.primitives",
)


def _torch_trunc_normal(weights: torch.Tensor, scale: float = 1.0, fan: str = "fan_in"):
    """Protenix's ``trunc_normal_init_``, drawn by torch rather than by SciPy.

    Same distribution, same bounds, same fan rule; a different generator (torch's,
    not NumPy's) and a different number of seconds.
    """
    fan_out, fan_in = weights.shape
    divisor = {"fan_in": fan_in, "fan_out": fan_out, "fan_avg": (fan_in + fan_out) / 2}[
        fan
    ]
    std = math.sqrt(scale / max(1, divisor)) / _TRUNCATED_STD
    with torch.no_grad():
        torch.nn.init.trunc_normal_(
            weights, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std
        )


@contextlib.contextmanager
def drawn_by_torch() -> Iterator[None]:
    """Protenix's truncated-normal draw, for as long as a model is being built.

    ``ProtenixDesign.__init__`` draws every one of its 137.8 M weights from
    ``trunc_normal_init_``, which is OpenFold's: it asks SciPy for
    ``truncnorm.rvs`` and copies the result in, one ``Linear`` at a time. On an H100
    box that is **21.4 s**, and it is the largest single thing in a PXDesign command
    once the transformers are on the engine -- 56 % of it -- for values that
    ``load_checkpoint`` overwrites a moment later.

    This is the same draw from ``torch.nn.init.trunc_normal_``: the same truncated
    normal, the same standard deviation and the same bounds, so a weight the
    checkpoint happens not to carry still gets the initialisation Protenix asked for
    -- nothing is left undrawn and nothing is left uninitialised. What changes is
    which generator is consumed (torch's rather than NumPy's) and how long it takes.

    It does not change what a run draws afterwards: upstream seeds **after** it has
    built the runner (``seed_everything`` is called per seed in
    ``pxdesign.runner.inference.main``, after ``InferenceRunner(configs)``), so the
    sampler starts from the same state either way and the designs of a seed are the
    same designs.
    """
    import importlib

    held = []
    try:
        for name in _INIT_HOMES:
            module = importlib.import_module(name)
            held.append((module, module.trunc_normal_init_))
            module.trunc_normal_init_ = _torch_trunc_normal
        yield
    finally:
        for module, original in held:
            module.trunc_normal_init_ = original


#: The ``torch.nn.init`` functions that draw (RFD4's list too: one owner, ``foldjet.models.design.shared.loading``).
DRAWS = loading.INIT_DRAWS


@contextlib.contextmanager
def undrawn_weights() -> Iterator[None]:
    """Do not draw the weights ``load_checkpoint`` replaces, when it is strict.

    ``InferenceRunner.init_model`` builds ``ProtenixDesign`` on the host, and every one
    of its 137.8 M weights is drawn there one ``Linear`` at a time -- 4.3 s of
    ``trunc_normal_init_`` (:func:`drawn_by_torch` made that from 21.4 s) and 1.1 s of
    ``reset_parameters`` in a command -- for values ``load_checkpoint`` overwrites a
    moment later. With ``load_strict`` (upstream's default) the load raises on any key
    of the model the checkpoint does not carry, so every parameter and persistent
    buffer ends as the checkpoint's value and no draw can reach a design; RFD4's
    ``from_pretrained`` is skipped the same way (:func:`foldjet.models.design.models.rfd4.undrawn_weights`).
    A non-strict run keeps its draws. Only ``init_model`` is patched, and the
    deterministic fills (``zeros_``, ``ones_``) still run.
    """
    import importlib

    from pxdesign.runner import inference

    original = inference.InferenceRunner.init_model

    def skipped(tensor: Any, *_args: object, **_options: object) -> Any:
        return tensor

    def init_model(self: Any) -> None:
        from foldjet.models.design.generation.driver import switched_off

        if not self.configs.load_strict or switched_off("undrawn"):
            original(self)
            return
        held = []
        try:
            for name in DRAWS:
                held.append((torch.nn.init, name, getattr(torch.nn.init, name)))
                setattr(torch.nn.init, name, skipped)
            for home in _INIT_HOMES:
                module = importlib.import_module(home)
                held.append((module, "trunc_normal_init_", module.trunc_normal_init_))
                module.trunc_normal_init_ = skipped
            original(self)
        finally:
            for owner, name, value in held:
                setattr(owner, name, value)

    inference.InferenceRunner.init_model = init_model
    try:
        yield
    finally:
        inference.InferenceRunner.init_model = original


#: Structures a run writes before the writer is worth forking for.
WRITERS_FROM = 8

#: The most writer processes one dump forks.
WRITERS = 8


@contextlib.contextmanager
def parallel_structure_dump(workers: int = WRITERS) -> Iterator[None]:
    """Write a target's designs with several processes, after the card is done.

    Upstream's ``DataDumper._save_structure`` writes the ``N_sample`` designs of a
    target one after another on the main thread -- a ``deepcopy`` of the atom array, a
    device-to-host copy of that sample's coordinates and an mmCIF write each -- and the
    card waits for all of it, because the designs only exist once the sampler has
    returned. At 300-1000 designs that is the largest block of the idle time that is
    not the sampler's own.

    The coordinates come to the host in one copy, and the files are written by forked
    children that touch nothing of CUDA: they only run the same ``save_atoms_to_cif``
    on the same atom array with the same coordinates, each a share of the indices, so
    the files are the files upstream writes. Fewer than :data:`WRITERS_FROM` designs
    are left to upstream's own loop, which a fork would not beat.
    """
    import multiprocessing
    import os

    from pxdesign.runner import dumper

    original = dumper.DataDumper._save_structure

    def save_structure(
        self: Any,
        pred_coordinates: Any,
        prediction_save_dir: str,
        sample_name: str,
        atom_array: Any,
        entity_poly_type: Any = None,
    ) -> None:
        count = pred_coordinates.shape[0]
        usable = min(workers, len(os.sched_getaffinity(0)))
        from foldjet.models.design.generation.driver import switched_off

        if count < WRITERS_FROM or usable < 2 or switched_off("writers"):
            return original(
                self,
                pred_coordinates,
                prediction_save_dir,
                sample_name,
                atom_array,
                entity_poly_type,
            )
        import numpy as np

        atom_array.set_annotation(
            "b_factor", np.round(np.zeros(len(atom_array)).astype(float), 2)
        )
        if "occupancy" not in atom_array._annot:
            atom_array.set_annotation(
                "occupancy", np.round(np.ones(len(atom_array)), 2)
            )
        coordinates = pred_coordinates.detach().cpu().numpy()

        def write(indices: range) -> None:
            import copy

            for index in indices:
                pred_atom_array = copy.deepcopy(atom_array)
                pred_atom_array.coord = coordinates[index]
                dumper.save_atoms_to_cif(
                    os.path.join(
                        prediction_save_dir, f"{sample_name}_sample_{index}.cif"
                    ),
                    pred_atom_array,
                    entity_poly_type,
                    sample_name,
                )

        context = multiprocessing.get_context("fork")
        children = [
            context.Process(target=write, args=(range(share, count, usable),))
            for share in range(usable)
        ]
        for child in children:
            child.start()
        for child in children:
            child.join()
        failed = [child.exitcode for child in children if child.exitcode]
        if failed:
            msg = f"a structure writer exited with {failed}"
            raise RuntimeError(msg)
        return None

    dumper.DataDumper._save_structure = save_structure
    try:
        yield
    finally:
        dumper.DataDumper._save_structure = original


def _ccd_cache(source: str, what: str, suffix: str) -> Path:
    """Where a table derived from the release file ``source`` is kept (name, size, mtime)."""
    import os

    from foldjet.runtime import paths

    info = os.stat(source)
    name = f"{what}.{Path(source).name}.{info.st_size}.{info.st_mtime_ns}.{suffix}"
    return paths.home() / "ccd" / name


def _keep(path: Path, write: Callable[[Path], None]) -> None:
    """Write ``path`` through a temporary name; a home that cannot be written is ignored."""
    import os

    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write(part)
        part.replace(path)
    except OSError:
        part.unlink(missing_ok=True)


class _Item:
    """What ``biotite``'s ``CIFColumn.as_item()`` returns for a one-row item."""

    def __init__(self, value: str) -> None:
        self._value = value

    def as_item(self) -> str:
        return self._value


class _NativeBlock:
    """One CCD block. ``chem_comp`` items come from the native reader (no biotite); any other
    category is answered by biotite's own parse of the block, made, and imported, on first use.
    """

    def __init__(self, components: _Components, code: str) -> None:
        self._components = components
        self._code = code

    def __getitem__(self, category: str):
        if category == "chem_comp":
            return _NativeChemComp(self._components, self._code)
        return self._components._biotite_block(self._code)[category]

    def __contains__(self, category: object) -> bool:
        return category in self._components._biotite_block(self._code)


class _NativeChemComp:
    def __init__(self, components: _Components, code: str) -> None:
        self._components = components
        self._code = code

    def __getitem__(self, item: str) -> _Item:
        return _Item(self._components._index.chem_comp(self._code, item))


class _Components:
    """The CCD components file as upstream's ``biotite_load_ccd_cif()`` returns it, block by block.

    Upstream parses all 428 MB in Python (``CIFFile.read``: 2.5 s, 8 M calls of
    ``cif._is_empty``) and then looks a few blocks up. This scans where each ``data_<code>``
    block starts once (natively, 0.12 s, kept on disk and read back in 10 ms) and answers the
    ``chem_comp`` items upstream asks for (``type``, ``one_letter_code``) from the native
    reader: no biotite. Other categories fall back to biotite's parse of that one block.
    ``in``, ``keys`` and ``items`` answer as the full file does.
    """

    def __init__(self, path: str) -> None:
        from foldjet.data.structure.ccd import CcdIndex

        self._path = path
        self._index = CcdIndex(path)
        self._blocks: dict[str, Any] = {}

    def __contains__(self, code: object) -> bool:
        return code in self._index

    def __iter__(self):
        return iter(self._index.keys())

    def __len__(self) -> int:
        return len(self._index)

    def keys(self):
        return self._index.keys()

    def _biotite_block(self, code: str):
        if code not in self._blocks:
            from foldjet.data.structure.cif import CIFBlock

            self._blocks[code] = CIFBlock(None, _native=self._index.block(code))
        return self._blocks[code]

    def __getitem__(self, code: str):
        if code not in self._index:
            raise KeyError(code)
        return _NativeBlock(self, code)

    def items(self):
        return ((code, self[code]) for code in self._index)

    def values(self):
        return (self[code] for code in self._index)


class _MolStore:
    """Upstream's ``{code: rdkit Mol}`` pickle (126 MB, 1.7 s to load), one row a code.

    The first ``get_component_rdkit_mol`` of a process unpickles all 43 677 molecules to
    hand back a few. This keeps each molecule's own pickle in an SQLite file beside the
    other tables (built once from the release's pickle, same key) and reads the rows asked for.
    """

    def __init__(self, pickle_path: str) -> None:
        import os
        import pickle
        import sqlite3

        self._path = _ccd_cache(pickle_path, "rdkit_mols", "sqlite")
        self._pid, self._db, self._mols, self._seen = os.getpid(), None, None, {}
        if not self._path.exists():
            with open(pickle_path, "rb") as handle:
                mols = pickle.load(handle)  # noqa: S301

            def write(part: Path) -> None:
                part.unlink(missing_ok=True)
                db = sqlite3.connect(part)
                db.execute("CREATE TABLE mol (code TEXT PRIMARY KEY, blob BLOB)")
                rows = (
                    (c, pickle.dumps(m, protocol=pickle.HIGHEST_PROTOCOL))
                    for c, m in mols.items()
                )
                db.executemany("INSERT INTO mol VALUES (?, ?)", rows)
                db.commit()
                db.close()

            _keep(self._path, write)
            if not self._path.exists():
                self._mols = mols  # nowhere to keep it: behave as upstream does

    def get(self, code: str):
        import os
        import pickle
        import sqlite3

        if self._mols is not None:
            return self._mols.get(code)
        if (
            self._pid != os.getpid()
        ):  # a forked loader starts its own connection and memo
            self._pid, self._db, self._seen = os.getpid(), None, {}
        if code not in self._seen:  # upstream hands back the same molecule every time
            if self._db is None:
                self._db = sqlite3.connect(f"file:{self._path}?mode=ro", uri=True)
            row = self._db.execute(
                "SELECT blob FROM mol WHERE code = ?", (code,)
            ).fetchone()
            self._seen[code] = None if row is None else pickle.loads(row[0])  # noqa: S301
        return self._seen[code]


@contextlib.contextmanager
def ccd_by_the_block() -> Iterator[None]:
    """Read the CCD for the codes a run asks about, not all 43 677 of them.

    A PXDesign command's input conversion asks Protenix's ``ccd`` module about a handful of
    residue names: ``mol_type`` and ``one_letter_code`` (``get_structure_dict``), the atoms of
    each (``get_component_atom_array``) and its reference molecule (``get_ccd_ref_info``).
    Upstream answers by parsing the **428 MB components file in Python** (2.5 s; the 8 M calls
    of ``cif._is_empty`` in a profile -- which is *not* the input structure, 4 ms) and by
    unpickling the **126 MB all-molecules pickle** (1.7 s).

    For the duration ``biotite_load_ccd_cif`` returns :class:`_Components` (each asked-for
    block parsed alone, by the same ``CIFFile``) and ``get_component_rdkit_mol`` reads
    :class:`_MolStore`. Every function of upstream's stays upstream's and unchanged, and
    ``test_ccd_by_the_block`` / the check in docs/guides/DESIGN.md compare what they return.
    """
    from protenix.data import ccd

    components: list[_Components] = []
    store: list[_MolStore] = []

    def biotite_load_ccd_cif() -> _Components:
        if not components:
            components.append(_Components(ccd.COMPONENTS_FILE))
        return components[0]

    def get_component_rdkit_mol(ccd_code: str):
        if not store:
            store.append(_MolStore(str(ccd.RKDIT_MOL_PKL)))
        return store[0].get(ccd_code)

    # PXDesign carries its own copy of the module (``pxdesign.data.ccd``: its own ``get_mol_type``
    # over the names it imported from Protenix's), which the dataloader's featuriser calls: a name
    # imported by value has to be replaced where it is used, so both modules are, when they read
    # the same file.
    modules = [ccd]
    try:
        from pxdesign.data import ccd as pxd_ccd
    except ImportError:
        pass
    else:
        if str(pxd_ccd.COMPONENTS_FILE) == str(ccd.COMPONENTS_FILE):
            modules.append(pxd_ccd)
    names = ("biotite_load_ccd_cif", "get_component_rdkit_mol")
    held = [
        (m, name, getattr(m, name))
        for m in modules
        for name in names
        if hasattr(m, name)
    ]
    for module, name, _ in held:
        setattr(
            module,
            name,
            {
                "biotite_load_ccd_cif": biotite_load_ccd_cif,
                "get_component_rdkit_mol": get_component_rdkit_mol,
            }[name],
        )
    try:
        yield
    finally:
        for module, name, function in held:
            setattr(module, name, function)


#: Items of the inference dataset from which a loader worker pays for itself. Upstream
#: asks for :data:`UPSTREAM_WORKERS` whatever the run is, and a design run's dataset is
#: its *targets*, not its designs: the quick-start run is one item, which 16 forked
#: workers read in turn after a start-up and a shutdown that the main process waits for.
WORKERS_FROM = 4

#: How many workers a run above :data:`WORKERS_FROM` items gets.
WORKERS = 2

#: What upstream's own configuration asks for (``configs_infer.num_workers``).
UPSTREAM_WORKERS = 16


def workers_for(items: int) -> int:
    """How many inference-dataloader workers ``items`` items are worth."""
    return WORKERS if items >= WORKERS_FROM else 0


@contextlib.contextmanager
def chosen_workers(workers: int | str = "auto") -> Iterator[None]:
    """Pick the inference loader's worker count from the size of the run.

    ``pxdesign.configs.configs_infer`` asks for 16 workers, and the inference dataset
    holds one item per *target*: a run of one target and 64 designs forks 16 worker
    processes out of a CUDA-initialised interpreter to read a single JSON entry, and
    the main process then waits on their pipes to shut them down.

    So for the duration this reads the dataset's length and sets the count from
    :func:`workers_for`, which is **upstream's own flag being overridden**: pass
    ``workers="upstream"`` to leave ``--num_workers`` alone, or an integer to fix it.
    The dataset, the sampler, the batching and the featurisation are upstream's; only
    how many processes read them changes, and the designs do not.

    A worker here brings no pin-memory thread, which is why nothing else is needed:
    ``pxdesign.data.infer_data_pipeline.get_inference_dataloader`` builds its
    ``DataLoader`` with no ``pin_memory`` argument at all. Where a loader does pin --
    BoltzGen's, and RFD4's four workers -- the pinning has to come off before a capture
    can be safe (:func:`foldjet.models.design.models.rfd4.unpinned_batches`, docs/guides/DESIGN.md).
    """
    from pxdesign.runner import inference as upstream

    if workers == "upstream":
        yield
        return
    inner = upstream.get_inference_dataloader

    def get_inference_dataloader(*args: Any, **options: Any):
        loader = inner(*args, **options)
        if workers != "auto":
            loader.num_workers = int(workers)
        else:
            # a release whose loader holds no dataset of its own is left alone
            items = getattr(loader, "dataset", None)
            if items is not None:
                loader.num_workers = workers_for(len(items))
        return loader

    upstream.get_inference_dataloader = get_inference_dataloader
    try:
        yield
    finally:
        upstream.get_inference_dataloader = inner


#: Upstream's ``ProtenixDesign.get_condition_embedding`` while :func:`streamed_dump` has it replaced.
_CONDITION: Any = None

#: The state of the dump being streamed: set by :func:`streamed_dump` for the batch in hand.
_STREAM: dict[str, Any] = {}

#: The next seed's batch iterator (``iterator``) and the persistent loader (``loader``: original, replacement) behind it.
_PREFETCH: dict[str, Any] = {}


def _on_device(obj: Any, pinned: list) -> None:
    """Upstream's ``to_device`` for a batch, but from pinned memory without a wait: the copies queue on the stream."""
    device = torch.device("cuda", torch.cuda.current_device())
    for key, value in obj.items():
        if isinstance(value, dict):
            _on_device(value, pinned)
        elif isinstance(value, torch.Tensor) and value.device.type == "cpu":
            held = value.pin_memory()
            pinned.append(held)
            obj[key] = held.to(device, non_blocking=True)


def _precompute_trunk(batch: Any) -> None:
    """Queue the next seed's condition embedding (upstream's ``get_condition_embedding``) now: its host side has a read of the card in it,
    which at the start of the next seed would wait for every queued kernel of this one.
    """
    model = _PREFETCH.get("model")
    data = batch[0][0]
    if (
        model is None
        or not isinstance(data, dict)
        or batch[0][2]
        or not isinstance(data.get("input_feature_dict"), dict)
    ):
        return
    owner, chunk_size, amp = model
    features = data["input_feature_dict"]
    with (
        torch.autocast("cuda", dtype=amp)
        if amp is not None
        else contextlib.nullcontext()
    ):
        result = _CONDITION(owner, features, chunk_size)
    _PREFETCH["trunk"] = (features, result)


def upload_next_batch() -> None:
    """Take the next seed's batch from the loader (its worker has featurized it while the card sampled) and queue its upload.

    Upstream moves a batch with a blocking copy at the start of the seed, which waits for every kernel queued before it: the
    host would then sit out the card's last steps instead of preparing the next seed under them.
    """
    from foldjet.models.design.generation.driver import switched_off

    if switched_off("upload"):
        return
    iterator = _PREFETCH.get("iterator")
    if iterator is None or "first" in _PREFETCH:
        return
    try:
        batch = next(iterator)
    except StopIteration:
        return
    pinned: list = []
    data = batch[0][0]
    if (
        isinstance(data, dict)
        and not batch[0][2]
        and isinstance(data.get("input_feature_dict"), dict)
    ):
        _on_device(data["input_feature_dict"], pinned)
    _precompute_trunk(batch)
    done = torch.cuda.Event()
    done.record()
    _PREFETCH["first"] = batch
    _PREFETCH["pinned"] = (pinned, done)  # alive until the next seed starts


class _SeededItems(torch.utils.data.Dataset):
    """A dataset whose items are drawn as if upstream had just called ``seed_everything(seed)``.

    Upstream seeds ``random``, NumPy and torch **before** it featurizes a seed's batch; a
    loader worker that featurizes the next seed while the card samples this one has to start
    from that same state, or the features (and the designs) would differ.
    """

    def __init__(self, dataset: Any) -> None:
        import multiprocessing

        self.dataset = dataset
        self.seed = multiprocessing.get_context("fork").Value("q", 0)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        from foldjet.runtime.utils.seed import cpu_seed_context

        with cpu_seed_context(self.seed.value):
            return self.dataset[index]


def _writer_loop(jobs: Any, results: Any) -> None:
    """One persistent writer: a ``target`` message sets the atom array and the directory, a ``design`` message writes one file."""
    with contextlib.suppress(OSError):
        os.nice(
            10
        )  # the files wait for the card's main thread, never the other way round: eight writers and the loader share the job's CPUs with the thread that launches the replays
    import copy

    from pxdesign.runner import dumper

    targets: dict[int, tuple] = {}
    while (job := jobs.get()) is not None:
        try:
            if job[0] == "target":
                # a target is named: the files of the last chunk of one seed are handed over after the next seed's target arrives
                targets[job[1]] = job[2:]
                for old in sorted(targets)[:-4]:
                    del targets[old]
                continue
            atom_array, entity_poly_type, sample_name, directory = targets[job[1]]
            pred = copy.deepcopy(atom_array)
            pred.coord = job[3]
            dumper.save_atoms_to_cif(
                os.path.join(directory, f"{sample_name}_sample_{job[2]}.cif"),
                pred,
                entity_poly_type,
                sample_name,
            )
            results.put(None)
        except Exception as error:  # noqa: BLE001
            results.put(f"{type(error).__name__}: {error}")


class _WriterPool:
    """Writer processes forked once per command (in the first, cold seed), then reused by every target and seed.

    A fork of the full process takes ~0.1 s of the host with the card idle; doing it per seed was
    that much idle card per seed (steady util). The processes touch nothing of CUDA; a target's
    atom array, directory and each design's coordinates reach them by queue.
    """

    def __init__(self, workers: int) -> None:
        import multiprocessing

        context = multiprocessing.get_context("fork")
        self.workers = workers
        self.jobs = [context.Queue() for _ in range(workers)]
        self.results = context.Queue()
        self.children = [
            context.Process(
                target=_writer_loop, args=(queue, self.results), daemon=True
            )
            for queue in self.jobs
        ]
        for child in self.children:
            child.start()
        self.turn = 0


_POOL: dict[int, _WriterPool] = {}

#: The number of the last target handed to the writers (a target is named, so a seed whose last chunk is still queued is not mixed up with the next).
_TARGETS = [0]

#: The writers of finished seeds whose files are still being written: a seed hands its last chunk to the writers and returns, the next one settles them.
_DEFERRED: list[Any] = []


def settle_writers(*, wait: bool = True) -> None:
    """The files of the deferred seeds are written: write their success markers (a marker never exists before its files).

    ``wait=False`` settles only the seeds whose files are already done (a sampler loop must not stall on the writers).
    """
    while _DEFERRED:
        held = _DEFERRED[0]
        if not wait and not held.poll():
            return
        _DEFERRED.pop(0)
        held.finish()
        for write, owner, directory in held.marks:
            write(owner, directory)


def _writer_pool(workers: int) -> _WriterPool:
    pool = _POOL.get(workers)
    if pool is None or not all(child.is_alive() for child in pool.children):
        pool = _POOL[workers] = _WriterPool(workers)
    return pool


class _Writers:
    """The writers for one target, fed one chunk of designs at a time while the card samples.

    The processes (:class:`_WriterPool`) are forked once, before the first chunk of the
    command is launched (the card is idle then); a target costs a message. A worker
    runs upstream's own ``save_atoms_to_cif`` on a deep copy of the atom array with that
    design's coordinates -- the file :meth:`DataDumper._save_structure` would write.
    """

    def __init__(
        self,
        count: int,
        atom_array: Any,
        entity_poly_type: Any,
        sample_name: str,
        directory: str,
        workers: int,
    ) -> None:
        import numpy as np

        atom_array.set_annotation(
            "b_factor", np.round(np.zeros(len(atom_array)).astype(float), 2)
        )
        if "occupancy" not in atom_array._annot:
            atom_array.set_annotation(
                "occupancy", np.round(np.ones(len(atom_array)), 2)
            )
        self.count = count
        self.directory = directory
        _TARGETS[0] += 1
        self.tid = _TARGETS[0]
        #: (function, owner, dump_dir): the success markers held back until the files are written (a deferred seed).
        self.marks: list[tuple[Any, Any, str]] = []
        self.pool = _writer_pool(workers)
        for queue in self.pool.jobs:
            queue.put(
                (
                    "target",
                    self.tid,
                    atom_array,
                    entity_poly_type,
                    sample_name,
                    directory,
                )
            )
        self.sent = 0
        self.pending: list[tuple[int, Any, Any]] = []
        self.received = 0
        self.failures: list[str] = []

    def stage(self, offset: int, piece: torch.Tensor) -> None:
        """Start the copy of one finished chunk to the host; the card goes on."""
        host = torch.empty(piece.shape, dtype=torch.float32, pin_memory=True)
        host.copy_(piece.detach(), non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        self.pending.append((offset, host, done))

    def flush(self, *, wait: bool = False) -> None:
        """Hand every staged chunk whose copy is complete to the writers."""
        keep = []
        pool = self.pool
        for offset, host, done in self.pending:
            if not (wait or done.query()):
                keep.append((offset, host, done))
                continue
            done.synchronize()
            coordinates = host.numpy()
            for row in range(coordinates.shape[0]):
                pool.jobs[pool.turn % pool.workers].put(
                    ("design", self.tid, offset + row, coordinates[row])
                )
                pool.turn += 1
                self.sent += 1
        self.pending = keep

    def poll(self) -> bool:
        """Hand over what is ready and take the answers that are in, without waiting; whether every file is written."""
        import queue

        self.flush()
        while self.received < self.sent:
            try:
                answer = self.pool.results.get_nowait()
            except queue.Empty:
                break
            self.received += 1
            if answer:
                self.failures.append(answer)
        return not self.pending and self.received == self.sent

    def finish(self) -> None:
        """Wait for every file; raise if a writer failed."""
        self.flush(wait=True)
        while self.received < self.sent:
            answer = self.pool.results.get()
            self.received += 1
            if answer:
                self.failures.append(answer)
        if self.failures:
            msg = f"a structure writer failed: {self.failures[0]}"
            raise RuntimeError(msg)


@contextlib.contextmanager
def streamed_dump(workers: int = WRITERS) -> Iterator[None]:
    """Write chunk k's structures while the card samples chunk k+1.

    ``_inference`` hands each batch to ``predict`` and the sampler returns every design
    of a target at once, so upstream's dump starts only after the last chunk and the card
    idles through all of it. This remembers the batch's atom array on its way out of the
    loader, lets the sampler start :class:`_Writers` and hand them each chunk as it
    finishes, and makes ``_save_structure`` wait for the files instead of writing them.
    The files are those of :func:`parallel_structure_dump`, written by the same call;
    only the time moves. ``runtime.off=stream`` leaves it to that one.
    """
    from foldjet.models.design.generation.driver import switched_off

    if switched_off("stream"):
        yield
        return
    from pxdesign.runner import dumper, inference

    run = inference.InferenceRunner._inference
    save = dumper.DataDumper._save_structure

    class Stash:
        def __init__(
            self, loader: Any, *, ahead: Any = None, now: int = 0, after: int = 0
        ) -> None:
            self.loader = loader
            #: The seeded dataset of the persistent loader, or ``None`` (no prefetch of the next seed).
            self.ahead = ahead
            self.now = now
            self.after = after

        def __iter__(self):
            batches = _PREFETCH.pop("iterator", None)
            first = _PREFETCH.pop("first", None)
            if first is not None and batches is not None:
                import itertools

                batches = itertools.chain([first], batches)
            if batches is None:
                if self.ahead is not None:
                    self.ahead.seed.value = self.now
                batches = iter(self.loader)
            for batch in batches:
                seed, held, defer = (
                    _STREAM.get("seed"),
                    _STREAM.get("dumper"),
                    _STREAM.get("defer", False),
                )
                _STREAM.clear()
                _STREAM.update(seed=seed, dumper=held, workers=workers, defer=defer)
                data, atom_array, message = batch[0]
                if not message:
                    _STREAM.update(
                        atom_array=atom_array,
                        entity_poly_type=data["entity_poly_type"],
                        sample=data["sample_name"],
                    )
                if self.ahead is not None:
                    # the next seed's batch is featurized by the loader's own worker while the card samples this
                    # one (``iter`` resets the persistent iterator, so this one ends here)
                    self.ahead.seed.value = self.after
                    _PREFETCH["iterator"] = iter(self.loader)
                    yield batch
                    return
                yield batch

    def inference_with_stash(self: Any, seed: int) -> Any:
        loader = self.design_test_dl
        seeds = list(getattr(self.configs, "seeds", None) or [])
        # the last seed of a command settles its files before it returns; the others let the next seed do it
        _STREAM.update(
            seed=seed,
            dumper=self.dumper,
            workers=workers,
            defer=bool(seeds) and seed != seeds[-1] and not switched_off("defer"),
        )
        ahead = (
            bool(seeds)
            and seed != seeds[-1]
            and len(loader) == 1
            and len(set(seeds)) == len(seeds)
            and not switched_off("prefetch")
        )
        if ahead:
            persistent = _PREFETCH.get("loader")
            if persistent is None or persistent[0] is not loader:
                # the same workers serve every seed: no fork of them in the gap between two seeds
                persistent = _PREFETCH["loader"] = (
                    loader,
                    torch.utils.data.DataLoader(
                        dataset=_SeededItems(loader.dataset),
                        batch_size=loader.batch_size,
                        sampler=loader.sampler,
                        collate_fn=loader.collate_fn,
                        num_workers=1,
                        persistent_workers=True,
                    ),
                )
            self.design_test_dl = Stash(
                persistent[1],
                ahead=persistent[1].dataset,
                now=seed,
                after=seeds[seeds.index(seed) + 1],
            )
        else:
            self.design_test_dl = Stash(loader)
        try:
            return run(self, seed)
        finally:
            self.design_test_dl = loader
            _STREAM.clear()
            if not ahead:
                _PREFETCH.clear()

    def save_structure(
        self: Any,
        pred_coordinates: Any,
        prediction_save_dir: str,
        sample_name: str,
        atom_array: Any,
        entity_poly_type: Any = None,
    ) -> None:
        writers = _STREAM.pop("writers", None)
        defer = _STREAM.get("defer", False)
        if writers is None:
            settle_writers()
            return save(
                self,
                pred_coordinates,
                prediction_save_dir,
                sample_name,
                atom_array,
                entity_poly_type,
            )
        if defer:
            # the last chunk's files are still being written: the next seed settles them (and the success marker)
            _DEFERRED.append(writers)
            return None
        settle_writers()
        writers.finish()
        return None

    mark = dumper.DataDumper._mark_task_complete

    def mark_task_complete(self: Any, dump_dir: str) -> None:
        if (
            _DEFERRED
            and _STREAM.get("defer", False)
            and os.path.normpath(os.path.join(dump_dir, "predictions"))
            == os.path.normpath(_DEFERRED[-1].directory)
        ):
            _DEFERRED[-1].marks.append((mark, self, dump_dir))
            return
        mark(self, dump_dir)

    from pxdesign.model import pxdesign as released

    condition = released.ProtenixDesign.get_condition_embedding
    global _CONDITION  # noqa: PLW0603
    _CONDITION = condition

    def get_condition_embedding(
        self: Any, input_feature_dict: Any, chunk_size: Any = None
    ) -> Any:
        held = _PREFETCH.get("trunk")
        if held is not None and held[0] is input_feature_dict:
            del _PREFETCH["trunk"]
            return held[1]
        amp = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else None
        )
        _PREFETCH["model"] = (self, chunk_size, amp)
        return condition(
            self, input_feature_dict=input_feature_dict, chunk_size=chunk_size
        )

    from protenix.model import generator as _generator

    schedule = _generator.InferenceNoiseScheduler.__call__
    schedules: dict[tuple, torch.Tensor] = {}

    def cached_schedule(
        self: Any,
        N_step: int = 200,  # noqa: N803 - upstream's own keyword
        device: Any = None,
        dtype: Any = torch.float32,
    ) -> torch.Tensor:
        # upstream ends the schedule with ``t[..., -1] = 0``, a host-scalar copy into a card tensor: it waits for every queued kernel.
        # The schedule is a function of its arguments only, and nothing writes into it
        key = (self.sigma_data, self.s_max, self.s_min, self.rho, N_step, device, dtype)
        if key not in schedules:
            schedules[key] = schedule(self, N_step=N_step, device=device, dtype=dtype)
        return schedules[key]

    to_device = inference.to_device

    def to_device_features_only(obj: Any, device: Any) -> Any:
        # a batch's own scalars (N_asym ...) stay on the host: upstream reads them (``.item()``) to log the sample, which on the card would wait for
        # every queued kernel, and only the features reach the model
        if isinstance(obj, dict) and isinstance(obj.get("input_feature_dict"), dict):
            to_device(obj["input_feature_dict"], device)
            return obj
        return to_device(obj, device)

    empty_cache = torch.cuda.empty_cache

    def empty_cache_unless_in_flight() -> None:
        # freeing cached blocks waits for the whole device: not while the last seed's steps are still queued
        if not _DEFERRED:
            empty_cache()

    inference.InferenceRunner._inference = inference_with_stash
    if not switched_off("todevice"):
        inference.to_device = to_device_features_only
    if not switched_off("sched"):
        _generator.InferenceNoiseScheduler.__call__ = cached_schedule
    if not switched_off("emptycache"):
        torch.cuda.empty_cache = empty_cache_unless_in_flight
    released.ProtenixDesign.get_condition_embedding = get_condition_embedding
    dumper.DataDumper._save_structure = save_structure
    dumper.DataDumper._mark_task_complete = mark_task_complete
    try:
        yield
    finally:
        inference.InferenceRunner._inference = run
        dumper.DataDumper._save_structure = save
        dumper.DataDumper._mark_task_complete = mark
        settle_writers()
        torch.cuda.empty_cache = empty_cache
        inference.to_device = to_device
        released.ProtenixDesign.get_condition_embedding = condition
        _generator.InferenceNoiseScheduler.__call__ = schedule


def _start_writers(count: int) -> _Writers | None:
    """The writers for the batch in hand, or ``None`` when there is nothing to stream."""
    if "atom_array" not in _STREAM or "writers" in _STREAM or count < WRITERS_FROM:
        return None
    usable = min(_STREAM["workers"], len(os.sched_getaffinity(0)) - 1)
    if usable < 2:
        return None
    directory = os.path.join(
        _STREAM["dumper"]._get_dump_dir("", _STREAM["sample"], _STREAM["seed"]),
        "predictions",
    )
    os.makedirs(directory, exist_ok=True)
    writers = _Writers(
        count,
        _STREAM["atom_array"],
        _STREAM["entity_poly_type"],
        _STREAM["sample"],
        directory,
        usable,
    )
    _STREAM["writers"] = writers
    return writers


# A writer thread was built for the audit's `cif.py:write` frames and dropped again:
# on the `infer` path these commands run, `DataDumper.dump` is never called and the
# designs come out as one `.pkl.gz`, so a thread had nothing to overlap -- 36.57 /
# 36.77 s against 36.66 / 36.80 s at 48 designs and five seeds, and no `7. dumper.dump`
# section in either breakdown (docs/guides/DESIGN.md).


#: The step of the last chunk at which the next seed's batch is taken from the loader and queued for upload.
UPLOAD_STEP = 8

#: Steps whose draws a sample's stream hands out in one launch (a different number would be a
#: different stream design: a draw of ``[K, ...]`` is not ``K`` draws of ``[...]`` on the card).
NOISE_BLOCK = 16

#: Rows of every denoiser call (PXDesign's default chunk): a constant, so a sample's bits do not
#: depend on N or on ``--sample_diffusion_chunk_size``.
PAD_WIDTH = 10

#: ``id`` of a schedule tensor -> (the tensor, its host copy): :func:`unblocked_sampler` reads a schedule from the card once.
_HOST_SCHEDULE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

#: Schedules whose host copy / step table are kept (a command has one).
_KEPT_SCHEDULES = 8

#: The per-step constants of a schedule (:func:`unblocked_sampler`): (the schedule, gamma + 1, noise_scale_lambda * delta_noise_level, eta) on the card.
_STEP_TABLES: dict[tuple, tuple] = {}

#: The seed of the run being sampled, as upstream's ``seed_everything`` last received it
#: (set by :func:`unblocked_sampler` for the length of the block).
_RUN: dict[str, int] = {}


def _rows(
    streams: list[torch.Generator], width: int, device: torch.device
) -> torch.Tensor:
    """``[len(streams), width]`` standard normals, row ``r`` from ``streams[r]``, on the card."""
    out = torch.empty(len(streams), width, device=device)
    for row, stream in enumerate(streams):
        out[row].normal_(generator=stream)
    return out


def rotation_from_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
    """``[..., 3, 3]`` rotations from ``[..., 4]`` Gaussian draws (normalised, uniform on SO(3))."""
    w, x, y, z = (quaternion / quaternion.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


def _augmented(
    x: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor
) -> torch.Tensor:
    """Algorithm 19 (centre, rotate, translate) of every row of ``x``, from its own draws.

    ``x`` is ``[..., A, 3]`` with one row per ``rotation`` ``[R, 3, 3]`` and ``translation`` ``[R, 3]``.
    """
    flat = x.reshape(rotation.shape[0], *x.shape[-2:]).float()
    flat = flat - flat.mean(dim=-2, keepdim=True)
    moved = torch.bmm(flat, rotation.transpose(-1, -2)) + translation[:, None, :]
    return moved.reshape(x.shape)


class _StepProgram:
    """The sampler's arithmetic of one diffusion step, held in the step graph together with the module call.

    The loop of :func:`unblocked_sampler` used to launch ~15 small kernels around every replay (the centring and rotation, the noise,
    the Euler update, the copies in and out of the graph's statics): ~100 us of a ~4.8 ms step, in which the card ran no replay and
    nvidia-smi read 98 %. Here they are captured with the module call, so a step is one graph launch and the card goes from one
    replay to the next.

    The state lives in static buffers (the coordinates, a step counter, the block of draws and rotations, the per-step constants of the
    noise schedule); the step reads its own row with a device index (``index_select``, no host read) and advances the counter. The
    arithmetic is the eager loop's expression by expression: the constants are the values the host loop computed (``gamma``,
    ``noise_scale_lambda * delta_noise_level``, ``eta``, as float32), gathered instead of passed as scalars, so the results are bit
    for bit the eager steps'.
    """

    def __init__(
        self,
        statics: tuple,
        *,
        rows: int,
        width: int,
        n_atom: int,
        batch_shape: tuple,
        total: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.statics = statics
        self.batch_shape, self.width, self.total, self.dtype = (
            tuple(batch_shape),
            width,
            total,
            dtype,
        )
        self.x_l = torch.zeros(
            *batch_shape, width, n_atom, 3, device=device, dtype=dtype
        )
        self.idx = torch.zeros(1, dtype=torch.int64, device=device)
        self.draws = torch.zeros(rows, NOISE_BLOCK, 7 + 3 * n_atom, device=device)
        self.rotation = torch.zeros(rows, NOISE_BLOCK, 3, 3, device=device)
        #: ``[steps, 3]``: a step's ``t_hat``, ``noise_scale_lambda * delta_noise_level`` and ``eta * (c_tau - t_hat)`` (:func:`step_table`).
        self.table = torch.zeros(total - 1, 3, device=device)
        self.graph: torch.cuda.CUDAGraph | None = None
        self._row: torch.Tensor | None = None

    def load(self, x_l: torch.Tensor, table: torch.Tensor) -> None:
        """A chunk starts: its first coordinates and the (shared) per-step constants; the step counter to 0."""
        self.x_l.copy_(x_l)
        self.table.copy_(table)
        self.idx.zero_()

    def seed_statics(self) -> None:
        """Step 0's inputs into the graph's statics (the warm-up pass of the capture runs the module on them)."""
        self.statics[0].copy_(self.x_l)
        level = self.table[0, 0].reshape((1,) * (len(self.batch_shape) + 1))
        self.statics[1].copy_(
            level.expand(*self.batch_shape, self.width).to(self.dtype)
        )

    def refill_block(self, streams: list[torch.Generator], step_t: int) -> None:
        """The draws of steps ``step_t ...`` (one launch per sample, as the eager loop), into the static block."""
        count = min(NOISE_BLOCK, self.total - 1 - step_t)
        for row, stream in enumerate(streams):
            self.draws[row, :count].normal_(generator=stream)
        self.rotation[:, :count].copy_(
            rotation_from_quaternion(self.draws[:, :count, :4])
        )

    def pre(self) -> None:
        """Augment, add the step's noise, write the module's inputs (into the graph's statics)."""
        slot = self.idx % NOISE_BLOCK
        rotation = self.rotation.index_select(1, slot).squeeze(1)
        draws = self.draws.index_select(1, slot).squeeze(1)
        self._row = self.table.index_select(0, self.idx)[0]
        x_l = _augmented(self.x_l, rotation, draws[:, 4:7]).to(self.dtype)
        noise = self._row[1] * (draws[:, 7:].reshape(x_l.shape).to(self.dtype))
        torch.add(x_l, noise, out=self.statics[0])
        level = (
            self._row[0]
            .reshape((1,) * (len(self.batch_shape) + 1))
            .expand(*self.batch_shape, self.width)
            .to(self.dtype)
        )
        self.statics[1].copy_(level)

    def post(self, x_denoised: torch.Tensor) -> None:
        """The Euler update from the module's output; the next step's coordinates and counter."""
        x_noisy, t_hat = self.statics
        delta = (x_noisy - x_denoised) / t_hat[..., None, None]
        torch.add(x_noisy, self._row[2] * delta, out=self.x_l)
        self.idx += 1


def step_table(
    sched: torch.Tensor, g1: torch.Tensor, k1: torch.Tensor, eta: torch.Tensor
) -> torch.Tensor:
    """``[steps, 3]`` float32 on the card: ``t_hat = c_tau_last * (gamma + 1)``, ``noise_scale_lambda * delta_noise_level`` and ``eta * (c_tau - t_hat)``.

    The same float32 products and differences, in the same order, as the eager loop's (the factor ``gamma + 1`` is one float32 value a step, as the
    loop's host scalar is when it meets the card's tensor), made once per command.
    """
    t_hat = sched[:-1] * g1
    return torch.stack((t_hat, k1, eta * (sched[1:] - t_hat)), dim=1).contiguous()


@contextlib.contextmanager
def unblocked_sampler() -> Iterator[None]:
    """Upstream's ``sample_diffusion`` without the two host waits it makes every step.

    The sampler draws a step as: centre and randomly rotate the coordinates, add noise,
    call the denoiser (one CUDA-graph replay here, ~7 ms of card at ten designs a
    call), one Euler update. Everything on the card is queued ahead -- except that the
    loop stops twice a step to wait for it:

    * ``gamma = ... if c_tau > gamma_min``: the noise schedule lives on the card, and a
      Python ``if`` on a card tensor is a device-to-host read, which returns only when
      every kernel before it, the previous replay included, has finished;
    * ``uniform_random_rotation`` draws the rotations with SciPy on the host and moves
      them with ``.to(device)`` from pageable memory, which is a synchronising copy.

    Between that wait and the next replay the host launches ~60 small kernels and the
    graph, and the card sits idle for all of it, every step, and the host can never
    run ahead of it. Here the schedule is read once, the branch is decided on the host
    copy, and the rotations are drawn on the card (no SciPy draw, no copy); the host
    may run two replays ahead of the card (``design.pxdesign.ahead``, 0 = unbounded).

    The arithmetic is upstream's (the same expressions in the same order, a host copy of a
    scalar is the value the card would have read). The random draws are not upstream's:
    sample ``i`` of a run owns a generator ``sample_generator(seed, i, device, "noise")``
    and every step draws one row from it on the card -- a rotation (a normalised Gaussian
    quaternion is uniform on SO(3)), a translation and the step's noise -- so sample ``i``
    is a function of ``(seed, i)`` and not of how many samples the run asked for or how
    the chunks fall (docs/guides/DESIGN_SEED.md section 3). One launch per sample per
    step, no host read, no host copy. ``seed`` is the one upstream passes to
    ``seed_everything`` for the run (a seed of the command line's ``--seeds``).
    ``runtime.off=sampler`` keeps upstream's loop (one ``[N, ...]`` block).
    """
    from foldjet.models.design.generation.driver import switched_off
    from pxdesign.model import pxdesign as released

    original = released.sample_diffusion
    if switched_off("sampler"):
        yield
        return

    def sample_diffusion(
        denoise_net: Any,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        noise_schedule: torch.Tensor,
        N_sample: int = 1,  # noqa: N803
        gamma0: float = 0.8,
        gamma_min: float = 1.0,
        noise_scale_lambda: float = 1.003,
        step_scale_eta: Any = None,
        diffusion_chunk_size: int | None = None,
        inplace_safe: bool = False,
        attn_chunk_size: int | None = None,
    ) -> torch.Tensor:
        eta_spec = (
            step_scale_eta
            if step_scale_eta is not None
            else {"type": "const", "min": 1.5, "max": 1.5}
        )
        if (
            not s_inputs.is_cuda
            or not noise_schedule.is_cuda
            or torch.cuda.is_current_stream_capturing()
        ):
            return original(
                denoise_net,
                input_feature_dict,
                s_inputs,
                s_trunk,
                z_trunk,
                noise_schedule,
                N_sample=N_sample,
                gamma0=gamma0,
                gamma_min=gamma_min,
                noise_scale_lambda=noise_scale_lambda,
                step_scale_eta=eta_spec,
                diffusion_chunk_size=diffusion_chunk_size,
                inplace_safe=inplace_safe,
                attn_chunk_size=attn_chunk_size,
            )
        n_atom = input_feature_dict["atom_to_token_idx"].size(-1)
        batch_shape = s_inputs.shape[:-2]
        device, dtype = s_inputs.device, s_inputs.dtype
        print("sampling eta schedule: ", eta_spec)
        # one read of the schedule, for the branch of every step. The schedule is the cached one (``cached_schedule``: a function of its
        # arguments, written by nobody), so its host copy is read once per command: a card-to-host copy waits for every kernel queued before
        # it, and at a seed's start those are the last chunk of the seed before and the next seed's upload and trunk (a ~100 ms stall of the host
        # with the card then idle for the sampler's whole set-up)
        held = _HOST_SCHEDULE.get(id(noise_schedule))
        if held is None or held[0] is not noise_schedule:
            if len(_HOST_SCHEDULE) >= _KEPT_SCHEDULES:
                _HOST_SCHEDULE.clear()
            held = _HOST_SCHEDULE[id(noise_schedule)] = (
                noise_schedule,
                noise_schedule.cpu(),
            )
        host = held[1]

        def eta_of(step_t: int, count: int) -> float:
            if isinstance(eta_spec, float):
                return eta_spec
            kind, low, high = eta_spec["type"], eta_spec["min"], eta_spec["max"]
            if kind == "const":
                assert low == high
                return low
            share = step_t / count
            if kind == "linear":
                return low + (high - low) * share
            if kind == "poly":
                return low + (high - low) * share**2
            if kind == "cos":
                return low + 0.5 * (high - low) * (1 - math.cos(math.pi * share))
            if kind in ("piecewise", "piecewise_65", "piecewise_70"):
                cut = {"piecewise": 0.5, "piecewise_65": 0.65, "piecewise_70": 0.70}[
                    kind
                ]
                return low if share < cut else high
            msg = "Unsupported eta schedule!"
            raise ValueError(msg)

        def step_constants() -> tuple:
            # the host loop's per-step scalars, as the same expressions on the same host values, kept as float32 on the card. A function of the schedule
            # and the call's scalars, so one set per command: a host-to-card copy of a pageable list waits for every kernel queued before it, which at
            # a seed's start is the last chunk of the seed before (a ~100 ms stall of the host, the card idle through the next seed's set-up)
            key = (
                id(noise_schedule),
                float(gamma0),
                float(gamma_min),
                float(noise_scale_lambda),
                repr(eta_spec),
                str(device),
            )
            held_tables = _STEP_TABLES.get(key)
            if held_tables is None or held_tables[0] is not noise_schedule:
                g1, k1, eta = [], [], []
                for step_t in range(len(noise_schedule) - 1):
                    gamma = float(gamma0) if host[step_t + 1] > gamma_min else 0
                    delta_noise_level = torch.sqrt(
                        (host[step_t] * (gamma + 1)) ** 2 - host[step_t] ** 2
                    )
                    g1.append(gamma + 1)
                    k1.append(noise_scale_lambda * delta_noise_level)
                    eta.append(eta_of(step_t, len(noise_schedule)))
                if len(_STEP_TABLES) >= _KEPT_SCHEDULES:
                    _STEP_TABLES.clear()
                held_tables = _STEP_TABLES[key] = (
                    noise_schedule,
                    step_table(
                        noise_schedule,
                        torch.tensor(g1, dtype=torch.float32, device=device),
                        torch.stack(k1).to(device=device, dtype=torch.float32),
                        torch.tensor(eta, dtype=torch.float32, device=device),
                    ),
                )
            return held_tables[1]

        step_program = getattr(
            getattr(denoise_net, "forward", None), "engine_step_program", None
        )
        fused = (
            step_program is not None
            and get_config().design.pxdesign.fused_step
            and dtype == torch.float32
            and noise_schedule.dtype == torch.float32
        )

        def one_chunk(count: int, first: int, *, final: bool = False) -> torch.Tensor:
            # The denoiser's kernels (cuBLAS, the engine's tiles) round differently for a
            # different number of rows, so a design would depend on the size of the call
            # that produced it. Every call has the same ``PAD_WIDTH`` rows, whatever N and
            # ``--sample_diffusion_chunk_size`` are: a short chunk runs the rows of
            # ``count`` plus stand-in samples (indices below 0, their own streams) that are
            # dropped. ``design.pxdesign.pad_chunks=0``: ``count`` rows, as upstream.
            width = PAD_WIDTH if padded else count
            rows = math.prod(batch_shape) * width
            streams = [
                seed_utils.sample_generator(
                    run_seed,
                    first + row % width if row % width < count else -1 - row,
                    device,
                    "noise",
                )
                for row in range(rows)
            ]
            x_l = noise_schedule[0] * _rows(streams, 3 * n_atom, device).reshape(
                *batch_shape, width, n_atom, 3
            ).to(dtype)
            draws = rotation = None
            total = len(noise_schedule)
            program = None
            if fused:
                table = step_constants()
                x_like = torch.empty_like(x_l)
                level_like = torch.empty(
                    *batch_shape, width, device=device, dtype=dtype
                )

                def make(statics: tuple) -> _StepProgram:
                    made = _StepProgram(
                        statics,
                        rows=rows,
                        width=width,
                        n_atom=n_atom,
                        batch_shape=batch_shape,
                        total=total,
                        dtype=dtype,
                        device=device,
                    )
                    made.load(x_l, table)
                    made.seed_statics()
                    return made

                with _same_noise_level():
                    program = step_program(
                        x_like,
                        level_like,
                        input_feature_dict,
                        s_inputs,
                        s_trunk,
                        z_trunk,
                        make,
                        (rows, width, n_atom, total),
                        inplace_safe=inplace_safe,
                        chunk_size=attn_chunk_size,
                    )
                if program is not None:
                    program.load(x_l, table)
            # The host runs at most `ahead` replays in front of the card (an event wait,
            # not a stream sync): the launch of the next step overlaps the replay of
            # this one, and nsys (node trace) dies on a deeper queue of graph launches.
            ahead = get_config().design.pxdesign.ahead
            final_pipelined = final and _STREAM.get("defer", False)
            if final and _STREAM.get("defer", False):
                # the last chunk of a seed that is not the command's last: the host runs this far in front, so the next seed's
                # host work (the files, the batch, the trunk, the sampler's set-up) is queued behind the replays instead of after them
                ahead = max(ahead, get_config().design.pxdesign.ahead_last)
            marks: list[Any] = []
            for step_t in range(total - 1):
                if final_pipelined and step_t == UPLOAD_STEP:
                    upload_next_batch()
                if ahead and len(marks) >= ahead:
                    marks[-ahead].synchronize()
                if program is not None:
                    # the whole step is one replay: the block of draws (every NOISE_BLOCK steps) is the only launch beside it
                    if step_t % NOISE_BLOCK == 0:
                        program.refill_block(streams, step_t)
                    program.graph.replay()  # pyright: ignore[reportOptionalMemberAccess]
                    if ahead:
                        mark = torch.cuda.Event()
                        mark.record()
                        marks.append(mark)
                    if writers is not None and step_t % 16 == 3:
                        settle_writers(wait=False)
                        if not _DEFERRED:
                            writers.flush()
                    continue
                c_tau_last, c_tau = noise_schedule[step_t], noise_schedule[step_t + 1]
                slot = step_t % NOISE_BLOCK
                if slot == 0:
                    # one launch per sample per block: [quaternion(4), translation(3), noise(3A)] a step
                    draws = torch.empty(
                        rows,
                        min(NOISE_BLOCK, total - 1 - step_t),
                        7 + 3 * n_atom,
                        device=device,
                    )
                    for row, stream in enumerate(streams):
                        draws[row].normal_(generator=stream)
                    rotation = rotation_from_quaternion(draws[..., :4])
                x_l = _augmented(x_l, rotation[:, slot], draws[:, slot, 4:7]).to(dtype)
                gamma = float(gamma0) if host[step_t + 1] > gamma_min else 0
                t_hat = c_tau_last * (gamma + 1)
                delta_noise_level = torch.sqrt(
                    (host[step_t] * (gamma + 1)) ** 2 - host[step_t] ** 2
                )
                x_noisy = x_l + noise_scale_lambda * delta_noise_level * (
                    draws[:, slot, 7:].reshape(x_l.shape).to(dtype)
                )
                t_hat = (
                    t_hat.reshape((1,) * (len(batch_shape) + 1))
                    .expand(*batch_shape, width)
                    .to(dtype)
                )
                with _same_noise_level():
                    x_denoised = denoise_net(
                        x_noisy=x_noisy,
                        t_hat_noise_level=t_hat,
                        input_feature_dict=input_feature_dict,
                        s_inputs=s_inputs,
                        s_trunk=s_trunk,
                        z_trunk=z_trunk,
                        chunk_size=attn_chunk_size,
                        inplace_safe=inplace_safe,
                    )
                delta = (x_noisy - x_denoised) / t_hat[..., None, None]
                dt = c_tau - t_hat
                if ahead:
                    mark = torch.cuda.Event()
                    mark.record()
                    marks.append(mark)
                x_l = x_noisy + eta_of(step_t, total) * dt[..., None, None] * delta
                if writers is not None and step_t % 16 == 3:
                    # the previous chunk's copy finished long ago: its files start now
                    settle_writers(wait=False)
                    if not _DEFERRED:
                        writers.flush()
            if program is not None:
                x_l = program.x_l.clone()
            return x_l[..., :count, :, :]

        def pair_chunks(
            spec_a: tuple[int, int], spec_b: tuple[int, int], *, final: bool = False
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            # Two chunks of a seed in one step graph (two branches on two streams: ``design.pxdesign.pair_graph``). Each chunk is what
            # :func:`one_chunk` makes of it (its own sample streams, coordinates, step program); only the replay is shared.
            width = PAD_WIDTH
            rows = math.prod(batch_shape) * width
            total = len(noise_schedule)

            def prepare(
                count: int, first: int
            ) -> tuple[list[torch.Generator], torch.Tensor]:
                streams = [
                    seed_utils.sample_generator(
                        run_seed,
                        first + row % width if row % width < count else -1 - row,
                        device,
                        "noise",
                    )
                    for row in range(rows)
                ]
                x_first = noise_schedule[0] * _rows(
                    streams, 3 * n_atom, device
                ).reshape(*batch_shape, width, n_atom, 3).to(dtype)
                return streams, x_first

            streams_a, x_a = prepare(*spec_a)
            streams_b, x_b = prepare(*spec_b)
            table = step_constants()
            x_like = torch.empty_like(x_a)
            level_like = torch.empty(*batch_shape, width, device=device, dtype=dtype)
            made: list[_StepProgram] = []

            def make(statics: tuple) -> _StepProgram:
                program_made = _StepProgram(
                    statics,
                    rows=rows,
                    width=width,
                    n_atom=n_atom,
                    batch_shape=batch_shape,
                    total=total,
                    dtype=dtype,
                    device=device,
                )
                program_made.load(x_b if made else x_a, table)
                program_made.seed_statics()
                made.append(program_made)
                return program_made

            with _same_noise_level():
                both = step_program(
                    x_like,
                    level_like,
                    input_feature_dict,
                    s_inputs,
                    s_trunk,
                    z_trunk,
                    make,
                    (rows, width, n_atom, total),
                    inplace_safe=inplace_safe,
                    chunk_size=attn_chunk_size,
                    pair=True,
                )
            if both is None or both[0] is None or both[1] is None:
                return None
            program_a, program_b = both
            program_a.load(x_a, table)
            program_b.load(x_b, table)
            ahead = get_config().design.pxdesign.ahead
            final_pipelined = final and _STREAM.get("defer", False)
            if final_pipelined:
                ahead = max(ahead, get_config().design.pxdesign.ahead_last)
            marks: list[Any] = []
            for step_t in range(total - 1):
                if final_pipelined and step_t == UPLOAD_STEP:
                    upload_next_batch()
                if ahead and len(marks) >= ahead:
                    marks[-ahead].synchronize()
                if step_t % NOISE_BLOCK == 0:
                    program_a.refill_block(streams_a, step_t)
                    program_b.refill_block(streams_b, step_t)
                program_a.graph.replay()  # pyright: ignore[reportOptionalMemberAccess]
                if ahead:
                    mark = torch.cuda.Event()
                    mark.record()
                    marks.append(mark)
                if writers is not None and step_t % 16 == 3:
                    settle_writers(wait=False)
                    if not _DEFERRED:
                        writers.flush()
            return program_a.x_l.clone()[..., : spec_a[0], :, :], program_b.x_l.clone()[
                ..., : spec_b[0], :, :
            ]

        writers = _start_writers(N_sample)
        padded = get_config().design.pxdesign.pad_chunks
        run_seed = _RUN.get("seed")
        if run_seed is None:
            # no runner seeded this call: a seed from torch's generator, once, on the host
            run_seed = int(torch.randint(0, seed_utils.SEED_LIMIT, ()))
        # the call size: the constant when padding, else the user's chunk
        call = PAD_WIDTH if padded else diffusion_chunk_size
        if call is None:
            piece = one_chunk(N_sample, 0, final=True)
            if writers is not None:
                writers.stage(0, piece)
            return piece
        print("diffusion_chunk_size: ", call)
        pieces = []
        chunks = N_sample // call + (N_sample % call != 0)
        pairing = (
            fused
            and padded
            and chunks % 2 == 0
            and get_config().design.pxdesign.pair_graph
        )
        i = 0
        while i < chunks:
            count = call if i < chunks - 1 else N_sample - i * call
            if pairing and i + 1 < chunks:
                count_b = call if i + 1 < chunks - 1 else N_sample - (i + 1) * call
                both = pair_chunks(
                    (count, i * call), (count_b, (i + 1) * call), final=i + 2 == chunks
                )
                if both is not None:
                    for k, piece in enumerate(both):
                        pieces.append(piece)
                        if writers is not None:
                            writers.stage((i + k) * call, piece)
                    i += 2
                    continue
                pairing = False
            pieces.append(one_chunk(count, i * call, final=i == chunks - 1))
            if writers is not None:
                writers.stage(i * call, pieces[-1])
            i += 1
        return torch.cat(pieces, -3)

    from pxdesign.runner import inference

    seeded = inference.seed_everything

    def seed_everything(*args: Any, **options: Any) -> Any:
        _RUN["seed"] = int(options["seed"] if "seed" in options else args[0])
        return seeded(*args, **options)

    released.sample_diffusion = sample_diffusion
    inference.seed_everything = seed_everything
    try:
        yield
    finally:
        released.sample_diffusion = original
        inference.seed_everything = seeded
        _RUN.clear()


@contextlib.contextmanager
def marked() -> Iterator[None]:
    """Print the wall-clock epoch at the start and end of each stage of a PXDesign command.

    Disabled in this build (the patch body is kept for reference): one ``MARK name begin|end epoch`` line per call of the
    runner's set-up methods, the checkpoint read, the condition (trunk) embedding, the
    sampler, the dump and each structure write, so that a command's start and end can be
    laid against a shell's ``date +%s.%N``. Nothing is patched.
    """
    import time

    yield
    return
    from pxdesign.model import pxdesign as released
    from pxdesign.runner import dumper, inference

    held: list[tuple[Any, str, Any]] = []

    def wrap(owner: Any, name: str, label: str) -> None:
        function = getattr(owner, name)

        def timed(*args: Any, **options: Any) -> Any:
            print(f"MARK {label} begin {time.time():.3f}", flush=True)
            try:
                return function(*args, **options)
            finally:
                print(f"MARK {label} end {time.time():.3f}", flush=True)

        held.append((owner, name, function))
        setattr(owner, name, timed)

    runner = inference.InferenceRunner
    for name in (
        "init_env",
        "init_model",
        "load_checkpoint",
        "init_dumper",
        "init_data",
        "_inference",
        "predict",
    ):
        wrap(runner, name, f"runner.{name}")
    wrap(released.ProtenixDesign, "get_condition_embedding", "trunk")
    wrap(released.ProtenixDesign, "sample_diffusion", "sampler")
    wrap(dumper.DataDumper, "dump", "dump")
    wrap(dumper.DataDumper, "_save_structure", "dump.structure")
    wrap(torch, "load", "torch.load")
    for name in (
        "get_configs",
        "process_input_file",
        "download_inference_cache",
        "convert_to_bioassembly_dict",
        "save_config",
        "seed_everything",
    ):
        wrap(inference, name, f"inference.{name}")
    print(f"MARK marked_entered begin {time.time():.3f}", flush=True)
    try:
        yield
    finally:
        for owner, name, function in reversed(held):
            setattr(owner, name, function)


@contextlib.contextmanager
def connected_models(
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
    draw: bool = True,
    workers: int | str = "auto",
) -> Iterator[list[dict[str, int]]]:
    """Connect (:func:`connect`) every PXDesign model a run builds, as it is first used.

    Upstream's runner builds its ``ProtenixDesign`` itself, so there is no model to hand
    :func:`connect` before the run: this puts the engine's stacks on each one at its
    first call and takes them off again at the end. Yields the list the moves are
    appended to, one entry per model.

    ``draw``: build that model with :func:`drawn_by_torch` (default), which is the
    same initialisation from torch instead of SciPy; ``False`` leaves upstream's.
    ``workers``: :func:`chosen_workers` for the inference dataloader (default
    ``"auto"``), ``"upstream"`` to leave ``--num_workers`` alone.
    """
    with contextlib.ExitStack() as held:
        held.enter_context(_px_compat_installed())
        from pxdesign.model import pxdesign as released

        held.enter_context(chosen_workers(workers))
        held.enter_context(ccd_by_the_block())
        held.enter_context(_native_cif_serialization())
        held.enter_context(deterministic_inference())
        if draw:
            held.enter_context(drawn_by_torch())
            held.enter_context(undrawn_weights())
        held.enter_context(parallel_structure_dump())
        held.enter_context(streamed_dump())
        held.enter_context(unblocked_sampler())
        held.enter_context(marked())
        yield held.enter_context(
            connector.on_first_use(
                released.ProtenixDesign,
                lambda model: sampler_base.announced(
                    "pxdesign",
                    connect(model, backend=backend, parts=parts),
                    lambda: _backend(backend),
                    detail="engine diffusion-transformer blocks",
                ),
            )
        )


# Running upstream's own CLI with these stacks connected is not PXDesign's own
# statement -- BoltzGen and RFD4-Proteina reduce to the same six -- so it is
# `foldjet.models.design.generation`, over the PXDESIGN row of its spec.


def _px_compat_active() -> bool:
    """Whether the ``biotite.*`` names currently resolve to :mod:`foldjet.data.structure.px_compat`."""
    import sys

    return bool(getattr(sys.modules.get("biotite"), "__px_compat__", False))


@contextlib.contextmanager
def _px_compat_installed() -> Iterator[None]:
    """Run upstream's data code on FoldJet's structure container instead of ``biotite``.

    PXDesign's parser, tokenizer and featurizer (and the Protenix modules they import) use
    ``biotite``'s ``AtomArray``/``BondList``, its CIF classes and a few ``struc`` functions. For the
    duration ``biotite.*`` resolves to :mod:`foldjet.data.structure.px_compat` (``sys.modules`` entries;
    nothing on disk changes), which implements exactly those names, each tested for equality against
    ``biotite`` 1.0.1; any other ``biotite`` name PXDesign imports is a stub that raises when called.
    ``design.pxdesign.compat = false`` (``design.pxdesign.compat=0``) leaves the real package (the reference build).
    """
    if not get_config().design.pxdesign.compat:
        yield
        return
    from foldjet.data.structure import px_compat

    ccd = None
    try:
        from pxdesign.configs.configs_data import data_configs

        ccd = data_configs["ccd_components_file"]
    except ImportError:
        pass
    uninstall = px_compat.install(ccd)
    try:
        yield
    finally:
        uninstall()


@contextlib.contextmanager
def _native_cif_serialization() -> Iterator[None]:
    """PXDesign's ``CIFWriter`` serialises with biotite's looped-category method: use the native
    one (byte-identical output). ``io.native = false`` (``io.native=0``) leaves upstream's own.
    """
    if not get_config().io.native or _px_compat_active():
        yield  # io.native off: upstream's own; otherwise px_compat's CIFCategory already serialises natively
        return
    from foldjet.data.structure.biotite_speed import fast_cif_serialization

    with fast_cif_serialization():
        yield


@contextlib.contextmanager
def deterministic_inference() -> Iterator[None]:
    """Run PXDesign's inference with ``seed_everything(seed, deterministic=True)``.

    Upstream's ``pxdesign/runner/inference.py`` seeds every RNG but passes
    ``deterministic=False``, so ``torch.use_deterministic_algorithms``, ``cudnn.deterministic``
    and ``CUBLAS_WORKSPACE_CONFIG`` stay off and the same seed gives different designs from run
    to run (up to ~9 A on the quick start). On at the quick start's N=100, chunk 64: 34.2 s
    against 33.3 s (median of three interleaved runs, +2.7 %). Off unless
    ``runtime.deterministic=1`` or when the command runs with ``--deterministic`` (torch's deterministic algorithms on); upstream's file is not edited. It also makes the host
    ``torch.cdist`` of the conditional template order-fixed (see below).
    """
    if (
        not get_config().runtime.deterministic
        and not torch.are_deterministic_algorithms_enabled()
    ):
        yield
        return
    from pxdesign.runner import inference

    original = inference.seed_everything
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    inference.seed_everything = lambda seed, deterministic: original(
        seed=seed, deterministic=True
    )

    # The conditional template's distance bins come from ``torch.cdist`` on the host. Above 25
    # points it multiplies matrices (``use_mm_for_euclid_dist_if_necessary``) with a thread
    # pool whose summation order changes between processes, so a distance next to a bin
    # boundary lands in another bin in about 1 run of 20 (measured: same input, different
    # ``cdist`` output; ``z_trunk`` then differs and so does every design). The direct
    # computation has one order.
    plain_cdist = torch.cdist

    def cdist(x1, x2, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"):
        return plain_cdist(x1, x2, p=p, compute_mode=compute_mode)

    torch.cdist = cdist
    try:
        yield
    finally:
        torch.cdist = plain_cdist
        inference.seed_everything = original
