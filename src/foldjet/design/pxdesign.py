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
:mod:`foldjet.design.connector`, the contract every design connector shares; what is
here is PXDesign's own: the leaf maps, the sample axis the sampler broadcasts over, and
the trunked atom pair.
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any

import torch

from foldjet.design import connector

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
#: (:data:`foldjet.design.connector.BUCKET`, 64), as every design model here.
BUCKET = connector.BUCKET

#: Backend -> the tile that backend's own token kernels need, where it is more than
#: :data:`BUCKET`. The fused H100 inference block takes whole 128-query tiles and
#: nothing else: its gate ends in ``single.shape[2] % 128 == 0``
#: (``foldjet_engine.kernels.integrations.token_dit.serves``), and a length off that
#: tile is not served more slowly, it is refused -- measured, not read off the gate:
#: the ``cuda`` backend raises ``BackendUnsupported`` ("outside the fused H100
#: inference block's range ... L a multiple of 128") at L = 192 and L = 320, both whole
#: design buckets, and there is no torch fallback under it
#: (``docs/guides/DESIGN.md``, "The bucket and the tile"). So the token path pads to
#: its tile inside :func:`_engine_forward` and masks the rest, and the bucket this
#: module publishes is the design bucket. The ``triton`` blocks compute the token
#: stack in torch (``TokenDiTProtenix._forward_triton``), which tiles nothing, so they
#: take the bucket as it is.
_TOKEN_TILES = {"cuda": 128}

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


#: CUDA capability -> the engine backend of the blocks. The same table the RFD4 trunk
#: keeps (:data:`foldjet.design.rfd4._BACKENDS`): the cards these blocks were measured
#: on.
_BACKENDS = {(9, 0): "cuda", (12, 0): "triton"}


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
    return connector.real(stack, "token")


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
    return connector.real(stack, "atom")


def token_tile(stack: torch.nn.Module) -> int:
    """Return the multiple ``stack``'s own kernels need, never below :data:`BUCKET`.

    :data:`BUCKET` for a backend that tiles nothing, its tile for one that does
    (:data:`_TOKEN_TILES`). Read once, when :func:`connect` installs the forward: a
    stack's backend is chosen when it is built and the sampler cannot change it.
    """
    return max(BUCKET, _TOKEN_TILES.get(stack.backend, BUCKET))


def _engine_forward(stack: torch.nn.Module, upstream: torch.nn.Module):
    """Upstream's ``forward(a, s, z, ...)`` on the engine's ``(single, cond, pair)``."""
    tile = token_tile(stack)

    def forward(a, s, z, *args, **kwargs):  # noqa: ANN001, ANN202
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
        padded = connector.pad_to(length, tile)
        mask = None
        if padded:
            # the fused blocks run whole tiles: the tokens are padded up to a tile
            # (:func:`token_tile`, the design bucket where the backend tiles nothing)
            # and the padding masked out of the keys, as the folding path pads buckets
            single = torch.nn.functional.pad(single, (0, 0, 0, padded))
            cond = torch.nn.functional.pad(cond, (0, 0, 0, padded))
            pair = torch.nn.functional.pad(pair, (0, 0, 0, padded, 0, padded))
            mask = torch.zeros(
                1, length + padded, dtype=torch.bool, device=single.device
            )
            mask[:, :length] = True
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

    def forward(q, c, p, *args, **kwargs):  # noqa: ANN001, ANN202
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
        out = stack(single, cond, pair)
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

    def forward(input_feature_dict, r_l=None, s=None, z=None, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        return inner(
            input_feature_dict,
            r_l,
            _one_sample(s, "the trunk single"),
            _one_sample(z, "the trunk pair"),
            *args,
            **kwargs,
        )

    return forward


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
        and (not isinstance(now, torch.Tensor) or was_version == now._version)  # noqa: SLF001
        for (was, was_version), now in zip(held, inputs, strict=True)
    )


def _held(inputs: tuple) -> tuple:
    """Pair each of ``inputs`` with the version it has, for :func:`_same_call`."""
    return tuple(
        (x, x._version if isinstance(x, torch.Tensor) else None)  # noqa: SLF001
        for x in inputs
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

    def forward(  # noqa: ANN202, PLR0917 -- upstream's own signature, in its order
        t_hat_noise_level,  # noqa: ANN001
        input_feature_dict,  # noqa: ANN001
        s_inputs,  # noqa: ANN001
        s_trunk,  # noqa: ANN001
        z_trunk,  # noqa: ANN001
        inplace_safe=False,  # noqa: ANN001, FBT002
        use_conditioning=True,  # noqa: ANN001, FBT002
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
            kept.clear()
            pair = torch.cat([z_trunk, module.relpe(input_feature_dict)], dim=-1)
            pair = module.linear_no_bias_z(module.layernorm_z(pair))
            pair = pair + module.transition_z1(pair)
            pair = pair + module.transition_z2(pair)
            single = module.linear_no_bias_s(
                module.layernorm_s(torch.cat([s_trunk, s_inputs], dim=-1))
            )
            kept["from"], kept["pair"], kept["single"] = _held(inputs), pair, single
        pair, single = kept["pair"], kept["single"]
        noise = module.fourier_embedding(
            t_hat_noise_level=torch.log(input=t_hat_noise_level / module.sigma_data) / 4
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


#: Upstream frees its cache inside the conditioning past this many tokens.
_EMPTY_CACHE_TOKENS = 2000

#: Steps of a shape to run eagerly before the step is captured. A capture costs
#: :data:`_STEP_WARMUPS` + 1 steps and a loop is ``N_step`` of them (200 by default),
#: so it pays for itself almost at once; two is enough to be sure the shape is the
#: loop's and not a one-off.
STEP_CAPTURE_AFTER = 2

#: Warm-up passes on the capture stream before capturing a step. One: by the time a
#: step is captured the module has already run eagerly twice on these very shapes.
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

    def __call__(self, varying: tuple, fixed: tuple, run) -> torch.Tensor:  # noqa: ANN001
        """``run()`` eagerly, or a replay of it once the step has settled."""
        if not self._usable(varying):
            return run()
        key = (*(((*t.shape,), t.dtype) for t in varying), *fixed[len(fixed) - 3 :])
        same = key == self.key and _same_call(self.held, fixed[: len(fixed) - 3])
        if not same:
            self.graph, self.out, self.statics = None, None, ()
            self.key, self.held, self.hits = key, _held(fixed[: len(fixed) - 3]), 0
        if self.graph is None:
            self.hits += 1
            if self.hits <= STEP_CAPTURE_AFTER or not self._capture(varying, run):
                return run()
        for static, live in zip(self.statics, varying, strict=True):
            static.copy_(live)
        self.graph.replay()  # pyright: ignore[reportOptionalMemberAccess]
        return self.out.clone()  # pyright: ignore[reportOptionalMemberAccess]

    def _capture(self, varying: tuple, run) -> bool:  # noqa: ANN001
        statics = tuple(t.clone() for t in varying)
        if self.stream is None or self.stream.device != statics[0].device:
            self.stream = torch.cuda.Stream(device=statics[0].device)
        try:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(_STEP_WARMUPS):
                    run(statics)
            torch.cuda.current_stream().wait_stream(self.stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            # thread_local for the same reason the BoltzGen connector needs it: a
            # global capture mode fails any other thread's CUDA call for the duration
            with torch.cuda.graph(
                graph, stream=self.stream, capture_error_mode="thread_local"
            ):
                out = run(statics)
        except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            # eager from here: a replay is an optimisation, never the arithmetic
            self.off = f"{type(exc).__name__}: {exc}"
            return False
        self.graph, self.statics, self.out = graph, statics, out
        self.captured += 1
        return True


def _graphed_step(module: torch.nn.Module) -> Callable[..., torch.Tensor]:
    """Upstream's ``DiffusionModule.forward``, replayed once the loop has settled."""
    inner = module.forward
    cache = _GraphedStep(module)

    def forward(  # noqa: ANN202, PLR0917 -- upstream's own signature, in its order
        x_noisy,  # noqa: ANN001
        t_hat_noise_level,  # noqa: ANN001
        input_feature_dict,  # noqa: ANN001
        s_inputs,  # noqa: ANN001
        s_trunk,  # noqa: ANN001
        z_trunk,  # noqa: ANN001
        inplace_safe=False,  # noqa: ANN001, FBT002
        chunk_size=None,  # noqa: ANN001
        use_conditioning=True,  # noqa: ANN001, FBT002
    ):
        def run(statics: tuple | None = None):  # noqa: ANN202
            live = (x_noisy, t_hat_noise_level)
            noisy, level = statics if statics is not None else live
            return inner(
                x_noisy=noisy,
                t_hat_noise_level=level,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                use_conditioning=use_conditioning,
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


def _torch_trunc_normal(weights: torch.Tensor, scale: float = 1.0, fan: str = "fan_in"):  # noqa: ANN202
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
    import importlib  # noqa: PLC0415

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


#: The ``torch.nn.init`` functions that draw (the same list as RFD4's, which is not
#: imported here: that module costs a second to import).
DRAWS = (
    "kaiming_uniform_",
    "kaiming_normal_",
    "xavier_uniform_",
    "xavier_normal_",
    "normal_",
    "uniform_",
)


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
    ``from_pretrained`` is skipped the same way (:func:`foldjet.design.rfd4.undrawn_weights`).
    A non-strict run keeps its draws. Only ``init_model`` is patched, and the
    deterministic fills (``zeros_``, ``ones_``) still run.
    """
    import importlib  # noqa: PLC0415

    from pxdesign.runner import inference  # noqa: PLC0415

    original = inference.InferenceRunner.init_model

    def skipped(tensor: Any, *_args: object, **_options: object) -> Any:
        return tensor

    def init_model(self: Any) -> None:
        from foldjet.design.generation.driver import switched_off  # noqa: PLC0415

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


#: Chunks of a sampler call from which the whole step is captured: the capture is paid
#: once (about a step and a half) and replayed ``N_step`` times a chunk, so it needs
#: chunks to spread over -- one or two chunks keep upstream's loop.
STEP_GRAPH_FROM_CHUNKS = 3


def graphed_sample_diffusion(original: Any) -> Any:
    """Upstream's ``sample_diffusion`` with each whole diffusion step one CUDA graph.

    The loop of ``pxdesign.model.generator.sample_diffusion`` is, per step: centre and
    randomly rotate the coordinates, add noise, call the denoiser, one Euler update.
    The denoiser is already a graph (:class:`_GraphedStep`); the rest is ~15 small
    kernels and, worse, a host step: ``centre_random_augmentation`` draws its rotation
    from SciPy on the host and copies it up, so between two replays the card waits for
    that -- 1.5 s of a 300-design command (about 250 us a step, 6000 steps).

    Here the step's ops are upstream's own, captured together with the denoiser. What
    leaves the loop is only where the numbers come from, with the same values:

    * the rotations: ``Rotation.random`` is drawn on the host for the whole chunk at
      once -- ``N_step x chunk`` of them, which is the stream NumPy's global generator
      would have given step by step -- and the graph reads row ``step`` of that table
      (``uniform_random_rotation`` is swapped for the read while capturing);
    * the schedule: ``t_hat``, the noise level, ``dt`` and ``eta`` of every step are
      computed with upstream's own expressions into tables the graph indexes with a
      device-side step counter, which the graph also advances;
    * torch's randoms (the translation, the noise) are drawn inside the graph on the
      default generator, whose offset a replay advances exactly as the eager call
      would. The generator's state is put back after the warm-up pass, so the draws
      of a seed are the ones the eager loop draws.

    A run that does not qualify keeps upstream's loop untouched: not fp32, a batch
    shape, an ``eta`` schedule that is not constant, fewer than
    :data:`STEP_GRAPH_FROM_CHUNKS` chunks, a failed capture, ``FOLDJET_OFF=sampler``.
    """
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    def sample_diffusion(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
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
        inplace_safe: bool = False,  # noqa: FBT002
        attn_chunk_size: int | None = None,
    ) -> torch.Tensor:
        from foldjet.design.generation.driver import switched_off  # noqa: PLC0415
        from protenix.model import utils as protenix_utils  # noqa: PLC0415

        kwargs = {
            "N_sample": N_sample,
            "gamma0": gamma0,
            "gamma_min": gamma_min,
            "noise_scale_lambda": noise_scale_lambda,
            "diffusion_chunk_size": diffusion_chunk_size,
            "inplace_safe": inplace_safe,
            "attn_chunk_size": attn_chunk_size,
        }
        if step_scale_eta is not None:
            kwargs["step_scale_eta"] = step_scale_eta

        def upstream() -> torch.Tensor:
            return original(
                denoise_net,
                input_feature_dict,
                s_inputs,
                s_trunk,
                z_trunk,
                noise_schedule,
                **kwargs,
            )

        eta_spec = step_scale_eta if step_scale_eta is not None else {"type": "const", "min": 1.5, "max": 1.5}
        if isinstance(eta_spec, float):
            eta = eta_spec
        elif eta_spec["type"] == "const" and eta_spec["min"] == eta_spec["max"]:
            eta = eta_spec["min"]
        else:
            return upstream()
        chunk = diffusion_chunk_size
        if (
            switched_off("sampler")
            or not chunk
            or N_sample // chunk + (N_sample % chunk != 0) < STEP_GRAPH_FROM_CHUNKS
            or s_inputs.shape[:-2] != ()
            or s_inputs.dtype != torch.float32
            or not s_inputs.is_cuda
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return upstream()

        print("sampling eta schedule: ", eta_spec)
        print("diffusion_chunk_size: ", chunk)
        n_atom = input_feature_dict["atom_to_token_idx"].size(-1)
        device, dtype = s_inputs.device, s_inputs.dtype
        steps = len(noise_schedule) - 1
        # upstream's own expressions, step by step, into tables
        dnls: list[torch.Tensor] = []
        gammas = [
            float(gamma0) if bool(c_tau > gamma_min) else 0
            for c_tau in noise_schedule[1:]
        ]
        per_chunk: dict[int, Any] = {}

        def tables(size: int) -> tuple[torch.Tensor, torch.Tensor]:
            th, dt = [], []
            for (c_last, c_tau), gamma in zip(
                zip(noise_schedule[:-1], noise_schedule[1:], strict=True),
                gammas,
                strict=True,
            ):
                t_hat = c_last * (gamma + 1)
                t_hat = t_hat.reshape((1,)).expand(size).to(dtype)
                th.append(t_hat)
                dt.append(c_tau - t_hat)
            return torch.stack(th), torch.stack(dt)

        for c_last, gamma in zip(noise_schedule[:-1], gammas, strict=True):
            t_hat = c_last * (gamma + 1)
            dnls.append(torch.sqrt(t_hat**2 - c_last**2))
        dnl = torch.stack(dnls)
        etas = torch.full((steps,), eta, device=device, dtype=torch.float32)

        def prepare(size: int) -> dict[str, Any]:
            th, dt = tables(size)
            run: dict[str, Any] = {
                "x": torch.zeros((size, n_atom, 3), device=device, dtype=dtype),
                "idx": torch.zeros(1, dtype=torch.long, device=device),
                "rot": torch.zeros((steps, size, 3, 3), device=device),
                "th": th,
                "dt": dt,
                "graph": None,
            }

            def body() -> None:
                idx = run["idx"]
                original_rotation = protenix_utils.uniform_random_rotation
                protenix_utils.uniform_random_rotation = lambda N_sample=1: run[  # noqa: ARG005, N803
                    "rot"
                ].index_select(0, idx)[0]
                try:
                    x = (
                        protenix_utils.centre_random_augmentation(
                            x_input_coords=run["x"], N_sample=1
                        )
                        .squeeze(dim=-3)
                        .to(dtype)
                    )
                finally:
                    protenix_utils.uniform_random_rotation = original_rotation
                level = dnl.index_select(0, idx)[0]
                x_noisy = x + noise_scale_lambda * level * torch.randn(
                    size=x.shape, device=device, dtype=dtype
                )
                t_hat = th.index_select(0, idx)[0]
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
                step_dt = run["dt"].index_select(0, idx)[0]
                run["x"].copy_(
                    x_noisy + etas.index_select(0, idx)[0] * step_dt[..., None, None] * delta
                )
                idx.add_(1)

            run["body"] = body
            return run

        def capture(run: dict[str, Any]) -> bool:
            stream = torch.cuda.Stream(device=device)
            saved = torch.cuda.get_rng_state(device)
            try:
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    run["body"]()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, stream=stream, capture_error_mode="thread_local"
                ):
                    run["body"]()
            except (RuntimeError, torch.cuda.OutOfMemoryError):
                torch.cuda.set_rng_state(saved, device)
                return False
            torch.cuda.set_rng_state(saved, device)  # the warm-up drew; eager would not
            run["graph"] = graph
            return True

        pieces = []
        count = N_sample // chunk + (N_sample % chunk != 0)
        for i in range(count):
            size = chunk if i < count - 1 else N_sample - i * chunk
            run = per_chunk.get(size)
            if run is None:
                run = per_chunk[size] = prepare(size)
                if not capture(run):
                    per_chunk.pop(size)
                    if not pieces:
                        return upstream()
                    msg = "the step capture failed mid-run"
                    raise RuntimeError(msg)
            x_l = noise_schedule[0] * torch.randn(
                size=(size, n_atom, 3), device=device, dtype=dtype
            )
            rotations = Rotation.random(num=steps * size)
            run["rot"].copy_(
                torch.from_numpy(rotations.as_matrix()).float().reshape(steps, size, 3, 3)
            )
            run["x"].copy_(x_l)
            run["idx"].zero_()
            for _ in range(steps):
                run["graph"].replay()
            pieces.append(run["x"].clone())
        return torch.cat(pieces, -3)

    return sample_diffusion


@contextlib.contextmanager
def graphed_sampler() -> Iterator[None]:
    """Run PXDesign's sampler with each whole step as one graph (:func:`graphed_sample_diffusion`)."""
    from pxdesign.model import pxdesign as released  # noqa: PLC0415

    original = released.sample_diffusion
    released.sample_diffusion = graphed_sample_diffusion(original)
    try:
        yield
    finally:
        released.sample_diffusion = original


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
    import multiprocessing  # noqa: PLC0415
    import os  # noqa: PLC0415

    from pxdesign.runner import dumper  # noqa: PLC0415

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
        from foldjet.design.generation.driver import switched_off  # noqa: PLC0415

        if count < WRITERS_FROM or usable < 2 or switched_off("writers"):
            return original(
                self,
                pred_coordinates,
                prediction_save_dir,
                sample_name,
                atom_array,
                entity_poly_type,
            )
        import numpy as np  # noqa: PLC0415

        atom_array.set_annotation(
            "b_factor", np.round(np.zeros(len(atom_array)).astype(float), 2)
        )
        if "occupancy" not in atom_array._annot:  # noqa: SLF001
            atom_array.set_annotation(
                "occupancy", np.round(np.ones(len(atom_array)), 2)
            )
        coordinates = pred_coordinates.detach().cpu().numpy()

        def write(indices: range) -> None:
            import copy  # noqa: PLC0415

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

    dumper.DataDumper._save_structure = save_structure  # noqa: SLF001
    try:
        yield
    finally:
        dumper.DataDumper._save_structure = original  # noqa: SLF001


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
    can be safe (:func:`foldjet.design.rfd4.unpinned_batches`, docs/guides/DESIGN.md).
    """
    from pxdesign.runner import inference as upstream

    if workers == "upstream":
        yield
        return
    inner = upstream.get_inference_dataloader

    def get_inference_dataloader(*args: Any, **options: Any):  # noqa: ANN202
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


# A writer thread was built for the audit's `cif.py:write` frames and dropped again:
# on the `infer` path these commands run, `DataDumper.dump` is never called and the
# designs come out as one `.pkl.gz`, so a thread had nothing to overlap -- 36.57 /
# 36.77 s against 36.66 / 36.80 s at 48 designs and five seeds, and no `7. dumper.dump`
# section in either breakdown (docs/guides/DESIGN.md).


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
    from pxdesign.model import pxdesign as released

    with contextlib.ExitStack() as held:
        held.enter_context(chosen_workers(workers))
        if draw:
            held.enter_context(drawn_by_torch())
            held.enter_context(undrawn_weights())
        held.enter_context(parallel_structure_dump())
        held.enter_context(graphed_sampler())
        yield held.enter_context(
            connector.on_first_use(
                released.ProtenixDesign,
                lambda model: connect(model, backend=backend, parts=parts),
            )
        )


# Running upstream's own CLI with these stacks connected is not PXDesign's own
# statement -- BoltzGen and RFD4-Proteina reduce to the same six -- so it is
# `foldjet.design.generation`, over the PXDESIGN row of its spec.
