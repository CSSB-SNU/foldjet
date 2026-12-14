"""BoltzDesign1 (Cho et al., MIT) with its Pairformer stacks on the engine.

BoltzDesign1 hallucinates a binder: it holds a one-hot-relaxed sequence as the
parameter and descends the folding model's own losses, so every optimisation step is
a forward **and a backward** through Boltz-1's trunk. Its own loop
(``boltzdesign/boltzdesign_utils.py``, ``boltz_hallucination``) builds the batch once
and then, for ``iters`` steps, calls ``Boltz1.get_distogram_confidence`` under grad and
``total_loss.backward()``; the diffusion module's outputs are detached, so what the
gradient crosses is the trunk (48 ``PairformerLayer``) and, when
``disconnect_pairformer`` is off, the confidence stack (4 more of the same layer).

That is where the time goes, and it is the engine's own block: Boltz-1's
``PairformerLayer`` is :class:`~foldjet_engine.modules.pairformer.PairformerBlock`
statement for statement -- the two triangle multiplications, the two triangle
attentions and the pair transition, then (``no_update_s`` off) the pair-biased single
attention and the single transition, each owning its residual. The engine's H100
kernels run the whole block forward and backward, which is what makes this worth the
swap; they are bf16, so :func:`connect` runs the stack in bf16 over upstream's fp32
parameters (the engine's :class:`~foldjet_engine.modules.primitives.MasterWeights`
layout: the gradient comes back fp32 onto upstream's own tensors).

The blocks share upstream's parameters (nothing is copied), so the release's weights
are what they run, and :func:`connect` only replaces ``PairformerModule.forward``:
upstream's embedder, MSA module, diffusion module, confidence heads, losses and
optimiser are untouched.

One thing the stack does not reproduce, on purpose: upstream masks a triangle
attention's keys with the **pair** mask, so at a *masked* query row every key is masked
and the softmax comes out uniform, where the engine's blocks mask the keys with the
token mask and a masked row still attends over the real ones. The two agree wherever
the token mask is set -- a masked row's value reaches no real row (the triangle
multiplication zeroes its factors, the attentions drop it as a key, the transition is
elementwise) and every loss masks it -- so the rows that differ are rows nothing reads.
Measured over two released-width blocks with a ragged mask: the whole pair 8.3e-02, the
unmasked block 3.8e-07.

Boltz-1's two gated triangle projections are each one fused ``Linear(c, 2c)`` read as
the blocks ``[left | right]`` (the layout :mod:`foldjet.models.checkpoints.converters
.boltz2` documents for Boltz-2, which keeps it), where the engine has four separate
matrices. Those four are tied as **views** of upstream's fused parameters -- the same
storage, no copy, and the gradient of each half lands on the fused tensor through the
slice -- which is why they are not in :data:`PAIRFORMER_BLOCK` but in
:data:`PAIRFORMER_SPLIT`.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

#: One triangle multiplication's leaves that are whole tensors: Boltz-1's
#: ``TriangleMultiplicationOutgoing`` / ``Incoming`` and the engine's
#: ``TriangleMultiplication``. The two fused projections are :data:`_TRIMUL_SPLIT`.
_TRIMUL = {
    "norm_in.weight": "ln_pair.weight",
    "norm_in.bias": "ln_pair.bias",
    "norm_out.weight": "ln_out.weight",
    "norm_out.bias": "ln_out.bias",
    "p_out.weight": "to_out.weight",
    "g_out.weight": "to_gate.weight",
}

#: The halves of Boltz's fused gated projections: ``ours -> (theirs, which half)``.
#: ``p_in`` / ``g_in`` are ``Linear(c, 2c)`` and upstream splits the product with
#: ``torch.chunk(x, 2, dim=-1)``, so the first ``d_hidden`` rows are the left factor
#: (``a``, ``bikd``) and the second the right (``b``, ``bjkd``).
_TRIMUL_SPLIT = {
    "to_left.weight": ("p_in.weight", 0),
    "to_right.weight": ("p_in.weight", 1),
    "to_left_gate.weight": ("g_in.weight", 0),
    "to_right_gate.weight": ("g_in.weight", 1),
}

#: One triangle attention's leaves: Boltz-1 keeps OpenFold's ``mha`` sub-module and the
#: ending node transposes its input instead of flipping the bias, which is the engine's
#: ``TriangleAttention(starting=False)`` (``model="boltz2"``).
_TRIATTN = {
    "layer_norm.weight": "ln_pair.weight",
    "layer_norm.bias": "ln_pair.bias",
    "linear.weight": "to_bias.weight",
    "mha.linear_q.weight": "to_query.weight",
    "mha.linear_k.weight": "to_key.weight",
    "mha.linear_v.weight": "to_value.weight",
    "mha.linear_g.weight": "to_gate.weight",
    "mha.linear_o.weight": "to_out.weight",
}

#: A transition: upstream's ``silu(fc1(h)) * fc2(h)`` is the engine's
#: ``swish_gate(expand_a, expand_b)``, and both add their own residual.
_TRANSITION = {
    "norm.weight": "ln_in.weight",
    "norm.bias": "ln_in.bias",
    "fc1.weight": "expand_a.weight",
    "fc2.weight": "expand_b.weight",
    "fc3.weight": "squeeze.weight",
}

#: The single track's pair-biased attention.
_SINGLE_ATTENTION = {
    "norm_s.weight": "ln_single.weight",
    "norm_s.bias": "ln_single.bias",
    "proj_q.weight": "to_query.weight",
    "proj_q.bias": "to_query.bias",
    "proj_k.weight": "to_key.weight",
    "proj_v.weight": "to_value.weight",
    "proj_g.weight": "to_gate.weight",
    "proj_o.weight": "to_out.weight",
    "proj_z.0.weight": "ln_pair.weight",
    "proj_z.1.weight": "to_bias.weight",
}

#: Upstream's leaves that have no engine leaf and need none. ``proj_z.0.bias`` is the
#: offset of the LayerNorm in front of the pair-bias projection: it reaches the logits
#: as ``to_bias.weight @ bias``, one constant per head on every logit of a row, and a
#: constant shifts no softmax -- the engine's ``AttentionPairBias`` has no such bias,
#: which is the same reading :mod:`foldjet.models.checkpoints.converters.boltz2` makes
#: of Boltz's diffusion atom transformers.
DROPPED = ("attention.proj_z.0.bias",)


def _under(prefix: str, leaves: Mapping[str, str], ours: str) -> dict[str, str]:
    return {f"{prefix}.{a}": f"{ours}.{b}" for a, b in leaves.items()}


#: The pair track's leaves of one ``PairformerLayer`` (whole tensors).
PAIR_TRACK = {
    **_under("tri_mul_out", _TRIMUL, "tri_multi_outgoing"),
    **_under("tri_mul_in", _TRIMUL, "tri_multi_incoming"),
    **_under("tri_att_start", _TRIATTN, "tri_atten_starting"),
    **_under("tri_att_end", _TRIATTN, "tri_atten_ending"),
    **_under("transition_z", _TRANSITION, "transition_pair"),
}

#: The single track's leaves, added when the layer has one (``no_update_s`` off).
SINGLE_TRACK = {
    **_under("attention", _SINGLE_ATTENTION, "single_attention"),
    **_under("transition_s", _TRANSITION, "single_transition"),
}

#: Every leaf of a full ``PairformerLayer`` that is one whole tensor on both sides.
PAIRFORMER_BLOCK = {**PAIR_TRACK, **SINGLE_TRACK}

#: The halves of the fused projections, over both triangle multiplications.
PAIRFORMER_SPLIT = {
    f"{ours}.{leaf}": (f"{theirs}.{source}", half)
    for theirs, ours in (
        ("tri_mul_out", "tri_multi_outgoing"),
        ("tri_mul_in", "tri_multi_incoming"),
    )
    for leaf, (source, half) in _TRIMUL_SPLIT.items()
}

#: Tokens are padded up to a multiple of this before the stack. A design job's lengths
#: are short, so the design bucket is 64; the H100 kernels run whole tiles and their
#: TriMul **backward** takes whole granules of 128 (``trimul_h100.TRAINING_GRANULE``),
#: which a hallucination step always records, so a kernel backend buckets to 128.
BUCKET = 64
_BUCKETS = {"cuda": 128, "triton": 128}

#: CUDA capability -> the engine backend of the blocks, and the dtype its kernels take.
#: The same table :mod:`foldjet.design.pxdesign` keeps: the cards these blocks were
#: measured on. The H100 Pairformer kernels are bf16, forward and backward.
_BACKENDS = {(9, 0): "cuda"}

#: The activation dtype each backend's kernels take (``None``: the caller's own).
_DTYPES = {"cuda": torch.bfloat16, "triton": torch.bfloat16}


def backend_for_this_gpu() -> str:
    """The engine backend measured for the visible card (H100)."""
    if not torch.cuda.is_available():
        msg = "the engine Pairformer blocks need a CUDA GPU"
        raise ValueError(msg)
    capability = torch.cuda.get_device_capability()
    if capability not in _BACKENDS:
        msg = (
            f"no engine Pairformer backend for CUDA capability {capability} "
            "(supported: H100)"
        )
        raise ValueError(msg)
    return _BACKENDS[capability]


def _layers(module: torch.nn.Module) -> list[torch.nn.Module]:
    """Upstream's ``PairformerModule.layers``, unwrapped from ``torch.compile``."""
    inner = getattr(module, "_orig_mod", module)
    return list(inner.layers)


def _shape(layers: Sequence[torch.nn.Module]) -> dict[str, int]:
    """``d_pair``, ``d_single``, the head counts and the transition widths."""
    first = layers[0]
    pair = first.tri_mul_out.norm_in.weight.shape[0]
    # upstream's ``Attention.c_hidden`` is the PER-HEAD width, which is what
    # ``PairformerConfig.d_hidden_tri_attention`` is too (the module takes the total)
    shape = {
        "d_pair": pair,
        "d_hidden_tri_multi": first.tri_mul_out.p_out.weight.shape[1],
        "d_hidden_tri_attention": first.tri_att_start.mha.c_hidden,
        "n_head_tri_attention": first.tri_att_start.no_heads,
        "pair_transition_n": first.transition_z.fc1.weight.shape[0] // pair,
        "d_single": 0,
    }
    if not first.no_update_s:
        single = first.attention.norm_s.weight.shape[0]
        shape["d_single"] = single
        shape["n_head_single"] = first.attention.num_heads
        shape["single_transition_n"] = first.transition_s.fc1.weight.shape[0] // single
    return shape


def _uniform(layers: Sequence[torch.nn.Module]) -> None:
    """Refuse a stack whose layers are not the one block the engine builds."""
    first = layers[0]
    for index, layer in enumerate(layers[1:], start=1):
        if layer.no_update_s != first.no_update_s:
            msg = (
                f"layer {index} updates the single track differently from layer 0 "
                f"(no_update_s {layer.no_update_s} against {first.no_update_s}): "
                "the engine stack is one block repeated"
            )
            raise ValueError(msg)


def _tie(stack: torch.nn.Module, layers: Sequence[torch.nn.Module]) -> None:
    """Make every weight of ``stack``'s blocks upstream's own tensor (no copy).

    The whole leaves (:data:`PAIRFORMER_BLOCK`) become upstream's ``Parameter``
    objects; the four halves of the fused projections (:data:`PAIRFORMER_SPLIT`)
    become slice views of upstream's fused parameters, held as plain attributes
    because a view is not a leaf -- autograd carries each half's gradient back onto the
    fused tensor through the slice.
    """
    single_track = not layers[0].no_update_s
    leaves = dict(PAIRFORMER_BLOCK) if single_track else dict(PAIR_TRACK)
    # DROPPED is the single attention's: a pair-only layer has no such leaf either
    dropped = set(DROPPED) if single_track else set()
    for index, layer in enumerate(layers):
        theirs = dict(layer.named_parameters())
        ours = stack.pairformer_blocks[index]
        named = dict(ours.named_parameters())
        known = set(leaves) | {s for s, _ in PAIRFORMER_SPLIT.values()} | dropped
        if set(theirs) != known:
            unknown = sorted(set(theirs) - known)
            missing = sorted(known - set(theirs))
            msg = (
                f"layer {index} is not a Boltz-1 PairformerLayer: "
                f"unmapped {unknown}, absent {missing}"
            )
            raise KeyError(msg)
        for their_name, our_name in leaves.items():
            source, target = theirs[their_name], named[our_name]
            if source.shape != target.shape:
                msg = (
                    f"layer {index} {their_name} -> {our_name}: "
                    f"{tuple(source.shape)} against {tuple(target.shape)}"
                )
                raise ValueError(msg)
            owner, _, leaf = our_name.rpartition(".")
            ours.get_submodule(owner)._parameters[leaf] = source  # noqa: SLF001
        for our_name, (their_name, half) in PAIRFORMER_SPLIT.items():
            source, target = theirs[their_name], named[our_name]
            rows = target.shape[0]
            if source.shape != (2 * rows, target.shape[1]):
                msg = (
                    f"layer {index} {their_name} is not two {tuple(target.shape)} "
                    f"blocks: {tuple(source.shape)}"
                )
                raise ValueError(msg)
            owner, _, leaf = our_name.rpartition(".")
            holder = ours.get_submodule(owner)
            del holder._parameters[leaf]  # noqa: SLF001
            setattr(holder, leaf, source[half * rows : (half + 1) * rows])


def _on_meta(build: Callable[[], torch.nn.Module]) -> torch.nn.Module:
    """Build a stack whose tensors are all meta, for :func:`_tie` to replace.

    The blocks are only a place to hang upstream's parameters, and drawing the trunk's
    170 M of them to throw away costs seconds (the engine's truncated normal is
    scipy's). Built on the meta device there is nothing to draw.
    """
    with torch.device("meta"):
        return build()


def _left_on_meta(stack: torch.nn.Module) -> list[str]:
    """Every tensor of ``stack`` -- the split views included -- still on meta."""
    left = [
        name
        for name, tensor in (*stack.named_parameters(), *stack.named_buffers())
        if tensor.device.type == "meta"
    ]
    for index, block in enumerate(stack.pairformer_blocks):
        for our_name in PAIRFORMER_SPLIT:
            owner, _, leaf = our_name.rpartition(".")
            held = getattr(block.get_submodule(owner), leaf, None)
            if held is None or held.device.type == "meta":
                left.append(f"pairformer_blocks.{index}.{our_name}")
    return sorted(left)


def engine_pairformer(
    module: torch.nn.Module, *, backend: str = "auto"
) -> torch.nn.Module:
    """The engine stack for upstream's ``PairformerModule``, sharing its parameters.

    ``module``: Boltz-1's ``pairformer_module`` (the trunk's or the confidence
    module's), compiled or not. Every whole weight of the returned stack IS upstream's
    parameter object and every half of a fused projection is a view of one, so the
    release's weights are what runs, nothing is copied, and a gradient reaches
    upstream's own tensors. A leaf either module has and the other does not raises.
    ``backend``: ``"auto"`` is :func:`backend_for_this_gpu`, else an engine backend.
    """
    from foldjet_engine.modules.pairformer import Pairformer, PairformerConfig

    layers = _layers(module)
    if not layers:
        msg = "upstream's PairformerModule has no layer"
        raise ValueError(msg)
    _uniform(layers)
    chosen = backend_for_this_gpu() if backend == "auto" else backend
    config = PairformerConfig(
        n_block=len(layers),
        p_drop=0.0,  # the design loop runs the model in eval: no live dropout
        model="boltz2",  # Boltz-1 keeps the layout Boltz-2 kept
        **_shape(layers),
    )
    stack = _on_meta(lambda: Pairformer(config, master_weights=True, backend=chosen))
    _tie(stack, layers)
    left = _left_on_meta(stack)
    if left:
        msg = f"the engine Pairformer stack kept nothing for {left}"
        raise ValueError(msg)
    return stack


def _engine_forward(
    stack: torch.nn.Module, dtype: torch.dtype | None, bucket: int = BUCKET
):
    """Upstream's ``forward(s, z, mask, pair_mask, chunk)`` on the engine's stack.

    Upstream takes a float token mask and the pair mask built from it; the engine's
    blocks take the token mask alone (``[B, L]`` bool) and build the pair mask
    themselves, so the pair mask is checked against the token mask instead of used.
    ``dtype`` is the activation dtype the backend's kernels take (bf16 for ``"cuda"``):
    the cast is part of the graph, so the backward returns upstream's own dtype and
    the gradients land fp32 on upstream's fp32 parameters. ``bucket`` is what the
    tokens are padded up to (:data:`BUCKET`, :data:`_BUCKETS`).
    """

    def forward(s, z, mask, pair_mask=None, chunk_size_tri_attn=None):  # noqa: ANN001, ANN202
        del chunk_size_tri_attn  # the torch path's own memory knob
        token = mask > 0 if mask.dtype != torch.bool else mask
        if token.dim() != _MASK_DIMS or token.shape[-1] != z.shape[-2]:
            msg = (
                f"token mask {tuple(mask.shape)} does not go with the pair "
                f"{tuple(z.shape)}"
            )
            raise ValueError(msg)
        outer = (*token.shape, token.shape[-1])
        if pair_mask is not None and tuple(pair_mask.shape) != outer:
            msg = (
                f"pair mask {tuple(pair_mask.shape)} is not the token mask's "
                f"outer product {outer}"
            )
            raise ValueError(msg)
        length = z.shape[-2]
        padded = -length % bucket
        single, pair = s, z
        if dtype is not None:
            single, pair = single.to(dtype), pair.to(dtype)
        if padded:
            # the fused blocks run whole tiles: the tokens are padded up to a tile and
            # the padding masked out, as the folding path pads its buckets
            single = torch.nn.functional.pad(single, (0, 0, 0, padded))
            pair = torch.nn.functional.pad(pair, (0, 0, 0, padded, 0, padded))
            token = torch.nn.functional.pad(token, (0, padded))
        if not stack.config.d_single:
            # a pair-only stack (``no_update_s``) leaves the single where it was,
            # which is what upstream's layer does when it skips its single track
            out_pair = stack(pair, token)
            return s, out_pair[:, :length, :length].to(z.dtype)
        out_pair, out_single = stack(pair, token, single)
        out_pair = out_pair[:, :length, :length]
        out_single = out_single[:, :length]
        return out_single.to(s.dtype), out_pair.to(z.dtype)

    return forward


#: What a token mask holds: ``(B, L)``.
_MASK_DIMS = 2

#: The stacks :func:`connect` moves: ``name -> where the module sits under the model``.
_PARTS = {
    "trunk": ("pairformer_module",),
    "confidence": ("confidence_module", "pairformer_module"),
}

#: The names :func:`connect` takes.
PARTS = tuple(_PARTS)


@contextlib.contextmanager
def connect(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
) -> Iterator[dict[str, int]]:
    """Run ``model``'s Pairformer stacks on the engine for the duration.

    ``model``: BoltzDesign1's ``Boltz1`` (``get_boltz_model``). ``parts``: which of
    :data:`PARTS` to move (all of them by default; ``"confidence"`` is the stack the
    hallucination loop's confidence losses backpropagate through, and is idle under
    ``disconnect_pairformer``). Yields ``{part: blocks moved}``. The module objects
    stay upstream's (their parameters, their place in the model): only the ``forward``
    the trunk calls is the engine's, so upstream's embedder, MSA module, diffusion
    module, losses and optimiser are untouched.
    """
    wanted = list(PARTS) if parts is None else list(parts)
    unknown = sorted(set(wanted) - set(PARTS))
    if unknown:
        msg = f"BoltzDesign1 has no part {unknown}; known: {list(PARTS)}"
        raise ValueError(msg)
    moved: dict[str, int] = {}
    restore: list[tuple[torch.nn.Module, object]] = []
    try:
        for name in wanted:
            module: torch.nn.Module | None = model
            for step in _PARTS[name]:
                module = getattr(module, step, None)
                if module is None:
                    break
            if module is None:
                continue  # a release without that stack (confidence_prediction off)
            inner = getattr(module, "_orig_mod", module)
            stack = engine_pairformer(module, backend=backend)
            chosen = backend_for_this_gpu() if backend == "auto" else backend
            restore.append((inner, inner.forward))
            inner.forward = _engine_forward(
                stack, _DTYPES.get(chosen), _BUCKETS.get(chosen, BUCKET)
            )
            moved[name] = len(stack.pairformer_blocks)
        yield moved
    finally:
        for module, original in restore:
            module.forward = original
