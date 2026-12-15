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

The tying, the backend choice, the bucket and the ``connect`` contextmanager itself are
:mod:`foldjet.design.connector`, the contract every design connector shares; what is
here is BoltzDesign1's own: the leaf maps, the mask note above, and the bf16 route a
step's backward takes.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

from foldjet.design import connector

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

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

#: Boltz's fused gated projections, in rows: ``theirs -> (ours left, ours right)``.
#: ``p_in`` / ``g_in`` are ``Linear(c, 2c)`` and upstream splits the product with
#: ``torch.chunk(x, 2, dim=-1)``, so the first ``d_hidden`` rows are the left factor
#: (``a``, ``bikd``) and the second the right (``b``, ``bjkd``).
_TRIMUL_PACKED = {
    "p_in.weight": ("to_left.weight", "to_right.weight"),
    "g_in.weight": ("to_left_gate.weight", "to_right_gate.weight"),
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


#: The pair track's leaves of one ``PairformerLayer`` (whole tensors).
PAIR_TRACK = {
    **connector.under("tri_mul_out", _TRIMUL, "tri_multi_outgoing"),
    **connector.under("tri_mul_in", _TRIMUL, "tri_multi_incoming"),
    **connector.under("tri_att_start", _TRIATTN, "tri_atten_starting"),
    **connector.under("tri_att_end", _TRIATTN, "tri_atten_ending"),
    **connector.under("transition_z", _TRANSITION, "transition_pair"),
}

#: The single track's leaves, added when the layer has one (``no_update_s`` off).
SINGLE_TRACK = {
    **connector.under("attention", _SINGLE_ATTENTION, "single_attention"),
    **connector.under("transition_s", _TRANSITION, "single_transition"),
}

#: Every leaf of a full ``PairformerLayer`` that is one whole tensor on both sides.
PAIRFORMER_BLOCK = {**PAIR_TRACK, **SINGLE_TRACK}

#: The fused projections of both triangle multiplications, as the tie reads them:
#: ``theirs -> (the engine's halves, in row order)``.
PAIRFORMER_PACKED = {
    f"{theirs}.{leaf}": tuple(f"{ours}.{half}" for half in halves)
    for theirs, ours in (
        ("tri_mul_out", "tri_multi_outgoing"),
        ("tri_mul_in", "tri_multi_incoming"),
    )
    for leaf, halves in _TRIMUL_PACKED.items()
}

#: The same, the other way round: ``ours -> (theirs, which half)``.
PAIRFORMER_SPLIT = {
    ours: (theirs, half)
    for theirs, halves in PAIRFORMER_PACKED.items()
    for half, ours in enumerate(halves)
}


def _leaves(*, single_track: bool) -> connector.Leaves:
    """One layer's leaves: its tracks' whole tensors, its fused projections as views.

    A view is not a leaf, so the halves are hung as plain attributes
    (``as_parameter`` off): a hallucination step descends this stack's gradients, an
    optimiser over it must see no non-leaf, and autograd carries each half's gradient
    back onto upstream's fused tensor through the slice.
    """
    return connector.Leaves(
        PAIRFORMER_BLOCK if single_track else PAIR_TRACK,
        packed=PAIRFORMER_PACKED,
        # DROPPED is the single attention's: a pair-only layer has no such leaf either
        absorbed=DROPPED if single_track else (),
        as_parameter=False,
    )


#: Tokens are padded up to a multiple of this before the stack. A design job's lengths
#: are short, so the design bucket is 64, and the H100 TriMul training path no longer
#: argues with that: the engine grew a row-padded route that pads the key axis to its
#: own granule (128) inside the kernel instead of turning the call away.
BUCKET = connector.BUCKET

#: But Boltz-1's Pairformer has a **single** track, and the H100
#: ``AttentionPairBias`` kernel takes whole tiles of 128 tokens with no padded route of
#: its own ("L 192: a multiple of 128 only", measured 2026-12-14 at L 150 and 192), so
#: a stack with single attention in it buckets to 128 and only a pair-only stack --
#: ef2inv's trunk, where ``d_single = 0`` -- gets the design bucket. Raising this to
#: 64 is one line here once that kernel takes a ragged length.
SINGLE_TRACK_BUCKET = connector.GRANULE

#: CUDA capability -> the engine backend of the blocks, and the dtype its kernels take.
#: The same table :mod:`foldjet.design.pxdesign` keeps: the cards these blocks were
#: measured on. The H100 Pairformer kernels are bf16, forward and backward.
_BACKENDS = {(9, 0): "cuda"}

#: The activation dtype each backend's kernels take (``None``: the caller's own).
_DTYPES = {"cuda": torch.bfloat16, "triton": torch.bfloat16}


def backend_for_this_gpu() -> str:
    """The engine backend measured for the visible card (H100)."""
    return connector.backend_for_gpu(
        _BACKENDS, blocks="Pairformer blocks", kind="Pairformer backend"
    )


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


def _left_on_meta(stack: torch.nn.Module) -> list[str]:
    """Every tensor of ``stack`` -- the split views included -- still on meta."""
    return connector.left_on_meta(
        stack,
        blocks=stack.pairformer_blocks,
        leaves=_leaves(single_track=True),
        prefix="pairformer_blocks.",
    )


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
    leaves = _leaves(single_track=not layers[0].no_update_s)
    stack = connector.on_meta(
        lambda: Pairformer(config, master_weights=True, backend=chosen)
    )
    connector.tie(
        stack.pairformer_blocks,
        layers,
        leaves,
        upstream_is="a Boltz-1 PairformerLayer",
        engine_is="Pairformer",
        unit="layer",
    )
    return connector.real(
        stack,
        "Pairformer",
        blocks=stack.pairformer_blocks,
        leaves=leaves,
        prefix="pairformer_blocks.",
    )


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
    tokens are padded up to (:data:`BUCKET`).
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
        # the fused blocks run whole tiles: the tokens are padded up to a tile and the
        # padding masked out, as the folding path pads its buckets
        ready = connector.cast_and_pad(
            z,
            token,
            # a pair-only stack (``no_update_s``) leaves the single where it was,
            # which is what upstream's layer does when it skips its single track
            s if stack.config.d_single else None,
            dtype=dtype,
            multiple=bucket,
        )
        if not stack.config.d_single:
            out_pair = stack(ready.pair, ready.mask)
            return s, out_pair[:, :length, :length].to(z.dtype)
        out_pair, out_single = stack(ready.pair, ready.mask, ready.single)
        out_pair = out_pair[:, :length, :length]
        out_single = out_single[:, :length]
        return out_single.to(s.dtype), out_pair.to(z.dtype)

    return forward


#: What a token mask holds: ``(B, L)``.
_MASK_DIMS = 2


def _install(stack: torch.nn.Module, upstream: torch.nn.Module):  # noqa: ANN202
    """The forward for ``stack``, in the dtype and the bucket its backend takes.

    The bucket is the stack's, not the backend's: a Boltz-1 layer that updates the
    single track carries an ``AttentionPairBias``, whose H100 kernel takes whole tiles
    of 128 (:data:`SINGLE_TRACK_BUCKET`); without one, the design bucket of 64 is
    enough, because every other kernel here pads a ragged length itself.
    """
    layers = _layers(upstream)
    single_track = bool(layers) and not layers[0].no_update_s
    kernels = stack.backend in _DTYPES
    bucket = SINGLE_TRACK_BUCKET if single_track and kernels else BUCKET
    return _engine_forward(stack, _DTYPES.get(stack.backend), bucket)


#: The stacks :func:`connect` moves, each on :func:`engine_pairformer`.
_PARTS = (
    connector.Part("trunk", ("pairformer_module",), engine_pairformer, _install),
    connector.Part(
        "confidence",
        ("confidence_module", "pairformer_module"),
        engine_pairformer,
        _install,
    ),
)

#: The names :func:`connect` takes.
PARTS = connector.names(_PARTS)


def connect(
    model: torch.nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
) -> contextlib.AbstractContextManager[dict[str, int]]:
    """Run ``model``'s Pairformer stacks on the engine for the duration.

    ``model``: BoltzDesign1's ``Boltz1`` (``get_boltz_model``). ``parts``: which of
    :data:`PARTS` to move (all of them by default; ``"confidence"`` is the stack the
    hallucination loop's confidence losses backpropagate through, and is idle under
    ``disconnect_pairformer``). Yields ``{part: blocks moved}``. The module objects
    stay upstream's (their parameters, their place in the model): only the ``forward``
    the trunk calls is the engine's, so upstream's embedder, MSA module, diffusion
    module, losses and optimiser are untouched.
    """
    return connector.connected(
        model,
        _PARTS,
        parts=parts,
        backend=backend,
        upstream="BoltzDesign1",
    )


# --------------------------------------------------------------------------------
# loading the release's weights
# --------------------------------------------------------------------------------
#: The initialisers ``boltz.model.layers.initialize`` offers. Every one of them ends in
#: ``trunc_normal_init_``, which draws ``scipy.stats.truncnorm.rvs`` on the host, one
#: call a tensor, and copies the result in.
_INITIALISERS = (
    "trunc_normal_init_",
    "lecun_normal_init_",
    "he_normal_init_",
    "glorot_uniform_init_",
    "final_init_",
    "gating_init_",
    "normal_init_",
    "ipa_point_weights_init_",
)


@contextlib.contextmanager
def without_random_init() -> Iterator[list[str]]:
    """Turn Boltz-1's weight initialisers into no-ops while a checkpoint is loaded.

    ``Boltz1.load_from_checkpoint`` constructs the model and *then* loads the state
    dict over it, so every parameter the release ships is drawn twice: once by
    ``boltz.model.layers.initialize`` and once from the file. The first draw is the
    expensive one -- ``trunc_normal_init_`` goes out to ``scipy.stats.truncnorm.rvs``
    on the host for each of a 48-block Pairformer's matrices -- and it is thrown away
    a moment later.

    A design run pays it before its first step, in the release's own loader and in
    anything else that calls it, so this is not a harness artefact. Inside this
    context the initialisers return without drawing, and what the parameters hold
    until the checkpoint lands is ``torch.nn.Linear``'s own initialisation.

    Yields the names it silenced. It is only safe around a load that covers the
    parameters those initialisers would have set -- which is what the loader does
    here, and the reason the saving is free: use it around
    ``Boltz1.load_from_checkpoint``, never around building a model to train.
    """
    from boltz.model.layers import initialize  # noqa: PLC0415

    silenced = []
    with contextlib.ExitStack() as stack:
        for name in _INITIALISERS:
            if not hasattr(initialize, name):
                continue
            stack.enter_context(_as_noop(initialize, name))
            silenced.append(name)
        yield silenced


@contextlib.contextmanager
def _as_noop(module: object, name: str) -> Iterator[None]:
    """Replace ``module.name`` with a function that does nothing, for the duration."""
    original = getattr(module, name)
    setattr(module, name, lambda *_args, **_kwargs: None)
    try:
        yield
    finally:
        setattr(module, name, original)


# --------------------------------------------------------------------------------
# the shared loop's predictor
# --------------------------------------------------------------------------------
def predictor(
    model: torch.nn.Module,
    *,
    binder_rows: torch.Tensor | None = None,
    checkpoint_recycles: bool = True,
) -> object:
    """Give Boltz-1 the interface the shared hallucination loop folds with.

    BoltzDesign1's shipped ``distogram_only`` default calls ``Boltz1.get_distogram``
    (``model.py`` l.255), not ``get_distogram_confidence``: the input embedder, then
    ``recycling_steps + 1`` rounds of [MSA module, 48-block Pairformer], then the
    distogram head. So the prediction a step reads is one head, and this is the
    statement between the loop's ``[L, 33]`` and it.

    The loop's ``[L, spec.width]`` is **already** Boltz-1's vocabulary -- the
    ``boltzdesign1`` spec row carries ``alphabet="XXARNDCQEGHILKMFPSTWYV-"`` and
    ``width=33``, and the loop concatenates the target's one-hot itself -- so what
    upstream's ``update_sequence`` does with ``batch['res_type']`` is the assignment
    here, with no mask: there is nothing to blend, the target's rows are one-hot
    already.

    ``binder_rows``: a bool ``[L]`` over the designed chain. Upstream refreshes the
    single MSA row and the binder's profile from the new sequence every step
    (``boltzdesign_utils`` l.794-798), both detached, and that is a feature of the
    predictor, not of the descent -- so it happens here. Left out, the batch's own
    ``msa`` and ``profile`` are passed through untouched, which is what a release with
    a real MSA wants.

    ``feats`` is upstream's own batch and is written in place, as upstream writes it.
    """
    from foldjet.design.readout import Prediction  # noqa: PLC0415

    # a boolean-mask index is a ``nonzero`` and so a host synchronisation, which a CUDA
    # graph refuses; the rows are a fixed set, so they are resolved to indices once, here
    rows = (
        binder_rows.nonzero(as_tuple=True)[0]
        if binder_rows is not None and binder_rows.dtype == torch.bool
        else binder_rows
    )

    def fold(
        feats: dict[str, torch.Tensor],
        *,
        soft_sequence: torch.Tensor,
        num_recycles: int = 0,
    ) -> Prediction:
        res_type = soft_sequence.unsqueeze(0)
        feats["res_type"] = res_type
        if rows is not None:
            msa = feats["msa"].clone()
            msa[:, 0, :, :] = res_type.detach()
            feats["msa"] = msa
            profile = feats["profile"].clone()
            profile[:, rows, :] = (
                msa[:, 0, rows, :].float().mean(dim=1, keepdim=True)
            )
            feats["profile"] = profile
        model.predict_args = {
            **getattr(model, "predict_args", {}),
            "recycling_steps": num_recycles,
        }
        # get_distogram returns (dict_out, s, z, s_inputs); the trunk tensors are the
        # confidence stack's inputs and a distogram-only step does not read them
        if checkpoint_recycles and num_recycles > 0:
            return Prediction(
                distogram_logits=_distogram_checkpointed(model, feats, num_recycles)[0]
            )
        out, _s, _z, _s_inputs = model.get_distogram(feats)
        return Prediction(distogram_logits=out["pdistogram"][0])

    return fold


def _distogram_checkpointed(
    model: torch.nn.Module, feats: dict[str, torch.Tensor], recycles: int
) -> torch.Tensor:
    """``Boltz1.get_distogram`` with each recycling round checkpointed.

    Upstream (``model.py`` l.255-311) runs ``recycling_steps + 1`` rounds of
    [recycle projections, MSA module, Pairformer] under ``set_grad_enabled(True)`` and
    never detaches between them, so the gradient reaches the sequence through **every**
    round -- which is what BoltzDesign1 descends. Kept as it is, four rounds hold four
    times the activations and do not fit 80 GB at 224 tokens. This is the same function
    with ``torch.utils.checkpoint`` around the round: the backward recomputes one round
    at a time, so the activations of one round are live instead of four, and the
    numbers are the same ones (the round is deterministic in eval).
    """
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

    with torch.set_grad_enabled(True):
        s_inputs = model.input_embedder(feats)
        s_init = model.s_init(s_inputs)
        z_init = (
            model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
        )
        z_init = z_init + model.rel_pos(feats)
        z_init = z_init + model.token_bonds(feats["token_bonds"].float())
        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]

        def one_round(
            s: torch.Tensor,
            z: torch.Tensor,
            s_init: torch.Tensor,
            z_init: torch.Tensor,
            s_inputs: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            s = s_init + model.s_recycle(model.s_norm(s))
            z = z_init + model.z_recycle(model.z_norm(z))
            if not model.no_msa:
                z = z + model.msa_module(z, s_inputs, feats)
            stack = model.pairformer_module
            if model.is_pairformer_compiled and not model.training:
                stack = stack._orig_mod  # noqa: SLF001
            return stack(s, z, mask=mask, pair_mask=pair_mask)

        for _ in range(recycles + 1):
            s, z = checkpoint(one_round, s, z, s_init, z_init, s_inputs, use_reentrant=False)
        return model.distogram_module(z)
