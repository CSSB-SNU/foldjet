"""The AF3-lineage modules, from a release's tensor names to FoldJet's records.

The releases share module structure and differ in leaf names (and in whether
a gated projection is fused). A family describes its leaf names once, with
the ``*Names`` dataclasses here, and each function maps one module: it reads
the tensors under ``prefix`` and returns ``{"sub/param": array}`` relative to
the module's record scope. Head counts are read off the release (the
pair-bias projection has one output per head), never assumed.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from foldjet.models.checkpoints.converters.tensors import (
    State,
    f32,
    get,
    glu_concatenated,
    glu_interleaved,
    heads_first,
    heads_last,
    join,
    linear,
)


def layer_norm(
    state: State, prefix: str, scope: str, *, offset: bool = True
) -> dict[str, np.ndarray]:
    """``LayerNorm`` -> ``scope/scale`` (+ ``scope/offset``)."""
    out = {f"{scope}/scale": get(state, join(prefix, "weight"))}
    if offset:
        out[f"{scope}/offset"] = get(state, join(prefix, "bias"))
    return out


def dense(state: State, prefix: str, scope: str) -> dict[str, np.ndarray]:
    """Map a bias-free ``Linear`` to ``scope/weights``."""
    return {f"{scope}/weights": linear(get(state, join(prefix, "weight")))}


def dense_bias(state: State, prefix: str, scope: str) -> dict[str, np.ndarray]:
    """Map a ``Linear`` with bias to ``scope/weights`` and ``scope/bias``."""
    return {
        **dense(state, prefix, scope),
        f"{scope}/bias": get(state, join(prefix, "bias")),
    }


def _heads(state: State, name: str) -> int:
    """Head count: the output width of a per-head projection."""
    return int(get(state, name).shape[0])


# --- trunk ------------------------------------------------------------------


@dataclass(frozen=True)
class TransitionNames:
    """A SwiGLU transition: norm, up projection, down projection.

    ``up`` names one fused ``[a | b]`` linear, or the two halves ``(a, b)``.
    """

    norm: str = "layer_norm"
    up: str | tuple[str, str] = "linear"
    down: str = "linear_o"


def transition(state: State, prefix: str, names: TransitionNames) -> dict:
    """Transition -> ``input_layer_norm``, ``transition1``, ``transition2``."""
    p = lambda leaf: join(prefix, leaf)
    out = layer_norm(state, p(names.norm), "input_layer_norm")
    if isinstance(names.up, tuple):
        a, b = (get(state, p(f"{leaf}.weight")) for leaf in names.up)
        out["transition1/weights"] = glu_concatenated(a, b)
    else:
        out.update(dense(state, p(names.up), "transition1"))
    out.update(dense(state, p(names.down), "transition2"))
    return out


@dataclass(frozen=True)
class TriangleNames:
    """A triangle multiplication.

    ``projection`` / ``gate`` name the fused ``[in -> 2 hidden]`` linears (stored
    in FoldJet's interleaved order already), or the split halves ``(a, b)``.
    """

    norm_in: str = "layer_norm_in"
    norm_out: str = "layer_norm_out"
    gate_out: str = "linear_g"
    out: str = "linear_z"
    projection: str | tuple[str, str] = "linear_ab_p"
    gate: str | tuple[str, str] = "linear_ab_g"


def triangle_multiplication(
    state: State, prefix: str, names: TriangleNames, *, outgoing: bool
) -> dict:
    """Triangle multiplication; the incoming one swaps the a / b halves."""
    p = lambda leaf: join(prefix, leaf)
    out = {
        **layer_norm(state, p(names.norm_in), "left_norm_input"),
        **layer_norm(state, p(names.norm_out), "center_norm"),
        **dense(state, p(names.gate_out), "gating_linear"),
        **dense(state, p(names.out), "output_projection"),
    }
    for scope, leaves in (("projection", names.projection), ("gate", names.gate)):
        if isinstance(leaves, tuple):
            a, b = (get(state, p(f"{leaf}.weight")) for leaf in leaves)
            if not outgoing:
                a, b = b, a
            out[f"{scope}/weights"] = glu_interleaved(a, b)
        else:
            out.update(dense(state, p(leaves), scope))
    return out


@dataclass(frozen=True)
class AttentionNames:
    """The q / k / v / gate / output linears of one attention, under ``module``.

    An empty ``module`` keeps the linears flat on the attention itself.
    """

    module: str = "mha"
    q: str = "linear_q"
    k: str = "linear_k"
    v: str = "linear_v"
    gate: str = "linear_g"
    out: str = "linear_o"

    def __call__(self, prefix: str, leaf: str) -> str:
        """Return the tensor name of ``leaf`` (e.g. ``self.q``) under ``prefix``."""
        return join(join(prefix, self.module) if self.module else prefix, leaf)


@dataclass(frozen=True)
class GridAttentionNames:
    """A triangle (grid) self-attention."""

    norm: str = "layer_norm"
    pair_bias: str = "linear"
    attention: AttentionNames = field(default_factory=AttentionNames)


def grid_attention(state: State, prefix: str, names: GridAttentionNames) -> dict:
    """Triangle attention -> ``act_norm``, projections, gating, output."""
    a = names.attention
    heads = _heads(state, join(prefix, f"{names.pair_bias}.weight"))
    out = {
        **layer_norm(state, join(prefix, names.norm), "act_norm"),
        **dense(state, join(prefix, names.pair_bias), "pair_bias_projection"),
        "q_projection/weights": heads_first(
            get(state, a(prefix, f"{a.q}.weight")), heads
        ),
        "k_projection/weights": heads_first(
            get(state, a(prefix, f"{a.k}.weight")), heads
        ),
        "v_projection/weights": heads_last(
            get(state, a(prefix, f"{a.v}.weight")), heads
        ),
        "gating_query/weights": get(state, a(prefix, f"{a.gate}.weight")),
        **dense(state, a(prefix, a.out), "output_projection"),
    }
    # Gate / output biases exist only in some releases (AF3's are bias-free).
    for leaf, scope in ((a.gate, "gating_query"), (a.out, "output_projection")):
        if a(prefix, f"{leaf}.bias") in state:
            out[f"{scope}/bias"] = get(state, a(prefix, f"{leaf}.bias"))
    return out


@dataclass(frozen=True)
class SingleAttentionNames:
    """The pair-biased single attention of a pairformer block."""

    norm: str = "layer_norm"
    pair_norm: str = "layer_norm_z"
    pair_bias: str = "linear_z"
    attention: AttentionNames = field(default_factory=AttentionNames)


def single_attention(state: State, prefix: str, names: SingleAttentionNames) -> dict:
    """Single attention -> the ``single_*`` records of a pairformer block."""
    a = names.attention
    heads = _heads(state, join(prefix, f"{names.pair_bias}.weight"))
    w = lambda leaf: get(state, a(prefix, f"{leaf}.weight"))
    out = {
        **layer_norm(state, join(prefix, names.pair_norm), "single_pair_logits_norm"),
        **dense(state, join(prefix, names.pair_bias), "single_pair_logits_projection"),
        **layer_norm(state, join(prefix, names.norm), "single_attention_layer_norm"),
        "single_attention_q_projection/weights": heads_last(w(a.q), heads),
        "single_attention_k_projection/weights": heads_last(w(a.k), heads),
        "single_attention_v_projection/weights": heads_last(w(a.v), heads),
        "single_attention_gating_query/weights": linear(w(a.gate)),
        "single_attention_transition2/weights": linear(w(a.out)),
    }
    q_bias = a(prefix, f"{a.q}.bias")
    if q_bias in state:
        out["single_attention_q_projection/bias"] = get(state, q_bias).reshape(
            heads, -1
        )
    return out


@dataclass(frozen=True)
class MsaAttentionNames:
    """MSA pair-weighted averaging (full tensor-name leaves, no shared module)."""

    norm: str = "layer_norm_m"
    pair_norm: str = "layer_norm_z"
    pair_bias: str = "linear_z"
    v: str = "mha.linear_v"
    gate: str = "mha.linear_g"
    out: str = "mha.linear_o"


def msa_attention(state: State, prefix: str, names: MsaAttentionNames) -> dict:
    """MSA pair-weighted averaging -> ``MSAAttention`` records."""
    p = lambda leaf: join(prefix, leaf)
    heads = _heads(state, p(f"{names.pair_bias}.weight"))
    return {
        **layer_norm(state, p(names.norm), "act_norm"),
        **layer_norm(state, p(names.pair_norm), "pair_norm"),
        **dense(state, p(names.pair_bias), "pair_logits"),
        "v_projection/weights": heads_last(get(state, p(f"{names.v}.weight")), heads),
        **dense(state, p(names.gate), "gating_query"),
        **dense(state, p(names.out), "output_projection"),
    }


@dataclass(frozen=True)
class OuterProductNames:
    """Outer product mean; ``out`` None: ``output_w`` / ``output_b`` are stored."""

    norm: str = "layer_norm"
    left: str = "linear_1"
    right: str = "linear_2"
    out: str | None = None


def outer_product_mean(state: State, prefix: str, names: OuterProductNames) -> dict:
    """Outer product mean; ``output_w`` / ``output_b`` sit at the module scope."""
    p = lambda leaf: join(prefix, leaf)
    out = {
        **layer_norm(state, p(names.norm), "layer_norm_input"),
        **dense(state, p(names.left), "left_projection"),
        **dense(state, p(names.right), "right_projection"),
    }
    if names.out is None:
        out["output_w"] = get(state, p("output_w"))
        out["output_b"] = get(state, p("output_b"))
    else:
        hidden = get(state, p(f"{names.left}.weight")).shape[0]
        w = get(state, p(f"{names.out}.weight"))  # [c_z, hidden * hidden]
        out["output_w"] = w.T.reshape(hidden, hidden, w.shape[0])
        out["output_b"] = get(state, p(f"{names.out}.bias"))
    return out


@dataclass(frozen=True)
class PairformerNames:
    """Leaf names of one pairformer-family block, by submodule."""

    transition: TransitionNames = field(default_factory=TransitionNames)
    triangle: TriangleNames = field(default_factory=TriangleNames)
    grid: GridAttentionNames = field(default_factory=GridAttentionNames)
    single: SingleAttentionNames = field(default_factory=SingleAttentionNames)
    msa: MsaAttentionNames = field(default_factory=MsaAttentionNames)
    outer_product: OuterProductNames = field(default_factory=OuterProductNames)


def _nest(scope: str, params: dict) -> dict:
    return {f"{scope}/{key}": value for key, value in params.items()}


def pair_stack(state: State, prefix: str, names: PairformerNames) -> dict:
    """Map the pair updates of a pairformer, template or MSA block."""
    p = lambda leaf: join(prefix, leaf)
    tri = names.triangle
    return {
        **_nest(
            "triangle_multiplication_outgoing",
            triangle_multiplication(state, p("tri_mul_out"), tri, outgoing=True),
        ),
        **_nest(
            "triangle_multiplication_incoming",
            triangle_multiplication(state, p("tri_mul_in"), tri, outgoing=False),
        ),
        **_nest(
            "pair_attention1", grid_attention(state, p("tri_att_start"), names.grid)
        ),
        **_nest("pair_attention2", grid_attention(state, p("tri_att_end"), names.grid)),
        **_nest(
            "pair_transition", transition(state, p("pair_transition"), names.transition)
        ),
    }


def pairformer_block(
    state: State,
    prefix: str,
    names: PairformerNames,
    *,
    pair: str = "",
    single: str = "attention_pair_bias",
) -> dict:
    """Map a pairformer block: pair stack under ``prefix.pair``, then single track."""
    out = pair_stack(state, join(prefix, pair) if pair else prefix, names)
    out.update(single_attention(state, join(prefix, single), names.single))
    out.update(
        _nest(
            "single_transition",
            transition(state, join(prefix, "single_transition"), names.transition),
        )
    )
    return out


# --- diffusion / atom transformers ------------------------------------------


@dataclass(frozen=True)
class AdaptiveNormNames:
    """Adaptive LayerNorm: ``sigmoid(scale(s)) * norm(x) + bias(s)``."""

    norm: str = "layer_norm_s"
    scale: str = "linear_s_gamma"
    bias: str = "linear_s_beta"


def adaptive_norm(
    state: State, prefix: str, names: AdaptiveNormNames, label: str = ""
) -> dict:
    """Adaptive LayerNorm -> ``{label}single_cond_{layer_norm,scale,bias}``."""
    p = lambda leaf: join(prefix, leaf)
    return {
        **layer_norm(
            state, p(names.norm), f"{label}single_cond_layer_norm", offset=False
        ),
        **dense_bias(state, p(names.scale), f"{label}single_cond_scale"),
        **dense(state, p(names.bias), f"{label}single_cond_bias"),
    }


@dataclass(frozen=True)
class DiffusionBlockNames:
    """One block of a diffusion / atom transformer (attention + gated transition)."""

    attention_block: str = "attention_pair_bias"
    adaptive: AdaptiveNormNames = field(default_factory=AdaptiveNormNames)
    #: The adaptive norm of a self-attention block, and the query / key-value
    #: norms of a cross-attention block, under ``attention_block``.
    self_norm: str = "adaptive_layer_norm"
    query_norm: str = "adaptive_layer_norm_q"
    key_norm: str = "adaptive_layer_norm_k"
    attention: AttentionNames = field(default_factory=AttentionNames)
    #: The attention output's gate, under ``attention_block``.
    output_gate: str = "linear_s"
    transition: str = "single_transition"
    transition_norm: str = "adaptive_layer_norm"
    transition_up: str | tuple[str, str] = "linear_a"
    transition_down: str = "linear_b"
    transition_gate: str = "linear_s"
    #: Per-block pair input (norm, bias projection) under ``attention_block``,
    #: or None where one pair norm serves the whole stack.
    pair_norm: str | None = None
    pair_bias: str = "linear_z"


def diffusion_block(
    state: State,
    prefix: str,
    names: DiffusionBlockNames,
    label: str,
    *,
    cross: bool,
) -> dict:
    """Map one diffusion-transformer block; all but the pair input carry ``label``."""
    block = join(prefix, names.attention_block)
    a = names.attention
    heads = _heads(state, join(block, f"{names.pair_bias}.weight"))
    w = lambda leaf: get(state, a(block, f"{leaf}.weight"))
    out: dict[str, np.ndarray] = {}
    if names.pair_norm is not None:
        out.update(
            layer_norm(
                state,
                join(block, names.pair_norm),
                "pair_input_layer_norm",
                offset=False,
            )
        )
        out.update(dense(state, join(block, names.pair_bias), "pair_logits_projection"))
    if cross:
        out.update(
            adaptive_norm(
                state, join(block, names.query_norm), names.adaptive, f"{label}q"
            )
        )
        out.update(
            adaptive_norm(
                state, join(block, names.key_norm), names.adaptive, f"{label}k"
            )
        )
    else:
        out.update(
            adaptive_norm(state, join(block, names.self_norm), names.adaptive, label)
        )
    out[f"{label}q_projection/weights"] = heads_last(w(a.q), heads)
    out[f"{label}q_projection/bias"] = get(state, a(block, f"{a.q}.bias")).reshape(
        heads, -1
    )
    out[f"{label}k_projection/weights"] = heads_last(w(a.k), heads)
    out[f"{label}v_projection/weights"] = heads_last(w(a.v), heads)
    out[f"{label}gating_query/weights"] = linear(w(a.gate))
    out[f"{label}transition2/weights"] = linear(w(a.out))
    out.update(
        dense_bias(state, join(block, names.output_gate), f"{label}adaptive_zero_cond")
    )
    out.update(
        conditioned_transition(state, join(prefix, names.transition), names, label)
    )
    return out


def conditioned_transition(
    state: State, prefix: str, names: DiffusionBlockNames, label: str
) -> dict:
    """Map the gated transition of a diffusion block to ``{label}ffw_*``."""
    p = lambda leaf: join(prefix, leaf)
    ffw = f"{label}ffw_"
    out = adaptive_norm(state, p(names.transition_norm), names.adaptive, ffw)
    if isinstance(names.transition_up, tuple):
        a, b = (get(state, p(f"{leaf}.weight")) for leaf in names.transition_up)
        out[f"{ffw}transition1/weights"] = glu_concatenated(a, b)
    else:
        out.update(dense(state, p(names.transition_up), f"{ffw}transition1"))
    out.update(dense(state, p(names.transition_down), f"{ffw}transition2"))
    out.update(dense_bias(state, p(names.transition_gate), f"{ffw}adaptive_zero_cond"))
    return out


def stacked_pair_bias(state: State, prefix: str, count: int, leaf: str) -> np.ndarray:
    """Stack the pair-bias projections of a shared-norm stack: ``[c, n, heads]``."""
    return np.stack(
        [linear(get(state, f"{prefix}.{i}.{leaf}.weight")) for i in range(count)],
        axis=1,
    )


__all__ = [
    "AdaptiveNormNames",
    "AttentionNames",
    "DiffusionBlockNames",
    "GridAttentionNames",
    "MsaAttentionNames",
    "OuterProductNames",
    "PairformerNames",
    "SingleAttentionNames",
    "TransitionNames",
    "TriangleNames",
    "adaptive_norm",
    "conditioned_transition",
    "dense",
    "dense_bias",
    "diffusion_block",
    "f32",
    "grid_attention",
    "layer_norm",
    "msa_attention",
    "outer_product_mean",
    "pair_stack",
    "pairformer_block",
    "single_attention",
    "stacked_pair_bias",
    "transition",
    "triangle_multiplication",
]
