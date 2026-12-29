"""AlphaFold2-Multimer's pair, MSA and structure-module operations on the engine.

:func:`connect` runs the port's own modules (:mod:`foldjet.design.af2.model`) on
:mod:`foldjet_engine`'s AlphaFold 2 variants for the duration of a context and puts
upstream's ``forward`` back at the end. Nothing is copied: every engine leaf IS
OpenFold's own ``Parameter`` object, or a contiguous row view of one where OpenFold
packs several of the engine's matrices into a fused projection
(:class:`~foldjet.design.connector.Leaves`), so a design loop that swaps released
parameter sets into the module (:class:`~foldjet.design.af2.model.AF2ParamBank`) keeps
running what it loaded, without re-connecting.

What moves, and where the seam is cut (:mod:`foldjet.design.af2.pair_ops`,
:mod:`foldjet.design.af2.msa_ops`):

* **the three pair stacks** -- the 48 Evoformer blocks, the 4 extra-MSA blocks and the
  2 template-pair blocks. The five pair operations of one block are swapped together,
  as one :class:`_PairOps`, because the engine's modules carry AlphaFold's residual and
  its row / column dropout themselves: the block's residual chain then stays in the
  kernels' dtype and the cast happens once per block rather than once per operation.
  The Evoformer and extra-MSA blocks hold the five in a ``PairStack``; a template block
  holds them directly and loops over the templates, so there are two wrappers and one
  leaf map.
* **the outer product mean** of every Evoformer and extra-MSA block -- the one operation
  that reads the MSA and writes the pair. Upstream's block adds the result itself
  (``z = z + opm(m)``), so the engine's module is asked for the raw outer product
  (``residual=None``) and nothing here owns a residual. It runs the engine's ``pytorch``
  backend with fp32 masters under a bf16 activation, which is where its speed comes
  from, not from a kernel: :func:`opm_backend_for` says why.
* **the two MSA attentions** of every Evoformer and extra-MSA block, *when a kernel
  serves them*. These are swapped
  one at a time, because AlphaFold's own ``dropout_wrapper`` sits between them and
  their residual: the wrapper hands back ``engine(m) - m``, the update OpenFold's block
  expects, which is exact (Sterbenz) at the depths a design run has.
* **the structure module's InvariantPointAttention**, which returns an update already.

**Backends are chosen per module from the call, not from the card.** The card decides
only whether an engine kernel is reachable at all (:func:`backend_for_this_gpu`); which
operation takes it is :data:`PAIR_KERNEL_WIDTHS` for the pair operations -- the widths
each family's H100 kernels serve -- and
:func:`~foldjet.design.af2.msa_ops.msa_backend_for` for the MSA attentions, which
answers ``"pytorch"`` at a design run's two rows whatever the card is. Today:

=================  ==========  ==========  ==========
operation          Evoformer   extra-MSA   template
=================  ==========  ==========  ==========
tri_mul_out / in   cuda        cuda        cuda
tri_att_start/end  cuda        cuda        cuda
pair_transition    cuda        cuda        cuda
outer_product_mean pytorch     pytorch     --
msa_att_row        cuda (<=4)  cuda (<=4)  --
msa_att_col        *upstream*  *upstream*  --
msa_transition     *upstream*  *upstream*  --
=================  ==========  ==========  ==========

``upstream`` means the module is not moved at all: at a design run's two rows no MSA
kernel is reachable, and the engine's reference measures slower than OpenFold's own
(:func:`_move_msa`). An explicit ``backend="pytorch"`` connect moves them anyway -- that
is the verification mode. (``msa_att_col`` and ``msa_transition`` of a shallow MSA have opt-in engine routes, off by default: :func:`shallow_msa_route`.)

The template stack's triangle multiplication used to be the one hole: the engine's H100
bias kernels already serve ``d_pair = d_hidden = 64`` as well as 128
(``trimul_h100.AF2_WIDTHS``) and only this table said 128. Where a call falls outside
a kernel's contract (e.g. a 64-wide training call with more than one template) the
engine module routes it to its reference itself. The MSA attentions flip by themselves,
from the depth, the day a design run has one.

A kernel backend computes in bfloat16, so a connected pair stack casts its block to
bf16 once, runs the five operations there and casts the result back to the dtype
upstream handed in; what that costs end to end is in ``docs/guides/DESIGN.md``. The
structure module's IPA kernels take the frames in fp32 and are given the caller's own
dtype unchanged.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
from typing import TYPE_CHECKING

import torch
from torch import nn

from foldjet.design import connector

from .msa_ops import OPM_OP, SHALLOW_ROW_MAX, iter_msa_ops, iter_msa_transitions, iter_opms, msa_backend_for
from .pair_ops import PAIR_OPS, iter_pair_owners

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, MutableMapping, Sequence

__all__ = [
    "PAIR_KERNEL_WIDTHS",
    "PARTS",
    "backend_for_this_gpu",
    "backend_modules",
    "connect",
    "opm_backend_for",
]

# --------------------------------------------------------------------------- backends

#: CUDA capability -> the engine backend AlphaFold 2's blocks were measured on. The
#: triangle attention, the triangle multiplication, the pair transition, the MSA
#: attentions and the IPA all carry H100 (sm_90a) CUDA kernels and nothing else: an
#: AF2 design run on another card raises here rather than falling back to the portable
#: Triton path, which on an H100 would be a bug and on another card is unmeasured.
_BACKENDS = {(9, 0): "cuda"}
_SHALLOW_MSA_ROWS = 128  # a row-attention MSA with fewer rows takes the shallow route

#: The pair widths each operation's engine kernels serve. **This is the one place a
#: kernel's arrival changes.** ``tri_mul_*`` serves 128 and 64: the H100 bias kernels
#: carry AlphaFold 2's four bias vectors at ``d_pair = d_hidden = 128`` (the Evoformer's
#: and the extra-MSA stack's width) and at 64 (the template pair stack's;
#: ``trimul_h100.AF2_WIDTHS``). The triangle attention (heads of 16 and of 32) and the
#: AF2 pair transition (any ``d`` a multiple of 64) serve both widths too.
PAIR_KERNEL_WIDTHS: dict[str, tuple[int, ...]] = {
    "tri_mul_out": (64, 128),
    "tri_mul_in": (64, 128),
    "tri_att_start": (64, 128),
    "tri_att_end": (64, 128),
    "pair_transition": (64, 128),
}

#: How a connected pair block adds AlphaFold's residual between its five operations.
#:
#: ``"engine"`` (the default): each engine module adds its own residual, so the whole
#: block -- the residual chain included -- runs in the kernels' dtype. That is what
#: costs the design gradient: the pair is a residual stream and every block rounds it
#: at the magnitude of ``|z|`` rather than of the update, which over 48 blocks is about
#: ``sqrt(48) * 2^-9`` (``docs/guides/DESIGN.md``).
#:
#: ``"fp32"``: keep the chain in float32 and add each operation's **update** into it,
#: which is the fix. :func:`_update` asks any module that takes ``residual=False`` for
#: its update directly -- rounded once, to the update's own magnitude -- and falls back
#: to ``engine(x) - x`` for one that does not yet, which recovers only what the kernel
#: already rounded. All three of the Evoformer's update-only modules
#: (:class:`TransitionAF2`, both :class:`TriangleMultiplicationAF2` and both
#: :class:`TriangleAttentionAF2`) take the keyword today, and the add itself is the
#: engine's :class:`StreamAddCast` -- the fp32 add, the transition's row mask and the
#: next operation's bf16 cast in one pass over ``[B, L, L, c_z]`` instead of three or
#: four. Per-module numbers are in ``docs/guides/DESIGN.md``.
RESIDUAL_MODES = ("engine", "fp32")

#: The parts :func:`connect` moves.
PARTS = (
    "evoformer",
    "extra_msa",
    "template",
    "outer_product_mean",
    "msa",
    "ipa",
)

#: The pair stacks among them.
PAIR_PARTS = ("evoformer", "extra_msa", "template")


def backend_for_this_gpu() -> str:
    """Give the engine backend AlphaFold 2's blocks were measured on (H100)."""
    return connector.backend_for_gpu(
        _BACKENDS, blocks="AlphaFold 2 blocks", kind="AlphaFold 2 block"
    )


def _resolve(backend: str) -> str:
    """``"auto"`` -> the visible card's backend; anything else is taken as given."""
    return backend_for_this_gpu() if backend == "auto" else backend


def pair_backends(
    c_z: int, backend: str, reference: Sequence[str] = ()
) -> dict[str, str]:
    """Which backend each of the five pair operations takes at pair width ``c_z``.

    Args:
        c_z: the stack's pair width (128 in the Evoformer and the extra-MSA stack, 64
            in the template pair stack).
        backend: the engine backend a kernel would run on (:func:`_resolve`'s answer);
            ``"pytorch"`` leaves every operation on the reference.
        reference: operation names held on the ``pytorch`` reference even where a kernel
            serves them. For bisecting an accuracy result one family at a time: the
            port without kernels agrees with JAX to cosine 0.998, so holding one
            operation back says what that operation costs.

    Returns:
        ``{operation: backend}``, one entry per
        :data:`~foldjet.design.af2.pair_ops.PAIR_OPS`.

    """
    if backend == "pytorch":
        return dict.fromkeys(PAIR_OPS, "pytorch")
    return {
        name: backend
        if c_z in PAIR_KERNEL_WIDTHS[name] and name not in reference
        else "pytorch"
        for name in PAIR_OPS
    }


def opm_backend_for(d_msa: int, backend: str, rows: int = 1) -> str:  # noqa: ARG001
    """Return the backend the outer product mean takes (for ``d_msa`` and ``rows``).

    This is the choice at MSA width ``d_msa`` and depth ``rows``.

    ``backend`` (the H100 ``cuda``) for a SHALLOW MSA (1-4 rows: a design run has one or
    two) on an H100, ``"pytorch"`` otherwise. AlphaFold 2's outer product carries a bias
    on both projections and divides by the pair count AFTER the out-projection; the
    engine's deep-MSA kernels (S a multiple of 256, no such bias at ``d_msa`` 256) do
    not
    serve it, and at one or two rows they would spend almost all of their time on the
    [L, L, 1024] outer product anyway. The shallow-MSA route
    (``foldjet_engine.kernels.outer_product_mean.small_s``) folds the out-projection
    through the left factor (K = 32 S per pair instead of 1024), writes the update once,
    in float32, and runs its backward in two passes over the incoming gradient. Both
    widths (256 and 64) take it. The reference route stays the answer anywhere else, and
    it is what is left when the engine refuses a call.

    Args:
        d_msa: the stack's MSA width (256 in the Evoformer, 64 in the extra-MSA stack).
        backend: the engine backend a kernel would run on.
        rows: how many MSA rows the coming calls have (:func:`connect`'s ``msa_rows``).

    Returns:
        The engine backend this operation is built on.

    """
    if backend != "cuda" or rows > SMALL_S_MAX_ROWS:
        return "pytorch"
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return "pytorch"
    return backend


#: the deepest MSA the engine's shallow-MSA outer product mean takes
SMALL_S_MAX_ROWS = 4


# ------------------------------------------------------------------------ the leaf maps

#: One OpenFold ``TriangleAttention`` -> the engine's :class:`TriangleAttentionAF2`.
#: ``linear`` is the pair-bias projection (``feat_2d_weights``, no bias); ``mha`` is
#: AlphaFold's ``Attention``, whose gate and out-projection carry the ``gating_b`` /
#: ``output_b`` vectors the AF2 variant exists for. OpenFold's ``c_hidden`` is the
#: PER-HEAD width, so the engine's ``d_hidden`` is ``no_heads * c_hidden``.
_TRI_ATT = {
    "layer_norm.weight": "ln_pair.weight",
    "layer_norm.bias": "ln_pair.bias",
    "linear.weight": "to_bias.weight",
    "mha.linear_q.weight": "to_query.weight",
    "mha.linear_k.weight": "to_key.weight",
    "mha.linear_v.weight": "to_value.weight",
    "mha.linear_g.weight": "to_gate.weight",
    "mha.linear_g.bias": "to_gate.bias",
    "mha.linear_o.weight": "to_out.weight",
    "mha.linear_o.bias": "to_out.bias",
}

#: One OpenFold ``FusedTriangleMultiplicationOutgoing`` / ``...Incoming`` -> the
#: engine's :class:`TriangleMultiplicationAF2`, the leaves that map one to one. Every
#: AlphaFold-Multimer v3 block is the *fused* form (``fuse_projection_weights=True``
#: in OpenFold's multimer preset), so the four front matrices arrive as two
#: ``Linear(c_z, 2 * c_hidden)`` and are split below.
_TRI_MUL = {
    "layer_norm_in.weight": "ln_pair.weight",
    "layer_norm_in.bias": "ln_pair.bias",
    "layer_norm_out.weight": "ln_out.weight",
    "layer_norm_out.bias": "ln_out.bias",
    "linear_g.weight": "to_gate.weight",
    "linear_g.bias": "to_gate.bias",
    "linear_z.weight": "to_out.weight",
    "linear_z.bias": "to_out.bias",
}

#: The fused halves, in OpenFold's own row order. ``linear_ab_p`` and ``linear_ab_g``
#: are read as ``[a | b]`` (``ab[..., :c_hidden]`` and ``ab[..., c_hidden:]``), and
#: OpenFold's ``_combine_projections`` contracts ``a`` with ``b`` as ``sum_k a_ik b_jk``
#: outgoing and ``sum_k a_ki b_kj`` incoming -- which is the engine's ``to_left`` /
#: ``to_right`` in BOTH directions, with no exchange. (The engine's
#: ``load_af2_fused`` swaps the halves for the incoming direction because it reads
#: AlphaFold's *haiku* layout, whose incoming equation ``kjc,kic->ijc`` is the other
#: way round; OpenFold's converter has already undone that, and this map is tied to
#: OpenFold's computation, which is what the port is verified against.)
_TRI_MUL_PACKED = {
    "linear_ab_p.weight": ("to_left.weight", "to_right.weight"),
    "linear_ab_p.bias": ("to_left.bias", "to_right.bias"),
    "linear_ab_g.weight": ("to_left_gate.weight", "to_right_gate.weight"),
    "linear_ab_g.bias": ("to_left_gate.bias", "to_right_gate.bias"),
}

#: One OpenFold ``PairTransition`` -> the engine's :class:`TransitionAF2`. AlphaFold 2's
#: transition is a biased expand, a plain ReLU and a biased squeeze -- not the engine's
#: default SwiGLU -- so the map is one to one.
_TRANSITION = {
    "layer_norm.weight": "ln_in.weight",
    "layer_norm.bias": "ln_in.bias",
    "linear_1.weight": "expand.weight",
    "linear_1.bias": "expand.bias",
    "linear_2.weight": "squeeze.weight",
    "linear_2.bias": "squeeze.bias",
}


def _packed_under(prefix: str, packed: dict, ours: str) -> dict[str, tuple[str, ...]]:
    """:func:`~foldjet.design.connector.under` for a packed map."""
    return {
        f"{prefix}.{theirs}": tuple(f"{ours}.{name}" for name in names)
        for theirs, names in packed.items()
    }


#: One pair block's one-to-one leaves: OpenFold's ``PairStack`` (Evoformer, extra-MSA)
#: or ``TemplatePairStackBlock``, which hold the five operations under the same five
#: names, -> one :class:`_PairOps`.
PAIR_BLOCK: dict[str, str] = {
    **connector.under("tri_mul_out", _TRI_MUL, "tri_mul_out"),
    **connector.under("tri_mul_in", _TRI_MUL, "tri_mul_in"),
    **connector.under("tri_att_start", _TRI_ATT, "tri_att_start"),
    **connector.under("tri_att_end", _TRI_ATT, "tri_att_end"),
    **connector.under("pair_transition", _TRANSITION, "pair_transition"),
}

#: The packed projections of one pair block (the two fused fronts of each direction).
PAIR_BLOCK_PACKED: dict[str, tuple[str, ...]] = {
    **_packed_under("tri_mul_out", _TRI_MUL_PACKED, "tri_mul_out"),
    **_packed_under("tri_mul_in", _TRI_MUL_PACKED, "tri_mul_in"),
}

#: AlphaFold 2's ``Attention`` inside one MSA attention -> the engine's
#: :class:`_AF2MSAAttentionBase` leaves. ``linear_g`` / ``linear_o`` carry
#: ``gating_b`` / ``output_b``.
_MSA_ATTENTION = {
    "layer_norm_m.weight": "ln_msa.weight",
    "layer_norm_m.bias": "ln_msa.bias",
    "mha.linear_q.weight": "to_query.weight",
    "mha.linear_k.weight": "to_key.weight",
    "mha.linear_v.weight": "to_value.weight",
    "mha.linear_g.weight": "to_gate.weight",
    "mha.linear_g.bias": "to_gate.bias",
    "mha.linear_o.weight": "to_out.weight",
    "mha.linear_o.bias": "to_out.bias",
}

#: :class:`MSARowAttentionWithPairBias`: the shared attention plus the pair bias.
MSA_ROW: dict[str, str] = {
    **_MSA_ATTENTION,
    "layer_norm_z.weight": "ln_pair.weight",
    "layer_norm_z.bias": "ln_pair.bias",
    "linear_z.weight": "to_bias.weight",
}

#: :class:`MSAColumnAttention`: OpenFold wraps one plain ``MSAAttention`` in
#: ``_msa_att``; the engine's module is the attention itself.
MSA_COLUMN: dict[str, str] = {
    f"_msa_att.{theirs}": ours for theirs, ours in _MSA_ATTENTION.items()
}

#: :class:`MSAColumnGlobalAttention` (the extra-MSA stack's column attention): one
#: averaged query per residue against a single shared key / value head.
MSA_COLUMN_GLOBAL: dict[str, str] = {
    "layer_norm_m.weight": "ln_msa.weight",
    "layer_norm_m.bias": "ln_msa.bias",
    "global_attention.linear_q.weight": "to_query.weight",
    "global_attention.linear_k.weight": "to_key.weight",
    "global_attention.linear_v.weight": "to_value.weight",
    "global_attention.linear_g.weight": "to_gate.weight",
    "global_attention.linear_g.bias": "to_gate.bias",
    "global_attention.linear_o.weight": "to_out.weight",
    "global_attention.linear_o.bias": "to_out.bias",
}

#: OpenFold's ``OuterProductMean`` -> the engine's :class:`OuterProductMean`. Both
#: projections carry a bias (OpenFold's ``Linear`` default), which is the engine's
#: ``projection_bias=True``; the out-projection is ``c_hidden**2 -> c_z`` on both sides,
#: and the engine's product index is ``left * d_hidden + right``, OpenFold's
#: ``einsum("...bac,...dae->...bdce")`` reshaped -- the same order.
OPM: dict[str, str] = {
    "layer_norm.weight": "ln_msa.weight",
    "layer_norm.bias": "ln_msa.bias",
    "linear_1.weight": "to_left.weight",
    "linear_1.bias": "to_left.bias",
    "linear_2.weight": "to_right.weight",
    "linear_2.bias": "to_right.bias",
    "linear_out.weight": "to_out.weight",
    "linear_out.bias": "to_out.bias",
}

#: OpenFold's ``InvariantPointAttentionMultimer`` -> the engine's
#: :class:`InvariantPointAttention` (``variant="multimer"``). ``PointProjection`` holds
#: its matrix under ``.linear``, and its output index is
#: ``head * 3 * n_point + coordinate * n_point + point`` on both sides.
IPA: dict[str, str] = {
    "linear_q.weight": "to_q_scalar.weight",
    "linear_k.weight": "to_k_scalar.weight",
    "linear_v.weight": "to_v_scalar.weight",
    "linear_q_points.linear.weight": "to_q_point.weight",
    "linear_q_points.linear.bias": "to_q_point.bias",
    "linear_k_points.linear.weight": "to_k_point.weight",
    "linear_k_points.linear.bias": "to_k_point.bias",
    "linear_v_points.linear.weight": "to_v_point.weight",
    "linear_v_points.linear.bias": "to_v_point.bias",
    "linear_b.weight": "to_bias.weight",
    "linear_b.bias": "to_bias.bias",
    "head_weights": "trainable_point_weights",
    "linear_out.weight": "to_out.weight",
    "linear_out.bias": "to_out.bias",
}


# ------------------------------------------------------------------- the engine blocks


class _PairOps(nn.Module):
    """The five engine pair operations of one AlphaFold 2 block.

    A plain container: it holds the engine modules under
    :data:`~foldjet.design.af2.pair_ops.PAIR_OPS`' own names, so one
    :func:`~foldjet.design.connector.tie` per block maps the whole block at once and
    names any leaf either side has and the other has not. Each engine module carries
    AlphaFold's residual and its row / column dropout itself, which is why the five are
    swapped together.
    """

    def __init__(
        self, shapes: dict[str, int], backends: dict[str, str], p_drop: float
    ) -> None:
        """Build the five on the meta device; see :func:`_engine_pair_blocks`."""
        from foldjet_engine.modules.stream import StreamAddCast  # noqa: PLC0415
        from foldjet_engine.modules.transition import TransitionAF2  # noqa: PLC0415
        from foldjet_engine.modules.triangle import (  # noqa: PLC0415
            TriangleAttentionAF2,
            TriangleMultiplicationAF2,
        )

        super().__init__()
        c_z = shapes["c_z"]
        n_head = shapes["no_heads_pair"]
        # OpenFold's c_hidden_pair_att is the PER-HEAD width; the engine's d_hidden is
        # the total.
        d_att = n_head * shapes["c_hidden_pair_att"]
        self.tri_mul_out = TriangleMultiplicationAF2(
            c_z,
            d_hidden=shapes["c_hidden_mul"],
            outgoing=True,
            p_drop=p_drop,
            backend=backends["tri_mul_out"],
        )
        self.tri_mul_in = TriangleMultiplicationAF2(
            c_z,
            d_hidden=shapes["c_hidden_mul"],
            outgoing=False,
            p_drop=p_drop,
            backend=backends["tri_mul_in"],
        )
        self.tri_att_start = TriangleAttentionAF2(
            c_z,
            n_head,
            d_hidden=d_att,
            starting=True,
            p_drop=p_drop,
            backend=backends["tri_att_start"],
        )
        self.tri_att_end = TriangleAttentionAF2(
            c_z,
            n_head,
            d_hidden=d_att,
            starting=False,
            p_drop=p_drop,
            backend=backends["tri_att_end"],
        )
        self.pair_transition = TransitionAF2(
            c_z, shapes["transition_n"], backend=backends["pair_transition"]
        )
        #: ``{operation: the backend it runs}``, for a report.
        self.taken = {name: getattr(self, name).backend_name for name in PAIR_OPS}
        #: The dtype the block runs in: bf16 if any operation is on a kernel, else the
        #: caller's own. One dtype for the whole block, so the residual chain between
        #: the five is not cast five times.
        self.compute_dtype = connector.activation_dtype(
            "cuda" if any(b != "pytorch" for b in self.taken.values()) else "pytorch"
        )
        #: The fp32 residual chain's add (``residual="fp32"`` only): ``chain + update``
        #: in fp32, the transition's row mask and the next operation's bf16 cast in ONE
        #: pass over ``[B, L, L, c_z]``. Its ``cuda`` kernels take an fp32 chain next to
        #: a bf16 update, which is exactly this chain, so they are reached whenever the
        #: block runs in bf16 at all; a block on the reference falls to the module's own
        #: ``pytorch`` form, which computes the same thing.
        self.stream = StreamAddCast(
            c_z, backend="cuda" if self.compute_dtype is not None else "pytorch"
        )
        #: Which of the five can be asked for their update instead of pair + update
        #: (:func:`_takes_residual_flag`), so a report can say which form each ran in
        #: and a silent miss cannot look like an accuracy ceiling.
        self.update_only = {
            name: _takes_residual_flag(getattr(self, name)) for name in PAIR_OPS
        }
        #: Whether the five are drawing AlphaFold's dropout (:meth:`set_dropout`). The
        #: engine's modules are built in ``nn.Module``'s default training mode, which
        #: the first call corrects.
        self.dropout_on = True

    def set_dropout(self, *, enabled: bool) -> None:
        """Put the five on AlphaFold's dropout, or off it (a no-op when unchanged).

        OpenFold's blocks hold ``nn.Dropout`` layers that
        :func:`~foldjet.design.af2.model._dropout_mode` switches for one call (what
        BindCraft's soft stages do); the engine's modules draw their own broadcast mask
        from their ``training`` flag, so the flag is mirrored here. The engine's draw is
        AlphaFold's: one keep value per row (starting node, triangle multiplication) or
        per column (ending node), scaled by ``1 / (1 - p)``. ``nn.Module.train``
        recurses, so a block that is already in the right mode is left alone: a design
        step calls this 54 times and the flag moves once a stage, not once a block.
        """
        if enabled is self.dropout_on:
            return
        self.dropout_on = enabled
        for name in PAIR_OPS:
            getattr(self, name).train(enabled)


class _Masks:
    """One pair stack's mask, read once per call instead of once per block.

    Upstream hands every block of a stack the same ``[B, L, L]`` pair mask; the engine's
    blocks take the ``[B, L]`` residue mask it is the outer product of. Reading it is
    two kernels, but *checking* that it really is an outer product
    (:func:`~foldjet.design.connector.residue_mask`) ends in a ``torch.equal``, which
    synchronises -- so the check runs once per connected context, on the first call, and
    the reading is cached per mask object for the blocks that follow. Holding the mask
    keeps its identity unambiguous for as long as the cache is alive.
    """

    def __init__(self) -> None:
        """Start empty; the first call fills the cache and checks the mask."""
        self._mask: torch.Tensor | None = None
        self._residue: torch.Tensor | None = None
        self._keep: torch.Tensor | None = None
        self._checked = False

    def read(
        self, pair_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Give ``(residue [B, L] bool, keep [B, L, L, 1] bool)`` of ``pair_mask``."""
        if pair_mask is None:
            return None, None
        if pair_mask is not self._mask:
            if not self._checked:
                self._residue = connector.residue_mask(pair_mask)
                self._checked = True
            else:
                self._residue = pair_mask.diagonal(dim1=-2, dim2=-1) > 0
            self._keep = (pair_mask > 0)[..., None]
            self._mask = pair_mask
        return self._residue, self._keep


def _ordered(block: nn.Module) -> tuple[str, ...]:
    """Give the order one upstream block runs its five operations in.

    The Evoformer and extra-MSA ``PairStack`` always multiplies first. A template block
    reads ``tri_mul_first`` from its config (``True`` for AlphaFold-Multimer v3).
    """
    if getattr(block, "tri_mul_first", True):
        return PAIR_OPS
    return (
        "tri_att_start",
        "tri_att_end",
        "tri_mul_out",
        "tri_mul_in",
        "pair_transition",
    )


def _drops(block: nn.Module) -> list[nn.Module]:
    """Give upstream's own dropout layers of one block, read once at connect time."""
    return [m for m in block.modules() if isinstance(m, nn.Dropout) and m.p > 0.0]


@functools.cache
def _class_takes_residual_flag(cls: type) -> bool:
    """Whether an engine class's forward takes ``residual=``, read off its reference.

    Every backend of a class takes the keyword or none of them does, and
    ``BackendModule.forward`` is ``(*args, **kwargs)``, so the class's own
    ``_forward_pytorch`` is what carries the signature.
    """
    reference = getattr(cls, "_forward_pytorch", None)
    if reference is None:
        return False
    return "residual" in inspect.signature(reference).parameters


def _takes_residual_flag(module: nn.Module) -> bool:
    """Whether ``module`` can be asked for its update instead of ``pair + update``."""
    return _class_takes_residual_flag(type(module))


def _update(
    module: nn.Module,
    pair: torch.Tensor,
    residue: torch.Tensor | None,
    *,
    takes_mask: bool,
) -> torch.Tensor:
    """One operation's update, without AlphaFold's residual.

    **This is the single function the engine's opt-in update-only call lands in.** A
    module that takes ``residual=False`` is asked for its update directly, on every
    backend; one that does not yet (:func:`_takes_residual_flag`) has it recovered by
    subtraction.

    The two are not the same number, and the difference is the whole point. Asking
    rounds the update **once, to the update's own magnitude**. Subtracting cannot: the
    kernel has already written ``pair + update`` rounded to ``ulp(|pair|)``, and
    ``y - pair`` is exact (Sterbenz) only at recovering that already-rounded value. On
    a residual stream whose ``|pair|`` is ten to thirty times the update, that is the
    difference between a relative error on the update and one on the pair.

    Either way the caller owns the residual: the update comes back in the activation
    dtype and must be added into a float32 stream (:data:`RESIDUAL_MODES`). Adding it
    in bfloat16 puts the defect straight back.
    """
    if _takes_residual_flag(module):
        if takes_mask:
            return module(pair, residue, residual=False)
        return module(pair, residual=False)
    out = module(pair, residue) if takes_mask else module(pair)
    return out - pair


def _run(
    ops: _PairOps,
    pair: torch.Tensor,
    pair_mask: torch.Tensor | None,
    *,
    order: tuple[str, ...],
    drops: list[nn.Module],
    masks: _Masks,
    mask_trans: bool,
    residual: str = "engine",
) -> torch.Tensor:
    """Run one block's five operations on the engine, with AlphaFold's residual chain.

    ``pair`` ``[B, L, L, c_z]`` and ``pair_mask`` ``[B, L, L]`` (or ``None``), in
    upstream's own dtype; returns the block's output in that dtype. ``residual`` is
    :data:`RESIDUAL_MODES`.
    """
    out_dtype = pair.dtype
    residue, keep = masks.read(pair_mask)
    ops.set_dropout(enabled=any(m.training for m in drops))
    dtype = ops.compute_dtype
    if residual == "fp32" and dtype is not None:
        chain = pair.float()
        cast = chain.to(dtype)
        last = len(order) - 1
        for index, name in enumerate(order):
            transition = name == "pair_transition"
            block = getattr(ops, name)
            if not _takes_residual_flag(block):
                # No update-only call, so this operation keeps the engine's residual.
                # It must NOT be recovered by subtraction here: `y - x` is exact in the
                # forward, but in the backward the gradient reaching `x` is
                # `J_out^T g - g`, two bfloat16 terms of the size of `g` differencing
                # to the much smaller `J_update^T g`. That cancellation injects about
                # 2^-8 of |g| per operation, and over 5 x 48 of them it destroys the
                # descent direction (measured: cosine 0.384 against the JAX reference,
                # where keeping the engine's residual gives 0.837).
                y = block(cast) if transition else block(cast, residue)
                if transition and mask_trans and keep is not None:
                    chain = torch.where(keep, y.float(), chain)
                else:
                    chain = y.float()
                cast = chain.to(dtype)
                continue
            step = _update(block, cast, residue, takes_mask=not transition)
            # OpenFold masks the transition's update where AlphaFold does not (its own
            # DISCREPANCY note); StreamAddCast takes that row mask, so the mask, the
            # fp32 add and the next operation's cast are one pass. The last operation
            # of the block has no next one, so it is not cast.
            rows = keep if (transition and mask_trans and keep is not None) else None
            chain, cast = ops.stream(chain, step, rows, index < last)
        return chain if chain.dtype == out_dtype else chain.to(out_dtype)
    x = pair if dtype is None else pair.to(dtype)
    for name in order:
        if name == "pair_transition":
            y = ops.pair_transition(x)
            # OpenFold masks the transition's update where AlphaFold does not
            # (its own DISCREPANCY note); the engine's module returns the residual
            # output, so the mask is applied by choosing between the two.
            x = y if not mask_trans or keep is None else torch.where(keep, y, x)
        else:
            x = getattr(ops, name)(x, residue)
    return x if x.dtype == out_dtype else x.to(out_dtype)


def _pair_stack_forward(  # noqa: ANN202
    ops: _PairOps, block: nn.Module, masks: _Masks, residual: str = "engine"
):
    """``PairStack.forward`` on the engine (the Evoformer and extra-MSA blocks).

    The signature is upstream's own, booleans and all: chunking and the attention
    kernels OpenFold can swap in are its memory knobs, and the engine's blocks have
    their own plans and take the call whole.
    """
    order, drops = _ordered(block), _drops(block)

    def forward(  # noqa: PLR0917
        z: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
        chunk_size: int | None = None,
        use_deepspeed_evo_attention: bool = False,  # noqa: FBT001, FBT002
        use_lma: bool = False,  # noqa: FBT001, FBT002
        inplace_safe: bool = False,  # noqa: FBT001, FBT002
        _mask_trans: bool = True,  # noqa: FBT001, FBT002
        _attn_chunk_size: int | None = None,
    ) -> torch.Tensor:
        del chunk_size, use_deepspeed_evo_attention, use_lma, _attn_chunk_size
        del inplace_safe
        return _run(
            ops,
            z,
            pair_mask,
            order=order,
            drops=drops,
            masks=masks,
            mask_trans=_mask_trans,
            residual=residual,
        )

    return forward


def _template_block_forward(  # noqa: ANN202
    ops: _PairOps, block: nn.Module, masks: _Masks, residual: str = "engine"
):
    """``TemplatePairStackBlock.forward`` on the engine.

    Upstream loops over the templates one at a time; the engine's blocks take a sample
    axis, so the ``N_templ`` axis is folded into it and the four templates run as one
    call. The signature is upstream's own (see :func:`_pair_stack_forward`).
    """
    order, drops = _ordered(block), _drops(block)

    def forward(  # noqa: PLR0917
        z: torch.Tensor,
        mask: torch.Tensor,
        chunk_size: int | None = None,
        use_deepspeed_evo_attention: bool = False,  # noqa: FBT001, FBT002
        use_lma: bool = False,  # noqa: FBT001, FBT002
        inplace_safe: bool = False,  # noqa: FBT001, FBT002
        _mask_trans: bool = True,  # noqa: FBT001, FBT002
        _attn_chunk_size: int | None = None,
    ) -> torch.Tensor:
        del chunk_size, use_deepspeed_evo_attention, use_lma, _attn_chunk_size
        del inplace_safe
        shape = z.shape
        length, width = shape[-2], shape[-1]
        flat = z.reshape(-1, length, length, width)
        flat_mask = None if mask is None else mask.reshape(-1, length, length)
        out = _run(
            ops,
            flat,
            flat_mask,
            order=order,
            drops=drops,
            masks=masks,
            mask_trans=_mask_trans,
            residual=residual,
        )
        return out.reshape(shape)

    return forward


def _engine_pair_blocks(
    owners: Sequence[nn.Module], kind: str, backend: str, reference: Sequence[str] = ()
) -> nn.ModuleList:
    """Build and tie one :class:`_PairOps` per upstream pair block of ``kind``."""
    shapes = _shapes_of(owners[0])
    backends = pair_backends(shapes["c_z"], backend, reference)
    p_drop = _pair_dropout(owners[0])
    leaves = connector.Leaves(
        PAIR_BLOCK,
        packed=PAIR_BLOCK_PACKED,
        # a stack whose gradients are descended: the packed halves stay views, off
        # named_parameters, and write their gradients onto upstream's fused matrix
        as_parameter=False,
    )
    blocks = connector.on_meta(
        lambda: nn.ModuleList(
            _PairOps(shapes, backends, p_drop) for _ in range(len(owners))
        )
    )
    connector.tie(
        list(blocks),
        list(owners),
        leaves,
        upstream_is=f"an AlphaFold 2 {kind} pair block",
        engine_is="pair",
    )
    connector.real(
        blocks, f"{kind} pair", blocks=list(blocks), leaves=leaves, prefix=""
    )
    return blocks


def _shapes_of(owner: nn.Module) -> dict[str, int]:
    """Read the widths of one pair block off upstream's own modules."""
    return {
        "c_z": owner.tri_att_start.c_in,
        "no_heads_pair": owner.tri_att_start.no_heads,
        "c_hidden_pair_att": owner.tri_att_start.c_hidden,
        "c_hidden_mul": owner.tri_mul_out.c_hidden,
        "transition_n": owner.pair_transition.n,
    }


def _pair_dropout(owner: nn.Module) -> float:
    """Read the row / column dropout rate upstream applies between the five."""
    rates = {m.p for m in owner.modules() if isinstance(m, nn.Dropout)}
    if len(rates) != 1:
        msg = (
            f"an AlphaFold 2 pair block with dropout rates {sorted(rates)}: "
            "expected one rate for the whole block"
        )
        raise ValueError(msg)
    return rates.pop()


# ------------------------------------------------------------------- the MSA attentions


def _msa_op_backend(block: nn.Module, name: str, backend: str) -> str:
    """Which backend one MSA attention would take, without building anything.

    The backend follows the MSA's own depth
    (:func:`~foldjet.design.af2.msa_ops.msa_backend_for`), read off the module's widths
    and the block's place, not off the card: at a design run's two rows every one of
    them is ``"pytorch"``, and nothing here is special-cased for that.
    ``MSAColumnGlobalAttention`` has no engine kernel of its own at any depth -- the
    whole class is the reference.
    """
    if backend == "pytorch":
        return "pytorch"
    upstream = getattr(block, name)
    if name == "msa_att_col" and not hasattr(upstream, "_msa_att"):
        return "pytorch"
    rows = _msa_rows(block)
    if name == "msa_att_col" and shallow_msa_route("col") and rows <= SHALLOW_ROW_MAX:
        return msa_backend_for(rows)  # the shallow column core: the row attention's rule (an H100)
    return msa_backend_for(rows, column=name == "msa_att_col")


def _engine_msa_op(
    block: nn.Module, name: str, want: str
) -> tuple[nn.Module, str]:
    """Build and tie one engine MSA attention for ``getattr(block, name)``.

    Returns the engine module and the backend it took (``want``,
    :func:`_msa_op_backend`'s answer).
    """
    from foldjet_engine.modules.msa import (  # noqa: PLC0415
        MSAColumnAttention,
        MSAColumnGlobalAttention,
        MSARowAttentionWithPairBias,
    )

    upstream = getattr(block, name)
    if name == "msa_att_row":
        cls, leaves = MSARowAttentionWithPairBias, connector.Leaves(MSA_ROW)
        args = (upstream.c_in, upstream.c_z, upstream.no_heads, upstream.c_hidden)
    elif hasattr(upstream, "_msa_att"):
        cls, leaves = MSAColumnAttention, connector.Leaves(MSA_COLUMN)
        args = (upstream.c_m, upstream.no_heads, upstream.c_hidden)
    else:
        cls, leaves = MSAColumnGlobalAttention, connector.Leaves(MSA_COLUMN_GLOBAL)
        args = (upstream.c_in, upstream.no_heads, upstream.c_hidden)
    engine = connector.on_meta(lambda: cls(*args, p_drop=0.0, backend=want))
    connector.tie(
        [engine],
        [upstream],
        leaves,
        upstream_is=f"an AlphaFold 2 {name}",
        engine_is="MSA attention",
    )
    return connector.real(engine, "MSA attention"), want


def _msa_rows(block: nn.Module) -> int:
    """Give how many MSA rows the stack this block belongs to will see.

    Read from the block, not from a feature dict: an extra-MSA block runs the released
    extra-MSA depth and an Evoformer block the cluster MSA plus one row per template.
    Neither is known here, so the rule is asked with the only thing that is -- a design
    run's depth, which :func:`~foldjet.design.af2.msa_ops.msa_backend_for` answers
    ``"pytorch"`` for. A caller that folds with a real MSA passes ``rows`` itself
    through :func:`connect`'s ``msa_rows``.
    """
    return getattr(block, "_foldjet_msa_rows", 1)


def _msa_shallow_forward(engine: nn.Module, dtype: torch.dtype | None):  # noqa: ANN202
    """Run upstream's row attention on the engine's shallow route.

    The MSA is in the kernels' dtype, the pair as the stream has it (the fused
    pair-bias pass reads float32 as is), the UPDATE back in the stream's dtype -- no
    ``out - m`` on a bf16 sum.
    """

    def forward(
        m: torch.Tensor,
        z: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs
        key = None if mask is None else mask.bool()
        out = engine(m if dtype is None else m.to(dtype), z, key)
        return out if out.dtype == m.dtype else out.to(m.dtype)

    return forward


def _msa_update_forward(engine: nn.Module, *, pair: bool):  # noqa: ANN202
    """Give upstream's MSA attention the UPDATE, as OpenFold's block adds it itself.

    The engine's module returns AlphaFold's residual output ``m + update``; upstream
    wants the update, because its own ``dropout_wrapper`` sits between. ``y - m`` is
    exact in the dtypes a design run uses (Sterbenz: ``m`` and ``y`` are within a factor
    of two of each other wherever the update is small, and where they are not the
    difference is one ulp of ``y`` -- the error the residual add itself carries).
    """

    def forward(
        m: torch.Tensor,
        z: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs  # chunk_size and upstream's swap-in attention kernels
        key = None if mask is None else mask.bool()
        out = engine(m, z, key) if pair else engine(m, key)
        return out - m

    return forward


#: The shallow-MSA routes (``col``: the column attention on the engine's fused core, ``transition``: the MSA transition on the
#: engine's ``TransitionAF2``) that :func:`connect` moves. **Both are OFF by default**: together they are 1.053x faster per step
#: (same-process A/B, BindCraft2 binder 60, bucket 64) but the design gradient is further from float64 than with upstream's float32
#: statements (``docs/design_benchmark_results.md``, "AlphaFold 2 shallow-MSA routes"). config ``design.hallucination.af2_shallow_msa = ["col", "transition"]`` (or
#: ``["all"]``) turns them on, read at every call (:func:`shallow_msa_route`).
def shallow_msa_route(key: str) -> bool:
    """Whether the shallow-MSA route ``key`` (``col`` / ``transition``) is moved (config ``design.hallucination.af2_shallow_msa``)."""
    from foldjet.config import get_config  # noqa: PLC0415

    return bool({"all", key} & set(get_config().design.hallucination.af2_shallow_msa))

#: Per-call switches of a route that was moved (``False``: upstream's own module runs for that call), read at every call, so a
#: same-process A/B captures one graph per setting.
SHALLOW_MSA: dict[str, bool] = {"col": True, "transition": True}


def _msa_col_shallow_forward(engine: nn.Module, dtype: torch.dtype | None, upstream):  # noqa: ANN001, ANN202
    """Upstream's column attention of a shallow MSA on the engine's fused core: bf16 activations, the UPDATE back in the stream's dtype."""

    def forward(m: torch.Tensor, mask: torch.Tensor | None = None, **kwargs: object) -> torch.Tensor:
        if not SHALLOW_MSA["col"]:
            return upstream(m, mask=mask, **kwargs)
        del kwargs  # chunk_size and upstream's swap-in attention kernels
        key = None if mask is None else mask.bool()
        out = engine(m if dtype is None else m.to(dtype), key)
        return out if out.dtype == m.dtype else out.to(m.dtype)

    return forward


def _msa_transition_forward(engine: nn.Module, dtype: torch.dtype | None, upstream):  # noqa: ANN001, ANN202
    """Upstream's ``MSATransition`` (``linear_2(relu(linear_1(LN(m)))) * mask``, the update) on the engine's ``TransitionAF2``.

    The engine returns the update of bf16 activations (``residual=False``: rounded once, from the accumulator); the mask multiplies it
    in the stream's dtype as upstream's own statement does.
    """

    def forward(m: torch.Tensor, mask: torch.Tensor | None = None, chunk_size: int | None = None) -> torch.Tensor:
        if not SHALLOW_MSA["transition"]:
            return upstream(m, mask=mask, chunk_size=chunk_size)
        del chunk_size
        if mask is None:
            mask = m.new_ones(m.shape[:-1])
        update = engine(m if dtype is None else m.to(dtype), residual=False)
        return update * mask.unsqueeze(-1)

    return forward

# --------------------------------------------------------------- the outer product mean


def _engine_opm(opm: nn.Module, backend: str, rows: int = 1) -> tuple[nn.Module, str]:
    """Build and tie the engine's outer product mean onto one block's own.

    Returns the engine module and the backend it took (:func:`opm_backend_for`). The
    engine's module keeps fp32 master weights, which here are upstream's own parameters:
    the tie makes them the masters, so a bf16 activation runs the projections as bf16
    GEMMs whose gradients come back fp32 and unrounded onto what a design loop descends.
    """
    from foldjet_engine.modules.msa import OuterProductMean  # noqa: PLC0415

    want = opm_backend_for(opm.c_m, backend, rows)
    engine = connector.on_meta(
        lambda: OuterProductMean(
            opm.c_m,
            opm.c_z,
            opm.c_hidden,
            # OpenFold's Linear carries a bias on both projections; it divides by the
            # pair count AFTER the out-projection (so the output bias is divided too),
            # with AlphaFold's own `n + eps`.
            projection_bias=True,
            normalize_before_proj=False,
            count_offset=opm.eps,
            master_weights=True,
            backend=want,
        )
    )
    connector.tie(
        [engine],
        [opm],
        connector.Leaves(OPM),
        upstream_is="an AlphaFold 2 OuterProductMean",
        engine_is="outer product mean",
        unit="module",
    )
    engine = connector.real(engine, "outer product mean")
    # the update is added into the float32 pair stream: a kernel route that can hand it
    # over in float32 does (one rounding fewer, one
    # pass fewer); the reference route ignores it
    engine.update_dtype = torch.float32
    return engine, want


def _opm_forward(engine: nn.Module, dtype: torch.dtype | None):  # noqa: ANN202
    """``OuterProductMean.forward`` on the engine, returning the pair UPDATE.

    Upstream's block adds the result itself (``z = z + opm(m)``), so the engine is asked
    for the raw outer product (``residual=None``) and nothing here owns a residual. The
    MSA is handed over in the kernels' dtype and the update comes back in float32, which
    is the dtype of the pair it is added into: the one rounding on this path is the
    update's own, at the update's magnitude.
    """

    def forward(
        m: torch.Tensor,
        mask: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs  # chunk_size, inplace_safe: the engine's module takes the call whole
        msa = m if dtype is None else m.to(dtype)
        out = engine(msa, None if mask is None else mask.bool())
        return out if out.dtype == m.dtype else out.to(m.dtype)

    return forward


# ----------------------------------------------------------------- the structure module


def _engine_ipa(ipa: nn.Module, backend: str) -> tuple[nn.Module, str]:
    """Build and tie the engine's IPA onto the structure module's own."""
    from foldjet_engine.modules.ipa import InvariantPointAttention  # noqa: PLC0415

    want = backend
    engine = connector.on_meta(
        lambda: InvariantPointAttention(
            ipa.c_s,
            ipa.c_z,
            n_head=ipa.no_heads,
            d_hidden=ipa.c_hidden,
            n_point_qk=ipa.no_qk_points,
            n_point_v=ipa.no_v_points,
            variant="multimer",
            backend=want,
        )
    )
    connector.tie(
        [engine],
        [ipa],
        connector.Leaves(IPA),
        upstream_is="AlphaFold-Multimer's InvariantPointAttention",
        engine_is="IPA",
        unit="module",
    )
    return connector.real(engine, "IPA"), want


def _ipa_forward(engine: nn.Module):  # noqa: ANN202
    """``InvariantPointAttentionMultimer.forward`` on the engine's kernels.

    Upstream hands the frames as a ``Rigid3Array`` and the mask as a float; the engine
    takes the rotation matrix, the translation and a bool mask. The translations are the
    rigid's own (the structure module keeps them in its position scale), which is what
    the engine's module documents it wants.
    """

    def forward(
        s: torch.Tensor,
        z: torch.Tensor | None,
        r,  # noqa: ANN001
        mask: torch.Tensor,
        inplace_safe: bool = False,  # noqa: FBT001, FBT002
        _offload_inference: bool = False,  # noqa: FBT001, FBT002
        _z_reference_list=None,  # noqa: ANN001
    ) -> torch.Tensor:
        del inplace_safe
        if _offload_inference and _z_reference_list is not None:
            z = _z_reference_list[0]
        return engine(
            s,
            z,
            mask.bool(),
            r.rotation.to_tensor(),
            r.translation.to_tensor(),
        )

    return forward


# ------------------------------------------------------------------------ the context


#: ``connect``'s report key (its last dotted part, or its first for ``opm.*`` / ``ipa``) -> the engine module it describes.
_REPORT_MODULES = {
    "tri_mul_out": "TriangleMultiplicationAF2",
    "tri_mul_in": "TriangleMultiplicationAF2",
    "tri_att_start": "TriangleAttentionAF2",
    "tri_att_end": "TriangleAttentionAF2",
    "pair_transition": "TransitionAF2",
    "stream": "StreamAddCast",
    "msa_att_row": "MSARowAttentionWithPairBias",
    "msa_att_col": "MSAColumnAttention",
    "msa_transition": "TransitionAF2 (MSA)",
    "opm": "OuterProductMean",
    "ipa": "IPA",
}


def backend_modules(report: Mapping[str, str]) -> dict[str, str]:
    """``connect``'s ``report`` -> ``{engine module: "cuda x108, pytorch x2"}``, for :func:`foldjet.design.report.backends_line`.

    The ``/residual`` / ``/update`` suffix of a pair operation is dropped: the backend is what is reported.
    """
    counts: dict[str, dict[str, int]] = {}
    for key, value in report.items():
        parts = key.split(".")
        name = _REPORT_MODULES.get(parts[0] if parts[0] in {"opm", "ipa"} else parts[-1], parts[-1])
        backend = value.split("/")[0]
        counts.setdefault(name, {})
        counts[name][backend] = counts[name].get(backend, 0) + 1
    return {
        name: ", ".join(f"{b} x{n}" for b, n in sorted(per.items())) for name, per in counts.items()
    }


@dataclasses.dataclass
class _Move:
    """What one :func:`connect` context is holding while it runs.

    ``restore``: ``(module, its own forward)``, put back in ``finally``. ``held``: the
    engine stacks, which nothing else in the model references -- they live exactly as
    long as the context does. ``report``: :func:`connect`'s, filled as modules move.
    """

    restore: list[tuple[nn.Module, object]]
    held: list[nn.Module]
    report: MutableMapping[str, str] | None

    def take(
        self,
        target: nn.Module,
        forward,  # noqa: ANN001
        engine: nn.Module | None = None,
    ) -> None:
        """Put ``forward`` on ``target``, keeping its own to give back."""
        self.restore.append((target, target.forward))
        target.forward = forward
        if engine is not None:
            self.held.append(engine)

    def note(self, key: str, backend: str) -> None:
        """Record which backend one module took."""
        if self.report is not None:
            self.report[key] = backend


def _move_pair(  # noqa: PLR0917
    af: nn.Module,
    kind: str,
    backend: str,
    move: _Move,
    residual: str = "engine",
    reference: Sequence[str] = (),
) -> dict[str, int]:
    """Move one pair stack's blocks onto the engine."""
    owners = [owner for k, _, owner in iter_pair_owners(af) if k == kind]
    if not owners:
        return {}
    blocks = _engine_pair_blocks(owners, kind, backend, reference)
    move.held.append(blocks)
    wrap = _template_block_forward if kind == "template" else _pair_stack_forward
    masks = _Masks()  # one stack, one mask: read once per call, not once per block
    for index, (owner, ops) in enumerate(zip(owners, blocks, strict=True)):
        move.take(owner, wrap(ops, owner, masks, residual))
        for name, taken in ops.taken.items():
            asked = ops.update_only[name] and residual == "fp32"
            form = "update" if asked else "residual"
            move.note(f"{kind}.{index}.{name}", f"{taken}/{form}")
        if residual == "fp32" and ops.compute_dtype is not None:
            move.note(f"{kind}.{index}.stream", ops.stream.backend_name)
    return {kind: len(owners)}


def _move_opm(af: nn.Module, backend: str, move: _Move) -> dict[str, int]:
    """Move the outer product mean of every Evoformer and extra-MSA block."""
    dtype = connector.activation_dtype(backend)
    count = 0
    for kind, index, block in list(iter_opms(af)):
        target = getattr(block, OPM_OP)
        engine, taken = _engine_opm(target, backend, _msa_rows(block))
        move.take(target, _opm_forward(engine, dtype), engine)
        move.note(f"opm.{kind}.{index}", taken)
        count += 1
    return {"outer_product_mean": count}


def _move_msa(af: nn.Module, backend: str, move: _Move) -> dict[str, int]:
    """Move every MSA attention a kernel serves; leave the rest where they are.

    At a design run's two rows :func:`_msa_op_backend` answers ``"pytorch"`` for every
    one of them, and then there is nothing to move *for*: the engine's reference does
    upstream's own arithmetic with a wrapper and a subtraction around it, which measures
    **slower** than upstream (``MSARowAttentionWithPairBias`` 22.6 -> 48.4 ms over one
    step's 104 calls, ``MSAColumnAttention`` 10.4 -> 34.0 ms; see
    ``docs/guides/DESIGN.md``). So one no kernel serves is left upstream, and is
    reported as ``"upstream"``.

    An explicit ``backend="pytorch"`` connect is the exception: that is the verification
    mode, which wants every module on the engine's reference whatever it costs.
    """
    count = 0
    for kind, index, name, block in list(iter_msa_ops(af)):
        want = _msa_op_backend(block, name, backend)
        key = f"msa.{kind}.{index}.{name}"
        if want == "pytorch" and backend != "pytorch":
            move.note(key, "upstream")
            continue
        engine, taken = _engine_msa_op(block, name, want)
        target = getattr(block, name)
        shallow = _msa_rows(block) < _SHALLOW_MSA_ROWS
        if want == "cuda" and name == "msa_att_row" and shallow:
            # shallow MSA: the engine hands back the update (the residual stays in the
            # stream's own dtype), on bf16 activations
            engine.update_only = True
            wrap = _msa_shallow_forward(engine, connector.activation_dtype(backend))
        elif want == "cuda" and name == "msa_att_col" and shallow:
            engine.update_only = True
            wrap = _msa_col_shallow_forward(engine, connector.activation_dtype(backend), target.forward)
        else:
            wrap = _msa_update_forward(engine, pair=name == "msa_att_row")
        move.take(target, wrap, engine)
        move.note(key, taken)
        count += 1
    return {"msa": count}


def _engine_msa_transition(upstream: nn.Module) -> nn.Module:
    """Build and tie the engine's ``TransitionAF2`` (``cuda``) for one upstream ``MSATransition``."""
    from foldjet_engine.modules.transition import TransitionAF2  # noqa: PLC0415

    engine = connector.on_meta(lambda: TransitionAF2(upstream.c_m, upstream.n, backend="cuda"))
    connector.tie(
        [engine],
        [upstream],
        connector.Leaves(_TRANSITION),
        upstream_is="an AlphaFold 2 MSATransition",
        engine_is="MSA transition",
    )
    return connector.real(engine, "MSA transition")


def _move_msa_transition(af: nn.Module, backend: str, move: _Move) -> dict[str, int]:
    """Move the MSA transition of every block whose MSA is shallow (a design run's two rows, the extra stack's one) onto the engine.

    The module is launch-bound at those depths: upstream's fp32 statements are a LayerNorm, two GEMMs on the CUDA cores, a ReLU and a
    mask, forward and backward; the engine's ``TransitionAF2`` is the LayerNorm row kernel and two wgmma GEMMs with the bias / ReLU
    in their epilogues, asked for the update (``residual=False``) as the pair operations are.
    """
    count = 0
    if backend == "pytorch" or not shallow_msa_route("transition"):
        return {}
    dtype = connector.activation_dtype(backend)
    for kind, index, block in list(iter_msa_transitions(af)):
        rows = _msa_rows(block)
        key = f"msa.{kind}.{index}.msa_transition"
        if rows > SHALLOW_ROW_MAX or msa_backend_for(rows) != "cuda":
            move.note(key, "upstream")
            continue
        target = block.msa_transition
        engine = _engine_msa_transition(target)
        move.take(target, _msa_transition_forward(engine, dtype, target.forward), engine)
        move.note(key, "cuda")
        count += 1
    return {"msa_transition": count} if count else {}


def _move_ipa(af: nn.Module, backend: str, move: _Move) -> dict[str, int]:
    """Move the structure module's InvariantPointAttention."""
    if not hasattr(af, "structure_module"):
        return {}
    ipa = af.structure_module.ipa
    engine, taken = _engine_ipa(ipa, backend)
    move.take(ipa, _ipa_forward(engine), engine)
    move.note("ipa", taken)
    return {"ipa": 1}


def _move_all(  # noqa: PLR0917
    af: nn.Module,
    wanted: set[str],
    backend: str,
    move: _Move,
    residual: str,
    reference: Sequence[str],
) -> dict[str, int]:
    """Move every wanted part of ``af`` onto the engine; ``{part: blocks moved}``."""
    moved: dict[str, int] = {}
    for kind in PAIR_PARTS:
        if kind in wanted:
            moved.update(_move_pair(af, kind, backend, move, residual, reference))
    if "outer_product_mean" in wanted:
        moved.update(_move_opm(af, backend, move))
    if "msa" in wanted:
        moved.update(_move_msa(af, backend, move))
        moved.update(_move_msa_transition(af, backend, move))
    if "ipa" in wanted:
        moved.update(_move_ipa(af, backend, move))
    return moved


@contextlib.contextmanager
def connect(
    model: nn.Module,
    *,
    backend: str = "auto",
    parts: Sequence[str] | None = None,
    msa_rows: int | None = None,
    residual: str = "engine",
    reference: Sequence[str] = (),
    report: MutableMapping[str, str] | None = None,
) -> Iterator[dict[str, int]]:
    """Run AlphaFold2-Multimer's blocks on the engine for the duration.

    Args:
        model: an :class:`~foldjet.design.af2.model.AF2Multimer`, or the ``AlphaFold``
            module inside one.
        backend: ``"auto"`` is the visible card's (:func:`backend_for_this_gpu`);
            ``"pytorch"`` connects every module to the engine's reference instead,
            which is what a CPU test wants.
        parts: which of :data:`PARTS` to move; all of them by default. An unknown name
            raises before anything is moved.
        msa_rows: how deep the MSA of the coming calls is, for
            :func:`~foldjet.design.af2.msa_ops.msa_backend_for`. The default, ``None``,
            is a design run's own depth, which that rule answers ``"pytorch"`` for.
        residual: how a pair block adds AlphaFold's residual between its five
            operations, one of :data:`RESIDUAL_MODES`. The default, ``"engine"``, lets
            each engine module add its own, so the block runs end to end in the
            kernels' dtype.
        reference: pair operation names held on the ``pytorch`` reference even where a
            kernel serves them (:func:`pair_backends`), for bisecting an accuracy
            result one family at a time.
        report: an optional mapping filled with ``{"<part>.<block>.<op>": backend}``,
            one entry per module moved -- what each one actually took, to print.

    Yields:
        ``{part: blocks moved}``. The module objects stay upstream's -- their
        parameters, their place in the model, what ``state_dict`` sees: only the
        ``forward`` their caller reaches is the engine's, and ``finally`` puts
        upstream's own back.

    """
    af = getattr(model, "af", model)
    wanted = set(PARTS) if parts is None else set(parts)
    unknown = sorted(wanted - set(PARTS))
    if unknown:
        msg = f"AlphaFold 2 has no part {unknown}; known: {list(PARTS)}"
        raise ValueError(msg)
    if residual not in RESIDUAL_MODES:
        msg = f"residual must be one of {list(RESIDUAL_MODES)}, got {residual!r}"
        raise ValueError(msg)
    chosen = _resolve(backend)
    if msa_rows is not None:
        for _, _, _, block in iter_msa_ops(af):
            block._foldjet_msa_rows = msa_rows  # noqa: SLF001

    move = _Move(restore=[], held=[], report=report)
    try:
        # the engine's granule-16 triangle attention is on while connected when the design runs the 16-row extent (``connector.af2_extent``), so a capture inside keeps that route
        with connector.af2_fine_kernels(int(getattr(model, "length_bucket", 0) or 0)):
            yield _move_all(af, wanted, chosen, move, residual, reference)
    finally:
        restore, held = move.restore, move.held
        for target, original in restore:
            target.forward = original
        held.clear()
