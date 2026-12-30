"""The conditioned (adaptive) layers and the atom cross attention transformer of FoldJet's own atom stack.

ESMFold2's atom stack is FoldJet-own (the engine's ESMFold2 atom block is pair-free sliding-window attention; FoldJet's has an atom pair and
rotary q / k: ``docs/ENGINE-UNSUPPORTED.md``), so :class:`DiffusionCrossAttTransformer` is a runtime module for that family. The released
dense token transformer (``DiffusionTransformer``) that the offline converter reads Haiku blobs into lives in
``foldjet.models.checkpoints.legacy``.
"""

import functools
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from foldjet.models.modules.dense.spec import ALPHAFOLD3, DenseSpec
from foldjet.models.modules.engine import modules as engine_modules
from foldjet.runtime.utils import atom_layout

Tensor = torch.Tensor
Projection = Callable[[Tensor], Tensor]


def swiglu(
    x: Tensor, project_a: Projection, project_b: Projection | None = None
) -> Tensor:
    """``silu(a) * b`` from one packed projection (chunked) or two separate checkpoint projections."""
    if project_b is None:
        a, b = project_a(x).chunk(2, dim=-1)
    else:
        a, b = project_a(x), project_b(x)
    return F.silu(a) * b


def adaptive_normalization(
    x: Tensor,
    cond: Tensor | None,
    *,
    normalize: Projection,
    normalize_cond: Projection | None = None,
    scale: Projection | None = None,
    shift: Projection | None = None,
    identity_scale: bool = False,
    activate_cond: bool = False,
    projected: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Conditioned normalization, with the original separate normalization steps.

    ``identity_scale`` selects the identity-centred form, ``(s + 1) * x``, over the sigmoid one. Both start near the identity at
    initialisation, so which a checkpoint was trained under is invisible until its weights are loaded. Families on that form also leave the
    conditioning unnormalised, which is why ``normalize_cond`` may be absent here and is not a no-op when it is not: a LayerNorm re-centres
    and re-scales even at unit scale.

    ``activate_cond`` passes the conditioning through SiLU before the scale and shift read it, which one family's atom blocks do in place of
    normalising it.

    ``projected`` is the pair ``(scale(context), shift(context))`` of a conditioning that does not change between calls (a fold's atom
    conditioning, see ``AdaptiveLayerNorm.project_cond``): it replaces the two projections, which are the only part of this function that reads ``cond``.
    """
    value = normalize(x)
    if cond is None:
        return value
    if projected is not None:
        scale_out, shift_out = projected
        gate = scale_out + 1.0 if identity_scale else torch.sigmoid(scale_out)
        return gate * value + shift_out
    if scale is None or shift is None:
        msg = "Conditioned normalization requires a scale and a shift"
        raise ValueError(msg)
    if normalize_cond is None and not identity_scale:
        msg = "Sigmoid conditioning requires the condition norm"
        raise ValueError(msg)
    context = cond if normalize_cond is None else normalize_cond(cond)
    if activate_cond:
        context = F.silu(context)
    gate = scale(context) + 1.0 if identity_scale else torch.sigmoid(scale(context))
    return gate * value + shift(context)


def conditioned_residual(
    single: Tensor,
    cond: Tensor,
    *,
    attention: Callable[[Tensor], Tensor],
    transition: Callable[[Tensor, Tensor], Tensor],
    residual_path: Callable[[Tensor], Tensor] | None = None,
) -> Tensor:
    """Compose raw attention and transition deltas with one residual each (``residual_path`` wraps each delta, e.g. dropout)."""
    delta = attention(single)
    single = single + (delta if residual_path is None else residual_path(delta))
    delta = transition(single, cond)
    return single + (delta if residual_path is None else residual_path(delta))


def reference_adaln(
    module: Any,  # duck-typed: the layer's own attributes are read
    x: torch.Tensor,
    cond: torch.Tensor | None,
    projected: tuple[Tensor, Tensor] | None = None,
) -> torch.Tensor:
    """Bind optional single-conditioning to the shared adaptive normalization."""
    conditioned = module.use_single_cond
    if (cond is not None) != conditioned:
        message = "Condition presence must match the checkpoint configuration"
        raise ValueError(message)
    return adaptive_normalization(
        x,
        cond,
        normalize=module.layer_norm,
        normalize_cond=getattr(module, "single_cond_layer_norm", None)
        if conditioned
        else None,
        scale=module.single_cond_scale if conditioned else None,
        shift=module.single_cond_bias if conditioned else None,
        identity_scale=getattr(module, "identity_scale", False),
        activate_cond=getattr(module, "activate_cond", False),
        projected=projected,
    )


def reference_conditioned_transition(
    module: Any,  # duck-typed: the layer's own attributes are read
    x: torch.Tensor,
    cond: torch.Tensor | None,
    hoisted: tuple | None = None,
) -> torch.Tensor:
    """Bind the transition layout; normalization, SwiGLU and gating are shared. ``hoisted`` is ``(adaln projection, output gate)`` of the
    block's conditioning (``DiffusionTransition.project_cond``)."""
    adaln, gate = (None, None) if hoisted is None else hoisted
    hidden = swiglu(
        module.adaptive_layernorm(x, cond, adaln),
        lambda value: (
            value.to(module.transition1.weight.dtype) @ module.transition1.weight.T
        ),
        None,
    )
    return module.adaptive_zero_init(hidden, cond, hoisted_gate=gate)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary embedding with TILED cos and sin -- [c|c], not interleaved.

    The tiling pairs with the split-into-halves rotation below. Interleaving
    instead reads correlation 0.88 on the atom encoder: high enough to look like
    noise, low enough to ruin the fold.
    """
    width = cos.shape[-1] * 2
    c = torch.concatenate([cos, cos], dim=-1)[..., None, :]
    s = torch.concatenate([sin, sin], dim=-1)[..., None, :]
    a, b = torch.split(x[..., :width], width // 2, dim=-1)
    rotated = torch.concatenate([-b, a], dim=-1)
    return torch.concatenate([x[..., :width] * c + rotated * s, x[..., width:]], dim=-1)


class RMSNorm(nn.Module):
    """Affine-free RMSNorm at float32 machine epsilon.

    Not `F.rms_norm(eps=None)`, which uses the eps of the INPUT dtype: under
    bf16 that is 7.8e-3 rather than 1.2e-7, which is a different function.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the module output."""
        eps = torch.finfo(torch.float32).eps
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _require_cond_width(width: int | None) -> int:
    if width is None:
        message = "Conditioned layers require a conditioning channel count"
        raise ValueError(message)
    return width


class AdaptiveLayerNorm(nn.Module):
    """LayerNorm whose scale and shift are predicted from a conditioning (AF3 paper, Alg. 26).

    Without conditioning it is a plain affine LayerNorm.
    """

    def __init__(
        self,
        c_x: int,
        c_single_cond: int | None,
        use_single_cond: bool = False,
        identity_scale: bool = False,
        eps: float = 1e-5,
        rms_norm: bool = False,
        activate_cond: bool = False,
    ) -> None:
        super().__init__()
        #: The activation is normalised with an affine-free RMSNorm and the
        #: conditioning passes through SiLU rather than a LayerNorm. Neither
        #: carries a parameter, so both are invisible to a tree diff.
        self.rms_norm = rms_norm
        self.activate_cond = activate_cond
        self.c_x = c_x
        self.c_single_cond = c_single_cond
        self.use_single_cond = use_single_cond
        #: The (s + 1) form leaves the conditioning unnormalised and its scale
        #: projection biasless; there is no norm here to map and keeping one at
        #: unit scale would still re-centre and re-scale.
        self.identity_scale = identity_scale
        if not use_single_cond:
            self.layer_norm = engine_modules.layer_norm(c_x, eps=eps)
            return
        width = _require_cond_width(c_single_cond)
        self.layer_norm = (
            RMSNorm()
            if rms_norm
            else engine_modules.layer_norm(
                c_x, eps=eps, elementwise_affine=False, bias=False
            )
        )
        if not identity_scale:
            self.single_cond_layer_norm = engine_modules.layer_norm(width, bias=False)
        self.single_cond_scale = nn.Linear(width, c_x, bias=not identity_scale)
        self.single_cond_bias = nn.Linear(width, c_x, bias=False)

    def project_cond(self, single_cond: torch.Tensor) -> tuple[Tensor, Tensor]:
        """The conditioning's scale and shift projections, which ``forward`` takes back as ``projected``: they read ``single_cond`` only, so a
        conditioning that is the same at every sampler step needs them once per fold, not once per step."""
        cond_norm = getattr(self, "single_cond_layer_norm", None)
        context = single_cond if cond_norm is None else cond_norm(single_cond)
        if self.activate_cond:
            context = F.silu(context)
        return self.single_cond_scale(context), self.single_cond_bias(context)

    def forward(
        self,
        x: torch.Tensor,
        single_cond: torch.Tensor | None = None,
        projected: tuple[Tensor, Tensor] | None = None,
    ) -> torch.Tensor:
        """Normalise ``x``, modulated by ``single_cond`` when the layer is conditioned."""
        return reference_adaln(self, x, single_cond, projected)


class AdaLNZero(nn.Module):
    """Output projection gated by the conditioning (AF3 paper's adaLN-Zero output, Alg. 24/25).

    ``raw_gate``: the gate multiplies as it is, from ``silu(cond)``, instead of
    through a sigmoid -- a sigmoid does not fold into a linear map, so the two
    are different functions whatever the weights.
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        c_single_cond: int | None,
        use_single_cond: bool = False,
        project: bool = True,
        zero_bias: bool = True,
        raw_gate: bool = False,
    ) -> None:
        super().__init__()
        self.raw_gate = raw_gate
        self.project_output = project
        self.c_in = c_in
        self.c_out = c_out
        self.c_single_cond = c_single_cond
        self.use_single_cond = use_single_cond
        #: Without the projection the raw concatenated heads are multiplied by
        #: the conditioning gate and that is the whole output.
        self.project = project
        if project:
            self.transition2 = nn.Linear(c_in, c_out, bias=False)
        if use_single_cond:
            self.adaptive_zero_cond = nn.Linear(
                _require_cond_width(c_single_cond), c_out, bias=zero_bias
            )

    def _gate_input(
        self, single_cond: torch.Tensor, *, activated: bool
    ) -> torch.Tensor:
        return F.silu(single_cond) if activated else single_cond

    def project_cond(self, single_cond: torch.Tensor) -> torch.Tensor:
        """The output gate's projection of the conditioning (before the sigmoid of a non-raw gate): ``forward`` takes it back as ``hoisted_gate``."""
        activated = self.raw_gate and self.project_output
        return self.adaptive_zero_cond(
            self._gate_input(single_cond, activated=activated)
        )

    def forward(
        self,
        x: torch.Tensor,
        single_cond: torch.Tensor | None = None,
        gate_logits: torch.Tensor | None = None,
        hoisted_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project ``x`` (optionally pre-gated by ``gate_logits``) and gate it by the conditioning."""
        if (single_cond is None) == bool(self.use_single_cond):
            message = "conditioning must be given exactly when the layer is conditioned"
            raise ValueError(message)
        if not self.project:
            if single_cond is None:
                message = "A gate-only output needs its conditioning"
                raise ValueError(message)
            logits = (
                self.adaptive_zero_cond(single_cond)
                if hoisted_gate is None
                else hoisted_gate
            )
            return torch.sigmoid(logits) * x
        inner = x if gate_logits is None else torch.sigmoid(gate_logits) * x
        out = self.transition2(inner)
        if not self.use_single_cond:
            return out
        _require_cond_width(self.c_single_cond)
        # A raw gate reads the SAME silu-activated conditioning as the scale
        # (one fused modulation produced both); the sigmoid gate reads it as is.
        gate = (
            self.adaptive_zero_cond(
                self._gate_input(
                    cast("torch.Tensor", single_cond), activated=self.raw_gate
                )
            )
            if hoisted_gate is None
            else hoisted_gate
        )
        return (gate if self.raw_gate else torch.sigmoid(gate)) * out


class DiffusionTransition(nn.Module):
    """Conditioned SwiGLU transition: adaptive norm, widen by ``num_intermediate_factor``, gated output."""

    def __init__(
        self,
        c_x: int,
        c_single_cond: int | None,
        num_intermediate_factor: int = 2,
        use_single_cond: bool = False,
        identity_scale: bool = False,
        norm_eps: float = 1e-5,
        zero_bias: bool = True,
        rms_conditioning: bool = False,
    ) -> None:
        super().__init__()
        self.c_x = c_x
        self.c_single_cond = c_single_cond
        self.num_intermediate_factor = num_intermediate_factor
        self.use_single_cond = use_single_cond
        hidden = num_intermediate_factor * c_x
        self.adaptive_layernorm = AdaptiveLayerNorm(
            c_x,
            c_single_cond,
            use_single_cond,
            identity_scale=identity_scale,
            eps=norm_eps,
            rms_norm=rms_conditioning,
            activate_cond=rms_conditioning,
        )
        # Both SwiGLU halves in one projection.
        self.transition1 = nn.Linear(c_x, 2 * hidden, bias=False)
        self.adaptive_zero_init = AdaLNZero(
            hidden,
            c_x,
            c_single_cond,
            use_single_cond,
            zero_bias=zero_bias,
            raw_gate=rms_conditioning,
        )

    def project_cond(self, single_cond: torch.Tensor) -> tuple:
        """``(adaln projection, output gate)`` of a conditioning that is the same at every call; ``forward`` takes it back as ``hoisted``."""
        norm_part = self.adaptive_layernorm.project_cond(single_cond)
        return norm_part, self.adaptive_zero_init.project_cond(single_cond)

    def forward(
        self,
        x: torch.Tensor,
        single_cond: torch.Tensor | None = None,
        hoisted: tuple | None = None,
    ) -> torch.Tensor:
        """The transition's delta for ``x``."""
        return reference_conditioned_transition(self, x, single_cond, hoisted)


class GatedDiffusionTransition(DiffusionTransition):
    """Conditioned transition whose SwiGLU output passes a linear up-gate.

    ``b = swiglu(norm(x)) * a_to_b(norm(x))`` before the zero-initialised output.
    It is a class of its own so the engine's conditioned-transition wrapper, which
    has no slot for the gate, leaves it alone and converts only its AdaLN.
    """

    def __init__(self, c_x: int, c_single_cond: int | None, **options: Any) -> None:
        super().__init__(c_x, c_single_cond, **options)
        self.a_to_b = nn.Linear(c_x, self.num_intermediate_factor * c_x, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        single_cond: torch.Tensor | None = None,
        hoisted: tuple | None = None,
    ) -> torch.Tensor:
        """The transition's delta for ``x``."""
        adaln, out_gate = (None, None) if hoisted is None else hoisted
        normed = self.adaptive_layernorm(x, single_cond, adaln)
        gate, value = self.transition1(normed).chunk(2, dim=-1)
        hidden = torch.nn.functional.silu(gate) * value * self.a_to_b(normed)
        return self.adaptive_zero_init(hidden, single_cond, hoisted_gate=out_gate)


def conditioned_transition(spec: DenseSpec) -> type[DiffusionTransition]:
    """Transition class for blocks conditioned on a single representation."""
    return GatedDiffusionTransition if spec.transition_up_gate else DiffusionTransition


def _padding_bias(
    mask_q: torch.Tensor, mask_k: torch.Tensor, *, key_masked: bool
) -> torch.Tensor:
    """Additive [..., 1, Q, K] logit bias for padded atoms.

    ``key_masked`` (the exact mode's OR form): a padded key is hidden from every
    query. Otherwise only pairs where BOTH sides are padding get the +1e9 entry,
    which is harmless because the key window stays inside the real atoms; the
    two fold alike.
    """
    pad_q = mask_q.logical_not()[..., None, :, None]
    pad_k = mask_k.logical_not()[..., None, None, :]
    if key_masked:
        return -1e9 * (pad_q.float() + pad_k.float())
    return 1e9 * pad_q * pad_k


class CrossAttention(nn.Module):
    """Gated multi-head attention from query atoms to their key window, with adaptive norms on both sides."""

    def __init__(
        self,
        key_dim: int = 128,
        value_dim: int = 128,
        c_single_cond: int = 128,
        num_head: int = 4,
        kq_norm: bool = False,
        identity_scale: bool = False,
        norm_eps: float = 1e-5,
        gating_query: bool = True,
        project_output: bool = True,
        zero_bias: bool = True,
        rms_conditioning: bool = False,
        key_masked: bool = False,
    ) -> None:
        super().__init__()
        self.kq_norm = kq_norm
        self.key_masked = key_masked
        self.use_gating_query = gating_query
        if kq_norm:
            self.query_layer_norm = engine_modules.layer_norm(key_dim)
            self.key_layer_norm = engine_modules.layer_norm(key_dim)
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.c_single_cond = c_single_cond
        self.num_head = num_head
        self.key_dim_per_head = key_dim // num_head
        self.value_dim_per_head = value_dim // num_head
        self.q_scale = self.key_dim_per_head ** (-0.5)
        self.rope_norm = RMSNorm()

        def side_norm() -> AdaptiveLayerNorm:
            return AdaptiveLayerNorm(
                c_x=key_dim,
                c_single_cond=c_single_cond,
                use_single_cond=True,
                identity_scale=identity_scale,
                eps=norm_eps,
                rms_norm=rms_conditioning,
                activate_cond=rms_conditioning,
            )

        self.q_adaptive_layernorm = side_norm()
        self.k_adaptive_layernorm = side_norm()
        self.q_projection = nn.Linear(key_dim, key_dim, bias=True)
        self.k_projection = nn.Linear(key_dim, key_dim, bias=False)
        self.v_projection = nn.Linear(value_dim, value_dim, bias=False)
        if gating_query:
            self.gating_query = nn.Linear(key_dim, value_dim, bias=False)
        self.adaptive_zero_init = AdaLNZero(
            value_dim,
            value_dim,
            key_dim,
            use_single_cond=True,
            project=project_output,
            zero_bias=zero_bias,
            raw_gate=rms_conditioning,
        )

    def project_cond(
        self, single_cond_q: torch.Tensor, single_cond_k: torch.Tensor
    ) -> tuple:
        """``(query norm, key norm, output gate)`` projections of the two conditionings: what ``forward`` reads of them and nothing else."""
        return (
            self.q_adaptive_layernorm.project_cond(single_cond_q),
            self.k_adaptive_layernorm.project_cond(single_cond_k),
            self.adaptive_zero_init.project_cond(single_cond_q),
        )

    def _heads(self, x: torch.Tensor, per_head: int) -> torch.Tensor:
        return x.unflatten(-1, (self.num_head, per_head))

    def forward(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        mask_q: torch.Tensor,
        mask_k: torch.Tensor,
        pair_logits: torch.Tensor | None = None,
        single_cond_q: torch.Tensor | None = None,
        single_cond_k: torch.Tensor | None = None,
        pair_mask: torch.Tensor | None = None,
        keys_from_queries: Callable[[torch.Tensor], torch.Tensor] | None = None,
        rope_q: tuple[torch.Tensor, torch.Tensor] | None = None,
        rope_k: tuple[torch.Tensor, torch.Tensor] | None = None,
        hoisted: tuple | None = None,
    ) -> torch.Tensor:
        """The attention update of the queries ``x_q`` [..., Q, C] from keys ``x_k`` [..., K, C].

        ``hoisted`` is :meth:`project_cond` of the two conditionings, made once per fold.

        ``keys_from_queries`` CHAINS the two adaptive normalisations instead of
        running them in parallel: the keys are gathered from the already-normed
        queries, so the key norm re-centres and re-scales a tensor whose
        statistics the query norm has already fixed, and sees its learned scale.
        Two chained LayerNorms are not one, and they are not two parallel ones.
        The gather has to happen BETWEEN them, which is why it arrives as a
        callback rather than a ready-made key tensor.
        """
        for mask, x in ((mask_q, x_q), (mask_k, x_k)):
            if tuple(mask.shape) != tuple(x.shape[-mask.ndim - 1 : -1]):
                message = f"{mask.shape}, {x.shape}"
                raise ValueError(message)
        bias = _padding_bias(mask_q, mask_k, key_masked=self.key_masked)
        if pair_mask is not None:
            # Attention opened only within a token, where a family restricts
            # it: the full window would spread each softmax over ~80 keys
            # instead of ~9, which damages intra-residue geometry.
            bias = torch.where(pair_mask[..., None, :, :], bias, -1e9)

        q_cond, k_cond, out_gate = (None, None, None) if hoisted is None else hoisted
        x_q = self.q_adaptive_layernorm(x_q, single_cond_q, q_cond)
        if keys_from_queries is not None:
            x_k = keys_from_queries(x_q)
        x_k = self.k_adaptive_layernorm(x_k, single_cond_k, k_cond)

        q, k = self.q_projection(x_q), self.k_projection(x_k)
        if self.kq_norm:
            q, k = self.query_layer_norm(q), self.key_layer_norm(k)
        q = self._heads(q, self.key_dim_per_head)
        k = self._heads(k, self.key_dim_per_head)
        if rope_q is not None and rope_k is not None:
            # Rotary positions after an affine-free RMSNorm (the family's only
            # positional signal); queries and keys are different subsets of
            # the flat atom list, so each carries its own rotation table.
            q = apply_rope(self.rope_norm(q.float()), *rope_q)
            k = apply_rope(self.rope_norm(k.float()), *rope_k)

        # The products run in the projection dtype; bias, mask and softmax in
        # fp32; the weighted sum back in the value dtype.
        logits = (
            torch.einsum("...qhc,...khc->...hqk", q * self.q_scale, k).float() + bias
        )
        if pair_logits is not None:
            logits += pair_logits
        probs = torch.softmax(logits, dim=-1)
        v = self._heads(self.v_projection(x_k), self.value_dim_per_head)
        mixed = torch.einsum("...hqk,...khc->...qhc", probs.to(v.dtype), v).flatten(-2)

        gate_logits = self.gating_query(x_q) if self.use_gating_query else None
        return self.adaptive_zero_init(
            mixed, single_cond_q, gate_logits=gate_logits, hoisted_gate=out_gate
        )


class DiffusionCrossAttTransformer(nn.Module):
    """Stack of atom attention + conditioned transition blocks over sliding atom windows (AF3 paper, Alg. 7)."""

    def __init__(
        self,
        c_query: int = 128,
        c_single_cond: int = 128,
        c_pair_cond: int = 16,
        num_blocks: int = 3,
        num_head: int = 4,
        spec: DenseSpec = ALPHAFOLD3,
    ) -> None:
        super().__init__()
        self.c_query = c_query
        self.c_single_cond = c_single_cond
        self.c_pair_cond = c_pair_cond
        self.num_blocks = num_blocks
        self.num_head = num_head
        #: Per-head width of the atom attention; the rotary tables are built to
        #: half of it.
        self.key_dim_per_head = c_query // num_head
        self.per_block_pair = spec.per_block_atom_pair_layer_norm
        self.parallel = spec.parallel_attention_transition
        self.chained_key_norm = spec.chained_atom_key_norm
        self.key_window = spec.atom_key_window
        self.keys_subset = spec.atom_keys_subset
        #: ESMFold2: the rank-based sliding window (the only pair_mask it builds) and the
        #: rotary q / k; the engine block reproduces both (``engine.modules.atom_blocks``).
        self.window_half = spec.atom_window_half
        self.rope = spec.atom_rope is not None

        pair_norm_bias = "pair_input_layer_norm" in spec.affine_norms
        if self.per_block_pair:
            self.pair_input_layer_norm = nn.ModuleList(
                engine_modules.layer_norm(c_pair_cond, bias=pair_norm_bias)
                for _ in range(num_blocks)
            )
            self.pair_logits_projection = nn.ModuleList(
                nn.Linear(c_pair_cond, num_head, bias=False) for _ in range(num_blocks)
            )
        else:
            # One projection makes every block's per-head logits at once.
            self.pair_input_layer_norm = engine_modules.layer_norm(
                c_pair_cond, bias=pair_norm_bias
            )
            self.pair_logits_projection = nn.Linear(
                c_pair_cond, num_blocks * num_head, bias=False
            )

        identity = (
            spec.adaptive_identity_scale
            if spec.atom_adaptive_identity_scale is None
            else spec.atom_adaptive_identity_scale
        )
        self.cross_attention = nn.ModuleList(
            CrossAttention(
                num_head=num_head,
                kq_norm=spec.attention_kq_norm,
                identity_scale=identity,
                gating_query=spec.atom_attention_gating_query,
                project_output=spec.atom_attention_project_output,
                zero_bias=spec.atom_adaptive_zero_bias,
                rms_conditioning=spec.atom_rms_conditioning,
                key_masked=spec.key_masked_atom_attention,
                norm_eps=spec.adaptive_norm_eps,
            )
            for _ in range(num_blocks)
        )
        self.transition_block = nn.ModuleList(
            conditioned_transition(spec)(
                c_x=c_query,
                c_single_cond=c_single_cond,
                use_single_cond=True,
                identity_scale=identity,
                zero_bias=spec.atom_adaptive_zero_bias,
                rms_conditioning=spec.atom_rms_conditioning,
                norm_eps=spec.adaptive_norm_eps,
            )
            for _ in range(num_blocks)
        )

    def project_cond(
        self, queries_single_cond: torch.Tensor, keys_single_cond: torch.Tensor
    ) -> list[tuple]:
        """Every conditioning projection of the stack, per block, for a conditioning that is the same at every sampler step of a fold (the atoms'
        single conditioning: the reference conformer and the trunk, never the noisy coordinates). ``forward`` takes the list back as ``hoisted``
        and skips those GEMMs, which are a third of this stack's kernels at one sample."""
        return [
            (
                attention.project_cond(queries_single_cond, keys_single_cond),  # pyright: ignore[reportCallIssue]  # ModuleList items are typed nn.Module
                transition.project_cond(queries_single_cond),  # pyright: ignore[reportCallIssue]  # ModuleList items are typed nn.Module
            )
            for attention, transition in zip(
                self.cross_attention, self.transition_block, strict=True
            )
        ]

    def _block_pair_logits(
        self, pair_cond: torch.Tensor
    ) -> list[torch.Tensor] | torch.Tensor:
        """Per block, the [subsets, heads, Q, K] pair logits."""
        if not self.per_block_pair:
            shared = self.pair_logits_projection(self.pair_input_layer_norm(pair_cond))
            # [n, q, k, blocks*heads] -> [blocks, n, heads, q, k]
            return shared.unflatten(-1, (self.num_blocks, self.num_head)).permute(
                3, 0, 4, 1, 2
            )
        return [
            projection(norm(pair_cond)).permute(0, 3, 1, 2)
            for norm, projection in zip(
                self.pair_input_layer_norm,  # pyright: ignore[reportArgumentType]  # ModuleLists when per_block_pair
                self.pair_logits_projection,  # pyright: ignore[reportArgumentType]
                strict=True,
            )
        ]

    def forward(
        self,
        queries_act: torch.Tensor,  # (num_subsets, num_queries, ch)
        queries_mask: torch.Tensor,  # (num_subsets, num_queries)
        queries_to_keys: atom_layout.GatherInfo,  # (num_subsets, num_keys)
        keys_mask: torch.Tensor,  # (num_subsets, num_keys)
        queries_single_cond: torch.Tensor,  # (num_subsets, num_queries, ch)
        keys_single_cond: torch.Tensor,  # (num_subsets, num_keys, ch)
        pair_cond: torch.Tensor,  # (num_subsets, num_queries, num_keys, ch)
        pair_mask: torch.Tensor | None = None,  # (num_subsets, num_queries, num_keys)
        rope_q: tuple[torch.Tensor, torch.Tensor] | None = None,
        rope_k: tuple[torch.Tensor, torch.Tensor] | None = None,
        engine_inputs: tuple[torch.Tensor | None, ...] | None = None,
        hoisted: list[tuple] | None = None,
    ) -> torch.Tensor:
        """The updated query atoms.

        ``hoisted`` is :meth:`project_cond` of the two conditionings (``None``: project them here).

        ``engine_inputs`` is the engine's ``(pair, key_mask[, uid])`` layout made once per fold by the
        caller (``uid``: the atoms' conformer ids, for a family whose pair mask is same-conformer): the engine hoists its pair bias per tensor object, and a view made here would be a
        new object at every call.
        """
        pair_logits = self._block_pair_logits(pair_cond)
        gather = functools.partial(
            atom_layout.convert, queries_to_keys, layout_axes=(-3, -2)
        )
        for index in range(self.num_blocks):
            attention = self.cross_attention[index]
            transition = self.transition_block[index]
            att_hoisted, tr_hoisted = (
                (None, None) if hoisted is None else hoisted[index]
            )
            keys_act = gather(queries_act)

            def attend(
                queries: torch.Tensor,
                attention=attention,
                keys_act=keys_act,
                logits=pair_logits[index],
                att_hoisted=att_hoisted,
            ) -> torch.Tensor:
                return attention(
                    x_q=queries,
                    x_k=keys_act,
                    mask_q=queries_mask,
                    mask_k=keys_mask,
                    pair_logits=logits,
                    single_cond_q=queries_single_cond,
                    single_cond_k=keys_single_cond,
                    pair_mask=pair_mask,
                    keys_from_queries=gather if self.chained_key_norm else None,
                    rope_q=rope_q,
                    rope_k=rope_k,
                    hoisted=att_hoisted,
                )

            if self.parallel:
                # Both updates read the block's input and are summed into it.
                queries_act = (
                    queries_act
                    + attend(queries_act)
                    + transition(queries_act, queries_single_cond, tr_hoisted)
                )
            else:
                queries_act = conditioned_residual(
                    queries_act,
                    queries_single_cond,
                    attention=attend,
                    transition=lambda value, cond, transition=transition, tr_hoisted=tr_hoisted: (
                        transition(value, cond, tr_hoisted)
                    ),
                )
        return queries_act
