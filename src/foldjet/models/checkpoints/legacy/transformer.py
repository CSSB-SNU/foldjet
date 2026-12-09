"""The dense released-layout token transformer and its self attention.

The token transformer is ``DiffusionTransformer`` (converter graph only). Runtime graphs
hold ``TokenDiT*`` engine blocks (:mod:`foldjet.modules.engine.transformers`); this is
the released AF3 layout the Haiku blob is read into before
:mod:`foldjet.models.checkpoints.legacy.released` converts it. Module and parameter
names are the checkpoints' record names.
"""

import torch
import torch.nn as nn

from foldjet.models.checkpoints.legacy.reference.attention import (
    dot_product_attention,
)
from foldjet.modules.dense.diffusion_transformer import (
    AdaLNZero,
    AdaptiveLayerNorm,
    conditioned_residual,
    conditioned_transition,
)
from foldjet.modules.dense.spec import ALPHAFOLD3, DenseSpec

#: ``x.ndim`` of an unbatched ``[tokens, channels]`` activation.
_UNBATCHED_NDIM = 2


def _split_heads(t: torch.Tensor, heads: int) -> torch.Tensor:
    """``[..., tokens, heads * d]`` -> ``[..., heads, tokens, d]`` (a view)."""
    return t.unflatten(-1, (heads, -1)).transpose(-3, -2)


def _merge_heads(t: torch.Tensor) -> torch.Tensor:
    """``[..., heads, tokens, d]`` -> ``[..., tokens, heads * d]``."""
    return t.transpose(-3, -2).flatten(-2)


class SelfAttention(nn.Module):
    """Token self attention, conditioned on the single track, with a pair-logit bias.

    Adaptive norm, then q (biased) / k / v projections, optional q / k layer norms
    over all heads, attention with the pair logits as bias, an optional sigmoid gate
    off the normed input, and the zero-initialised conditioned output.
    """

    def __init__(
        self,
        c_x: int = 768,
        c_single_cond: int = 384,
        num_head: int = 16,
        use_single_cond: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
        kq_norm: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
        identity_scale: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
        norm_eps: float = 1e-5,
        gating_query: bool = True,  # noqa: FBT001, FBT002 - positional flag is public API
        project_output: bool = True,  # noqa: FBT001, FBT002 - positional flag is public API
        gate_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.c_x = c_x
        self.c_single_cond = c_single_cond
        self.num_head = num_head
        self.qkv_dim = c_x // num_head
        self.use_single_cond = use_single_cond
        self.kq_norm = kq_norm
        self.use_gating_query = gating_query
        # Added to the gate logits before the sigmoid: no linear weight can absorb
        # it, since the sigmoid sits between them.
        self.gate_bias = gate_bias

        # Registration order is the checkpoint's record order.
        if kq_norm:
            self.query_layer_norm = nn.LayerNorm(c_x)
            self.key_layer_norm = nn.LayerNorm(c_x)
        self.adaptive_layernorm = AdaptiveLayerNorm(
            c_x,
            c_single_cond,
            use_single_cond,
            identity_scale=identity_scale,
            eps=norm_eps,
        )
        self.q_projection = nn.Linear(c_x, c_x, bias=True)
        self.k_projection = nn.Linear(c_x, c_x, bias=False)
        self.v_projection = nn.Linear(c_x, c_x, bias=False)
        if gating_query:
            self.gating_query = nn.Linear(c_x, c_x, bias=False)
        self.adaptive_zero_init = AdaLNZero(
            c_x, c_x, c_single_cond, use_single_cond, project=project_output
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        pair_logits: torch.Tensor | None = None,
        single_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend over the tokens of ``x``.

        Shapes: ``x`` ``[..., tokens, c_x]`` (unbatched: ``[tokens, c_x]``), ``mask``
        ``[tokens]``, ``pair_logits`` ``[heads, tokens, tokens]``. ``single_cond`` is
        required exactly when the module was built with ``use_single_cond``.
        """
        if self.use_single_cond != (single_cond is not None):
            needs = "needs" if self.use_single_cond else "takes no"
            message = f"this attention {needs} a single conditioning"
            raise ValueError(message)

        normed = self.adaptive_layernorm(x, single_cond)
        q = self.q_projection(normed)
        k = self.k_projection(normed)
        v = self.v_projection(normed)
        if self.kq_norm:
            # Over all heads at once, before the per-head split.
            q = self.query_layer_norm(q)
            k = self.key_layer_norm(k)

        unbatched = x.ndim == _UNBATCHED_NDIM
        q, k, v = (_split_heads(t, self.num_head) for t in (q, k, v))
        if unbatched:
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        attended = dot_product_attention(q, k, v, mask=mask, bias=pair_logits)
        if unbatched:
            attended = attended.squeeze(0)
        attended = _merge_heads(attended)

        gate_logits = None
        if self.use_gating_query:
            gate_logits = self.gating_query(normed)
            if self.gate_bias:
                gate_logits = gate_logits + self.gate_bias
        return self.adaptive_zero_init(attended, single_cond, gate_logits=gate_logits)


class DiffusionTransformer(nn.Module):
    """The diffusion module's token transformer: conditioned attention + transition.

    ``num_blocks`` blocks share one pair-logit source. The pair condition is normed
    once and projected to logits per super-block of ``super_block_size`` blocks
    (AF3's layout), or normed and projected per block when the spec says so
    (``per_block_pair_layer_norm``).
    """

    def __init__(
        self,
        c_act: int = 768,
        c_single_cond: int = 384,
        c_pair_cond: int = 128,
        num_head: int = 16,
        num_blocks: int = 24,
        super_block_size: int = 4,
        spec: DenseSpec = ALPHAFOLD3,
    ) -> None:
        super().__init__()
        self.c_act = c_act
        self.c_single_cond = c_single_cond
        self.c_pair_cond = c_pair_cond
        self.num_head = num_head
        self.num_blocks = num_blocks
        self.super_block_size = super_block_size
        self.num_super_blocks = num_blocks // super_block_size
        self.per_block_pair = spec.per_block_pair_layer_norm
        self.parallel = spec.parallel_attention_transition

        pair_norm_bias = "pair_input_layer_norm" in spec.affine_norms
        if self.per_block_pair:
            self.pair_input_layer_norm = nn.ModuleList(
                nn.LayerNorm(c_pair_cond, bias=pair_norm_bias)
                for _ in range(num_blocks)
            )
            self.pair_logits_projection = nn.ModuleList(
                nn.Linear(c_pair_cond, num_head, bias=False) for _ in range(num_blocks)
            )
        else:
            self.pair_input_layer_norm = nn.LayerNorm(c_pair_cond, bias=pair_norm_bias)
            self.pair_logits_projection = nn.ModuleList(
                nn.Linear(c_pair_cond, super_block_size * num_head, bias=False)
                for _ in range(self.num_super_blocks)
            )

        self.self_attention = nn.ModuleList(
            SelfAttention(
                c_act,
                c_single_cond,
                use_single_cond=True,
                kq_norm=spec.attention_kq_norm,
                identity_scale=spec.adaptive_identity_scale,
                gating_query=spec.token_attention_gating_query,
                norm_eps=spec.adaptive_norm_eps,
            )
            for _ in range(num_blocks)
        )
        transition = conditioned_transition(spec)
        self.transition_block = nn.ModuleList(
            transition(
                c_act,
                c_single_cond,
                use_single_cond=True,
                identity_scale=spec.adaptive_identity_scale,
                norm_eps=spec.adaptive_norm_eps,
            )
            for _ in range(num_blocks)
        )

    def _block(
        self,
        idx: int,
        act: torch.Tensor,
        mask: torch.Tensor,
        logits: torch.Tensor,
        single_cond: torch.Tensor,
        *,
        parallel: bool = False,
    ) -> torch.Tensor:
        """Block ``idx`` with its ``[heads, tokens, tokens]`` pair logits.

        ``parallel`` sums attention and transition off the same input (only the
        per-block layout has it).
        """
        attention = self.self_attention[idx]
        transition = self.transition_block[idx]
        if parallel:
            return (
                act
                + attention(act, mask, logits, single_cond)
                + transition(act, single_cond)
            )
        return conditioned_residual(
            act,
            single_cond,
            attention=lambda value: attention(value, mask, logits, single_cond),
            transition=transition,
        )

    def forward(
        self,
        act: torch.Tensor,
        mask: torch.Tensor,
        single_cond: torch.Tensor,
        pair_cond: torch.Tensor,
        extra_pair_bias: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,  # noqa: ARG002 - accepted for the engine stack's call signature
    ) -> torch.Tensor:
        """Run every block over ``act``.

        ``key_mask`` is ``[1, N_token]`` bool: ``mask > 0`` made by the caller. The
        engine keys its hoisted pair bias on that tensor's address, so a caller that
        runs the sampler's steps passes one tensor for all of them; made here, it would
        be a new tensor at every call (and inside a compiled region, at every replay).

        ``extra_pair_bias`` is (N_token, N_token), added to every head's pair
        logits in every block. Only the structural-token family supplies one:
        its expander states the token relationships the pair itself cannot,
        having just been built rather than trained on this token set.
        """
        if self.per_block_pair:
            norms, projections = self.pair_input_layer_norm, self.pair_logits_projection
            for idx in range(self.num_blocks):
                logits = projections[idx](norms[idx](pair_cond)).permute(2, 0, 1)  # pyright: ignore[reportIndexIssue]  # a ModuleList when per_block_pair
                if extra_pair_bias is not None:
                    logits = logits + extra_pair_bias[None].to(logits.dtype)
                act = self._block(
                    idx, act, mask, logits, single_cond, parallel=self.parallel
                )
            return act

        normed_pair = self.pair_input_layer_norm(pair_cond)
        for group in range(self.num_super_blocks):
            # [tokens, tokens, blocks * heads] -> [blocks, heads, tokens, tokens]
            logits = self.pair_logits_projection[group](normed_pair)
            logits = logits.unflatten(
                -1, (self.super_block_size, self.num_head)
            ).permute(2, 3, 0, 1)
            if extra_pair_bias is not None:
                logits = logits + extra_pair_bias[None, None].to(logits.dtype)
            for j in range(self.super_block_size):
                idx = group * self.super_block_size + j
                act = self._block(idx, act, mask, logits[j], single_cond)
        return act
