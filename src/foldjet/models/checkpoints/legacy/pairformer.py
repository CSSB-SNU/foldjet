"""Released-layout trunk blocks (offline converter graph): pairformer and MSA blocks.

Both blocks share one pair track -- triangle multiplication out / in, row and
column triangle attention, pair transition -- run either sequentially (each
update reads the running pair) or in parallel (every update reads the pair
entering the stage and the deltas are summed), as ``DenseSpec`` says.
"""

import torch
import torch.nn as nn

from foldjet.models.checkpoints.legacy.attention import (
    GridSelfAttention,
    MSAAttention,
)
from foldjet.models.checkpoints.legacy.primitives import OuterProductMean, Transition
from foldjet.models.checkpoints.legacy.reference.composition import (
    MSAUpdateConfig,
    msa_pair_update,
    msa_row_update,
)
from foldjet.models.checkpoints.legacy.routing import (
    transition_residual,
    triangle_residual,
)
from foldjet.models.checkpoints.legacy.transformer import SelfAttention
from foldjet.models.checkpoints.legacy.triangle_multiplication import (
    TriangleMultiplication,
)
from foldjet.modules.dense.spec import ALPHAFOLD3, DenseSpec


def _add_pair_track(
    block: nn.Module,
    *,
    c_pair: int,
    spec: DenseSpec,
    heads: int,
    with_attention: bool,
    transition_factor: int,
    tri_hidden_dim: int | None = None,
    attention_kwargs: dict | None = None,
) -> None:
    """Register the pair-track modules on ``block`` under the checkpoint names."""
    for name, outgoing in (
        ("triangle_multiplication_outgoing", True),
        ("triangle_multiplication_incoming", False),
    ):
        block.add_module(
            name,
            TriangleMultiplication(
                c_pair=c_pair,
                _outgoing=outgoing,
                hidden_dim=tri_hidden_dim,
                divide_by_length=spec.triangle_mul_divide_by_length,
            ),
        )
    if with_attention:
        for name, transpose in (("pair_attention1", False), ("pair_attention2", True)):
            block.add_module(
                name,
                GridSelfAttention(
                    c_pair=c_pair,
                    num_head=heads,
                    transpose=transpose,
                    spec=spec,
                    **(attention_kwargs or {}),
                ),
            )
    block.pair_transition = Transition(
        c_x=c_pair, num_intermediate_factor=transition_factor
    )


def _pair_sequential(
    block: nn.Module, pair: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Each pair update reads (and is added to) the running pair."""
    pair = triangle_residual(block.triangle_multiplication_outgoing, pair, mask)
    pair = triangle_residual(block.triangle_multiplication_incoming, pair, mask)
    if block.with_pair_attention:
        pair = block.pair_attention1.residual(pair, mask)
        pair = block.pair_attention2.residual(pair, mask)
    return transition_residual(block.pair_transition, pair)


def _triangle_deltas(
    block: nn.Module, pair: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return block.triangle_multiplication_outgoing(
        pair, mask
    ) + block.triangle_multiplication_incoming(pair, mask)


def _attention_deltas(
    block: nn.Module, pair: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return block.pair_attention1(pair, mask=mask) + block.pair_attention2(
        pair, mask=mask
    )


class PairformerBlock(nn.Module):
    """Pair track; with ``with_single``, pair-biased single attention + transition."""

    def __init__(
        self,
        n_heads: int = 16,
        c_pair: int = 128,
        c_single: int = 384,
        c_hidden_mul: int = 128,  # noqa: ARG002 - public constructor argument, kept for the call API
        n_heads_pair: int = 4,
        num_intermediate_factor: int = 4,
        single_intermediate_factor: int | None = None,
        with_single: bool = True,  # noqa: FBT001, FBT002 - positional flag is public API
        with_pair_attention: bool = True,  # noqa: FBT001, FBT002 - positional flag is public API
        spec: DenseSpec = ALPHAFOLD3,
        pair_qkv_dim: int | None = None,
        dual_output: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
        tri_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.with_single = with_single
        self.num_intermediate_factor = num_intermediate_factor
        # A family that folds from a language model keeps only the triangle
        # multiplications: building the attentions anyway would leave them at
        # random init, and its checkpoint carries no weights for them.
        self.with_pair_attention = with_pair_attention
        _add_pair_track(
            self,
            c_pair=c_pair,
            spec=spec,
            heads=n_heads_pair,
            with_attention=with_pair_attention,
            transition_factor=num_intermediate_factor,
            tri_hidden_dim=tri_hidden_dim,
            attention_kwargs={"qkv_dim": pair_qkv_dim, "dual_output": dual_output},
        )
        self.c_single = c_single
        #: Every update reads the representation ENTERING the block and their
        #: results are summed into it, where AF3 threads each update through the
        #: running activation.
        self.parallel = spec.parallel_pairformer_block
        if with_single:
            self.single_pair_logits_norm = nn.LayerNorm(c_pair)
            self.single_pair_logits_projection = nn.Linear(c_pair, n_heads, bias=False)
            self.single_attention_ = SelfAttention(
                c_x=c_single,
                num_head=n_heads,
                use_single_cond=False,
                gate_bias=spec.single_attention_gate_bias,
            )
            # The single transition normally widens by the same factor as the
            # pair one. A stack that narrows only its pair transition says so.
            self.single_transition = Transition(
                c_x=c_single,
                num_intermediate_factor=(
                    num_intermediate_factor
                    if single_intermediate_factor is None
                    else single_intermediate_factor
                ),
            )

    def run_dense(
        self,
        pair: torch.Tensor,
        pair_mask: torch.Tensor,
        single: torch.Tensor | None,
        seq_mask: torch.Tensor | None,
        extra_pair_bias: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run this block for :func:`foldjet.modules.engine.graph.run_block`.

        The dense calling convention.
        """
        if single is None:
            return self(pair, pair_mask=pair_mask)
        return self(pair, pair_mask, single, seq_mask, extra_pair_bias=extra_pair_bias)

    def forward(
        self,
        pair: torch.Tensor,
        pair_mask: torch.Tensor,
        single: torch.Tensor | None = None,
        seq_mask: torch.Tensor | None = None,
        extra_pair_bias: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return the updated ``pair`` [N, N, c_pair] (and ``single`` [N, c_single]).

        ``extra_pair_bias`` [N, N] is added to the single attention's pair logits
        on every head; only the structural-token refiner supplies one.
        """
        entering = pair
        if self.parallel:
            # The fused residual helpers add into the running activation, which
            # is the schedule this family does not use; call the modules for
            # their deltas instead.
            deltas = _triangle_deltas(self, entering, pair_mask)
            if self.with_pair_attention:
                # Summed one at a time (not as one pair of attentions): the
                # rounding order of the release-layout graph.
                deltas = deltas + self.pair_attention1(entering, mask=pair_mask)
                deltas = deltas + self.pair_attention2(entering, mask=pair_mask)
            pair = entering + deltas + self.pair_transition(entering)
        else:
            pair = _pair_sequential(self, pair, pair_mask)
        if not self.with_single:
            return pair

        if single is None or seq_mask is None:
            message = "Single-track pairformer requires single features and a mask"
            raise ValueError(message)
        # A parallel block's single reads the pair ENTERING it, not the one its
        # own pair track just produced. Sequential blocks thread the updated
        # pair through, which is the other schedule entirely.
        source = entering if self.parallel else pair
        logits = self.single_pair_logits_projection(
            self.single_pair_logits_norm(source)
        ).permute(2, 0, 1)
        if extra_pair_bias is not None:
            logits = logits + extra_pair_bias[None].to(logits.dtype)
        update: torch.Tensor = self.single_attention_(
            single, seq_mask, pair_logits=logits
        )
        if self.parallel:
            # Both single updates read the single entering the block.
            return pair, single + update + self.single_transition(single)
        single += update
        return pair, transition_residual(self.single_transition, single)


class EvoformerBlock(nn.Module):
    """MSA block: outer product mean and MSA row update, then the pair track."""

    def __init__(
        self,
        c_msa: int = 64,
        c_pair: int = 128,
        n_heads_pair: int = 4,
        spec: DenseSpec = ALPHAFOLD3,
    ) -> None:
        super().__init__()
        self.msa_update_config = MSAUpdateConfig(
            order="msa_first" if spec.msa_update_before_opm else "opm_first"
        )
        self.outer_product_mean = OuterProductMean(
            c_msa=c_msa,
            num_output_channel=c_pair,
            num_outer_channel=spec.opm_channel,
            projection_bias=spec.opm_projection_bias,
            groups=spec.opm_groups,
            bias_after_norm=spec.opm_bias_after_norm,
            clamped_norm=spec.opm_clamped_norm,
        )
        self.msa_attention1 = MSAAttention(
            c_msa=c_msa, c_pair=c_pair, value_dim=spec.msa_value_dim
        )
        self.msa_transition = Transition(c_x=c_msa)
        self.with_pair_attention = spec.pair_attention
        _add_pair_track(
            self,
            c_pair=c_pair,
            spec=spec,
            heads=n_heads_pair,
            with_attention=self.with_pair_attention,
            transition_factor=4,
        )
        #: Two parallel stages: the two triangle multiplications and the
        #: transition all read the post-outer-product pair and are summed into
        #: it, then both attention directions read that result and are summed in
        #: turn. AF3 threads all five sequentially. The MSA row update is
        #: parallel too: its transition reads the MSA entering the block.
        self.parallel = spec.parallel_msa_block

    def _msa_update(
        self, msa: torch.Tensor, pair: torch.Tensor, msa_mask: torch.Tensor
    ) -> torch.Tensor:
        if self.parallel:
            # The transition reads the MSA entering the block, as the attention
            # does, and both deltas are summed into it.
            return (
                msa
                + self.msa_attention1(msa, msa_mask, pair)
                + self.msa_transition(msa)
            )
        return msa_row_update(
            msa,
            pair,
            attention_residual=lambda m, z: self.msa_attention1.residual(
                m, msa_mask, z
            ),
            transition_residual=lambda m: transition_residual(self.msa_transition, m),
        )

    def _pair_update(self, pair: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        if not self.parallel:
            return _pair_sequential(self, pair, pair_mask)
        pair = pair + (
            _triangle_deltas(self, pair, pair_mask) + self.pair_transition(pair)
        )
        if not self.with_pair_attention:
            return pair
        return pair + _attention_deltas(self, pair, pair_mask)

    def forward(
        self,
        msa: torch.Tensor,
        pair: torch.Tensor,
        msa_mask: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the updated (msa [S, N, c_msa], pair [N, N, c_pair])."""
        new_msa, new_pair = msa_pair_update(
            msa,
            pair,
            config=self.msa_update_config,
            outer_product_delta=lambda m: self.outer_product_mean(m, msa_mask),
            msa_residual=lambda m, z: self._msa_update(m, z, msa_mask),
            pair_residual=lambda z: self._pair_update(z, pair_mask),
        )
        if new_msa is None:
            message = "MSA update unexpectedly removed the MSA track"
            raise RuntimeError(message)
        return new_msa, new_pair
