"""Released-layout pair and MSA attention (offline converter containers).

Parameter names follow the released checkpoints.
"""

import torch
import torch.nn as nn

from foldjet.models.checkpoints.legacy.reference.attention import (
    dot_product_attention,
)
from foldjet.modules.dense.spec import ALPHAFOLD3, DenseSpec


def _row_chunked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mask: torch.Tensor | None,
    bias: torch.Tensor | None,
    budget: int = 450_000_000,
) -> torch.Tensor:
    """Attention over the row axis, in batches small enough to allocate.

    The logits are (rows, heads, n, n) and the row count IS the token count, so
    the temporary grows as the CUBE of it: 594 tokens asks for 9 GiB and 1140
    for 68. The bound is a platform-neutral budget on the N-squared score
    batch, rounded down to a power of two, which is the vendor's own rule.

    The bias is shared across rows -- it is a per-head pair term, not a per-row
    one -- so it rides each batch whole rather than being sliced.
    """
    rows, _, tokens, _ = q.shape
    chunk = max(1, budget // max(1, tokens * tokens))
    chunk = 1 << (chunk.bit_length() - 1)
    if chunk >= rows:
        return dot_product_attention(q, k, v, mask=mask, bias=bias)
    parts = [
        dot_product_attention(
            q[start : start + chunk],
            k[start : start + chunk],
            v[start : start + chunk],
            mask=None if mask is None else mask[start : start + chunk],
            bias=bias,
        )
        for start in range(0, rows, chunk)
    ]
    return torch.concatenate(parts, dim=0)


def _split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """[b, n, h*d] -> [b, h, n, d]."""
    return x.unflatten(-1, (heads, -1)).transpose(-2, -3)


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    """[b, h, n, d] -> [b, n, h*d]."""
    return x.transpose(-2, -3).flatten(-2)


class GridSelfAttention(nn.Module):
    """Gated attention along the rows of the pair grid (columns when ``transpose``).

    Each row i attends over j with a per-head bias projected from the pair
    itself; the output is gated by a sigmoid of a pair projection.
    """

    def __init__(
        self,
        c_pair: int = 128,
        num_head: int = 4,
        transpose: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
        spec: DenseSpec = ALPHAFOLD3,
        qkv_dim: int | None = None,
        dual_output: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
    ) -> None:
        super().__init__()
        #: A second output projection per direction, combined as
        #: ``kept + transpose(other)``. The trunk's single projection is that
        #: sum already; a head trained with two needs both.
        self.dual_output = dual_output
        self.c_pair = c_pair
        self.num_head = num_head
        self.qkv_dim = qkv_dim or c_pair // num_head
        self.transpose = transpose
        self.transposed_bias = transpose and spec.transposed_column_pair_bias
        #: The ending-node direction is NOT turned back: the two directions are
        #: one module whose single output projection reads them in that mixed
        #: orientation, so the sum is taken as it stands.
        self.untransposed_output = (
            transpose and spec.untransposed_column_pair_output and not dual_output
        )
        width = num_head * self.qkv_dim
        biased = spec.triangle_attention_bias
        self.act_norm = nn.LayerNorm(c_pair)
        self.pair_bias_projection = nn.Linear(c_pair, num_head, bias=False)
        for name in ("q_projection", "k_projection", "v_projection"):
            self.add_module(name, nn.Linear(c_pair, width, bias=False))
        self.gating_query = nn.Linear(c_pair, width, bias=biased)
        self.output_projection = nn.Linear(width, c_pair, bias=biased)
        if dual_output:
            self.output_projection_transposed = nn.Linear(width, c_pair, bias=biased)

    def _attention(
        self, pair: torch.Tensor, mask: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        heads = [
            _split_heads(proj(pair), self.num_head)
            for proj in (self.q_projection, self.k_projection, self.v_projection)
        ]
        mixed = _merge_heads(_row_chunked_attention(*heads, mask=mask, bias=bias))
        gated = torch.sigmoid(self.gating_query(pair)) * mixed
        kept = self.output_projection(gated)
        if self.dual_output:
            return kept, self.output_projection_transposed(gated)
        return kept

    def forward(self, pair: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Update [N, N, c_pair] for ``pair`` [N, N, c_pair] under ``mask`` [N, N]."""
        pair = self.act_norm(pair)
        bias = self.pair_bias_projection(pair).permute(2, 0, 1)
        if self.transposed_bias:
            bias = bias.transpose(-1, -2)
        rows = pair.permute(1, 0, 2) if self.transpose else pair
        result = self._attention(rows, mask, bias)
        if isinstance(result, tuple):
            kept, other = result
            if self.transpose:
                kept, other = kept.permute(1, 0, 2), other.permute(1, 0, 2)
            return kept + other.transpose(-2, -3)
        if self.transpose and not self.untransposed_output:
            return result.permute(1, 0, 2)
        return result

    def residual(self, pair: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``pair + forward(pair, mask)``.

        ``mask`` is the outer-product pair mask, as everywhere in the dense graph.
        """
        return pair + self(pair, mask)


class MSAAttention(nn.Module):
    """MSA rows averaged along tokens with weights from the pair (no queries or keys).

    The weights are a softmax over j of a per-head pair projection, the same
    for every MSA row; the averaged values are gated by the MSA itself.
    """

    def __init__(
        self,
        c_msa: int = 64,
        c_pair: int = 128,
        num_head: int = 8,
        value_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.c_msa = c_msa
        self.c_pair = c_pair
        self.num_head = num_head
        self.value_dim = value_dim or c_msa // num_head
        width = num_head * self.value_dim
        self.act_norm = nn.LayerNorm(c_msa)
        self.pair_norm = nn.LayerNorm(c_pair)
        self.pair_logits = nn.Linear(c_pair, num_head, bias=False)
        self.v_projection = nn.Linear(c_msa, width, bias=False)
        self.gating_query = nn.Linear(c_msa, width, bias=False)
        self.output_projection = nn.Linear(width, c_msa, bias=False)

    def forward(
        self, msa: torch.Tensor, msa_mask: torch.Tensor, pair: torch.Tensor
    ) -> torch.Tensor:
        """Return the update [S, N, c_msa] for ``msa``, its mask [S, N] and ``pair``."""
        msa = self.act_norm(msa)
        logits = self.pair_logits(self.pair_norm(pair)).permute(2, 0, 1)
        # A token no MSA row covers is a key nobody attends to. Masked MSA rows
        # reach the pair only through the outer product mean, which masks them
        # again, so a per-row value mask here is redundant.
        logits += 1e9 * (torch.max(msa_mask, dim=0).values - 1.0)
        weights = torch.softmax(logits, dim=-1)
        values = self.v_projection(msa).unflatten(-1, (self.num_head, -1))
        mixed = torch.einsum("hqk, bkhc -> bqhc", weights.to(values.dtype), values)
        mixed = mixed.flatten(-2)
        return self.output_projection(torch.sigmoid(self.gating_query(msa)) * mixed)

    def residual(
        self, msa: torch.Tensor, msa_mask: torch.Tensor, pair: torch.Tensor
    ) -> torch.Tensor:
        """``msa + forward(msa, msa_mask, pair)``."""
        return msa + self(msa, msa_mask, pair)
