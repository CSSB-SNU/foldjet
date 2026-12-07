"""Released-layout transition and outer-product-mean (offline converter containers).

Parameter names follow the released checkpoints; the transition math is the
shared ``routing.reference_transition``.
"""

import torch
import torch.nn as nn

from foldjet.models.checkpoints.legacy.routing import reference_transition


class Transition(nn.Module):
    """LayerNorm, gated (SwiGLU) widening by ``num_intermediate_factor``, projection."""

    def __init__(self, c_x: int, num_intermediate_factor: int = 4) -> None:
        super().__init__()
        self.num_intermediate_factor = num_intermediate_factor
        self.c_in = c_x
        hidden = num_intermediate_factor * c_x
        self.input_layer_norm = nn.LayerNorm(c_x)
        # One projection holds both halves of the gated unit.
        self.transition1 = nn.Linear(c_x, 2 * hidden, bias=False)
        self.transition2 = nn.Linear(hidden, c_x, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the transition's output (no residual)."""
        return reference_transition(self, x)


class OuterProductMean(nn.Module):
    """MSA -> pair update: per token pair, MSA-row mean of left x right projections.

    ``groups > 1`` is the grouped variant (products within each group, summed
    over depth, then a norm). The exact-mode variants change only where the
    pair count enters: clamped at one (``clamped_norm``) and / or after the
    output bias (``bias_after_norm``).
    """

    def __init__(
        self,
        c_msa: int = 64,
        num_output_channel: int = 128,
        num_outer_channel: int = 32,
        projection_bias: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
        groups: int = 1,
        bias_after_norm: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
        clamped_norm: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
    ) -> None:
        super().__init__()
        self.c_msa = c_msa
        self.num_outer_channel = num_outer_channel
        self.num_output_channel = num_output_channel
        self.groups = groups
        self.bias_after_norm = bias_after_norm
        self.clamped_norm = clamped_norm
        #: Offset added to the pair count before the divide (AF3's normalisation).
        self.epsilon = 1e-3

        k = num_outer_channel
        self.layer_norm_input = nn.LayerNorm(c_msa)
        self.left_projection = nn.Linear(c_msa, groups * k, bias=projection_bias)
        self.right_projection = nn.Linear(c_msa, groups * k, bias=projection_bias)
        if groups > 1:
            # Grouped: the outer product contracts only the MSA-depth axis and
            # BROADCASTS the group index, giving G*K*K products where one group
            # gives K*K. The product norm carries eps 0.1 because the depth axis
            # is summed and never divided; that norm is what absorbs the scale.
            self.product_norm = nn.LayerNorm(groups * k * k, eps=0.1)
        leading = (groups,) if groups > 1 else ()
        self.output_w = nn.Parameter(torch.randn(*leading, k, k, num_output_channel))
        self.output_b = nn.Parameter(torch.randn(num_output_channel))

    def forward(self, msa: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Pair update [N, N, out] from ``msa`` [S, N, C] and its ``mask`` [S, N]."""
        weight = mask.to(msa.dtype).unsqueeze(-1)
        normed = self.layer_norm_input(msa)
        left = weight * self.left_projection(normed)
        right = weight * self.right_projection(normed)
        if self.groups > 1:
            return self._grouped(left, right)
        if not (self.bias_after_norm or self.clamped_norm):
            from foldjet.models.checkpoints.legacy.reference.attention import (  # noqa: PLC0415 - deferred until the ungrouped path runs (import time)
                af3_outer_product_mean,
            )

            # Mean over MSA rows, offset ``epsilon``, bias before the divide;
            # the fast mode runs this for every family.
            return af3_outer_product_mean(
                left, right, weight, self.output_w, self.output_b, eps=self.epsilon
            )
        return self._exact_variant(left, right, weight)

    def _exact_variant(
        self, left: torch.Tensor, right: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        """Run the exact mode's release variants, which fold alike (<= 0.1 A)."""
        # products[j, c, e, i] = sum_s left[s, i, c] * right[s, j, e]
        products = torch.einsum("acb,ade->dceb", left.permute(0, 2, 1), right)
        projected = torch.einsum("dceb,cef->dbf", products, self.output_w)
        count = torch.einsum("abc,adc->bdc", weight, weight)
        # A clamp at one against AF3's offset: a scale, not an offset.
        divisor = count.clamp_min(1.0) if self.clamped_norm else self.epsilon + count
        if self.bias_after_norm:
            # Divide FIRST, so the output bias is not scaled by the pair count.
            return projected.permute(1, 0, 2) / divisor + self.output_b
        return (projected + self.output_b).permute(1, 0, 2) / divisor

    def _grouped(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Outer products taken WITHIN each group, summed over MSA depth only."""
        g, k = self.groups, self.num_outer_channel
        products = torch.einsum(
            "sigk,sjgl->ijgkl", left.unflatten(-1, (g, k)), right.unflatten(-1, (g, k))
        )
        normed = self.product_norm(products.flatten(-3))
        weight = self.output_w.reshape(g * k * k, self.num_output_channel)
        return torch.einsum("ijn,nf->ijf", normed, weight) + self.output_b
