"""Released-layout triangle update (the offline converter's parameter container).

The parameter names are those of the released checkpoints; the math is the
shared triangle update of ``routing.reference_triangle``.
"""

import torch
import torch.nn as nn

from foldjet.models.checkpoints.legacy.routing import reference_triangle

#: Contraction over the third token k: edges (i, k) and (j, k) for the
#: "outgoing" update, (k, i) and (k, j) for the "incoming" one.
_OUTGOING = "cik,cjk->cij"
_INCOMING = "ckj,cki->cij"


class TriangleMultiplication(nn.Module):
    """Pair update through triangles of edges, gated (outgoing or incoming)."""

    def __init__(
        self,
        c_pair: int = 128,
        _outgoing: bool = True,  # noqa: FBT001, FBT002 - positional flag is public API
        hidden_dim: int | None = None,
        divide_by_length: bool = False,  # noqa: FBT001, FBT002 - positional flag is public API
    ) -> None:
        super().__init__()
        self.c_pair = c_pair
        #: Read by the shared triangle update (engine): the contraction is
        #: divided by the sequence length before the centre norm. Exact mode only.
        self.divide_by_length = divide_by_length
        #: The projection width; AF3 ties it to the channel count, one family's
        #: template stack widens it without widening the pair.
        width = hidden_dim or c_pair
        self.equation = _OUTGOING if _outgoing else _INCOMING
        layers = {
            "left_norm_input": nn.LayerNorm(c_pair),
            "projection": nn.Linear(c_pair, 2 * width, bias=False),
            "gate": nn.Linear(c_pair, 2 * width, bias=False),
            "center_norm": nn.LayerNorm(width),
            "output_projection": nn.Linear(width, c_pair, bias=False),
            "gating_linear": nn.Linear(c_pair, c_pair, bias=False),
        }
        for name, layer in layers.items():
            self.add_module(name, layer)

    def forward(self, pair: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return the update (a delta) for ``pair`` [N, N, C] under ``mask`` [N, N]."""
        return reference_triangle(self, pair, mask)
