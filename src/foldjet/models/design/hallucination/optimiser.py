"""Mosaic's ``simplex_APGM``: accelerated projected gradient descent on the simplex.

The other hallucination programs descend logits (:func:`~foldjet.models.design.hallucination.loop.norm_seq_grad`
and a plain SGD step). Mosaic (escalante-bio, MIT) holds a probability vector per
position instead and runs, for ``n_steps``,

    ``v = x + momentum * (x - x_prev)``                 (the point the loss is read at)
    ``g = d loss / d v``;  ``g -= mean(g, -1)``;  ``g *= min(1, sqrt(N) / ||g||)``
    ``x_prev, x = x, project_simplex(v - stepsize * g)``

where ``N`` is the number of positions and ``project_simplex`` is the Euclidean
projection of every row onto the unit simplex (``projection_simplex`` of
``mosaic.optimizers``, itself Blondel's). The predictor is handed ``v`` itself -- no
softmax, no gain -- and the design Mosaic keeps is the ``x`` the lowest-loss ``v`` was
followed by (its own comment: "this isn't exactly right, because we evaluated loss at
``v``, not ``x``").

Everything here is plain tensor arithmetic with no host read, so the whole step -- fold,
backward, this update -- is one CUDA graph like every other row's
(:mod:`foldjet.models.design.hallucination.graph`); :func:`project_simplex` is a sort, a cumulative
sum and a gather. Upstream projects in float64 on the host; this one runs in the
parameter's dtype, and the test compares it with a float64 reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["apgm_input", "apgm_next", "project_simplex"]


def project_simplex(values: Tensor) -> Tensor:
    """Project every row of ``values`` (``[..., K]``) onto the unit simplex.

    ``argmin_{y >= 0, sum y = 1} ||y - x||`` by the sort-and-threshold rule: with the row
    sorted descending as ``u``, ``rho`` is the number of entries with
    ``u_j - (cumsum(u)_j - 1) / j > 0`` and the threshold is
    ``(cumsum(u)_rho - 1) / rho``.
    """
    ordered = torch.sort(values, dim=-1, descending=True).values
    cumulative = torch.cumsum(ordered, dim=-1) - 1
    rank = torch.arange(
        1, values.shape[-1] + 1, device=values.device, dtype=values.dtype
    )
    rho = (ordered - cumulative / rank > 0).sum(-1, keepdim=True)
    theta = cumulative.gather(-1, rho - 1) / rho.to(values.dtype)
    return torch.clamp(values - theta, min=0)


def apgm_input(params: Tensor, previous: Tensor, momentum: float) -> Tensor:
    """The extrapolated point ``v`` the loss is evaluated at."""
    return params + momentum * (params - previous)


def apgm_next(
    params: Tensor,
    previous: Tensor,
    grad: Tensor,
    *,
    momentum: float,
    stepsize: float,
) -> Tensor:
    """The next iterate from ``grad``, the gradient of the loss with respect to ``params``.

    The loss is a function of ``v = params + momentum * (params - previous)`` and the
    caller differentiates it with respect to ``params`` (the leaf the CUDA graph owns),
    so the gradient at ``v`` is ``grad / (1 + momentum)`` -- exactly, ``v`` being linear
    in ``params``. It is centred over the amino-acid axis (a simplex step has no
    component along the all-ones direction), NaNs become 0 as upstream's
    ``nan_to_num``, and it is clipped to Frobenius norm ``sqrt(N)``.
    """
    with torch.no_grad():
        g = torch.nan_to_num(grad / (1 + momentum))
        g = g - g.mean(dim=-1, keepdim=True)
        limit = float(g.shape[-2]) ** 0.5
        norm = torch.linalg.vector_norm(g)
        g = g * torch.clamp(limit / (norm + 1e-30), max=1.0)
        v = apgm_input(params, previous, momentum)
        return project_simplex(v - stepsize * g)
