"""ColabDesign's supervised losses, in PyTorch: ``dgram_cce``, ``fape`` and ``rmsd``.

They are the terms the ``fixbb``, ``partial`` and binder-redesign protocols add to the
unsupervised library of :mod:`foldjet.models.design.hallucination.losses` (``colabdesign/af/loss.py``:
``get_dgram_loss``, ``get_fape_loss``, ``get_rmsd_loss`` and the ``_get_pw_loss`` that
gives the first two their homo-oligomer reading). Each is a function of the predictor's
distogram logits or atom37 positions and of the *true* atom37 coordinates the protocol
was given, so each can be checked on its own against the JAX original.

What is easy to get wrong, all kept as upstream has it:

* ``dgram_cce`` and ``fape`` take their glycine decision (CA instead of CB for the
  pseudo-beta) from the sequence **being designed**, not from the native one;
* with ``copies > 1`` the loss is ``(intra + inter) / copies``, where ``inter`` pairs every
  copy's rows with every other copy's columns and keeps the best of the ``C x C``
  assignments in each direction (copies are interchangeable);
* ``rmsd`` aligns on the first ``L`` residues but measures on all of them (``include_L``)
  or on the rest only (the binder, in a redesign), and with three or more copies the rest
  is matched all-against-all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

__all__ = [
    "dgram_loss",
    "fape_loss",
    "kabsch",
    "pairwise_loss",
    "pseudo_beta",
    "rmsd_loss",
]

#: atom37 columns (``residue_constants.atom_order``).
N_INDEX, CA_INDEX, C_INDEX, CB_INDEX = 0, 1, 2, 3
#: ``residue_constants.restype_order['G']``.
GLYCINE = 7

#: The 63 inner bin edges of AlphaFold's 64-bin distogram.
_EDGE_LO, _EDGE_HI, _EDGE_COUNT = 2.3125, 21.6875, 63


def pseudo_beta(
    aatype: Tensor, positions: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor]:
    """AlphaFold's ``pseudo_beta_fn``: CB, or CA for a glycine, and its atom mask."""
    is_gly = (aatype == GLYCINE)[:, None]
    beta = torch.where(is_gly, positions[:, CA_INDEX], positions[:, CB_INDEX])
    weight = torch.where(is_gly[:, 0], mask[:, CA_INDEX], mask[:, CB_INDEX])
    return beta, weight


def pairwise_loss(
    true: Tensor,
    pred: Tensor,
    loss_fn: Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]],
    *,
    weights: Tensor | None = None,
    copies: int = 1,
    return_mtx: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """ColabDesign's ``_get_pw_loss``: a pair loss with the homo-oligomer reading.

    ``loss_fn(t, p, m)`` returns the per-pair matrix and its masked mean over the last
    two axes. With ``copies > 1`` the intra-copy block is the first copy's, and the
    inter-copy loss takes, for every copy of the true structure, the best copy of the
    prediction and the other way round (``i_loss.min(0)`` and ``.min(1)``), summed over
    copies and halved.
    """
    length = true.shape[0]
    if weights is None:
        weights = torch.ones(length, dtype=pred.dtype, device=pred.device)
    mask = weights[:, None] * weights[None, :]
    if copies <= 1:
        mtx, loss = loss_fn(true, pred, mask)
        return mtx if return_mtx else loss
    each, rest = length // copies, copies - 1
    mtx, loss = loss_fn(true[:each, :each], pred[:each, :each], mask[:each, :each])
    t_i, p_i, m_i = true[each:, :each], pred[each:, :each], mask[each:, :each]
    # (C, L, L, F) -> true (C, 1, L, L, F), pred (1, C, L, L, F), mask (C, 1, L, L)
    t_i = t_i.reshape(rest, each, each, -1)
    p_i = p_i.reshape(rest, each, each, -1)
    m_i = m_i.reshape(rest, each, each)
    i_mtx, i_loss = loss_fn(t_i[:, None], p_i[None, :], m_i[:, None])
    i_loss = sum(i_loss.amin(i).sum() for i in (0, 1)) / 2
    if return_mtx:
        return mtx, i_mtx
    return (loss + i_loss) / copies


def dgram_loss(
    logits: Tensor,
    aatype: Tensor,
    true_positions: Tensor,
    true_mask: Tensor,
    seq_mask: Tensor,
    *,
    copies: int = 1,
    return_mtx: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """``dgram_cce``: cross-entropy of the distogram against the true one.

    ``aatype`` is the residue types of the sequence being designed (it picks CA for
    glycine); ``true_positions`` / ``true_mask`` are the atom37 coordinates of the
    backbone to recover.
    """
    beta, weight = pseudo_beta(aatype, true_positions, true_mask)
    distance = (beta[:, None] - beta[None, :]).square().sum(-1, keepdim=True)
    edges = torch.linspace(
        _EDGE_LO, _EDGE_HI, _EDGE_COUNT, device=logits.device, dtype=logits.dtype
    )
    true = F.one_hot((distance > edges.square()).sum(-1), logits.shape[-1]).to(
        logits.dtype
    )

    def cce(t: Tensor, p: Tensor, m: Tensor) -> tuple[Tensor, Tensor]:
        value = -(t * F.log_softmax(p, dim=-1)).sum(-1)
        return value, (value * m).sum((-1, -2)) / (m.sum((-1, -2)) + 1e-8)

    weight = torch.where(seq_mask.bool(), weight, torch.zeros_like(weight))
    return pairwise_loss(
        true, logits, cce, weights=weight, copies=copies, return_mtx=return_mtx
    )


def _robust_norm(x: Tensor, *, keepdim: bool = False, eps: float = 1e-8) -> Tensor:
    return torch.sqrt(x.square().sum(-1, keepdim=keepdim) + eps)


def _frames(n: Tensor, ca: Tensor, c: Tensor) -> Tensor:
    v1, v2 = c - ca, n - ca
    e1 = v1 / _robust_norm(v1, keepdim=True)
    coefficient = (e1 * v2).sum(-1, keepdim=True)
    e2 = v2 - coefficient * e1
    e2 = e2 / _robust_norm(e2, keepdim=True)
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-1)


def _in_frames(rotation: Tensor, translation: Tensor) -> Tensor:
    """Every residue's CA, seen from every other residue's backbone frame."""
    delta = translation[None, :] - translation[:, None]
    return torch.einsum("rji,rsj->rsi", rotation, delta)


def fape_loss(
    positions: Tensor,
    true_positions: Tensor,
    true_mask: Tensor,
    seq_mask: Tensor,
    *,
    clamp: float = 10.0,
    copies: int = 1,
    return_mtx: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """``fape``: frame-aligned point error of the CA atoms, clamped and over ten."""
    mask = torch.where(seq_mask.bool()[:, None], true_mask, torch.zeros_like(true_mask))
    weight = mask[:, N_INDEX] * mask[:, CA_INDEX] * mask[:, C_INDEX]
    true = _in_frames(
        _frames(
            true_positions[:, N_INDEX],
            true_positions[:, CA_INDEX],
            true_positions[:, C_INDEX],
        ),
        true_positions[:, CA_INDEX],
    )
    pred = _in_frames(
        _frames(positions[:, N_INDEX], positions[:, CA_INDEX], positions[:, C_INDEX]),
        positions[:, CA_INDEX],
    )

    def error(t: Tensor, p: Tensor, m: Tensor) -> tuple[Tensor, Tensor]:
        value = torch.clamp(_robust_norm(t - p), 0, clamp) / 10.0
        return value, (value * m).sum((-1, -2)) / (m.sum((-1, -2)) + 1e-8)

    return pairwise_loss(
        true, pred, error, weights=weight, copies=copies, return_mtx=return_mtx
    )


#: Cyclic-Jacobi sweeps of :func:`_jacobi_eigh3`; the off-diagonal norm falls
#: quadratically, so six leave float64 round-off.
_JACOBI_SWEEPS = 6

#: A rotation whose off-diagonal entry is below this fraction of the two diagonal entries is
#: already converged.
_JACOBI_SKIP = 1e-14


def _jacobi_eigh3(matrix: Tensor) -> tuple[Tensor, Tensor]:
    """Eigenvalues (descending) and eigenvectors (columns) of a symmetric ``3 x 3``.

    ``torch.linalg.svd`` / ``eigh`` on CUDA synchronise with the host to read back their
    status, which a CUDA graph cannot capture -- and a hallucination step is exactly a
    captured graph. Cyclic Jacobi is plain tensor arithmetic: it captures, and autograd
    differentiates the unrolled rotations (to round-off, the eigenvector derivative).
    """
    a = matrix
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    v = eye.expand_as(a)
    for _ in range(_JACOBI_SWEEPS):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[..., p, q]
            # a rotation under round-off is skipped: dividing by it would overflow theta^2,
            # and so its gradient
            scale = a[..., p, p].abs() + a[..., q, q].abs() + 1e-300
            small = apq.abs() < _JACOBI_SKIP * scale
            safe = torch.where(small, torch.ones_like(apq), apq)
            theta = (a[..., q, q] - a[..., p, p]) / (2 * safe)
            sign = torch.where(
                theta >= 0, torch.ones_like(theta), -torch.ones_like(theta)
            )
            t = sign / (theta.abs() + torch.sqrt(theta.square() + 1))
            t = torch.where(small, torch.zeros_like(t), t)
            c = 1 / torch.sqrt(t.square() + 1)
            s = t * c
            g = eye.expand_as(a).clone()
            g[..., p, p] = c
            g[..., q, q] = c
            g[..., p, q] = s
            g[..., q, p] = -s
            a = g.transpose(-1, -2) @ a @ g
            v = v @ g
    values = torch.diagonal(a, dim1=-2, dim2=-1)
    order = torch.argsort(values, dim=-1, descending=True)
    values = torch.gather(values, -1, order)
    v = torch.gather(v, -1, order[..., None, :].expand_as(v))
    return values, v


def kabsch(a: Tensor, b: Tensor) -> Tensor:
    """ColabDesign's ``_np_kabsch``: the rotation taking ``a`` onto ``b``.

    ``u @ vh`` of the SVD of ``a^T b``, with the smallest singular direction's sign
    chosen so the product is a rotation and never a reflection. The SVD is built from the
    eigenvectors of ``m^T m`` (:func:`_jacobi_eigh3`), in float64, so that it can sit
    inside a captured step; the two largest left vectors are ``m v / sigma`` and the
    third is their cross product, signed to make ``det = +1``.
    """
    dtype = a.dtype
    m = a.transpose(-1, -2).double() @ b.double()
    values, v = _jacobi_eigh3(m.transpose(-1, -2) @ m)
    sigma = torch.sqrt(torch.clamp(values, min=1e-300))
    u1 = (m @ v[..., :, 0:1])[..., 0] / sigma[..., 0:1]
    u2 = (m @ v[..., :, 1:2])[..., 0] / sigma[..., 1:2]
    u3 = torch.cross(u1, u2, dim=-1)
    det_v = (v[..., :, 0] * torch.cross(v[..., :, 1], v[..., :, 2], dim=-1)).sum(-1)
    u3 = u3 * torch.where(det_v >= 0, 1.0, -1.0).to(u3.dtype)[..., None]
    u = torch.stack([u1, u2, u3], dim=-1)
    return (u @ v.transpose(-1, -2)).to(dtype)


def rmsd_loss(
    positions: Tensor,
    true_positions: Tensor,
    true_mask: Tensor,
    seq_mask: Tensor,
    *,
    first: int | None = None,
    include_first: bool = True,
    copies: int = 1,
) -> tuple[Tensor, Callable[[Tensor], Tensor]]:
    """``rmsd`` after aligning on the first ``first`` residues, and the alignment.

    ``first`` is ColabDesign's ``L``: how many residues the superposition is fitted on
    (all of them when ``None``). ``include_first=False`` measures the RMSD of the
    remaining residues only -- a binder after the target was superposed. The returned
    function applies the fitted superposition to any coordinates.
    """
    true = true_positions[:, CA_INDEX]
    pred = positions[:, CA_INDEX]
    weights = torch.where(
        seq_mask.bool(),
        true_mask[:, CA_INDEX],
        torch.zeros_like(true_mask[:, CA_INDEX]),
    )
    weights = (weights / (weights.sum(-1, keepdim=True) + 1e-8))[..., None]
    length = true.shape[-2]
    if copies > 1:
        if first is None:
            first = rest_len = length // copies
            others = copies - 1
        else:
            rest_len, others = (length - first) // copies, copies
    else:
        first, rest_len, others = (
            (length, 0, 0) if first is None else (first, length - first, 1)
        )
    if rest_len == 0:
        t_a, p_a, w_a = true, pred, weights
    else:
        t_a, p_a, w_a = (x[..., :first, :] for x in (true, pred, weights))
        t_r, p_r, w_r = (x[..., first:, :] for x in (true, pred, weights))
    t_mu = (t_a * w_a).sum(-2, keepdim=True) / w_a.sum((-1, -2))
    p_mu = (p_a * w_a).sum(-2, keepdim=True) / w_a.sum((-1, -2))
    rotation = kabsch((p_a - p_mu) * w_a, t_a - t_mu)

    def align(x: Tensor) -> Tensor:
        return (x - p_mu) @ rotation + t_mu

    def msd(t: Tensor, p: Tensor, w: Tensor) -> Tensor:
        return (w * (align(p) - t).square()).sum((-1, -2))

    if rest_len == 0:
        value = msd(true, pred, weights)
    elif others > 1:
        w_total = w_r.sum((-1, -2))
        t_r = t_r.reshape(-1, others, 1, rest_len, 3).transpose(0, -3)
        p_r = p_r.reshape(-1, 1, others, rest_len, 3).transpose(0, -3)
        w_r = w_r.reshape(-1, others, 1, rest_len, 1).transpose(0, -3)
        inter = msd(t_r, p_r, w_r)
        inter = ((inter.amin(0).sum(0) + inter.amin(1).sum(0)) / 2).reshape(())
        value = inter + msd(t_a, p_a, w_a) if include_first else inter / w_total
    elif include_first:
        value = msd(true, pred, weights)
    else:
        value = msd(t_r, p_r, w_r) / w_r.sum((-1, -2))
    return torch.sqrt(value + 1e-8), align
