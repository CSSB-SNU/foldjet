"""The losses a binder hallucination descends, as functions of a prediction.

Every term here takes a :class:`foldjet.design.readout.Predicted` -- the AF2
network's own ``AF2Output``, a :class:`~foldjet.design.readout.Prediction` an
adapter built, or a stub with the right attributes -- and returns a scalar, so each
can be checked on its own. None of them knows which predictor folded the complex.

The set is BindCraft's eleven, which is the widest of the three programs: it is
ColabDesign's ``AfDesign`` binder losses (``colabdesign/af/loss.py``,
``_loss_binder``) plus the four BindCraft adds as callbacks in
``functions/colabdesign_utils.py`` -- radius of gyration, interface pTM, helicity and
the N-to-C terminus distance -- and the twelfth, ``epitope``, is ef2inv's second
cross-chain block. BoltzDesign1 and ef2inv use a subset: which, and at what weight,
is :attr:`~foldjet.design.hallucination.spec.HallucinationSpec.weights`.

What the terms are computed from, and the places the arithmetic is easy to get wrong:

* ``plddt`` is ``1 - pLDDT`` averaged over the **binder**; ``pae`` is the predicted
  aligned error divided by :attr:`~.HallucinationSpec.pae_scale` (31), symmetrised,
  averaged over the binder's rows and every column (so binder-binder *and*
  binder-target), and ``i_pae`` the same quantity over the binder rows and the target
  columns only.
* ``con`` and ``i_con`` are the two-level ``min_k`` all three programs use: for every
  row, the mean of the ``num`` smallest contact values over the allowed columns, then
  the mean of those over the allowed rows. The contact value of a pair is a
  categorical cross-entropy against the distogram renormalised below the cutoff
  (``binary=False``), not the plain probability of being in contact. Which side the
  outer average runs over is :attr:`ContactSpec.rows`; with a hotspot and
  :attr:`~.HallucinationSpec.hotspot_rows`, ColabDesign swaps the two, which is what
  BindCraft runs.
* ``helix`` is BindCraft's own callback, not ColabDesign's ``get_helix_loss``: the
  *binary* contact loss at a 6 A cutoff over the ``i - j == 3`` diagonal of the binder
  block. BoltzDesign1's ``helix_loss`` is the same statement.
* ``rg`` is an ELU hinge above ``2.38 * n ** 0.365`` A. BindCraft measures the radius
  on the binder's CA atoms; ef2inv, whose coordinates come out of a no-grad diffusion
  sampler, measures it on the binder block of the distogram
  (:attr:`~.HallucinationSpec.rg`). ``NC`` is a ReLU of an ELU hinge above 7 A on the
  binder's CA atoms.
* ``i_ptm`` is ``1 - ipTM``; ``exp_res`` is ``1 - sigmoid`` of the
  experimentally-resolved head at CA. ``exp_res`` and ``seq_ent`` carry weight 0 in
  BindCraft, so they never move the trajectory, but ColabDesign sums them into the
  total and so do we.

The weighted sum is ColabDesign's: ``sum(v * w[k] if k in w else v)``, so a term with
no weight entry enters the total unweighted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from foldjet.design.hallucination.spec import CA_INDEX, ContactSpec
from foldjet.design.readout import require

if TYPE_CHECKING:
    from collections.abc import Mapping

    from foldjet.design.hallucination.spec import HallucinationSpec
    from foldjet.design.readout import Predicted

__all__ = [
    "CA_INDEX",
    "ContactSpec",
    "Layout",
    "binder_block_mask",
    "binder_losses",
    "binder_masks",
    "contact_loss",
    "contact_map_loss",
    "distogram_bins",
    "distogram_mean_radius_of_gyration_loss",
    "experimentally_resolved_loss",
    "helix_loss",
    "interface_ptm_loss",
    "masked_mean",
    "min_k",
    "offset_from_residue_index",
    "pae_loss",
    "plddt_loss",
    "radius_of_gyration_loss",
    "sequence_entropy_loss",
    "termini_distance_loss",
    "weighted_total",
]

#: Bin counts the distogram heads come in: AlphaFold's 64 and the template's 39.
_BINS_64 = 64
_BINS_39 = 39

#: What ``_get_con_loss`` subtracts from the logits of the bins outside the cutoff.
_MASKED_LOGIT = 1e7

#: The radius-of-gyration threshold is ``2.38 * n ** 0.365`` angstrom -- the same
#: constants in BindCraft's ``add_rg_loss``, BoltzDesign1's and ef2inv's.
_RG_SCALE = 2.38
_RG_EXPONENT = 0.365

#: The longest distance ef2inv's distogram radius of gyration counts (its
#: ``compute_globularity_loss`` clamps the bin distance there).
_RG_DISTOGRAM_CLAMP = 27.0


@dataclass(frozen=True)
class Layout:
    """What one trajectory's complex is, which is per run and not per model.

    ``offset`` is the residue-index difference matrix the contact terms read their
    sequence separation and their helix diagonal off; ``hotspot`` names target
    residues a cross-chain term restricts itself to, and ``seq_mask`` the residues
    that exist at all.
    """

    target_len: int
    binder_len: int
    offset: Tensor
    hotspot: Tensor | None = None
    seq_mask: Tensor | None = None


def distogram_bins(
    num_bins: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:

    """ColabDesign's ``get_dgram_bins``: AlphaFold's bin edges, by bin count.

    This is AlphaFold's reading and no one else's -- Boltz-1 and ESMFold2 put their
    bins elsewhere, and say so on their spec
    (:attr:`~.HallucinationSpec.bins`). It stays because it is what the recorded
    BindCraft trajectory was checked against, and because a 64-bin head that is not
    AlphaFold's would otherwise be read silently as one.
    """
    if num_bins == _BINS_64:
        zero = torch.zeros(1, device=device, dtype=dtype)
        edges = torch.linspace(2.3125, 21.6875, 63, device=device, dtype=dtype)
        return torch.cat([zero, edges])
    if num_bins == _BINS_39:
        return torch.linspace(3.25, 50.75, 39, device=device, dtype=dtype) + 1.25
    msg = f"no distogram bin edges defined for {num_bins} bins"
    raise ValueError(msg)


def contact_map_loss(
    dgram_logits: Tensor,
    *,
    cutoff: float,
    binary: bool,
    bins: Tensor | None = None,
    eps_inside: bool = True,
) -> Tensor:
    """Turn a distogram into the per-pair contact loss (``_get_con_loss``).

    With ``binary`` the loss is ``-log`` of the probability mass below the cutoff --
    and ColabDesign's ``1e-8`` is added inside the sum, once per bin, which is what is
    reproduced here. Otherwise it is the cross-entropy of the distogram against itself
    renormalised below the cutoff, which is also ef2inv's ``binned_entropy`` and
    BoltzDesign1's ``_get_con_loss`` statement for statement.

    ``bins``: where this predictor's bins sit (``spec.bins.values()``). Left out, they
    are read off the bin count the way ColabDesign reads AlphaFold's.
    """
    if bins is None:
        bins = distogram_bins(
            dgram_logits.shape[-1], device=dgram_logits.device, dtype=dgram_logits.dtype
        )
    else:
        bins = bins.to(device=dgram_logits.device, dtype=dgram_logits.dtype)
    below = (bins < cutoff).to(dgram_logits.dtype)
    if binary:
        px = F.softmax(dgram_logits, dim=-1)
        if eps_inside:
            return -torch.log((below * px + 1e-8).sum(-1))
        # BindCraft2 adds the 1e-8 once, outside the sum
        return -torch.log((below * px).sum(-1) + 1e-8)
    masked = dgram_logits - _MASKED_LOGIT * (1 - below)
    px_ = F.softmax(masked, dim=-1)
    return -(px_ * F.log_softmax(dgram_logits, dim=-1)).sum(-1)


def min_k(
    x: Tensor, k: float, mask: Tensor | None = None, eps: float = 1e-8
) -> Tensor:
    """Average the ``k`` smallest entries of the last axis, over ``mask`` only.

    ColabDesign's ``min_k``, which is also BoltzDesign1's and ef2inv's
    ``masked_min_k``: entries outside the mask are sorted to the end as NaN and
    dropped, so a row with fewer than ``k`` allowed entries averages what it has, and
    an empty row gives 0.
    """
    if mask is None:
        y, _ = torch.sort(x, dim=-1)
    else:
        nan = torch.full_like(x, float("nan"))
        y, _ = torch.sort(torch.where(mask.to(torch.bool), x, nan), dim=-1)
    index = torch.arange(y.shape[-1], device=x.device)
    keep = (index < k) & ~torch.isnan(y)
    return torch.where(keep, y, torch.zeros_like(y)).sum(-1) / (keep.sum(-1) + eps)


def contact_loss(
    dgram_logits: Tensor,
    offset: Tensor,
    spec: ContactSpec,
    *,
    mask_1d: Tensor | None = None,
    mask_1b: Tensor | None = None,
    mask_2d: Tensor | None = None,
    bins: Tensor | None = None,
    eps: float = 1e-8,
    eps_inside: bool = True,
) -> Tensor:
    """ColabDesign's ``get_con_loss`` for one contact block.

    ``mask_1b`` (or ``mask_2d``) says which columns a row may count, ``mask_1d`` which
    rows enter the outer average.
    """
    p = contact_map_loss(
        dgram_logits,
        cutoff=spec.cutoff,
        binary=spec.binary,
        bins=bins,
        eps_inside=eps_inside,
    )
    if spec.seqsep is None:
        m = torch.ones_like(offset, dtype=torch.bool)
    else:
        m = offset.abs() >= spec.seqsep
    if mask_2d is None:
        if mask_1b is not None:
            m = m & mask_1b.to(torch.bool)
    else:
        m = m & mask_2d.to(torch.bool)
    p = min_k(p, spec.num, m, eps)
    return min_k(p, spec.num_pos, mask_1d, eps)


def masked_mean(x: Tensor, mask: Tensor | None = None) -> Tensor:
    """Average ``x`` over ``mask`` (ColabDesign's ``mask_loss``)."""
    if mask is None:
        return x.mean()
    return (x * mask).sum() / (1e-8 + mask.sum())


def plddt_loss(plddt: Tensor, mask_1d: Tensor | None = None) -> Tensor:
    """Compute ``1 - pLDDT`` averaged over the masked residues."""
    return masked_mean(1 - plddt, mask_1d)


def experimentally_resolved_loss(
    logits: Tensor, mask_1d: Tensor | None = None, *, ca_index: int = CA_INDEX
) -> Tensor:
    """Compute ``1 - sigmoid`` of the experimentally-resolved head at CA."""
    p = 1 - torch.sigmoid(logits)[..., ca_index]
    return masked_mean(p, mask_1d)


def pae_loss(
    pae: Tensor,
    mask_1d: Tensor | None = None,
    mask_1b: Tensor | None = None,
    mask_2d: Tensor | None = None,
    *,
    scale: float = 31.0,
) -> Tensor:
    """Average the symmetrised predicted aligned error over a block, scaled by 31."""
    p = pae / scale
    p = (p + p.transpose(-1, -2)) / 2
    n = p.shape[-1]
    ones = torch.ones(n, dtype=p.dtype, device=p.device)
    row = ones if mask_1d is None else mask_1d
    col = ones if mask_1b is None else mask_1b
    block = (
        torch.ones((n, n), dtype=p.dtype, device=p.device)
        if mask_2d is None
        else mask_2d
    )
    return masked_mean(p, block * row[:, None] * col[None, :])


def helix_loss(
    dgram_logits: Tensor,
    offset: Tensor,
    mask_2d: Tensor | None = None,
    *,
    cutoff: float = 6.0,
    diagonal: int = 3,
    bins: Tensor | None = None,
    eps_inside: bool = True,
    mode: str = "binary",
    target: float = -2.0,
) -> Tensor:
    """Compute the helicity term over the ``i - j == diagonal`` diagonal.

    BindCraft's ``add_helix_loss`` restricts ColabDesign's helix bias to the binder
    block with a mask built from the target and binder lengths, and uses the *binary*
    contact loss at 6 angstrom; BoltzDesign1's ``_get_helix_loss`` is the same.

    ``mode="log_elu"`` is Mosaic's ``HelixLoss``: the mean over the diagonal of
    ``log P(d < cutoff)`` (a log-sum-exp over the bins under the cutoff, of the
    log-softmax), then ``elu(target - mean)``.
    """
    if mode == "log_elu":
        if bins is None:
            bins = distogram_bins(
                dgram_logits.shape[-1],
                device=dgram_logits.device,
                dtype=dgram_logits.dtype,
            )
        below = bins.to(dgram_logits.device, dgram_logits.dtype) < cutoff
        log_p = F.log_softmax(dgram_logits, dim=-1)
        log_contact = torch.logsumexp(
            log_p.masked_fill(~below, float("-inf")), dim=-1
        )
        mask = offset == diagonal
        if mask_2d is not None:
            mask = mask & mask_2d.to(torch.bool)
        weight = mask.to(log_contact.dtype)
        value = (log_contact * weight).sum() / weight.sum().clamp(min=1)
        return F.elu(target - value)
    x = contact_map_loss(
        dgram_logits, cutoff=cutoff, binary=True, bins=bins, eps_inside=eps_inside
    )
    mask = offset == diagonal
    if mask_2d is not None:
        mask = mask & mask_2d.to(torch.bool)
    weight = mask.to(x.dtype)
    return (x * weight).sum() / (weight.sum() + 1e-8)


def radius_of_gyration_loss(ca: Tensor) -> Tensor:
    """The radius-of-gyration hinge on the binder's CA atoms (``add_rg_loss``)."""
    rg = torch.sqrt(torch.square(ca - ca.mean(0)).sum(-1).mean() + 1e-8)
    rg_th = _RG_SCALE * ca.shape[0] ** _RG_EXPONENT
    return F.elu(rg - rg_th)


def distogram_radius_of_gyration_loss(
    dgram_logits: Tensor, bins: Tensor, *, clamp: float = _RG_DISTOGRAM_CLAMP
) -> Tensor:
    """The same hinge, with the radius read off the distogram (ef2inv's ``glob``).

    ef2inv cannot measure it on coordinates -- its diffusion sampler runs under
    ``no_grad`` -- so it takes the expected squared distance of every binder pair,
    sums the strict lower triangle and divides by ``n ** 2``, which is the identity
    ``Rg^2 = (1 / 2 n^2) * sum_ij d_ij^2`` with the two triangles folded into one.
    The threshold and the ELU are the same.
    """
    bins = bins.to(device=dgram_logits.device, dtype=dgram_logits.dtype)
    px = F.softmax(dgram_logits, dim=-1)
    squared = (px * bins.clamp(max=clamp).square()).sum(-1)
    n = squared.shape[-1]
    lower = torch.tril(torch.ones_like(squared), diagonal=-1)
    rg = torch.sqrt((squared * lower).sum() / (n * n) + 1e-8)
    rg_th = _RG_SCALE * n**_RG_EXPONENT
    return F.elu(rg - rg_th)


def distogram_mean_radius_of_gyration_loss(
    dgram_logits: Tensor, bins: Tensor, *, target: float | None = None
) -> Tensor:
    """Mosaic's ``DistogramRadiusOfGyration`` on the binder block of the distogram.

    ``rg = sqrt(mean_ij E[d_ij^2] + 1e-8)`` with the diagonal set to 0 and the mean
    over the whole ``n x n`` block -- twice ef2inv's :func:`distogram_radius_of_gyration_loss`
    in the squared radius, because that one sums only the strict lower triangle -- and
    the bin values are not clamped. The hinge is ``elu(rg - target)``, the target being
    ``2.38 * n ** 0.365`` unless one is given.
    """
    bins = bins.to(device=dgram_logits.device, dtype=dgram_logits.dtype)
    squared = (F.softmax(dgram_logits, dim=-1) * bins.square()).sum(-1)
    n = squared.shape[-1]
    squared = squared * (1 - torch.eye(n, device=squared.device, dtype=squared.dtype))
    rg = torch.sqrt(squared.mean() + 1e-8)
    rg_th = _RG_SCALE * n**_RG_EXPONENT if target is None else target
    return F.elu(rg - rg_th)


def termini_distance_loss(ca: Tensor, threshold: float = 7.0) -> Tensor:
    """Compute BindCraft's N-to-C terminus distance hinge on the binder's CA atoms."""
    distance = torch.linalg.norm(ca[0] - ca[-1])
    return F.relu(F.elu(distance - threshold))


def interface_ptm_loss(iptm: Tensor) -> Tensor:
    """Compute ``1 - ipTM`` (BindCraft's ``add_i_ptm_loss``)."""
    return 1 - iptm


def sequence_entropy_loss(
    seq_logits: Tensor, temp: float | Tensor, mask: Tensor | None = None
) -> Tensor:
    """Compute the mean entropy of ``softmax(logits / temp)`` over the designed part.

    ColabDesign always adds this term; BindCraft leaves its weight at 0.
    """
    x = seq_logits / temp
    ent = -(F.softmax(x, dim=-1) * F.log_softmax(x, dim=-1)).sum(-1)
    if mask is None:
        return ent.mean()
    return (ent * mask).sum() / (mask.sum() + 1e-8)


def binder_masks(
    target_len: int,
    binder_len: int,
    *,
    hotspot: Tensor | None = None,
    seq_mask: Tensor | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Return ColabDesign's ``(binder_id, target_id)`` row masks for the binder loss.

    With a hotspot, ``target_id`` is the hotspot positions only -- and ColabDesign
    then swaps the roles in ``i_con``, averaging over the hotspot rows rather than the
    binder's.
    """
    if seq_mask is None:
        seq_mask = torch.ones(target_len + binder_len, device=device, dtype=dtype)
    binder_id = torch.zeros_like(seq_mask)
    binder_id[-binder_len:] = seq_mask[-binder_len:]
    target_id = torch.zeros_like(seq_mask)
    if hotspot is None:
        target_id[:target_len] = seq_mask[:target_len]
    else:
        index = hotspot.to(torch.long)
        target_id[index] = seq_mask[index]
    return binder_id, target_id


def offset_from_residue_index(residue_index: Tensor) -> Tensor:
    """Return ColabDesign's ``offset`` matrix from a residue index vector."""
    idx = residue_index.flatten()
    return idx[:, None] - idx[None, :]


def binder_block_mask(
    target_len: int,
    binder_len: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return the binder-by-binder block mask the helix term uses."""
    one_d = torch.cat(
        [
            torch.zeros(target_len, device=device, dtype=dtype),
            torch.ones(binder_len, device=device, dtype=dtype),
        ]
    )
    return one_d[:, None] * one_d[None, :]


def _cross_chain_masks(
    rows: str, binder_id: Tensor, target_id: Tensor
) -> tuple[Tensor, Tensor]:
    """``(outer rows, inner columns)`` of a cross-chain contact block."""
    if rows == "binder":
        return binder_id, target_id
    if rows in {"target", "hotspot"}:
        return target_id, binder_id
    msg = f"unknown contact rows {rows!r}; expected binder, target or hotspot"
    raise ValueError(msg)


def binder_losses(  # noqa: C901 -- one statement per term, no branching logic
    prediction: Predicted,
    spec: HallucinationSpec,
    layout: Layout,
    *,
    seq_logits: Tensor | None = None,
    temp: float | Tensor = 1.0,
    exp_res_logits: Tensor | None = None,
) -> dict[str, Tensor]:
    """Every loss term ``spec`` switches on, under ColabDesign's names.

    A term is computed if and only if it has a weight on the spec. Two of them need an
    input that is not part of the prediction contract -- ``seq_ent`` the sequence
    logits, ``exp_res`` the experimentally-resolved head -- and are skipped when it is
    not handed over; both carry weight 0 in BindCraft, so leaving them out changes no
    total.
    """
    dgram = require(prediction, "distogram_logits", term="con")
    bins = spec.bins.values(device=dgram.device, dtype=dgram.dtype)
    binder_id, target_id = binder_masks(
        layout.target_len,
        layout.binder_len,
        hotspot=layout.hotspot,
        seq_mask=layout.seq_mask,
        device=dgram.device,
        dtype=dgram.dtype,
    )
    # BindCraft2's interface_pae averages over the whole target even with a hotspot
    target_all = torch.zeros_like(target_id)
    target_all[: layout.target_len] = 1
    offset = layout.offset
    want = spec.weights
    losses: dict[str, Tensor] = {}

    if "plddt" in want:
        losses["plddt"] = plddt_loss(
            require(prediction, "plddt", term="plddt"), binder_id
        )
    if "pae" in want:
        losses["pae"] = pae_loss(
            require(prediction, "pae", term="pae"),
            mask_1d=binder_id,
            mask_1b=binder_id if spec.pae_columns == "binder" else None,
            scale=spec.pae_scale,
        )
    if "con" in want:
        losses["con"] = contact_loss(
            dgram,
            offset,
            spec.con,
            mask_1d=binder_id,
            mask_1b=binder_id,
            bins=bins,
            eps=spec.contact_eps,
            eps_inside=spec.binary_eps_inside,
        )
    if "i_pae" in want:
        losses["i_pae"] = pae_loss(
            require(prediction, "pae", term="i_pae"),
            mask_1d=binder_id,
            mask_1b=target_all if spec.i_pae_columns == "target" else target_id,
            scale=spec.pae_scale,
        )
    if "i_con" in want:
        # ColabDesign points the outer average at the hotspot when there is one; a
        # release that gives the hotspot its own term (ef2inv) leaves this alone
        rows = (
            "target"
            if spec.hotspot_rows and layout.hotspot is not None
            else spec.i_con.rows
        )
        mask_1d, mask_1b = _cross_chain_masks(rows, binder_id, target_id)
        losses["i_con"] = contact_loss(
            dgram,
            offset,
            spec.i_con,
            mask_1d=mask_1d,
            mask_1b=mask_1b,
            bins=bins,
            eps=spec.contact_eps,
            eps_inside=spec.binary_eps_inside,
        )
    if "exp_res" in want and exp_res_logits is not None:
        losses["exp_res"] = experimentally_resolved_loss(
            exp_res_logits, binder_id, ca_index=spec.ca_index or CA_INDEX
        )
    if "helix" in want:
        losses["helix"] = helix_loss(
            dgram,
            offset,
            binder_block_mask(
                layout.target_len,
                layout.binder_len,
                device=dgram.device,
                dtype=dgram.dtype,
            ),
            cutoff=spec.helix_cutoff,
            diagonal=spec.helix_offset,
            bins=bins,
            eps_inside=spec.binary_eps_inside,
            mode=spec.helix_mode,
            target=spec.helix_target,
        )
    if "epitope" in want and spec.epitope is not None and layout.hotspot is not None:
        mask_1d, mask_1b = _cross_chain_masks(spec.epitope.rows, binder_id, target_id)
        losses["epitope"] = contact_loss(
            dgram,
            offset,
            spec.epitope,
            mask_1d=mask_1d,
            mask_1b=mask_1b,
            bins=bins,
            eps=spec.contact_eps,
            eps_inside=spec.binary_eps_inside,
        )
    if "rg" in want:
        losses["rg"] = _radius_of_gyration(prediction, spec, layout, dgram, bins)
    if "i_ptm" in want:
        losses["i_ptm"] = interface_ptm_loss(require(prediction, "iptm", term="i_ptm"))
    if "NC" in want:
        losses["NC"] = termini_distance_loss(
            _binder_ca(prediction, spec, layout, term="NC"), spec.termini_threshold
        )
    if "seq_ent" in want and seq_logits is not None:
        losses["seq_ent"] = sequence_entropy_loss(seq_logits, temp)
    return losses


def _binder_ca(
    prediction: Predicted, spec: HallucinationSpec, layout: Layout, *, term: str
) -> Tensor:
    """The binder's CA coordinates, or a refusal naming the term that wanted them."""
    if spec.ca_index is None:
        msg = (
            f"the {term!r} loss measures CA coordinates, and {spec.model}'s predictor "
            "hands none the gradient reaches (spec.ca_index is None)"
        )
        raise ValueError(msg)
    positions = require(prediction, "positions", term=term)
    return positions[-layout.binder_len :, spec.ca_index]


def _radius_of_gyration(
    prediction: Predicted,
    spec: HallucinationSpec,
    layout: Layout,
    dgram: Tensor,
    bins: Tensor,
) -> Tensor:
    """``rg`` from whichever quantity this release measures it on."""
    if spec.rg == "ca":
        return radius_of_gyration_loss(_binder_ca(prediction, spec, layout, term="rg"))
    if spec.rg == "distogram":
        block = dgram[-layout.binder_len :, -layout.binder_len :]
        return distogram_radius_of_gyration_loss(block, bins)
    if spec.rg == "distogram_mean":
        block = dgram[-layout.binder_len :, -layout.binder_len :]
        return distogram_mean_radius_of_gyration_loss(
            block, bins, target=spec.rg_target
        )
    msg = (
        f"{spec.model} has an 'rg' weight but spec.rg is {spec.rg!r}: "
        "expected 'ca', 'distogram' or 'distogram_mean'"
    )
    raise ValueError(msg)


def weighted_total(
    losses: Mapping[str, Tensor], weights: Mapping[str, float]
) -> Tensor:
    """Sum the terms the way ColabDesign does: unweighted when there is no weight."""
    total: Tensor | None = None
    for k, v in losses.items():
        term = v * weights[k] if k in weights else v
        total = term if total is None else total + term
    if total is None:
        msg = "no loss terms to sum"
        raise ValueError(msg)
    return total
