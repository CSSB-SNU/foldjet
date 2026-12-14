"""The losses BindCraft's binder hallucination descends, in PyTorch.

BindCraft (Pacesa et al.) hallucinates a binder by holding a continuous sequence as
the parameter and descending AlphaFold2-Multimer's own confidence heads. Its losses
are ColabDesign's ``AfDesign`` binder losses (``colabdesign/af/loss.py``,
``_loss_binder``) plus the four BindCraft adds as callbacks in
``functions/colabdesign_utils.py`` -- radius of gyration, interface pTM, helicity and
the N-to-C terminus distance. This module is each of those as its own function, taking
the AF2 outputs and returning a scalar, so every one can be checked on its own against
the numbers the JAX program recorded.

What the terms are computed from, and the places the arithmetic is easy to get wrong:

* ``plddt`` is ``1 - pLDDT`` averaged over the **binder**; ``pae`` is the predicted
  aligned error divided by 31, symmetrised, averaged over the binder's rows and every
  column (so binder-binder *and* binder-target), and ``i_pae`` the same quantity over
  the binder rows and the target columns only.
* ``con`` and ``i_con`` are ColabDesign's two-level ``min_k``: for every row, the mean
  of the ``num`` smallest contact values over the allowed columns, then the mean of
  those over the allowed rows. The contact value of a pair is a categorical
  cross-entropy against the distogram renormalised below the cutoff (``binary=False``,
  which is what BindCraft sets), not the plain probability of being in contact. With a
  hotspot, ``i_con`` swaps the two: the inner ``min_k`` runs over the binder and the
  outer over the hotspot residues.
* ``helix`` is BindCraft's own callback, not ColabDesign's ``get_helix_loss``: the
  binder protocol never adds the latter. It is the *binary* contact loss at a 6 A
  cutoff over the ``i - j == 3`` diagonal of the binder block.
* ``rg`` is an ELU hinge above ``2.38 * n ** 0.365`` A, and ``NC`` a ReLU of an ELU
  hinge above 7 A -- both on the binder's CA atoms only.
* ``i_ptm`` is ``1 - ipTM``; ``exp_res`` is ``1 - sigmoid`` of the
  experimentally-resolved head at CA. ``exp_res`` and ``seq_ent`` carry weight 0, so
  they never move the trajectory, but ColabDesign sums them into the total and so do
  we.

The weighted sum is ColabDesign's: ``sum(v * w[k] if k in w else v)``, so a term with
no weight entry enters the total unweighted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from collections.abc import Mapping

    from foldjet.design.af2 import AF2Output

#: ColabDesign scales the predicted aligned error by this before averaging it.
PAE_SCALE = 31.0

#: atom37 index of CA (``residue_constants.atom_order["CA"]``).
CA_INDEX = 1

#: Bin counts the distogram heads come in: AlphaFold's 64 and the template's 39.
_BINS_64 = 64
_BINS_39 = 39

#: What ``_get_con_loss`` subtracts from the logits of the bins outside the cutoff.
_MASKED_LOGIT = 1e7

#: BindCraft's radius-of-gyration threshold is ``2.38 * n ** 0.365`` angstrom.
_RG_SCALE = 2.38
_RG_EXPONENT = 0.365

#: The helix term looks at the ``i - j == 3`` diagonal, at a 6 angstrom cutoff.
_HELIX_OFFSET = 3
_HELIX_CUTOFF = 6.0

#: The default threshold of BindCraft's termini-distance loss, in angstrom.
TERMINI_THRESHOLD = 7.0


@dataclass(frozen=True)
class ContactSpec:
    """One of ColabDesign's two ``con`` option blocks.

    ``num`` is how many of the closest partners a row averages, ``num_pos`` how many
    rows the result averages over (BindCraft leaves it at every row), ``cutoff`` the
    contact distance in angstrom, ``binary`` picks the binary rather than the
    categorical cross-entropy, and ``seqsep`` -- only the intramolecular block has one
    -- drops pairs closer than that along the chain.
    """

    num: int
    cutoff: float
    binary: bool = False
    seqsep: int | None = None
    num_pos: float = float("inf")


def distogram_bins(
    num_bins: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return ColabDesign's distogram bin edges (``get_dgram_bins``)."""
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
) -> Tensor:
    """Turn a distogram into ColabDesign's per-pair contact loss (``_get_con_loss``).

    With ``binary`` the loss is ``-log`` of the probability mass below the cutoff --
    and ColabDesign's ``1e-8`` is added inside the sum, once per bin, which is what is
    reproduced here. Otherwise it is the cross-entropy of the distogram against itself
    renormalised below the cutoff.
    """
    bins = distogram_bins(
        dgram_logits.shape[-1], device=dgram_logits.device, dtype=dgram_logits.dtype
    )
    below = (bins < cutoff).to(dgram_logits.dtype)
    if binary:
        px = F.softmax(dgram_logits, dim=-1)
        return -torch.log((below * px + 1e-8).sum(-1))
    masked = dgram_logits - _MASKED_LOGIT * (1 - below)
    px_ = F.softmax(masked, dim=-1)
    return -(px_ * F.log_softmax(dgram_logits, dim=-1)).sum(-1)


def min_k(x: Tensor, k: float, mask: Tensor | None = None) -> Tensor:
    """Average the ``k`` smallest entries of the last axis, over ``mask`` only.

    ColabDesign's ``min_k``: entries outside the mask are sorted to the end as NaN and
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
    return torch.where(keep, y, torch.zeros_like(y)).sum(-1) / (keep.sum(-1) + 1e-8)


def contact_loss(
    dgram_logits: Tensor,
    offset: Tensor,
    spec: ContactSpec,
    *,
    mask_1d: Tensor | None = None,
    mask_1b: Tensor | None = None,
    mask_2d: Tensor | None = None,
) -> Tensor:
    """Compute ColabDesign's ``get_con_loss`` for one option block.

    ``mask_1b`` (or ``mask_2d``) says which columns a row may count, ``mask_1d`` which
    rows enter the outer average.
    """
    p = contact_map_loss(dgram_logits, cutoff=spec.cutoff, binary=spec.binary)
    if spec.seqsep is None:
        m = torch.ones_like(offset, dtype=torch.bool)
    else:
        m = offset.abs() >= spec.seqsep
    if mask_2d is None:
        if mask_1b is not None:
            m = m & mask_1b.to(torch.bool)
    else:
        m = m & mask_2d.to(torch.bool)
    p = min_k(p, spec.num, m)
    return min_k(p, spec.num_pos, mask_1d)


def masked_mean(x: Tensor, mask: Tensor | None = None) -> Tensor:
    """Average ``x`` over ``mask`` (ColabDesign's ``mask_loss``)."""
    if mask is None:
        return x.mean()
    return (x * mask).sum() / (1e-8 + mask.sum())


def plddt_loss(plddt: Tensor, mask_1d: Tensor | None = None) -> Tensor:
    """Compute ``1 - pLDDT`` averaged over the masked residues."""
    return masked_mean(1 - plddt, mask_1d)


def experimentally_resolved_loss(
    logits: Tensor, mask_1d: Tensor | None = None
) -> Tensor:
    """Compute ``1 - sigmoid`` of the experimentally-resolved head at CA."""
    p = 1 - torch.sigmoid(logits)[..., CA_INDEX]
    return masked_mean(p, mask_1d)


def pae_loss(
    pae: Tensor,
    mask_1d: Tensor | None = None,
    mask_1b: Tensor | None = None,
    mask_2d: Tensor | None = None,
) -> Tensor:
    """Average the symmetrised predicted aligned error over a block, scaled by 31."""
    p = pae / PAE_SCALE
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
) -> Tensor:
    """Compute BindCraft's helicity term over the ``i - j == 3`` diagonal.

    BindCraft's ``add_helix_loss`` restricts ColabDesign's helix bias to the binder
    block with a mask built from the target and binder lengths, and uses the *binary*
    contact loss at 6 angstrom.
    """
    x = contact_map_loss(dgram_logits, cutoff=_HELIX_CUTOFF, binary=True)
    mask = offset == _HELIX_OFFSET
    if mask_2d is not None:
        mask = mask & mask_2d.to(torch.bool)
    weight = mask.to(x.dtype)
    return (x * weight).sum() / (weight.sum() + 1e-8)


def radius_of_gyration_loss(ca: Tensor) -> Tensor:
    """Compute BindCraft's radius-of-gyration hinge on the binder's CA atoms."""
    rg = torch.sqrt(torch.square(ca - ca.mean(0)).sum(-1).mean() + 1e-8)
    rg_th = _RG_SCALE * ca.shape[0] ** _RG_EXPONENT
    return F.elu(rg - rg_th)


def termini_distance_loss(ca: Tensor, threshold: float = TERMINI_THRESHOLD) -> Tensor:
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
    """Return the binder-by-binder block mask BindCraft's helix term uses."""
    one_d = torch.cat(
        [
            torch.zeros(target_len, device=device, dtype=dtype),
            torch.ones(binder_len, device=device, dtype=dtype),
        ]
    )
    return one_d[:, None] * one_d[None, :]


@dataclass(frozen=True)
class LossSpec:
    """Everything the binder losses need besides the AF2 outputs.

    The weights and contact blocks come straight out of BindCraft's advanced-settings
    JSON (:meth:`from_advanced_settings`); the three flags switch the terms BindCraft
    adds as ColabDesign callbacks.
    """

    target_len: int
    binder_len: int
    con: ContactSpec
    i_con: ContactSpec
    weights: Mapping[str, float]
    use_rg_loss: bool = True
    use_i_ptm_loss: bool = True
    use_termini_distance_loss: bool = False

    @classmethod
    def from_advanced_settings(
        cls, settings: Mapping[str, Any], *, target_len: int, binder_len: int
    ) -> LossSpec:
        """Build the spec one of BindCraft's ``settings_advanced`` JSON files describes.

        ``seq_ent`` and ``exp_res`` keep ColabDesign's default weight of 0, and the
        helicity weight is the value BindCraft passes to ``add_helix_loss`` (its
        ``load_helicity``, which is ``weights_helicity`` unless ``random_helicity``
        asks for a draw from ``U(-3, 1)``).
        """
        weights = {
            "seq_ent": 0.0,
            "exp_res": 0.0,
            "plddt": float(settings["weights_plddt"]),
            "pae": float(settings["weights_pae_intra"]),
            "i_pae": float(settings["weights_pae_inter"]),
            "con": float(settings["weights_con_intra"]),
            "i_con": float(settings["weights_con_inter"]),
            "helix": float(settings["weights_helicity"]),
        }
        use_rg = bool(settings.get("use_rg_loss", False))
        use_iptm = bool(settings.get("use_i_ptm_loss", False))
        use_nc = bool(settings.get("use_termini_distance_loss", False))
        if use_rg:
            weights["rg"] = float(settings["weights_rg"])
        if use_iptm:
            weights["i_ptm"] = float(settings["weights_iptm"])
        if use_nc:
            weights["NC"] = float(settings["weights_termini_loss"])
        return cls(
            target_len=target_len,
            binder_len=binder_len,
            con=ContactSpec(
                num=int(settings["intra_contact_number"]),
                cutoff=float(settings["intra_contact_distance"]),
                binary=False,
                seqsep=9,
            ),
            i_con=ContactSpec(
                num=int(settings["inter_contact_number"]),
                cutoff=float(settings["inter_contact_distance"]),
                binary=False,
            ),
            weights=weights,
            use_rg_loss=use_rg,
            use_i_ptm_loss=use_iptm,
            use_termini_distance_loss=use_nc,
        )


def binder_losses(
    output: AF2Output,
    spec: LossSpec,
    *,
    offset: Tensor,
    hotspot: Tensor | None = None,
    seq_mask: Tensor | None = None,
    seq_logits: Tensor | None = None,
    temp: float = 1.0,
    exp_res_logits: Tensor | None = None,
) -> dict[str, Tensor]:
    """Compute every term of BindCraft's binder loss, under ColabDesign's names.

    ``offset`` and the masks come from the prepared inputs. ``exp_res_logits`` is
    optional because the experimentally-resolved head is not part of the AF2 output
    contract; its weight is 0, so leaving it out changes no total.
    """
    binder_id, target_id = binder_masks(
        spec.target_len,
        spec.binder_len,
        hotspot=hotspot,
        seq_mask=seq_mask,
        device=output.plddt.device,
        dtype=output.plddt.dtype,
    )
    dgram = output.distogram_logits
    losses = {
        "plddt": plddt_loss(output.plddt, binder_id),
        "pae": pae_loss(output.pae, mask_1d=binder_id),
        "con": contact_loss(
            dgram, offset, spec.con, mask_1d=binder_id, mask_1b=binder_id
        ),
        "i_pae": pae_loss(output.pae, mask_1d=binder_id, mask_1b=target_id),
    }
    if hotspot is None:
        losses["i_con"] = contact_loss(
            dgram, offset, spec.i_con, mask_1d=binder_id, mask_1b=target_id
        )
    else:
        losses["i_con"] = contact_loss(
            dgram, offset, spec.i_con, mask_1d=target_id, mask_1b=binder_id
        )
    if exp_res_logits is not None:
        losses["exp_res"] = experimentally_resolved_loss(exp_res_logits, binder_id)
    losses["helix"] = helix_loss(
        dgram,
        offset,
        binder_block_mask(
            spec.target_len, spec.binder_len, device=dgram.device, dtype=dgram.dtype
        ),
    )
    ca = output.positions[-spec.binder_len :, CA_INDEX]
    if spec.use_rg_loss:
        losses["rg"] = radius_of_gyration_loss(ca)
    if spec.use_i_ptm_loss:
        losses["i_ptm"] = interface_ptm_loss(output.iptm)
    if spec.use_termini_distance_loss:
        losses["NC"] = termini_distance_loss(ca)
    if seq_logits is not None:
        losses["seq_ent"] = sequence_entropy_loss(seq_logits, temp)
    return losses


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
