"""Input features for the AlphaFold2-Multimer design path.

The feature dictionary is OpenFold's multimer one, without a batch dimension and without
a recycling dimension: :class:`foldjet.models.design.models.af2.model.AF2Multimer` adds both.

Two entry points:

* :func:`binder_features` -- the BindCraft case, a fixed target chain read from a
  structure plus a hallucinated binder of a given length. It reproduces ColabDesign's
  ``mk_afdesign_model(protocol="binder").prep_inputs(...)`` feature by feature.
* :func:`sequence_features` -- turns a soft (continuous) sequence into ``target_feat``
  and ``msa_feat``. :meth:`AF2Multimer.forward` calls it for you when you pass
  ``soft_sequence``; it is exported because the design loop may want the features alone.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from ._openfold.np import residue_constants as rc

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

# ColabDesign's msa_feat layout (prep.py's prep_input_features), which is AlphaFold's:
# [0:23] cluster MSA one-hot, [23] has_deletion, [24] deletion_value,
# [25:48] cluster profile, [48] deletion_mean. AlphaFold-Multimer's preprocess_msa
# linear takes all 49.
MSA_FEAT_DIM = 49

#: 20 amino acids + unknown; the model pads a soft [L, 20] to this itself.
TARGET_FEAT_DIM = 21

#: The amino acids a soft sequence is a distribution over.
RESTYPE_NUM = 20

#: ColabDesign's gap between two chains' residue indices.
CHAIN_GAP = 50

#: A soft sequence is ``[L, 20]``.
_SEQUENCE_NDIM = 2

#: The four tables AlphaFold indexes by residue type.
_ATOM_TABLES = (
    "atom14_atom_exists",
    "atom37_atom_exists",
    "residx_atom14_to_atom37",
    "residx_atom37_to_atom14",
)


def straight_through_onehot(soft: torch.Tensor) -> torch.Tensor:
    """Return ``one_hot(argmax(soft))`` carrying ``soft``'s gradient.

    This is ColabDesign's ``seq["hard"]``: the value the model sees is a one-hot, the
    gradient that comes back is the one the soft sequence would have had.
    """
    hard = torch.nn.functional.one_hot(soft.argmax(-1), soft.shape[-1]).to(soft.dtype)
    return (hard - soft).detach() + soft


def sequence_features(
    soft_sequence: torch.Tensor,
    hard_sequence: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Build ``target_feat`` and ``msa_feat`` from a sequence being designed.

    ColabDesign's ``update_seq`` writes two sequences into the same call's MSA
    features: the *pseudo* (soft) sequence into the cluster-MSA block and, when
    ``pssm_hard`` is set -- which AlphaFold-Multimer always is -- the straight-through
    *hard* sequence into the profile block. ``target_feat`` is the soft one.

    Args:
        soft_sequence: ``[L, 20]``, rows summing to one (a softmax, a one-hot, or
            anything in between). Gradients flow back into it through the model's
            ``preprocess_1d``/``preprocess_msa``/``left_single``/``right_single``
            linears, which is exactly the matrix product with the embedding weight.
        hard_sequence: ``[L, 20]`` for the MSA profile block. Defaults to
            ``soft_sequence``; ColabDesign's multimer path passes
            :func:`straight_through_onehot` of the soft sequence here.

    Returns:
        ``{"target_feat": [L, 21], "msa_feat": [1, L, 49]}``.

    """
    if soft_sequence.ndim != _SEQUENCE_NDIM or soft_sequence.shape[-1] != RESTYPE_NUM:
        msg = f"soft_sequence must be [L, 20], got {tuple(soft_sequence.shape)}"
        raise ValueError(msg)
    if hard_sequence is None:
        hard_sequence = soft_sequence
    elif hard_sequence.shape != soft_sequence.shape:
        msg = (
            "hard_sequence must have soft_sequence's shape, got "
            f"{tuple(hard_sequence.shape)} vs {tuple(soft_sequence.shape)}"
        )
        raise ValueError(msg)

    length = soft_sequence.shape[0]
    # target_feat is the 21-class restype one-hot; a soft sequence never has mass on the
    # unknown class, so the last column stays zero (ColabDesign pads the same way).
    pad = soft_sequence.new_zeros(length, TARGET_FEAT_DIM - RESTYPE_NUM)
    target_feat = torch.cat([soft_sequence, pad], dim=-1)

    # ColabDesign writes msa_feat[..., 0:22] = pad(soft, 22) and
    # msa_feat[..., 25:47] = pad(hard, 22), everything else zero. Padding 20 to 22 only
    # adds zeros, so the two sequences land in 0:20 and 25:45 and the rest -- the
    # unknown/gap/mask columns, the two deletion channels and the deletion mean -- is
    # zero either way.
    zeros = soft_sequence.new_zeros(1, length, MSA_FEAT_DIM)
    msa_feat = torch.cat(
        [
            soft_sequence[None],
            zeros[..., RESTYPE_NUM:25],
            hard_sequence[None],
            zeros[..., 45:],
        ],
        dim=-1,
    )
    return {"target_feat": target_feat, "msa_feat": msa_feat}


@functools.cache
def restype_atom_tables(device: torch.device) -> dict[str, torch.Tensor]:
    """AlphaFold's four residue-type atom tables, built **once** per device.

    These are the constants ``make_atom14_masks`` rebuilds on every call: three
    ``torch.tensor(<python list>, device=...)`` and a ``[21, 37]`` mask filled by a
    Python double loop that writes about 160 scalars into a CUDA tensor one at a time.
    On the design path that ran once per ``forward``, which is 165-odd host-to-device
    copies a step -- and it is what refused a CUDA-graph capture of the whole step
    (``Cannot copy between CPU and CUDA tensors during CUDA graph capture``). Built
    here on the host and moved once, the gather that uses them is pure device work and
    the step captures.

    Args:
        device: where the tables are wanted. One entry is cached per device.

    Returns:
        ``atom14_to_atom37`` / ``atom37_to_atom14`` ``[21, 14]`` / ``[21, 37]`` int32
        and ``atom14_mask`` / ``atom37_mask`` of the same shapes, float32 -- row 20 is
        AlphaFold's ``UNK``, all zero.

    """
    atom14_to_atom37, atom37_to_atom14, atom14_mask = [], [], []
    for letter in rc.restypes:
        names = rc.restype_name_to_atom14_names[rc.restype_1to3[letter]]
        atom14_to_atom37.append([rc.atom_order[n] if n else 0 for n in names])
        index14 = {name: i for i, name in enumerate(names)}
        atom37_to_atom14.append([index14.get(n, 0) for n in rc.atom_types])
        atom14_mask.append([1.0 if n else 0.0 for n in names])
    # AlphaFold's dummy row for UNK
    atom14_to_atom37.append([0] * 14)
    atom37_to_atom14.append([0] * 37)
    atom14_mask.append([0.0] * 14)

    atom37_mask = torch.zeros(len(rc.restypes) + 1, 37)
    for restype, letter in enumerate(rc.restypes):
        for name in rc.residue_atoms[rc.restype_1to3[letter]]:
            atom37_mask[restype, rc.atom_order[name]] = 1

    index = torch.int32
    return {
        "atom14_to_atom37": torch.tensor(atom14_to_atom37, dtype=index).to(device),
        "atom37_to_atom14": torch.tensor(atom37_to_atom14, dtype=index).to(device),
        "atom14_mask": torch.tensor(atom14_mask, dtype=torch.float32).to(device),
        "atom37_mask": atom37_mask.to(device),
    }


def aatype_features(
    aatype: torch.Tensor,
    seq_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return ``aatype`` and the four atom14/atom37 tables that hang off it.

    These are the tables ColabDesign's ``update_aatype`` writes, which OpenFold's
    ``make_atom14_masks`` also builds -- one gather each out of
    :func:`restype_atom_tables`, which holds the constants on the device instead of
    rebuilding them per call. The only addition is ColabDesign's masking of padded
    residues. ``tests/design/test_af2.py`` checks the four against
    ``make_atom14_masks`` itself.

    Args:
        aatype: ``[L]`` AlphaFold restype indices.
        seq_mask: ``[L]``, zero where the residue is padding.

    Returns:
        ``aatype`` plus ``atom14_atom_exists``, ``atom37_atom_exists``,
        ``residx_atom14_to_atom37`` and ``residx_atom37_to_atom14``.

    """
    aatype = aatype.to(torch.long)
    by_restype = restype_atom_tables(aatype.device)
    tables = {
        "atom14_atom_exists": by_restype["atom14_mask"][aatype],
        "atom37_atom_exists": by_restype["atom37_mask"][aatype],
        "residx_atom14_to_atom37": by_restype["atom14_to_atom37"][aatype].long(),
        "residx_atom37_to_atom14": by_restype["atom37_to_atom14"][aatype].long(),
    }
    mask = (seq_mask[:, None] > 0).to(aatype.device)
    out = {
        key: torch.where(mask, tables[key], torch.zeros_like(tables[key]))
        for key in _ATOM_TABLES
    }
    out["aatype"] = aatype
    return out


def _multi_chain_ids(
    lengths: list[int],
    entity_ids: Sequence[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Build ``asym_id``/``sym_id``/``entity_id``, ColabDesign's way.

    ColabDesign's ``get_multi_id`` numbers all three from zero by chain
    (``entity_id`` by entity when chains repeat). AlphaFold's own pipeline numbers them
    from one and makes ``sym_id`` the index *within* an entity; the relative-position
    encoding only reads equality of ``asym_id`` and ``entity_id`` and the difference of
    ``sym_id`` within one entity, so the two conventions give the same encoding.
    """
    if entity_ids is None:
        entity_ids = range(len(lengths))
    asym, sym, ent = [], [], []
    for i, (length, entity) in enumerate(zip(lengths, entity_ids, strict=True)):
        asym.append(torch.full((length,), float(i)))
        sym.append(torch.full((length,), float(i)))
        ent.append(torch.full((length,), float(entity)))
    return {
        "asym_id": torch.cat(asym),
        "sym_id": torch.cat(sym),
        "entity_id": torch.cat(ent),
    }


def blank_features(
    lengths: Iterable[int],
    *,
    entity_ids: Sequence[int] | None = None,
    num_templates: int = 1,
    num_extra_msa: int = 1,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Build an all-blank multimer feature dict for chains of the given ``lengths``.

    Everything the model reads is present and zero-valued except the masks AlphaFold
    expects to be one (``seq_mask``, ``msa_mask``) and ``residue_index``, which counts
    within each chain with ColabDesign's 50-residue gap between chains.

    Args:
        lengths: the chains' lengths, in the order they are laid out.
        entity_ids: which entity each chain is a copy of; the default makes every chain
            its own entity.
        num_templates: template rows to make room for.
        num_extra_msa: extra-MSA rows to make room for (all masked out).
        device: where to build the tensors.
        dtype: the floating-point dtype of the float features.

    Returns:
        The feature dict, without a batch dimension.

    """
    lengths = [int(x) for x in lengths]
    total = sum(lengths)

    # ColabDesign's chain break: the next chain starts CHAIN_GAP past the previous
    # chain's last index (prep.py's `res_idx[-1] + arange(binder_len) + 50`).
    residue_index, offset = [], 0
    for length in lengths:
        within = torch.arange(length, dtype=torch.long, device=device)
        residue_index.append(within + offset)
        offset += length - 1 + CHAIN_GAP
    residue_index = torch.cat(residue_index)

    aatype = torch.zeros(total, dtype=torch.long, device=device)
    seq_mask = torch.ones(total, dtype=dtype, device=device)
    feats = {
        "residue_index": residue_index,
        "seq_mask": seq_mask,
        "msa_mask": torch.ones(1, total, dtype=dtype, device=device),
        "target_feat": torch.zeros(total, TARGET_FEAT_DIM, dtype=dtype, device=device),
        "msa_feat": torch.zeros(1, total, MSA_FEAT_DIM, dtype=dtype, device=device),
        "extra_msa": torch.zeros(num_extra_msa, total, dtype=torch.long, device=device),
        "extra_deletion_matrix": torch.zeros(
            num_extra_msa, total, dtype=dtype, device=device
        ),
        "extra_msa_mask": torch.zeros(num_extra_msa, total, dtype=dtype, device=device),
        "template_aatype": torch.zeros(
            num_templates, total, dtype=torch.long, device=device
        ),
        "template_all_atom_positions": torch.zeros(
            num_templates, total, 37, 3, dtype=dtype, device=device
        ),
        "template_all_atom_mask": torch.zeros(
            num_templates, total, 37, dtype=dtype, device=device
        ),
    }
    for key, value in _multi_chain_ids(lengths, entity_ids).items():
        feats[key] = value.to(device=device, dtype=dtype)
    feats.update(aatype_features(aatype, seq_mask))
    return feats


def binder_features(
    *,
    target_aatype: torch.Tensor,
    target_all_atom_positions: torch.Tensor,
    target_all_atom_mask: torch.Tensor,
    binder_length: int,
    target_residue_index: torch.Tensor | None = None,
    rm_target_seq: bool = False,
    rm_target_sidechains: bool = False,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Build features for BindCraft's case: a fixed target plus a hallucinated binder.

    The target occupies residues ``[0, T)`` and the binder ``[T, T + binder_length)``,
    in that order, as ColabDesign's binder protocol lays them out. The target's
    structure is given to the model as its single template; the binder's template rows
    are empty (``use_binder_template=False``, ColabDesign's default).

    ``target_feat`` and ``msa_feat`` are left blank -- fill them from a sequence with
    :func:`sequence_features`, or let :meth:`AF2Multimer.forward` do it.

    Args:
        target_aatype: ``[T]``, AlphaFold restype indices of the target chain.
        target_all_atom_positions: ``[T, 37, 3]`` atom37 coordinates, angstrom.
        target_all_atom_mask: ``[T, 37]``.
        binder_length: residues to hallucinate.
        target_residue_index: ``[T]``, the target's own numbering; defaults to
            ``arange(T)``. The binder continues 50 residues past the target's last
            index.
        rm_target_seq: hide the target's sequence from the template (ColabDesign's
            ``rm_target_seq``, off by default).
        rm_target_sidechains: hide the target's sidechains from the template; implied by
            ``rm_target_seq``.
        device: where to build the tensors.
        dtype: the floating-point dtype of the float features.

    Returns:
        The feature dict, without a batch dimension.

    """
    target_length = int(target_aatype.shape[0])
    total = target_length + int(binder_length)
    feats = blank_features(
        [target_length, int(binder_length)], device=device, dtype=dtype
    )

    if target_residue_index is not None:
        index = torch.as_tensor(target_residue_index, dtype=torch.long, device=device)
        feats["residue_index"] = torch.cat(
            [index, index[-1] + CHAIN_GAP + torch.arange(binder_length, device=device)]
        )

    aatype = torch.zeros(total, dtype=torch.long, device=device)
    aatype[:target_length] = target_aatype.to(device=device, dtype=torch.long)
    feats.update(aatype_features(aatype, feats["seq_mask"]))

    positions = torch.zeros(1, total, 37, 3, dtype=dtype, device=device)
    atom_mask = torch.zeros(1, total, 37, dtype=dtype, device=device)
    positions[0, :target_length] = target_all_atom_positions.to(
        device=device, dtype=dtype
    )
    atom_mask[0, :target_length] = target_all_atom_mask.to(device=device, dtype=dtype)

    # ColabDesign's per-residue rm / rm_seq / rm_sc masks, in its own order: a residue
    # whose sequence is hidden has its sidechains hidden with it, and the binder is
    # removed from the template entirely.
    rm = torch.zeros(total, dtype=torch.bool, device=device)
    rm[target_length:] = True
    rm_seq = rm.clone()
    rm_seq[:target_length] = rm_target_seq
    rm_sc = rm_seq.clone()
    rm_sc[:target_length] = rm_target_seq or rm_target_sidechains

    atom_mask[..., 5:] = torch.where(
        rm_sc[None, :, None], torch.zeros_like(atom_mask[..., 5:]), atom_mask[..., 5:]
    )
    atom_mask = torch.where(rm[None, :, None], torch.zeros_like(atom_mask), atom_mask)

    feats["template_aatype"] = torch.where(rm_seq, torch.full_like(aatype, 21), aatype)[
        None
    ]
    feats["template_all_atom_positions"] = positions
    feats["template_all_atom_mask"] = atom_mask
    return feats


def to_device(
    feats: Mapping[str, torch.Tensor],
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Move a feature dict to ``device``, casting only its floating-point entries.

    Args:
        feats: the feature dict.
        device: where to move it.
        dtype: the floating-point dtype to cast the float features to.

    Returns:
        A new dict on ``device``.

    """
    out = {}
    for key, value in feats.items():
        tensor = torch.as_tensor(value)
        out[key] = (
            tensor.to(device=device, dtype=dtype)
            if tensor.is_floating_point()
            else tensor.to(device=device)
        )
    return out


# --------------------------------------------------------------------------------
# length bucketing
# --------------------------------------------------------------------------------
#: feature keys whose residue axis is the first one
_RESIDUE_FIRST = (
    "residue_index",
    "seq_mask",
    "asym_id",
    "sym_id",
    "entity_id",
    "aatype",
    "target_feat",
    "atom14_atom_exists",
    "atom37_atom_exists",
    "residx_atom14_to_atom37",
    "residx_atom37_to_atom14",
)
#: feature keys with a leading row axis (MSA rows, templates) and the residue axis second
_RESIDUE_SECOND = (
    "msa_mask",
    "msa_feat",
    "extra_msa",
    "extra_deletion_matrix",
    "extra_msa_mask",
    "template_aatype",
    "template_all_atom_positions",
    "template_all_atom_mask",
)
#: chain-id features a pad residue copies from the last real residue
_COPIED = ("asym_id", "sym_id", "entity_id")


def padded_length(length: int, bucket: int) -> int:
    """Round ``length`` up to a multiple of ``bucket`` (``bucket <= 1`` keeps it)."""
    if bucket <= 1:
        return length
    return -(-length // bucket) * bucket


def pad_rows(x: torch.Tensor, length: int) -> torch.Tensor:
    """Append zero rows to a ``[L, ...]`` tensor up to ``length`` rows."""
    extra = length - x.shape[0]
    if extra <= 0:
        return x
    return torch.cat([x, x.new_zeros(extra, *x.shape[1:])], dim=0)


def pad_features(
    feats: Mapping[str, torch.Tensor], length: int
) -> dict[str, torch.Tensor]:
    """Pad a multimer feature dict (no batch axis) to ``length`` residues.

    The padding sits after the last real residue and is invisible to the network: its
    ``seq_mask`` and ``msa_mask`` are zero, so no attention, triangle update, outer
    product, structure-module frame or template reads it; it copies the last residue's
    chain ids, continues ``residue_index`` and is otherwise zero (residue type 0, whose
    atom tables the zero ``seq_mask`` empties). ``num_res`` of every real residue's
    prediction is therefore the unpadded one, which
    :meth:`~foldjet.models.design.models.af2.model.AF2Multimer.forward` cuts back out afterwards.
    """
    real = int(feats["seq_mask"].shape[-1])
    extra = length - real
    out = dict(feats)
    if extra <= 0:
        return out
    for key in _RESIDUE_FIRST:
        if key not in feats:
            continue
        x = feats[key]
        if key in _COPIED:
            tail = x[-1:].expand(extra, *x.shape[1:])
            out[key] = torch.cat([x, tail], dim=0)
        elif key == "residue_index":
            tail = x[-1] + torch.arange(1, extra + 1, device=x.device, dtype=x.dtype)
            out[key] = torch.cat([x, tail], dim=0)
        else:
            out[key] = pad_rows(x, length)
    for key in _RESIDUE_SECOND:
        if key not in feats:
            continue
        x = feats[key]
        out[key] = torch.cat([x, x.new_zeros(x.shape[0], extra, *x.shape[2:])], dim=1)
    return out
