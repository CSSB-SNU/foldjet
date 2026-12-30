"""Pseudo-beta atoms of dense residues (the template distogram reads them)."""

import torch

from foldjet.data.features import dense_protein
from foldjet.runtime.utils.device_constants import on_device


def pseudo_beta_fn(
    aatype: torch.Tensor,
    dense_atom_positions: torch.Tensor,
    dense_atom_masks: torch.Tensor,
    is_ligand: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Position [..., N, 3] and float mask [..., N] of each residue's pseudo-beta atom.

    The pseudo-beta slot per residue type is ``dense_protein.RESTYPE_PSEUDOBETA_INDEX``
    (CB, CA for glycine, C4 / C2 for nucleotides); a ligand token uses its first slot.
    """
    table = on_device(dense_protein.RESTYPE_PSEUDOBETA_INDEX, aatype.device)
    slot = table.long()[aatype.long()]
    if is_ligand is not None:
        slot = slot.masked_fill(is_ligand.bool(), 0)
    position = dense_atom_positions.gather(
        -2, slot[..., None, None].expand(*slot.shape, 1, dense_atom_positions.shape[-1])
    ).squeeze(-2)
    present = dense_atom_masks.gather(-1, slot[..., None]).squeeze(-1).float()
    return position, present
