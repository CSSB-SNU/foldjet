"""Bond orders for the token bond matrix, which the ligand bond gather drops.

The featurised example publishes each ligand-ligand bond as a pair of token
indices and nothing else. A family that embeds the bond ORDER -- Boltz-2's
token bond types -- then has to be handed one, and writing every bond as single
turns benzene into cyclohexane: 3PTB's benzamidine came out with 1.52 A ring
bonds against the release's 1.39 A. The orders are read as the release reads
them: from the CCD component's RDKit molecule after sanitisation, so
aromaticity is RDKit's perception and not the CCD's own flag.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Codes before the +1 that frees zero for "no bond"; Boltz-2's own numbering.
OTHER, SINGLE, DOUBLE, TRIPLE, AROMATIC, COVALENT = range(6)
_RDKIT = {"SINGLE": SINGLE, "DOUBLE": DOUBLE, "TRIPLE": TRIPLE, "AROMATIC": AROMATIC}
#: Example key, one entry per row of the ligand-ligand bond gather.
KEY = "ligand_ligand_bond_order"
_GATHER = "tokens_to_ligand_ligand_bonds"


def _component_orders(ccd: Any, name: str) -> dict[frozenset[str], int]:
    from rdkit import Chem  # noqa: PLC0415 - optional dep

    from foldjet.data.featurise.ref import mol_from_ccd  # noqa: PLC0415 - RDKit

    entry = ccd.get(name)
    if entry is None:
        return {}
    try:
        mol = mol_from_ccd(entry)
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001 - an unsanitisable component keeps single bonds
        return {}
    orders = {}
    for bond in mol.GetBonds():
        pair = frozenset(
            mol.GetAtomWithIdx(i).GetProp("atom_name")
            for i in (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        )
        orders[pair] = _RDKIT.get(bond.GetBondType().name, OTHER)
    return orders


def ligand_ligand_orders(
    all_tokens: Any, example: dict[str, Any], ccd: Any
) -> np.ndarray:
    """Return one int32 order per row of the example's ligand-ligand bond gather.

    ``all_tokens`` is the unpadded token layout the gather indexes. A bond inside
    one residue takes the component's order; a bond between residues is a
    covalent link; a padding row is 0.
    """
    index = np.asarray(example[f"{_GATHER}:gather_idxs"])
    valid = np.asarray(example[f"{_GATHER}:gather_mask"]).all(axis=-1)
    orders = np.zeros(index.shape[0], dtype=np.int32)
    cache: dict[str, dict[frozenset[str], int]] = {}
    for row in np.flatnonzero(valid):
        a, b = index[row]
        if (all_tokens.chain_id[a], all_tokens.res_id[a]) != (
            all_tokens.chain_id[b],
            all_tokens.res_id[b],
        ):
            orders[row] = COVALENT
            continue
        name = str(all_tokens.res_name[a])
        if name not in cache:
            cache[name] = _component_orders(ccd, name)
        pair = frozenset((str(all_tokens.atom_name[a]), str(all_tokens.atom_name[b])))
        orders[row] = cache[name].get(pair, SINGLE)
    return orders
