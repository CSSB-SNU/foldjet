"""The ``biotite`` subset BoltzGen imports (structure.AtomArray, connect_via_residue_names, sasa, hbond, info, pdbx, pdb).

Skeleton: modules exist so that upstream imports work; names are filled in with equality-tested implementations.
"""

from __future__ import annotations

PACKAGES = (
    "biotite",
    "biotite.structure",
    "biotite.structure.sasa",
    "biotite.structure.info",
    "biotite.structure.io",
    "biotite.structure.io.pdbx",
    "biotite.structure.io.pdb",
)


def populate(mods: dict) -> None:
    """Attach the implemented names to the registered modules."""
