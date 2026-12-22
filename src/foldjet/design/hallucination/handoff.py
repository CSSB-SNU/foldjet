"""``design hallucinate MODEL --mpnn``: each accepted design into the shared MPNN stage, from the arrays the loop holds.

One hand-off for every model of the runner whose predictor returns AlphaFold atom37 coordinates (BindCraft, BindCraft2): a finished
trajectory's payload (:func:`foldjet.design.hallucination.designs._payload`) is turned into the stage's input by the SAME table the
design's ``design_NNNNN.pdb`` is written from (:func:`foldjet.design.hallucination.designs.atom_table`, coordinates at the file's
3 decimals), through :func:`foldjet.design.fused.structure_from_columns`' own route, so every field of the structure equals
``read_structure(design_NNNNN.pdb)`` and ``design sample`` over the written files gives the stage's sequences byte for byte.

What a model supplies is a row of :data:`foldjet.design.fused.UPSTREAM_DEFAULTS` (model / variant / temperature / sequences / omit /
interface rule); the designed chain is the binder (chain ``B`` of the file: the target is chain ``A``) and the target keeps its sequence,
as BindCraft's ``design_chains = 'A,' + binder`` with the target fixed and BindCraft2's target-chain DESIGN flags cleared.
Only a trajectory the model accepted (its verdict left no failure) is handed over: BindCraft runs MPNN after an accepted trajectory only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from foldjet.design.fused import SequenceStage

#: the binder's chain letter in the design's PDB (:func:`foldjet.design.hallucination.designs.atom_table`)
BINDER_CHAIN = "B"

#: models of the runner that hold atom37 coordinates, so can feed the stage
CONNECTED = ("bindcraft", "bindcraft2")

#: why the others cannot (printed by ``--mpnn``)
NOT_CONNECTED = {
    "boltzdesign1": (
        "FoldJet's boltzdesign1 optimises the sequence on the Boltz distogram and never runs the structure module, so no coordinates "
        "exist for MPNN (upstream folds each design with Boltz first, then runs LigandMPNN on the CIF)"
    ),
    "ef2inv": (
        "ef2inv has no MPNN stage upstream (the design is the argmax of the optimised logits) and its coordinates are ESMFold2's atom list, "
        "not atom37; nothing is written for a sequence stage to read"
    ),
}


def structure_of(payload: dict[str, Any]) -> Any:
    """The stage's input for one finished design: the design PDB's atom table (rounded as the file is), built into a structure."""
    from foldjet.design.hallucination.designs import atom_table  # noqa: PLC0415
    from foldjet.design.structure import structure_from_atoms  # noqa: PLC0415

    return structure_from_atoms(atom_table(payload, decimals=3))


def sequence_handoff(stage: SequenceStage, out: Path, *, rejected: bool = False) -> Callable[[int, dict[str, Any]], None]:
    """Return the hook ``run_designs`` calls with each accepted design's ``(index, payload)``; it offers it to the running ``stage``."""
    from foldjet.design.inputs import Options  # noqa: PLC0415

    def offer(index: int, payload: dict[str, Any]) -> None:
        if payload.get("positions") is None or (payload.get("failures") and not rejected):
            return
        if stage._pushed is None:  # noqa: SLF001 -- the stage's thread starts at the first design: its graph capture then never overlaps the loop's own
            stage.start()
        name = f"design_{index:05d}"
        stage.paths[name] = str(out / f"{name}.pdb")
        stage.offer(name, structure_of(payload), Options(chains=(BINDER_CHAIN,)))

    return offer


def finish(stage: SequenceStage) -> dict[str, Any]:
    """Finish the stage's files (it is started by the first design handed over; a run that accepted none starts it empty) and return its report."""
    if stage._pushed is None:  # noqa: SLF001
        stage.start()
    return stage.finish()
