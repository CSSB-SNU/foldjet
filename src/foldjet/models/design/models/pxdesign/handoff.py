"""``generate pxdesign --mpnn``: PXDesign's sampled complexes into the sequence stage, from the arrays its dumper holds.

PXDesign's own pipeline hands a design to PXDesignBench's ProteinMPNN through files (a CIF per sample, converted to PDB, a JSON job, a
subprocess). Here the one point where FoldJet holds the final coordinates is ``DataDumper._save_structure(pred_coordinates, ...,
sample_name, atom_array, ...)``: ``pred_coordinates`` is ``[samples, atoms, 3]`` on the card and ``atom_array`` the all-atom annotation the
CIF is written from. The hook runs the dumper first (so the CIFs are exactly what they were, whatever else patched it), then hands every
sample to the stage under the CIF's own stem (``<sample_name>_sample_<i>``, which is what seeds the stage, as in the file route).

The designed chain is the generated binder: upstream drops the last entry of ``data["sequences"]`` as "generated binder chain"
(``pxdesign/runner/inference.py``, ``_inference``), so it is the last chain of the atom array. The target chains keep their sequence
(PXDesignBench: ``fix_pos`` = the conditioning chains). The CIF holds each float32 exactly (shortest round-trip decimal), so nothing is rounded (:data:`DECIMALS`).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

#: PXDesign's CIF holds each coordinate as the shortest decimal that reads back as the same float32 (e.g. 0.030294571): no rounding.
DECIMALS = None


@contextlib.contextmanager
def sequence_handoff(stage: Any) -> Iterator[None]:
    """Enter once PXDesign's package can be imported (the driver does, after connecting the engine)."""
    from foldjet.models.design.shared import fused
    from foldjet.models.design.shared.inputs import Options
    from pxdesign.runner import dumper

    written = dumper.DataDumper._save_structure

    def save(
        self: Any,
        pred_coordinates: Any,
        prediction_save_dir: Any,
        sample_name: Any,
        atom_array: Any,
        entity_poly_type: Any = None,
    ) -> None:
        written(
            self,
            pred_coordinates,
            prediction_save_dir,
            sample_name,
            atom_array,
            entity_poly_type,
        )
        coordinates = pred_coordinates.detach().cpu().numpy()
        chain = np.asarray(atom_array.chain_id)
        binder = str(chain[-1])
        columns = {
            "chain_id": chain, "res_id": atom_array.res_id, "res_name": atom_array.res_name, "atom_name": atom_array.atom_name,
            "element": atom_array.element, "hetero": atom_array.hetero,
            "occupancy": atom_array.occupancy if "occupancy" in atom_array._annot else 1.0,
        }  # fmt: skip
        for index in range(coordinates.shape[0]):
            name = f"{sample_name}_sample_{index}"
            stage.paths[name] = f"{prediction_save_dir}/{name}.cif"
            stage.offer(
                name,
                fused.structure_from_columns(
                    coordinates[index], decimals=DECIMALS, **columns
                ),
                Options(chains=(binder,)),
            )

    dumper.DataDumper._save_structure = save
    try:
        yield
    finally:
        dumper.DataDumper._save_structure = written
