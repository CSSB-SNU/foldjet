# ruff: noqa: E501
"""``generate rfd4 --mpnn``: RFD4-Proteina's generated structures into the sequence stage, from the atom arrays its worker holds.

RFD4-Proteina has no MPNN stage upstream (it designs sequence and structure together); chaining one is FoldJet's addition, so the
stage's defaults are ProteinMPNN's (``fused.UPSTREAM_DEFAULTS``) and every chain is designed. The one point where FoldJet holds the final
atoms is ``rfproteina.metrics.utils.metrics_utils._stage_generated_structure(payload, ...)``: it writes
``to_cif_file(align_atom_array_to_input_frame(generated_array), generated_output_path)``, so the hook runs it, then builds the stage's
input from the *same* aligned array (the aligned one: the file is aligned, ``designed_atom_array`` in its result is not) under the file's
stem. The CIF holds coordinates at 3 decimals.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

#: atomworks writes ``np.round(coord, 3)`` of the float32 array (``io_utils._preprocess_structure_for_cif``): the hand-off applies the same call (float32 arithmetic, not the exact-value rounding of ``fused.as_written``).
DECIMALS = 3


@contextlib.contextmanager
def sequence_handoff(stage: Any) -> Iterator[None]:  # noqa: ANN401
    """Enter once RFD4's package can be imported; before :func:`foldjet.design.rfd4.overlap.overlapped_host_work` is not required."""
    from rfproteina.metrics.utils import metrics_utils  # noqa: PLC0415

    from foldjet.design import fused  # noqa: PLC0415

    written = metrics_utils._stage_generated_structure  # noqa: SLF001
    to_cif = metrics_utils.to_cif_file
    caught: dict[str, Any] = {}  # destination file name -> the array its CIF was written from (the workers may run in threads: one spy, keyed)

    def spy(array: Any, target: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        caught[Path(target).name] = array
        return to_cif(array, target, *args, **kwargs)

    def staged(payload: dict, generated_structure_mm: Any = None) -> Any:  # noqa: ANN401
        path = payload.get("generated_output_path")
        if path is None or payload.get("reuse_existing_structure", False):
            return written(payload, generated_structure_mm)
        result = written(payload, generated_structure_mm)
        array = caught.pop(Path(path).name, None)
        if array is None:  # the write failed: the file route has nothing to read either
            return result
        occupancy = np.asarray(array.occupancy) if "occupancy" in array.get_annotation_categories() else 1.0
        name = Path(path).stem
        stage.paths[name] = str(path)
        stage.offer(name, fused.structure_from_columns(
            np.round(array.coord, DECIMALS), chain_id=array.chain_id, res_id=array.res_id, res_name=array.res_name, atom_name=array.atom_name,
            element=array.element, hetero=array.hetero, occupancy=occupancy, decimals=DECIMALS,
        ))  # fmt: skip
        return result

    metrics_utils.to_cif_file = spy
    metrics_utils._stage_generated_structure = staged  # noqa: SLF001
    try:
        yield
    finally:
        metrics_utils._stage_generated_structure = written  # noqa: SLF001
        metrics_utils.to_cif_file = to_cif
