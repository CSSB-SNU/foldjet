"""Faster stand-ins for two per-token helpers of RFD4's ``copy_generated_coordinates_to_input``.

They are applied to the upstream module right after it is imported (:func:`aw_compat.install`); the results are
the same as upstream's (checked on the real dumped calls), only the per-token numpy overhead is gone.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def patch_coordinate_transfer(mod: Any) -> None:  # noqa: ANN401
    original_copy = mod._copy_coords_by_atom_name  # noqa: SLF001
    original_levels = mod.get_residue_level_annotations

    def copy_coords_by_atom_name(source_array: Any, source_mask: np.ndarray, target_array: Any, target_mask: np.ndarray) -> None:  # noqa: ANN401
        s_idx, t_idx = np.flatnonzero(source_mask), np.flatnonzero(target_mask)
        s_names, t_names = source_array.atom_name[s_idx].tolist(), target_array.atom_name[t_idx].tolist()
        where = {n: i for i, n in enumerate(s_names)}
        if len(where) != len(s_names) or len(set(t_names)) != len(t_names):
            original_copy(source_array, source_mask, target_array, target_mask)  # repeated names: upstream's pairing rule
            return
        pairs = [(i, where[n]) for i, n in enumerate(t_names) if n in where]
        if pairs:
            ti, si = zip(*pairs, strict=True)
            target_array.coord[t_idx[list(ti)]] = source_array.coord[s_idx[list(si)]]

    def get_residue_level_annotations(atom_array: Any, token_mask: np.ndarray, annotations_to_exclude: Any = None) -> dict:  # noqa: ANN401
        if annotations_to_exclude is None:
            return original_levels(atom_array, token_mask, annotations_to_exclude)
        idx = np.flatnonzero(token_mask)
        out = {}
        for annot in set(atom_array.get_annotation_categories(n_body=1)) - annotations_to_exclude:
            values = atom_array.get_annotation(annot)[idx]
            if values.ndim > 1:
                continue
            first = values[0] if len(values) else None
            if len(values) == 0:
                continue
            same = values == first
            if values.dtype.kind == "f":
                same = same | (np.isnan(values) & np.isnan(first))
            if same.all():
                out[annot] = first
        return out

    mod._copy_coords_by_atom_name = copy_coords_by_atom_name  # noqa: SLF001
    mod.get_residue_level_annotations = get_residue_level_annotations
    from foldjet.structure import aw_copy  # noqa: PLC0415

    aw_copy.install(mod)  # the whole token loop and the export glue behind it: one pass over columns


PATCHES = {"rfproteina.utils.coordinate_transfer": patch_coordinate_transfer}


def patch_metrics_pool(mod: Any) -> None:  # noqa: ANN401
    """Upstream's metrics workers are spawned (they would import the real atomworks): give them the adapter first."""
    import multiprocessing as mp  # noqa: PLC0415
    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415

    from foldjet.structure.aw_compat import metrics_worker_init  # noqa: PLC0415

    def start(self: Any, val_dataset_tags: Any) -> None:  # noqa: ANN401
        if self.num_workers <= 0 or self._executor is not None:
            return
        self._executor = ProcessPoolExecutor(
            max_workers=self.num_workers,
            mp_context=mp.get_context("spawn"),
            initializer=metrics_worker_init,
            initargs=(self._mm_cfgs, val_dataset_tags, mod.VERBOSE.get()),
        )
        mod.logger.info(f"Metrics pool: started with {self.num_workers} spawn workers")

    mod.MetricsPool.start = start


PATCHES["rfproteina.metrics.utils.metrics_utils"] = patch_metrics_pool


def patch_flow_matcher_encoding(mod: Any) -> None:  # noqa: ANN401
    """The flow matcher's sequence loss reads ``<M>`` from the vocabulary of the checkpoint.

    Upstream imports ``UNIFIED_ATOM37_ENCODING`` from ``atomworks.ml.encoding_definitions``, a name the adapter does not
    provide (it would be a stub whose ``token_to_idx["<M>"]`` makes ``sequence != <M>`` a Python bool, and the loss mask an
    integer tensor that ``torch.where`` refuses). The same module's other readers (``rfproteina.proteina``, the data schema)
    use ``rfproteina.encoding.UNIFIED_ATOM37_ENCODING``, the vocabulary packaged with RFD4: this module reads it too.
    """
    from rfproteina.encoding import UNIFIED_ATOM37_ENCODING  # noqa: PLC0415

    mod.UNIFIED_ATOM37_ENCODING = UNIFIED_ATOM37_ENCODING


PATCHES["rfproteina.flow_matching.product_space_flow_matcher"] = patch_flow_matcher_encoding
