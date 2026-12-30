"""Sequence design: putting a sequence on a backbone, scored or sampled.

ProteinMPNN and LigandMPNN, scoring (:mod:`foldjet.models.design.models.mpnn`) and sampling
(:mod:`foldjet.models.design.models.mpnn.generate`) -- one capability, because the decode is the
scoring path one position at a time. What the two share is
:mod:`~foldjet.models.design.sequence.core`; what each owns is its own file.

There is no spec here and should not be: the released checkpoint says which of the
two families it is, and :mod:`foldjet_engine.modules.mpnn` is the model itself rather
than an upstream one the engine is slid under, so there is neither a connector nor a
table of rows to write.
"""

from foldjet.models.design.sequence.core import (
    ALPHABET,
    counted_positions,
    decoding_orders,
    encode,
    encode_sequence,
    ligand_inputs,
    log_probabilities,
    negative_log_likelihood,
    on_device,
)

__all__ = [
    "ALPHABET",
    "counted_positions",
    "decoding_orders",
    "encode",
    "encode_sequence",
    "ligand_inputs",
    "log_probabilities",
    "negative_log_likelihood",
    "on_device",
]
