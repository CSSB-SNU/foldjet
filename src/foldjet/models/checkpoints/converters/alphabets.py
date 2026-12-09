"""Residue alphabets of the releases, against FoldJet's (AF3's) 31 classes.

FoldJet: 0-20 protein + UNK, 21 gap, 22-25 RNA A/G/C/U, 26-29 DNA A/G/C/T,
30 unknown nucleic. The OpenFold-lineage releases (OpenFold3, Protenix,
OpenDDE) use 32: 0-20 protein + UNK, 21-25 RNA A/G/C/U/N, 26-30 DNA
A/G/C/T/N, 31 gap. Protein indices coincide, so a missing permutation passes
every protein check and only misreads nucleic acids and gaps.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

import numpy as np

#: ``OPENFOLD_RESTYPE[i]`` is the OpenFold-lineage class of FoldJet class ``i``.
OPENFOLD_RESTYPE = np.array(
    [*range(21), 31, 21, 22, 23, 24, 26, 27, 28, 29, 25], dtype=np.int32
)

#: The OpenFold-lineage unknown-DNA class, which has no FoldJet class.
OPENFOLD_UNKNOWN_DNA = 30

#: The 32-class MSA one-hot: FoldJet's extra 32nd class is unknown DNA.
OPENFOLD_MSA = np.array([*OPENFOLD_RESTYPE, OPENFOLD_UNKNOWN_DNA], dtype=np.int32)

#: Widths of the OpenFold-lineage ``s_inputs`` blocks:
#: ``[atom features 384, restype 32, profile 32, deletion mean 1]`` = 449.
ATOM_FEATURES = 384
_RESTYPE_AT = ATOM_FEATURES
_PROFILE_AT = ATOM_FEATURES + 32
_DELETION_AT = ATOM_FEATURES + 64


def target_feat_rows(
    weight: np.ndarray, restype: np.ndarray = OPENFOLD_RESTYPE
) -> np.ndarray:
    """Rows of a weight over ``s_inputs`` (449) in FoldJet's ``target_feat`` order.

    FoldJet's order is ``[restype 31, profile 31, deletion mean 1, atom 384]``
    (447 rows); the unknown-DNA rows have no input and are dropped.
    """
    return np.concatenate(
        [
            weight[_RESTYPE_AT + restype],
            weight[_PROFILE_AT + restype],
            weight[_DELETION_AT : _DELETION_AT + 1],
            weight[:ATOM_FEATURES],
        ]
    )


def msa_rows(weight: np.ndarray, classes: np.ndarray = OPENFOLD_MSA) -> np.ndarray:
    """Rows of the MSA embedding ``[one-hot 32, extra columns...]`` in FoldJet order."""
    return np.concatenate([weight[classes], weight[len(classes) :]])


def single_condition_rows(
    values: np.ndarray, single: int, restype: np.ndarray = OPENFOLD_RESTYPE
) -> np.ndarray:
    """Axis 0 of ``[single, s_inputs 449]`` in FoldJet's order, unknown DNA KEPT.

    The diffusion's single conditioning is LayerNorm-ed over all its channels,
    and a LayerNorm turns a zero input into ``-mean / std``: the two unknown-DNA
    channels (restype and profile) stay, each right after its 31 classes, so the
    normalisation runs over the release's 833 channels, not 831.
    """
    inputs = values[single:]
    unknown = OPENFOLD_UNKNOWN_DNA
    return np.concatenate(
        [
            values[:single],
            inputs[_RESTYPE_AT + restype],
            inputs[_RESTYPE_AT + unknown : _RESTYPE_AT + unknown + 1],
            inputs[_PROFILE_AT + restype],
            inputs[_PROFILE_AT + unknown : _PROFILE_AT + unknown + 1],
            inputs[_DELETION_AT : _DELETION_AT + 1],
            inputs[:ATOM_FEATURES],
        ]
    )
