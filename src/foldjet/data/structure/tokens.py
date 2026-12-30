"""Token and segment operations on an :class:`~foldjet.data.structure.atomarray.AtomArray`.

A token is a residue, except where a ``token_id`` annotation says otherwise or an ``atomize``
flag splits it into atoms. The functions have the semantics of the ones upstream (atomworks /
biotite) calls: ``get_token_starts``, ``apply_token_wise``, ``spread_token_wise`` and the generic
segment forms, written here over numpy (``reduceat`` for the common reductions, a loop for any
other callable).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = [
    "apply_and_spread_token_wise",
    "apply_residue_wise",
    "apply_segment_wise",
    "apply_token_wise",
    "get_token_count",
    "get_token_starts",
    "spread_residue_wise",
    "spread_segment_wise",
    "spread_token_wise",
]

_REDUCE = {
    np.any: np.logical_or,
    np.all: np.logical_and,
    np.max: np.maximum,
    np.min: np.minimum,
    np.sum: np.add,
}


def get_token_starts(array, *, add_exclusive_stop: bool = False) -> np.ndarray:
    """Indices where a token starts (``[0, ...]``, plus the array length when asked)."""
    n = array.array_length()
    if n == 0:
        return np.array([])
    names = array.get_annotation_categories()
    if "token_id" in names:
        change = array.token_id[1:] != array.token_id[:-1]
    else:
        atomize = array.atomize[1:] if "atomize" in names else np.zeros(n - 1, bool)
        chain = array.chain_iid if "chain_iid" in names else array.chain_id
        change = (
            (chain[1:] != chain[:-1])
            | (array.res_id[1:] != array.res_id[:-1])
            | (array.ins_code[1:] != array.ins_code[:-1])
            | (array.res_name[1:] != array.res_name[:-1])
            | atomize
        )
    starts = np.flatnonzero(change) + 1
    return (
        np.concatenate(([0], starts, [n]))
        if add_exclusive_stop
        else np.concatenate(([0], starts))
    )


def get_token_count(array) -> int:
    """Number of tokens."""
    return len(get_token_starts(array))


def spread_segment_wise(starts: np.ndarray, input_data: np.ndarray) -> np.ndarray:
    """Repeat each per-segment value over the atoms of its segment (``starts`` has the stop)."""
    return np.repeat(np.asarray(input_data), np.diff(starts), axis=0)


def apply_segment_wise(
    starts: np.ndarray, data: np.ndarray, function: Callable, axis: int | None = None
) -> np.ndarray:
    """``function`` over each segment ``data[starts[i]:starts[i+1]]`` (``starts`` has the stop)."""
    starts = np.asarray(starts)
    data = np.asarray(data)
    reduce = _REDUCE.get(function)
    sizes = np.diff(starts)
    if (
        reduce is not None
        and axis in (None, 0)
        and len(sizes)
        and (sizes > 0).all()
        and starts[0] == 0
        and starts[-1] == len(data)
        and not (function in (np.any, np.all) and data.dtype != bool)
        and not (
            function is np.sum and data.dtype.kind != "i"
        )  # float sums differ in rounding order
        and data.ndim == 1
    ):
        return reduce.reduceat(data, starts[:-1])
    processed = None
    for i in range(len(starts) - 1):
        segment = data[starts[i] : starts[i + 1]]
        value = function(segment) if axis is None else function(segment, axis=axis)
        if processed is None:
            if isinstance(value, np.ndarray):
                processed = np.zeros((len(starts) - 1, *value.shape), dtype=value.dtype)
            else:
                processed = np.zeros(len(starts) - 1, dtype=type(value))
        processed[i] = value
    return processed if processed is not None else np.zeros(0)


def spread_token_wise(
    array, input_data: np.ndarray, token_starts: np.ndarray | None = None
) -> np.ndarray:
    """Per-token values onto the atoms of each token."""
    if token_starts is None:
        token_starts = get_token_starts(array, add_exclusive_stop=True)
    return spread_segment_wise(token_starts, input_data)


def apply_token_wise(
    array,
    data: np.ndarray,
    function: Callable,
    axis: int | None = None,
    token_starts: np.ndarray | None = None,
) -> np.ndarray:
    """``function`` over the atoms of each token."""
    if token_starts is None:
        token_starts = get_token_starts(array, add_exclusive_stop=True)
    return apply_segment_wise(token_starts, data, function, axis)


def apply_and_spread_token_wise(
    array,
    data: np.ndarray,
    function: Callable,
    axis: int | None = None,
    token_starts: np.ndarray | None = None,
) -> np.ndarray:
    """:func:`apply_token_wise` and spread the result back to the atoms."""
    if token_starts is None:
        token_starts = get_token_starts(array, add_exclusive_stop=True)
    return spread_token_wise(
        array, apply_token_wise(array, data, function, axis, token_starts), token_starts
    )


def apply_residue_wise(
    array, data: np.ndarray, function: Callable, axis: int | None = None
) -> np.ndarray:
    """``function`` over the atoms of each residue."""
    return apply_segment_wise(
        array.get_residue_starts(add_exclusive_stop=True), data, function, axis
    )


def spread_residue_wise(array, input_data: np.ndarray) -> np.ndarray:
    """Per-residue values onto the atoms of each residue."""
    return spread_segment_wise(
        array.get_residue_starts(add_exclusive_stop=True), input_data
    )
