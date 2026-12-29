"""Inference padding uses explicit semantic axes.

A bucket is a physical tensor size chosen by FoldJet, independent of any engine
configuration table. Tokens round up to multiples of 128; atoms use the
allocation ladder below; MSA uses its own ladder. Real inputs are never truncated.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Any

import torch

TOKEN_BUCKET_SIZE = 128
# Design-model inference (generation, hallucination) pads to 64 tokens;
# folding-style inference and all training stay on TOKEN_BUCKET_SIZE (128).
DESIGN_TOKEN_BUCKET_SIZE = 64
ATOM_SHAPES = (
    1024,
    2048,
    4096,
    8192,
)  # FoldJet atom ladder, below the two long-input rungs
# Finite sequence for AF3's featurizer API, covering every supported atom count.
# This is an inference allocation list owned by FoldJet.
TOKEN_SHAPES = tuple(range(TOKEN_BUCKET_SIZE, ATOM_SHAPES[-1] + 1, TOKEN_BUCKET_SIZE))
# 1024 is the shared inference policy's per-recycle MSA sample; without it every
# adapter padded those rows to 2048 and ran the MSA stack half on padding.
MSA_SHAPES = (1024, 2048, 4096, 8192, 16384)
# FoldJet's own atom ladder (the engine keeps no shape-key constant any more); the
# rungs above 8192 only size padding so long homo-oligomer inputs can run until memory,
# not the ladder, stops them.
ATOM_BUCKETS = (*ATOM_SHAPES, 16384, 32768, 40960, 49152, 65536, 98304, 131072)


def token_bucket(size: int) -> int:
    """Round real or expanded structural tokens up to the next multiple of 128."""
    if size < 1:
        message = f"tokens must be positive, got {size}"
        raise ValueError(message)
    return ((size + TOKEN_BUCKET_SIZE - 1) // TOKEN_BUCKET_SIZE) * TOKEN_BUCKET_SIZE


def design_token_bucket(size: int) -> int:
    """Round design-inference tokens up to the next multiple of 64."""
    if size < 1:
        message = f"tokens must be positive, got {size}"
        raise ValueError(message)
    step = DESIGN_TOKEN_BUCKET_SIZE
    return ((size + step - 1) // step) * step


def ceiling(size: int, edges: tuple[int, ...], axis: str) -> int:
    """Choose the smallest supported extent containing every real element."""
    if size < 1:
        message = f"{axis} must be positive, got {size}"
        raise ValueError(message)
    index = bisect_left(edges, size)
    if index == len(edges):
        message = f"{axis}={size} exceeds largest inference bucket {edges[-1]}"
        raise ValueError(message)
    return edges[index]


def pad_axis(
    value: torch.Tensor, axis: int, extent: int, fill: int = 0
) -> torch.Tensor:
    """Right-pad one declared axis without changing dtype or real values."""
    axis %= value.ndim
    count = value.shape[axis]
    if count > extent:
        message = f"Cannot truncate axis {axis}: {count} > {extent}"
        raise ValueError(message)
    if count == extent:
        return value
    shape = list(value.shape)
    shape[axis] = extent - count
    return torch.cat((value, value.new_full(shape, fill)), dim=axis)


@dataclass(frozen=True)
class BucketShape:
    """Real and allocated inference dimensions."""

    tokens: int
    atoms: int
    msa: int | None
    token_bucket: int
    atom_bucket: int
    msa_bucket: int | None

    @classmethod
    def select(cls, tokens: int, atoms: int, msa: int | None) -> BucketShape:
        """Round tokens by 128 and preserve the atom/MSA allocation ladders."""
        return cls(
            tokens,
            atoms,
            msa,
            token_bucket(tokens),
            ceiling(atoms, ATOM_BUCKETS, "atoms"),
            None if msa is None else ceiling(msa, MSA_SHAPES, "msa"),
        )


# Flat-atom cross-attention windows: 32 query atoms against 128 key atoms.
QUERY_WINDOW = 32
KEY_WINDOW = 128


def _atom_ids(layout: dict) -> list[tuple]:
    """(chain, residue number, atom name) of every entry, in flat order."""
    return list(
        zip(
            layout["chain_id"].ravel(),
            layout["res_id"].ravel(),
            layout["atom_name"].ravel(),
            strict=True,
        )
    )


def _index_map(source: dict, target: dict) -> dict:
    """Gather info taking each target entry from the source entry of the same atom.

    An atom id seen twice in the source resolves to its last entry; padding
    entries all share one id, so a padded target slot points at the source's
    last padding slot, unmasked, as the checkpoints' featuriser does.
    """
    import numpy as np  # noqa: PLC0415

    where = {atom: flat for flat, atom in enumerate(_atom_ids(source))}
    found = [where.get(atom) for atom in _atom_ids(target)]
    shape = target["atom_name"].shape
    return {
        "gather_idxs": np.array(
            [0 if f is None else f for f in found], dtype=int
        ).reshape(shape),
        "gather_mask": np.array([f is not None for f in found], dtype=bool).reshape(
            shape
        ),
        "input_shape": np.array(source["atom_name"].shape),
    }


def _carry(gather: dict, values: Any, extent: int) -> dict:
    """Move a per-token-atom array along a token-atom gather, masked."""
    import numpy as np  # noqa: PLC0415

    picked = values.reshape(-1)[gather["gather_idxs"]]
    return {
        "gather_idxs": picked * gather["gather_mask"],
        "gather_mask": None,
        "input_shape": np.array((extent,)),
    }


def _cross_attention_gathers(token_atoms: Any, num_tokens: int, num_atoms: int) -> dict:
    """Build the flat-atom gathers of the atom cross-attention for padded shapes.

    ``token_atoms`` is the featuriser's [tokens, 24] atom layout (anything with
    ``atom_name`` / ``res_id`` / ``chain_id`` arrays). Real atoms are flattened in
    token order and padded to ``num_atoms``; queries are consecutive blocks of 32,
    keys the 128 flat atoms centred on each query block, shifted inside the real
    atoms at either end.
    """
    import numpy as np  # noqa: PLC0415

    def pad(values: Any, shape: tuple, fill: Any) -> Any:
        return np.pad(
            values,
            [(0, new - old) for old, new in zip(values.shape, shape, strict=True)],
            constant_values=fill,
        )

    fills = {
        "atom_name": np.array("", dtype=object),
        "res_id": 0,
        "chain_id": np.array("", dtype=object),
    }
    slots = token_atoms.atom_name.shape[1]
    grid = {
        k: pad(getattr(token_atoms, k), (num_tokens, slots), v)
        for k, v in fills.items()
    }
    real = grid["atom_name"].astype(bool)
    flat = {k: pad(v[real], (num_atoms,), fills[k]) for k, v in grid.items()}
    blocks = num_atoms // QUERY_WINDOW
    queries = {k: v.reshape(blocks, QUERY_WINDOW) for k, v in flat.items()}

    centres = np.arange(QUERY_WINDOW / 2, num_atoms, QUERY_WINDOW)
    window = (
        centres[:, None] + np.arange(-KEY_WINDOW / 2, KEY_WINDOW / 2)[None, :]
    ).astype(int)
    last = int(real.sum()) - 1
    for row in range(len(window)):
        if window[row, 0] < 0:
            window[row] -= window[row, 0]
        elif window[row, -1] > last:
            window[row] -= window[row, -1] - last
    keys = {k: v[window] for k, v in flat.items()}

    to_queries = _index_map(grid, queries)
    to_keys = _index_map(grid, keys)
    token_index = np.broadcast_to(
        np.arange(num_tokens).astype(np.int64)[:, None], (num_tokens, slots)
    )
    gathers = {
        "token_atoms_to_queries": to_queries,
        "tokens_to_queries": _carry(to_queries, token_index, num_tokens),
        "tokens_to_keys": _carry(to_keys, token_index, num_tokens),
        "queries_to_keys": _index_map(queries, keys),
        "queries_to_token_atoms": _index_map(queries, grid),
    }
    for name, source in (
        ("tokens_to_queries", to_queries),
        ("tokens_to_keys", to_keys),
    ):
        gathers[name]["gather_mask"] = (
            real.reshape(-1)[source["gather_idxs"]] * source["gather_mask"]
        )
    return {
        f"{name}:{field}": value
        for name, info in gathers.items()
        for field, value in info.items()
    }


def bucket_af3(example: dict) -> tuple[dict, BucketShape]:
    """Pad a featurised example to its bucket: MSA rows, flat-atom gathers.

    The featuriser must have padded tokens to a multiple of 128 already
    (``TOKEN_SHAPES``). The dense [tokens, 24] geometry stays as it is; only the
    flat cross-attention gathers are rebuilt for the bucket's atom count, and the
    MSA is cut or padded to its rung (every dropped row is empty).
    """
    import numpy as np  # noqa: PLC0415

    layout = example["token_atoms_layout"]
    layout = (
        layout.item() if isinstance(layout, np.ndarray) and layout.ndim == 0 else layout
    )
    seq_mask = np.asarray(example["seq_mask"])
    tokens = int(seq_mask.sum())
    atoms = int(np.count_nonzero(layout.atom_name))
    rows = np.flatnonzero(np.asarray(example["msa_mask"]).any(axis=-1))
    shape = BucketShape.select(tokens, atoms, int(rows[-1]) + 1 if len(rows) else 1)
    if seq_mask.shape[0] != shape.token_bucket:
        message = "AF3 inputs were not featurized with 128-step inference token buckets"
        raise ValueError(message)
    result = dict(example)
    for name in ("msa", "msa_mask", "deletion_matrix"):
        value = result[name]
        extra = shape.msa_bucket - value.shape[0]
        result[name] = (
            np.pad(value, ((0, extra), (0, 0)))
            if extra > 0
            else value[: shape.msa_bucket]
        )
    result.update(
        _cross_attention_gathers(layout, shape.token_bucket, shape.atom_bucket)
    )
    return result, shape
