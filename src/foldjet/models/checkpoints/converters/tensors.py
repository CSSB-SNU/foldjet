"""Layout transforms from a PyTorch release tensor to a FoldJet parameter record.

Each one is a pure re-indexing (transpose, reshape, gather, concatenation): no
arithmetic, so a converted value is bitwise the released one. A PyTorch
``Linear.weight`` is ``[out, in]``; a record's ``weights`` is ``[in, out]``.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

#: A release state dict: tensor name -> torch tensor or array.
type State = Mapping[str, Any]


def f32(value: Any) -> np.ndarray:
    """Return a release tensor (torch or array) as a float32 array."""
    if hasattr(value, "detach"):
        return value.detach().float().numpy()
    return np.asarray(value, dtype=np.float32)


def numpy_state(state: State) -> dict[str, np.ndarray]:
    """Every tensor of ``state`` as a float32 array."""
    return {name: f32(value) for name, value in state.items()}


def strip_prefix(state: State, prefix: str = "module.") -> dict[str, Any]:
    """Drop a data-parallel ``prefix`` from every tensor name that has it."""
    return {(name.removeprefix(prefix)): value for name, value in state.items()}


def join(prefix: str, leaf: str) -> str:
    """``prefix.leaf``, or ``leaf`` alone when ``prefix`` is empty."""
    return f"{prefix}.{leaf}" if prefix else leaf


def get(state: State, name: str) -> np.ndarray:
    """``state[name]`` as float32, naming the missing tensor if absent."""
    if name not in state:
        message = f"Release tensor {name!r} is missing"
        raise KeyError(message)
    return f32(state[name])


def linear(weight: Any) -> np.ndarray:
    """``Linear.weight`` ``[out, in]`` -> ``[in, out]``."""
    return f32(weight).T


def heads_last(weight: Any, heads: int) -> np.ndarray:
    """``[heads * dim, in]`` -> ``[in, heads, dim]`` (projections into heads)."""
    w = f32(weight)
    return np.ascontiguousarray(w.T).reshape(w.shape[1], heads, -1)


def heads_first(weight: Any, heads: int) -> np.ndarray:
    """``[heads * dim, in]`` -> ``[heads, dim, in]`` (the pair-attention q / k)."""
    w = f32(weight)
    return w.reshape(heads, -1, w.shape[1])


def glu_interleaved(a: Any, b: Any) -> np.ndarray:
    """Two ``[hidden, in]`` halves -> ``[in, 2 hidden]``, a at even, b at odd."""
    a, b = f32(a), f32(b)
    return np.stack([a.T, b.T], axis=-1).reshape(a.shape[1], -1)


def glu_concatenated(a: Any, b: Any) -> np.ndarray:
    """Two ``[hidden, in]`` halves -> ``[in, 2 hidden]`` as the blocks ``[a | b]``."""
    return np.concatenate([f32(a).T, f32(b).T], axis=-1)


def shift_element_rows(weight: np.ndarray) -> np.ndarray:
    """Fold a 0-based element index (``atomic number - 1``) into the rows.

    ``one_hot(max(0, e - 1)) @ W == one_hot(e) @ W[max(0, arange(n) - 1)]``
    for every ``e``, so a release that embeds elements 0-based reads FoldJet's
    1-based index through a row gather instead of an input shift.
    """
    rows = np.maximum(0, np.arange(weight.shape[0]) - 1)
    return weight[rows]


def per_atom_logits(weight: Any, atoms: int) -> np.ndarray:
    """``[atoms, c, bins]`` -> ``[c, atoms, bins]``, zero padded to ``atoms``."""
    w = np.transpose(f32(weight), (1, 0, 2))
    missing = atoms - w.shape[1]
    if missing > 0:
        pad = np.zeros((w.shape[0], missing, w.shape[2]), dtype=w.dtype)
        w = np.concatenate([w, pad], axis=1)
    return w


def count_blocks(state: State, prefix: str) -> int:
    """How many ``prefix.<i>.`` blocks ``state`` holds (0 if none)."""
    pattern = re.compile(rf"{re.escape(prefix)}\.(\d+)\.")
    found = {int(m.group(1)) for name in state if (m := pattern.match(name))}
    return max(found) + 1 if found else 0


def stack(blocks: Iterable[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack per-block parameters on a new leading layer axis.

    A block that lacks a parameter another block has (the last MSA block of
    several releases has no MSA update) gets zeros of that shape in its slot,
    so the stack stays rectangular.
    """
    blocks = list(blocks)
    shapes: dict[str, np.ndarray] = {}
    for block in blocks:
        for key, value in block.items():
            shapes.setdefault(key, value)
    return {
        key: np.stack(
            [block[key] if key in block else np.zeros_like(ref) for block in blocks]
        )
        for key, ref in shapes.items()
    }


def stack_grouped(
    blocks: Iterable[Mapping[str, np.ndarray]], groups: int
) -> dict[str, np.ndarray]:
    """Stack on two leading axes ``[groups, blocks // groups]`` (nested stacks)."""
    flat = stack(blocks)
    return {
        key: value.reshape((groups, value.shape[0] // groups, *value.shape[1:]))
        for key, value in flat.items()
    }


def stacked_blocks(
    prefix: str, count: int, block: Callable[[str], dict]
) -> dict[str, np.ndarray]:
    """``stack`` of ``block(f"{prefix}.{i}")`` for ``i < count``."""
    return stack(block(f"{prefix}.{i}") for i in range(count)) if count else {}


def under(scope: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Prefix every key of ``params`` with ``scope/``."""
    return {f"{scope}/{key}": value for key, value in params.items()}
