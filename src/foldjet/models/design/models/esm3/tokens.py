"""Strings to ESM3 tokens and back (the tokenizers of ``esm.tokenization``, without ``transformers``)."""

from __future__ import annotations

import itertools
import math

import numpy as np

from foldjet.models.design.models.esm3 import constants as C

_SEQUENCE_INDEX = {token: i for i, token in enumerate(C.SEQUENCE_VOCAB)}
_SS8_INDEX = {char: 3 + i for i, char in enumerate(C.SS8_VOCAB)}


def encode_sequence(sequence: str) -> np.ndarray:
    """``<cls>`` + residues + ``<eos>``; ``_`` is the mask, ``|`` a chain break."""
    ids = [C.SEQUENCE_BOS]
    for char in sequence:
        if char == C.MASK_STR:
            ids.append(C.SEQUENCE_MASK)
        elif char in _SEQUENCE_INDEX and len(char) == 1:
            ids.append(_SEQUENCE_INDEX[char])
        else:
            message = f"sequence character {char!r} is not an ESM3 token"
            raise ValueError(message)
    ids.append(C.SEQUENCE_EOS)
    return np.asarray(ids, np.int64)


def decode_sequence(tokens: np.ndarray) -> str:
    """The residues of ``tokens`` (BOS and EOS dropped); a mask is ``_``."""
    out = []
    for token in np.asarray(tokens).tolist()[1:-1]:
        out.append(C.MASK_STR if token == C.SEQUENCE_MASK else C.SEQUENCE_VOCAB[token])
    return "".join(out)


def encode_ss8(secondary_structure: str) -> np.ndarray:
    """Eight-class secondary structure (``GHITEBSC``; ``_`` masked), BOS and EOS added."""
    ids = [C.SS8_PAD]
    for char in secondary_structure:
        if char == C.MASK_STR:
            ids.append(C.SS8_PAD)
        elif char in _SS8_INDEX:
            ids.append(_SS8_INDEX[char])
        else:
            message = (
                f"secondary structure character {char!r} is not one of {C.SS8_VOCAB}"
            )
            raise ValueError(message)
    ids.append(C.SS8_PAD)
    return np.asarray(ids, np.int64)


def decode_ss8(tokens: np.ndarray) -> str:
    chars = []
    for token in np.asarray(tokens).tolist()[1:-1]:
        chars.append(C.SS8_VOCAB[token - 3] if token >= 3 else C.MASK_STR)
    return "".join(chars)


def encode_sasa(values: list[float | None]) -> np.ndarray:
    """SASA values (``None`` masked) in the 16 bins of the released tokenizer, BOS and EOS added."""
    ids = [C.SASA_PAD]
    for value in values:
        if value is None:
            ids.append(C.SASA_PAD)
        else:
            if math.isnan(value):
                message = (
                    "a NaN SASA value cannot be tokenized; use None to mask a position"
                )
                raise ValueError(message)
            ids.append(
                3
                + int(
                    np.searchsorted(np.asarray(C.SASA_BOUNDARIES), value, side="left")
                )
            )
    ids.append(C.SASA_PAD)
    return np.asarray(ids, np.int64)


def sasa_midpoints() -> np.ndarray:
    """Midpoint of each SASA token's range (NaN for the three specials)."""
    edges = [0.0, *C.SASA_BOUNDARIES, C.SASA_BOUNDARIES[-1] * 2]
    mid = [(high + low) / 2 for low, high in itertools.pairwise(edges)]
    return np.asarray([math.nan] * 3 + mid, np.float64)


def decode_sasa(tokens: np.ndarray) -> list[float | None]:
    mid = sasa_midpoints()
    return [
        None if token < 3 else float(mid[token])
        for token in np.asarray(tokens).tolist()[1:-1]
    ]
