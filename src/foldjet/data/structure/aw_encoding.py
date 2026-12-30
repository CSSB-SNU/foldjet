"""``TokenEncoding``: ordered tokens with their atom-name layouts (what RFD4's 37-slot vocabulary is built on).

Behaviour follows what upstream calls: ``tokens``, ``n_tokens``, ``token_to_idx``, ``idx_to_token``,
``idx_to_atom``, ``atom_to_idx``, ``token_atoms`` and ``resolve_unknown_token_name`` (an unknown
residue maps to the unknown token of its chemical-component type).
"""

from __future__ import annotations

from functools import cached_property
from typing import Any

import numpy as np

from foldjet.data.structure import _aw_constants as K

UNKNOWN_ELEMENT_TOKEN = 0


class TokenEncoding:
    """Ordered ``token -> atom names`` table with the integer codes its order defines."""

    def __init__(
        self,
        token_atoms: dict[Any, Any],
        chemcomp_type_to_unknown: dict[str, str] | None = None,
    ) -> None:
        def clean(atoms: Any) -> np.ndarray:
            return np.array(
                [("" if a is None else str(a).strip()) for a in np.asarray(atoms)]
            )

        self.token_atoms = {
            (t.strip() if isinstance(t, str) else t): clean(a)
            for t, a in token_atoms.items()
        }
        lengths = {len(a) for a in self.token_atoms.values()}
        if len(lengths) != 1 or any(a.ndim != 1 for a in self.token_atoms.values()):
            message = f"every token needs one 1-D atom list of the same length, got lengths {sorted(lengths)}"
            raise ValueError(message)
        self.chemcomp_type_to_unknown = {
            k.upper(): v for k, v in (chemcomp_type_to_unknown or {}).items()
        }
        for chem_type, unknown in self.chemcomp_type_to_unknown.items():
            if unknown not in self.token_atoms:
                message = f"Unknown token {unknown} not defined in `token_atoms`."
                raise ValueError(message)
            if chem_type not in K.CHEM_COMP_TYPES:
                message = f"Unknown chemcomp type {chem_type}."
                raise ValueError(message)

    @cached_property
    def tokens(self) -> np.ndarray:
        keys = list(self.token_atoms)
        if all(isinstance(k, str) for k in keys):
            return np.array(keys, dtype=str)
        if all(isinstance(k, int | np.integer) for k in keys):
            return np.array(keys, dtype=int)
        return np.array(keys, dtype=object)

    @cached_property
    def unknown_tokens(self) -> np.ndarray:
        return np.array(list(self.chemcomp_type_to_unknown.values()), dtype=str)

    @cached_property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @cached_property
    def n_atoms_per_token(self) -> int:
        return len(self.token_atoms[self.tokens[0]])

    @cached_property
    def idx_to_token(self) -> np.ndarray:
        return self.tokens

    @cached_property
    def idx_to_atom(self) -> np.ndarray:
        return np.vstack(list(self.token_atoms.values()))

    @cached_property
    def token_to_idx(self) -> dict[Any, int]:
        return {token: i for i, token in enumerate(self.tokens)}

    @cached_property
    def atom_to_idx(self) -> dict[tuple[Any, str], int]:
        out: dict[tuple[Any, str], int] = {}
        for token in self.tokens:
            for i, name in enumerate(self.token_atoms[token]):
                if name != "":
                    out[token, name] = i
        return out

    def resolve_unknown_token_name(self, token_name: Any, token_is_atom: bool) -> Any:
        """``token_name`` when known, else the unknown token of its chemical-component type."""
        if token_name in self.token_atoms:
            return token_name
        if token_is_atom:
            if UNKNOWN_ELEMENT_TOKEN not in self.token_atoms:
                message = f"unknown atom token `{token_name}` and no unknown-element token in the encoding"
                raise KeyError(message)
            return UNKNOWN_ELEMENT_TOKEN
        if not self.chemcomp_type_to_unknown:
            message = f"unknown residue token `{token_name}` and no `chemcomp_type_to_unknown` mapping"
            raise KeyError(message)
        from foldjet.data.structure.aw_ccd import get_chem_comp_type

        chem_type = get_chem_comp_type(token_name)
        if chem_type not in self.chemcomp_type_to_unknown:
            message = f"could not resolve unknown residue `{token_name}`: chemcomp type `{chem_type}` has no unknown token"
            raise KeyError(message)
        return self.chemcomp_type_to_unknown[chem_type]

    @cached_property
    def idx_to_element(self) -> np.ndarray:
        from foldjet.data.structure.aw_funcs import infer_elements

        by_number: dict[Any, str] = {}
        for elt, number in K.ELEMENT_NAME_TO_ATOMIC_NUMBER.items():
            by_number[str(number)] = elt.upper()
            by_number[number] = elt.upper()
        out = np.full((self.n_tokens, self.n_atoms_per_token), "", dtype="<U3")
        for idx, names in enumerate(self.token_atoms.values()):
            inferred = infer_elements(np.where(names == K.UNKNOWN_ELEMENT, "", names))
            if np.all(inferred == ""):
                inferred = np.array([by_number.get(e, e) for e in names], dtype="<U3")
            inferred[names == K.UNKNOWN_ELEMENT] = K.UNKNOWN_ELEMENT
            out[idx] = inferred
        return out
