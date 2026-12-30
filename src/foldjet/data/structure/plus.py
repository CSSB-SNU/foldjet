"""``AtomArrayPlus`` and the standard-annotation registry.

Written from the behaviour of atomworks' ``AtomArrayPlus`` / ``StandardAnnotation`` classes
(what upstream code calls), not from their code. Implemented so far: the registry (names,
aliases, canonical stored names), ``Level`` (apply / spread over residues, tokens, chains,
system), one-body and zero-body annotations with alias synchronisation, ``annotation`` /
``mask`` / ``has_annotation`` / ``set_annotation`` / ``default_annotation``, and the definitions
RFD4 reads on the generate path: ``expsegmin``/``expsegmax`` (S_SEGMIN/S_SEGMAX), ``sequence``
(C_SEQ), ``coordinate`` (C_CRD), ``index`` (C_IDX). Anything else a caller reaches
(two-body annotations, structure-dependent defaults that need the annotator) raises
``NotImplementedError`` naming what is missing; nothing falls back silently.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum, StrEnum
from typing import Any, ClassVar

import numpy as np

from foldjet.data.structure.atomarray import AtomArray
from foldjet.data.structure.tokens import (
    apply_segment_wise,
    get_token_starts,
    spread_segment_wise,
)

__all__ = [
    "STANDARD_ANNOTATIONS",
    "AtomArrayPlus",
    "Level",
    "StandardAnnotationBase",
    "as_atom_array_plus",
    "get_annotation",
    "has_annotation",
]

MASKED = "<M>"  # the value a masked sequence condition holds
MAX_TEXT_ANNOTATION_WIDTH = 64  # width of a stored per-atom text annotation
NO_DEFAULT = object()


class Level(StrEnum):
    """Where an annotation applies."""

    ATOM = "atom"
    TOKEN = "token"  # noqa: S105 - the marker's own name, not a credential
    RESIDUE = "residue"
    CHAIN = "chain"
    MOLECULE = "molecule"
    SYSTEM = "system"

    def _grouping(self, array: AtomArray) -> tuple[str, np.ndarray]:
        if self == Level.ATOM:
            message = "Apply and spread does not make sense for atom level."
            raise ValueError(message)
        if self == Level.TOKEN:
            return "segment", get_token_starts(array, add_exclusive_stop=True)
        if self == Level.RESIDUE:
            return "segment", array.get_residue_starts(add_exclusive_stop=True)
        if self == Level.CHAIN:
            key = (
                "chain_iid"
                if "chain_iid" in array.get_annotation_categories()
                else "chain_id"
            )
            return "group", array.get_annotation(key)
        if self == Level.MOLECULE:
            return "group", array.get_annotation("molecule_id")
        return "group", np.ones(array.array_length(), np.int32)

    def apply(self, array: AtomArray, data: np.ndarray, func: Callable) -> Any:
        """``func`` over each segment / group of ``data``."""
        kind, grouping = self._grouping(array)
        if kind == "segment":
            return apply_segment_wise(grouping, data, func)
        return _apply_group_wise(grouping, data, func)

    def spread(self, array: AtomArray, data: np.ndarray) -> np.ndarray:
        """Per-segment / per-group values onto the atoms."""
        kind, grouping = self._grouping(array)
        if kind == "segment":
            return spread_segment_wise(grouping, data)
        _, inverse = np.unique(grouping, return_inverse=True)
        return np.asarray(data)[inverse.reshape(-1)]

    def apply_and_spread(
        self, array: AtomArray, data: np.ndarray, func: Callable
    ) -> np.ndarray:
        """:meth:`apply` and spread the result back."""
        kind, grouping = self._grouping(array)
        if kind == "segment":
            return spread_segment_wise(
                grouping, apply_segment_wise(grouping, data, func)
            )
        uniq, inverse = np.unique(grouping, return_inverse=True)
        inverse = inverse.reshape(-1)
        values = [func(np.asarray(data)[inverse == k]) for k in range(len(uniq))]
        return np.asarray(values)[inverse]


def _apply_group_wise(
    groups: np.ndarray, data: np.ndarray, func: Callable
) -> np.ndarray:
    uniq, inverse = np.unique(groups, return_inverse=True)
    inverse = inverse.reshape(-1)
    return np.asarray([func(np.asarray(data)[inverse == k]) for k in range(len(uniq))])


class AnnotationList2D:
    """Atom pairs with one value each (two-body annotation): ``pairs`` ``[K, 2]`` int, ``values`` ``[K]``."""

    def __init__(self, n_atoms: int, pairs: np.ndarray, values: np.ndarray) -> None:
        self.n_atoms = int(n_atoms)
        self.pairs = np.asarray(pairs).reshape(-1, 2)
        self.values = np.asarray(values)

    def __repr__(self) -> str:
        return f"AnnotationList2D(n_atoms={self.n_atoms}, pairs={self.pairs}, values={self.values})"

    def remap(self, index: object, n_atoms: int) -> AnnotationList2D:
        """The pairs among the atoms kept by ``index`` (indices renumbered), the others dropped."""
        kept = np.arange(self.n_atoms)[index]
        new = np.full(self.n_atoms, -1, np.int64)
        new[kept] = np.arange(len(kept))
        a, b = new[self.pairs[:, 0]], new[self.pairs[:, 1]]
        keep = (a >= 0) & (b >= 0)
        return AnnotationList2D(
            n_atoms,
            np.column_stack([a[keep], b[keep]]).astype(self.pairs.dtype),
            self.values[keep],
        )


class AtomArrayPlus(AtomArray):
    """An :class:`AtomArray` with system (0-body) annotations and 1-body annotations kept apart."""

    def __init__(self, length: int) -> None:
        super().__init__(length)
        object.__setattr__(self, "_system", {})
        object.__setattr__(self, "_annot2d", {})

    def copy(self) -> AtomArrayPlus:
        """Deep copy."""
        base = super().copy()
        out = AtomArrayPlus(len(base))
        object.__setattr__(out, "coord", base.coord)
        out._annot.clear()
        out._annot.update(base._annot)
        object.__setattr__(out, "bonds", base.bonds)
        object.__setattr__(out, "box", base.box)
        out._annot2d.update(
            {
                k: AnnotationList2D(v.n_atoms, v.pairs.copy(), v.values.copy())
                for k, v in self._annot2d.items()
            }
        )
        out._system.update({k: np.array(v, copy=True) for k, v in self._system.items()})
        return out

    def __getitem__(self, index: object) -> AtomArrayPlus:
        base = super().__getitem__(index)
        out = AtomArrayPlus(len(base))
        object.__setattr__(out, "coord", base.coord)
        out._annot.clear()
        out._annot.update(base._annot)
        object.__setattr__(out, "bonds", base.bonds)
        object.__setattr__(out, "box", base.box)
        out._annot2d.update(
            {k: v.remap(index, len(base)) for k, v in self._annot2d.items()}
        )
        out._system.update({k: np.array(v, copy=True) for k, v in self._system.items()})
        return out

    def get_annotation_categories(self, n_body: int | None = None) -> list[str]:  # type: ignore[override]
        """Names of the annotations (``n_body`` 0 = system, 1 = per atom, None = per atom)."""
        if n_body == 0:
            return list(self._system)
        if n_body == "all":
            return [*self._system, *self._annot]
        if n_body in (None, 1):
            return list(self._annot)
        if n_body == 2:
            return list(self._annot2d)
        message = f"{n_body}-body annotations are not implemented"
        raise NotImplementedError(message)

    def get_annotation(self, name: str, n_body: int | None = None) -> np.ndarray:  # type: ignore[override]
        """One annotation column (``n_body=0``: the system value)."""
        if n_body == 0:
            return self._system[name]
        if n_body in (None, 1):
            return self._annot[name]
        if n_body == 2:
            return self._annot2d[name]
        message = f"{n_body}-body annotations are not implemented"
        raise NotImplementedError(message)

    def set_annotation(
        self, name: str, values: object, n_body: int | None = None
    ) -> None:  # type: ignore[override]
        """Set a column (``n_body=0``: a system value)."""
        if n_body == 0:
            self._system[name] = np.asarray(values)
        elif n_body in (None, 1):
            super().set_annotation(name, values)
        elif n_body == 2:
            self._annot2d[name] = values
        else:
            message = f"{n_body}-body annotations are not implemented"
            raise NotImplementedError(message)

    def get_annotation_2d_categories(self) -> list[str]:
        return list(self._annot2d)

    def get_annotation_2d(self, name: str) -> AnnotationList2D:
        return self._annot2d[name]

    def del_annotation(self, name: str, n_body: int | None = None) -> None:  # type: ignore[override]
        """Remove an annotation."""
        if n_body == 0:
            del self._system[name]
        elif n_body == 2:
            del self._annot2d[name]
        else:
            super().del_annotation(name)


def as_atom_array_plus(array: AtomArray) -> AtomArrayPlus:
    """``array`` as an :class:`AtomArrayPlus` (itself when it already is one)."""
    if isinstance(array, AtomArrayPlus):
        return array
    out = AtomArrayPlus(len(array))
    object.__setattr__(out, "coord", array.coord)
    out._annot.clear()
    out._annot.update(array._annot)
    object.__setattr__(out, "bonds", array.bonds)
    object.__setattr__(out, "box", array.box)
    return out


def get_annotation(array: AtomArray, name: str, n_body: int = 1) -> np.ndarray | None:
    """The annotation or None when it is absent."""
    if n_body == 0:
        return getattr(array, "_system", {}).get(name)
    if n_body == 2:
        return getattr(array, "_annot2d", {}).get(name)
    if n_body != 1:
        message = f"{n_body}-body annotations are not implemented"
        raise NotImplementedError(message)
    return array._annot.get(name)


def has_annotation(array: AtomArray, name: str, n_body: int | str = 1) -> bool:
    """Whether the annotation is present (``n_body="all"``: at any order)."""
    if n_body == "all":
        return any(get_annotation(array, name, n) is not None for n in (0, 1, 2))
    return get_annotation(array, name, n_body) is not None


class _Registry(type):
    registry: ClassVar[dict[str, type]] = {}

    def __new__(mcs, name, bases, namespace):
        cls = super().__new__(mcs, name, bases, namespace)
        key = namespace.get("name")
        if key:
            if "_" in key:
                message = (
                    "StandardAnnotations must not contain underscores in their names"
                )
                raise AssertionError(message)
            cls.level = Level(cls.level)
            cls.aliases = tuple(namespace.get("aliases", ()))
            cls.full_name = cls.get_full_name()
            cls.enum = (
                cls.dtype
                if isinstance(cls.dtype, type) and issubclass(cls.dtype, Enum)
                else None
            )
            claimed = {
                n
                for c in mcs.registry.values()
                for n in (c.name, c.full_name, *c.aliases)
            }
            for candidate in (key, cls.full_name, *cls.aliases):
                if candidate in claimed:
                    message = f"StandardAnnotation name or alias {candidate!r} is already registered"
                    raise ValueError(message)
            mcs.registry[key] = cls
        return cls


class StandardAnnotationBase(metaclass=_Registry):
    """A typed, defaulted annotation with mask semantics; use the class methods, never instances."""

    _prefix: ClassVar[str] = "annotation"
    aliases: ClassVar[tuple[str, ...]] = ()
    value_shape: ClassVar[tuple[int, ...]] = ()
    default_value: ClassVar[Any] = NO_DEFAULT

    def __init__(self) -> None:
        message = (
            f"{type(self).__name__} is a definitional class; use its class methods"
        )
        raise RuntimeError(message)

    @classmethod
    def get_full_name(cls) -> str:
        """The stored column name."""
        return f"{cls._prefix}_{cls.name}_{cls.n_body}_{cls.level}"

    @classmethod
    def storage_dtype(cls) -> np.dtype:
        """The numpy dtype values are stored in."""
        if isinstance(cls.dtype, type) and issubclass(cls.dtype, Enum):
            return np.asarray([m.value for m in cls.dtype]).dtype
        dtype = np.dtype(cls.dtype)
        if cls.n_body != 0 and dtype.kind in "US" and dtype.itemsize == 0:
            return np.dtype((dtype.type, MAX_TEXT_ANNOTATION_WIDTH))
        return dtype

    @classmethod
    def has_annotation(cls, array: AtomArray) -> bool:
        """Whether the value (or an alias) is on the array."""
        return any(
            has_annotation(array, n, cls.n_body) for n in (cls.full_name, *cls.aliases)
        )

    @classmethod
    def _read_existing(cls, array: AtomArray) -> np.ndarray | None:
        found = [
            (n, v)
            for n in (cls.full_name, *cls.aliases)
            if (v := get_annotation(array, n, cls.n_body)) is not None
        ]
        if not found:
            return None
        first_name, first = found[0]
        for other_name, other in found[1:]:
            if not np.array_equal(first, other, equal_nan=first.dtype.kind == "f"):
                message = f"Conflicting fields '{first_name}' and '{other_name}' both resolve to StandardAnnotation '{cls.name}'."
                raise ValueError(message)
        return first

    @classmethod
    def default_annotation(cls, array: AtomArray) -> np.ndarray:
        """A uniform fill, or an override for structure-dependent defaults."""
        if cls.default_value is NO_DEFAULT or cls.n_body not in (0, 1):
            message = (
                f"StandardAnnotation `{cls.name}` must implement default_annotation()."
            )
            raise NotImplementedError(message)
        shape = () if cls.n_body == 0 else (array.array_length(), *cls.value_shape)
        dtype = cls.storage_dtype()
        if dtype.kind in "US" and dtype.itemsize == 0:
            dtype = np.asarray(cls.default_value, dtype=dtype).dtype
        return np.full(shape, cls.default_value, dtype=dtype)

    @classmethod
    def mask_from_annotation(cls, annotation: np.ndarray) -> np.ndarray:
        """The mask a value annotation implies."""
        if np.issubdtype(cls.storage_dtype(), np.bool_):
            return annotation
        message = (
            f"StandardAnnotation `{cls.name}` does not define mask_from_annotation()."
        )
        raise NotImplementedError(message)

    @classmethod
    def mask(cls, array: AtomArray, default: Any = "generate") -> np.ndarray:
        """The mask of the stored or generated annotation."""
        annotation = cls._read_existing(array)
        if annotation is None:
            if isinstance(default, str) and default == "generate":
                annotation = cls.default_annotation(array)
            elif isinstance(default, str) and default == "raise":
                message = f"AtomArray is missing {cls.n_body}-body annotation `{cls.full_name}`."
                raise ValueError(message)
            else:
                return default
        return cls.mask_from_annotation(annotation)

    @classmethod
    def annotation(cls, array: AtomArray, default: Any = "generate") -> np.ndarray:
        """The stored annotation, else the generated default (or ``default``)."""
        annotation = cls._read_existing(array)
        if annotation is None:
            if isinstance(default, str) and default == "generate":
                annotation = cls.default_annotation(array)
            elif isinstance(default, str) and default == "raise":
                message = f"AtomArray is missing {cls.n_body}-body annotation `{cls.full_name}`."
                raise ValueError(message)
            else:
                annotation = default
        return annotation

    @classmethod
    def annotation_and_mask_at_declared_level(
        cls, array: AtomArray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Annotation and mask with one entry per element of the declared level (per residue for residue-level ones)."""
        annotation, mask = cls.annotation(array), cls.mask(array)
        if cls.n_body == 0:
            return np.asarray(annotation).reshape(1), np.asarray(
                mask, dtype=bool
            ).reshape(1)
        n = array.array_length()
        idx = (
            np.arange(n)
            if cls.level == Level.ATOM or n == 0
            else cls.level.apply(array, np.arange(n), lambda v: v[0])
        )
        return np.asarray(annotation)[idx], np.asarray(mask, dtype=bool)[idx]

    @classmethod
    def set_annotation(
        cls, array: AtomArray, values: object, *, pairs: object = None
    ) -> None:
        """Store the value under the canonical name; an alias already on the array is replaced too."""
        if cls.n_body == 2:
            if isinstance(values, AnnotationList2D):
                ann = values
            else:
                p = (
                    np.zeros((0, 2), dtype=np.int64)
                    if pairs is None
                    else np.asarray(pairs, dtype=np.int64)
                )
                v = np.asarray(values, dtype=cls.storage_dtype())
                ann = AnnotationList2D(len(array), p, v)
            array.set_annotation(cls.full_name, ann, n_body=2)
            for alias in cls.aliases:
                if has_annotation(array, alias, 2):
                    array.del_annotation(alias, n_body=2)
            return
        if cls.n_body not in (0, 1):
            message = f"{cls.n_body}-body annotations are not implemented"
            raise NotImplementedError(message)
        values = np.asarray(values)
        if cls.n_body == 0:
            values = np.asarray(values, dtype=cls.storage_dtype())
            array.set_annotation(cls.full_name, values, n_body=0)
        else:
            array.set_annotation(cls.full_name, values)
        for alias in cls.aliases:
            if has_annotation(array, alias, cls.n_body):
                if cls.n_body == 0:
                    array.set_annotation(alias, values, n_body=0)
                else:
                    array.del_annotation(alias)
                    array.set_annotation(alias, values)


class _ConditionBase(StandardAnnotationBase):
    _prefix = "condition"
    has_ground_truth: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.has_ground_truth = (
            cls.ground_truth_value.__func__
            is not _ConditionBase.ground_truth_value.__func__
        )

    @classmethod
    def ground_truth_value(cls, array: AtomArray) -> np.ndarray | None:
        """The condition target read off the structure (``None``: not structure-derived)."""
        return None

    @classmethod
    def set_annotation_from_ground_truth(
        cls, array: AtomArray, mask: np.ndarray
    ) -> None:
        """Set the structure-derived value at the masked atoms and the default everywhere else."""
        if cls.n_body != 1 or not cls.has_ground_truth:
            message = (
                f"{cls.name} must be a one-body condition with a ground-truth value."
            )
            raise ValueError(message)
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != (array.array_length(),):
            message = f"Expected a boolean mask of shape ({array.array_length()},), got {mask.shape} with dtype {mask.dtype}."
            raise ValueError(message)
        annotation = cls.default_annotation(array).copy()
        if mask.any():
            truth = cls.ground_truth_value(array)
            annotation[mask] = truth[mask]
        cls.set_annotation(array, annotation)


class ExpandableSegmentMinLength(StandardAnnotationBase):
    """Per-residue minimum length of an expandable segment sentinel (-1: none)."""

    name = "expsegmin"
    n_body = 1
    level = Level.RESIDUE
    dtype = int
    aliases = ("S_SEGMIN",)
    default_value = -1

    @classmethod
    def mask_from_annotation(cls, annotation: np.ndarray) -> np.ndarray:
        return annotation != -1


class ExpandableSegmentMaxLength(StandardAnnotationBase):
    """Per-residue maximum length of an expandable segment sentinel (-1: none)."""

    name = "expsegmax"
    n_body = 1
    level = Level.RESIDUE
    dtype = int
    aliases = ("S_SEGMAX",)
    default_value = -1

    @classmethod
    def mask_from_annotation(cls, annotation: np.ndarray) -> np.ndarray:
        return annotation != -1


class Sequence(_ConditionBase):
    """The conditioned residue identity (``<M>``: masked)."""

    name = "sequence"
    n_body = 1
    level = Level.RESIDUE
    dtype = str
    aliases = ("C_SEQ",)
    default_value = MASKED

    @classmethod
    def mask_from_annotation(cls, annotation: np.ndarray) -> np.ndarray:
        return annotation != MASKED

    @classmethod
    def ground_truth_value(cls, array: AtomArray) -> np.ndarray:
        """The residue names."""
        return array.res_name


class Coordinate(_ConditionBase):
    """The conditioned coordinates (NaN rows: unconditioned)."""

    name = "coordinate"
    n_body = 1
    level = Level.ATOM
    dtype = float
    aliases = ("C_CRD",)
    value_shape = (3,)
    default_value = np.nan

    @classmethod
    def mask_from_annotation(cls, annotation: np.ndarray) -> np.ndarray:
        return np.isfinite(annotation).any(axis=1)

    @classmethod
    def ground_truth_value(cls, array: AtomArray) -> np.ndarray:
        """The atom coordinates."""
        return array.coord


class Index(_ConditionBase):
    """Whether a residue's index is given."""

    name = "index"
    n_body = 1
    level = Level.RESIDUE
    dtype = bool
    aliases = ("C_IDX",)
    default_value = True


class Atomize(StandardAnnotationBase):
    """Per-atom flag: treated atomistically (non-polymers and non-canonical polymer residues)."""

    name = "atomize"
    n_body = 1
    level = Level.ATOM
    dtype = bool
    aliases = ("S_ATM",)

    @classmethod
    def get_full_name(cls) -> str:
        return "atomize"

    @classmethod
    def default_annotation(cls, array: AtomArray) -> np.ndarray:
        from foldjet.data.structure.aw_annotator import ensure_annotations

        ensure_annotations(
            array, "is_polymer", "is_standard_aa", "is_standard_rna", "is_standard_dna"
        )
        standard = array.is_polymer & (
            array.is_standard_aa
            | array.is_standard_rna
            | array.is_standard_dna
            | ExpandableSegmentMinLength.mask(array, default="generate")
        )
        return ~standard


class NTerminus(_ConditionBase):
    name = "n-terminus"
    n_body = 1
    level = Level.RESIDUE
    dtype = bool
    aliases = ("mask_n-terminus_1_residue", "C_NTR")

    @classmethod
    def default_annotation(cls, array: AtomArray) -> np.ndarray:
        from foldjet.data.structure.aw_annotator import ensure_annotations

        ensure_annotations(
            array,
            "is_polymer",
            "is_chain_start",
            "is_res_start",
            "within_chain_res_idx",
        )
        hit = (
            array.is_polymer & (array.within_chain_res_idx == 0) & array.is_chain_start
        )
        seg = array.get_residue_starts(add_exclusive_stop=True)
        return spread_segment_wise(seg, apply_segment_wise(seg, hit, np.any))


class CTerminus(_ConditionBase):
    name = "c-terminus"
    n_body = 1
    level = Level.RESIDUE
    dtype = bool
    aliases = ("mask_c-terminus_1_residue", "C_CTR")

    @classmethod
    def default_annotation(cls, array: AtomArray) -> np.ndarray:
        from foldjet.data.structure.aw_annotator import ensure_annotations

        ensure_annotations(
            array,
            "is_polymer",
            "is_chain_start",
            "is_res_start",
            "within_chain_res_idx",
        )
        chains = (
            array.chain_iid
            if "chain_iid" in array.get_annotation_categories()
            else array.chain_id
        )
        idx = array.get_annotation("within_chain_res_idx")
        last = np.zeros(len(array), bool)
        for chain in np.unique(chains):
            in_chain = chains == chain
            last |= in_chain & (idx == idx[in_chain].max())
        seg = array.get_residue_starts(add_exclusive_stop=True)
        return spread_segment_wise(
            seg, apply_segment_wise(seg, last & array.is_polymer, np.any)
        )


class _Registry2:
    """``STANDARD_ANNOTATIONS`` / ``CONDITIONS`` access to the registry (``a-b`` is also reachable as ``a_b``)."""

    def __init__(self, prefix: str | None = None) -> None:
        self._prefix = prefix

    def _find(self, name: str) -> type[StandardAnnotationBase]:
        reg = _Registry.registry
        cls = reg.get(name) or reg.get(name.replace("_", "-"))
        if cls is None:  # canonical full name or accepted alias
            cls = next(
                (c for c in reg.values() if name in (c.full_name, *c.aliases)), None
            )
        if cls is None or (self._prefix is not None and cls._prefix != self._prefix):
            raise KeyError(name)
        return cls

    def __getitem__(self, name: str) -> type[StandardAnnotationBase]:
        return self._find(name)

    def get(self, name: str) -> type[StandardAnnotationBase]:
        return self._find(name)

    def __getattr__(self, name: str) -> type[StandardAnnotationBase]:
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            return self._find(name)
        except KeyError:
            message = f"no StandardAnnotation named {name!r} is implemented"
            raise AttributeError(message) from None

    def __iter__(self):
        return iter(
            c for c in _Registry.registry.values() if self._prefix in (None, c._prefix)
        )

    def get_field_names(
        self, n_body: int | str = "all", *, include_aliases: bool = False
    ) -> list[str]:
        """Canonical (and alias) stored names."""
        names: list[str] = []
        for cls in _Registry.registry.values():
            if n_body in ("all", cls.n_body):
                names.append(cls.full_name)
                if include_aliases:
                    names.extend(cls.aliases)
        return names


STANDARD_ANNOTATIONS = _Registry2()
CONDITIONS = _Registry2("condition")
ConditionBase = _ConditionBase
S_SEGMIN, S_SEGMAX = ExpandableSegmentMinLength, ExpandableSegmentMaxLength
S_ATM = Atomize
C_SEQ, C_CRD, C_IDX = Sequence, Coordinate, Index
C_NTR, C_CTR = NTerminus, CTerminus

# registration order of atomworks' own definitions (it fixes the order of saved CIF columns)
_REG = _Registry.registry
for _name in (
    "expsegmin",
    "expsegmax",
    "atomize",
    "sequence",
    "coordinate",
    "index",
    "n-terminus",
    "c-terminus",
):
    _REG[_name] = _REG.pop(_name)
del _REG, _name


def _standard_annotations(self: AtomArray) -> list:
    """The registered standard annotations present on the array, in registry order (what the CIF writer saves)."""
    from foldjet.data.structure.cif_out import StandardAnnotationValue

    out = []
    for cls in _Registry.registry.values():
        if cls.n_body in (0, 1) and cls.has_annotation(self):
            out.append(
                StandardAnnotationValue(cls.full_name, cls.n_body, cls.annotation(self))
            )
    return out


AtomArrayPlus.standard_annotations = _standard_annotations  # type: ignore[attr-defined]
