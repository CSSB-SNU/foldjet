"""Atom queries (pandas-like expressions, path selections) and chain-id generation.

Own implementation of what RFD4's condition specs use: ``QueryExpression`` evaluates a restricted Python expression
(names are annotation columns and ``x``/``y``/``z``; comparisons, ``in``, boolean and bit operators, ``has_bonds()``,
``has_nan_coord()``, ``sa_mask('C_CRD')``, ``sel('A/*/*/[N,CA]')``, ``apply_and_spread(level, data, reduction)``), and
``AtomSelectionStack`` parses ``chain/res_name/res_id/atom_name/transformation_id`` paths with ``*`` and ``[a,b,5-9]``.
"""

from __future__ import annotations

import ast
import itertools
import operator
import re
from collections.abc import Iterator, Sequence
from functools import reduce
from string import ascii_uppercase
from typing import Any

import numpy as np

_CMP = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_REDUCTIONS = {
    "all": np.all,
    "any": np.any,
    "max": np.max,
    "mean": np.mean,
    "min": np.min,
    "sum": np.sum,
}


def create_chain_id_generator(
    unavailable_chain_ids: Sequence[str] = (),
) -> Iterator[str]:
    """``A``..``Z``, ``AA``, ``AB``, ... skipping the unavailable ids."""
    taken = set(unavailable_chain_ids)
    length = 1
    while True:
        for combo in itertools.product(ascii_uppercase, repeat=length):
            cid = "".join(combo)
            if cid not in taken:
                yield cid
        length += 1


def _bool(mask: Any, n: int) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 0:
        mask = np.full(n, bool(mask))
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if len(mask) != n:
        message = f"Query resulted in mask of length {len(mask)}, but AtomArray has length {n}"
        raise ValueError(message)
    return mask


class AtomSelection:
    def __init__(
        self,
        chain_id: str = "*",
        res_name: str = "*",
        res_id: int | str = "*",
        atom_name: str = "*",
        transformation_id: int | str = "*",
    ) -> None:
        self.chain_id, self.res_name, self.atom_name = chain_id, res_name, atom_name
        self.res_id = int(res_id) if res_id != "*" else res_id
        self.transformation_id = str(transformation_id)

    def get_mask(self, a: Any, raise_on_empty: bool = True) -> np.ndarray:
        m = np.ones(len(a), bool)
        for field, value in (
            ("chain_id", self.chain_id),
            ("res_name", self.res_name),
            ("res_id", self.res_id),
            ("atom_name", self.atom_name),
            ("transformation_id", self.transformation_id),
        ):
            if value not in {"*", ""}:
                m &= a.get_annotation(field) == value
        if raise_on_empty and not m.any():
            message = f"No atoms found for selection: {self.chain_id}/{self.res_name}/{self.res_id}/{self.atom_name}"
            raise ValueError(message)
        return m


class AtomSelectionStack:
    _FIELDS = ("chain_id", "res_name", "res_id", "atom_name", "transformation_id")

    def __init__(self, selections: list[AtomSelection]) -> None:
        self.selections = selections

    @staticmethod
    def _split(text: str, sep: str) -> list[str]:
        parts, buf, depth = [], [], 0
        for ch in text:
            depth += (ch == "[") - (ch == "]")
            if ch == sep and depth == 0:
                parts.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        parts.append("".join(buf))
        return parts

    @classmethod
    def _field(cls, value: str, *, is_res_id: bool) -> list[Any]:
        v = value.strip()
        if v in ("*", ""):
            return ["*"]
        if "[" in v or "]" in v:
            if not (v.startswith("[") and v.endswith("]")):
                message = f"Malformed bracket list in selection field: {v!r}"
                raise ValueError(message)
            items = [i.strip() for i in v[1:-1].split(",") if i.strip()]
            if not items:
                message = f"Empty bracket list in selection field: {v!r}"
                raise ValueError(message)
            out: list[Any] = []
            for item in items:
                out.extend(cls._item(item, is_res_id=is_res_id))
            return out
        return cls._scalar(v, is_res_id=is_res_id)

    @classmethod
    def _item(cls, item: str, *, is_res_id: bool) -> list[Any]:
        if item == "*":
            return ["*"]
        if is_res_id and (m := re.fullmatch(r"(-?\d+)-(-?\d+)", item)):
            a, b = int(m.group(1)), int(m.group(2))
            return list(range(a, b + (1 if a <= b else -1), 1 if a <= b else -1))
        return cls._scalar(item, is_res_id=is_res_id)

    @staticmethod
    def _scalar(value: str, *, is_res_id: bool) -> list[Any]:
        if is_res_id:
            try:
                return [int(value)]
            except ValueError:
                message = f"Invalid res_id {value!r}: ranges must be wrapped in brackets, e.g. '[5-10]'."
                raise ValueError(message) from None
        return [value]

    @classmethod
    def from_query(cls, query: str | list[str]) -> AtomSelectionStack:
        items = [query] if isinstance(query, str) else list(query)
        tokens = [
            t.strip() for item in items for t in cls._split(item, ",") if t.strip()
        ]
        stack = cls([])
        stack._fields = []  # per token: {field: options}
        for token in tokens:
            parts = token.split("/")
            parts += ["*"] * (5 - len(parts))
            stack._fields.append(
                {
                    f: cls._field(v, is_res_id=(f == "res_id"))
                    for f, v in zip(cls._FIELDS, parts[:5], strict=False)
                }
            )
        stack.selections = [
            AtomSelection(*combo)
            for fv in stack._fields
            for combo in itertools.product(*(fv[f] for f in cls._FIELDS))
        ]
        return stack

    def get_mask(self, a: Any, raise_on_empty: bool = True) -> np.ndarray:
        if not self.selections:
            return np.zeros(len(a), bool)
        if hasattr(
            self, "_fields"
        ):  # a product of options is the AND over fields of "any option matches"
            masks = []
            for fv in self._fields:
                m = np.ones(len(a), bool)
                for f in self._FIELDS:
                    opts = fv[f]
                    if "*" not in opts:
                        m &= np.isin(
                            a.get_annotation(f),
                            opts
                            if f != "transformation_id"
                            else [str(o) for o in opts],
                        )
                masks.append(m)
            out = reduce(np.logical_or, masks)
            if raise_on_empty and not out.any():
                message = "No atoms found for selection"
                raise ValueError(message)
            return out
        return reduce(
            np.logical_or, [s.get_mask(a, raise_on_empty) for s in self.selections]
        )


class QueryExpression:
    def __init__(self, expr: str) -> None:
        self.expr = expr
        self.tree = ast.parse(expr, mode="eval")

    def mask(self, a: Any) -> np.ndarray:
        ns = {k: a.get_annotation(k) for k in a.get_annotation_categories()}
        if a.coord.ndim == 2:
            ns.update(x=a.coord[:, 0], y=a.coord[:, 1], z=a.coord[:, 2])
        return _bool(self._eval(self.tree.body, ns, a), a.array_length())

    def query(self, a: Any) -> Any:
        return a[self.mask(a)]

    def idxs(self, a: Any) -> np.ndarray:
        return np.flatnonzero(self.mask(a))

    def __str__(self) -> str:
        return self.expr

    def _call(self, node: ast.Call, ns: dict, a: Any) -> Any:
        if not isinstance(node.func, ast.Name):
            message = "Complex function calls not supported"
            raise ValueError(message)
        name = node.func.id
        n = a.array_length()
        if name == "apply_and_spread":
            if len(node.args) != 3 or node.keywords:
                message = "Function 'apply_and_spread' expects level, data, and reduction arguments"
                raise ValueError(message)
            level, data, red = (self._eval(x, ns, a) for x in node.args)
            if red not in _REDUCTIONS:
                message = f"Unknown apply_and_spread() reduction '{red}'. Expected one of {sorted(_REDUCTIONS)}."
                raise ValueError(message)
            from foldjet.data.structure.plus import Level

            data = np.asarray(data)
            if data.ndim == 0 or len(data) != n:
                message = f"apply_and_spread() data must have one value per atom; got shape {data.shape} for {n} atoms."
                raise ValueError(message)
            return Level(level).apply_and_spread(a, data, _REDUCTIONS[red])
        if name in ("sa_mask", "sel"):
            if len(node.args) != 1 or node.keywords:
                message = f"Function '{name}' expects a single argument"
                raise ValueError(message)
            arg = self._eval(node.args[0], ns, a)
            if not isinstance(arg, str):
                message = f"Function '{name}' argument must evaluate to a string"
                raise TypeError(message)
            if name == "sel":
                return _bool(
                    AtomSelectionStack.from_query(arg).get_mask(
                        a, raise_on_empty=False
                    ),
                    n,
                )
            from foldjet.data.structure.plus import STANDARD_ANNOTATIONS

            sa = STANDARD_ANNOTATIONS[arg]
            if sa.n_body != 1:
                message = f"sa_mask('{arg}') requires a one-body standard annotation"
                raise ValueError(message)
            return _bool(sa.mask(a), n)
        if node.args or node.keywords:
            message = f"Function '{name}' does not accept arguments"
            raise ValueError(message)
        if name == "has_nan_coord":
            nan = np.isnan(a.coord).any(axis=-1)
            return nan.any(axis=0) if nan.ndim == 2 else nan
        if name == "has_bonds":
            if a.bonds is None:
                return np.zeros(n, bool)
            return np.isin(np.arange(n), np.unique(a.bonds.as_array()[:, :2]))
        message = f"Function '{name}' is not defined"
        raise NameError(message)

    def _eval(self, node: ast.AST, ns: dict, a: Any) -> Any:
        n = a.array_length()
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, ns, a)
            results = []
            for op, comp in zip(node.ops, node.comparators, strict=False):
                right = self._eval(comp, ns, a)
                if isinstance(op, (ast.In, ast.NotIn)):
                    if not isinstance(right, (list, tuple, np.ndarray)):
                        message = f"Argument of type '{type(right)}' is not iterable"
                        raise TypeError(message)
                    hit = (
                        np.isin(left, right)
                        if isinstance(left, np.ndarray)
                        else (left in right)
                    )
                    results.append(
                        ~hit
                        if isinstance(op, ast.NotIn) and isinstance(left, np.ndarray)
                        else (not hit if isinstance(op, ast.NotIn) else hit)
                    )
                else:
                    results.append(_CMP[type(op)](left, right))
                left = right
            return reduce(np.logical_and, results) if len(results) > 1 else results[0]
        if isinstance(node, ast.BoolOp):
            vals = [_bool(self._eval(v, ns, a), n) for v in node.values]
            f = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            return reduce(f, vals)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.BitAnd, ast.BitOr)):
                lo, ro = (
                    _bool(self._eval(node.left, ns, a), n),
                    _bool(self._eval(node.right, ns, a), n),
                )
                return (lo & ro) if isinstance(node.op, ast.BitAnd) else (lo | ro)
            message = f"Unsupported binary operation: {type(node.op)}"
            raise ValueError(message)
        if isinstance(node, ast.UnaryOp):
            v = self._eval(node.operand, ns, a)
            if isinstance(node.op, (ast.Not, ast.Invert)):
                return (
                    np.invert(_bool(v, n))
                    if isinstance(node.op, ast.Invert)
                    else np.logical_not(_bool(v, n))
                )
            return operator.pos(v) if isinstance(node.op, ast.UAdd) else operator.neg(v)
        if isinstance(node, ast.Call):
            return _bool(self._call(node, ns, a), n)
        if isinstance(node, ast.Name):
            if node.id in ns:
                return ns[node.id]
            message = f"Name '{node.id}' is not defined"
            raise NameError(message)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.List):
            return [self._eval(e, ns, a) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval(e, ns, a) for e in node.elts)
        message = f"Unsupported node type: {type(node)}"
        raise ValueError(message)


def query(a: Any, expr: str) -> Any:
    return QueryExpression(expr).query(a)


def mask(a: Any, expr: str) -> np.ndarray:
    return QueryExpression(expr).mask(a)


def idxs(a: Any, expr: str) -> np.ndarray:
    return QueryExpression(expr).idxs(a)


def flatten(d: dict, *, fuse_keys: str | None = None) -> dict:
    """Nested dict -> ``{(k1, k2, ...): leaf}`` (keys joined by ``fuse_keys`` when given)."""
    if not isinstance(d, dict):
        message = f"Expected a dict, got {type(d)}"
        raise TypeError(message)

    def walk(node: dict, parent: tuple = ()) -> dict:
        out: dict = {}
        for k, v in node.items():
            key = (*parent, str(k))
            if isinstance(v, dict):
                out.update(walk(v, key))
            else:
                out[key] = v
        return out

    flat = walk(d)
    return (
        {fuse_keys.join(k): v for k, v in flat.items()}
        if fuse_keys is not None
        else flat
    )


def _nested_key(d: Any, key: Any) -> tuple:
    if not hasattr(d, "items"):
        message = f"Expected a dictionary-like object, got {type(d)}"
        raise TypeError(message)
    key = (key,) if isinstance(key, str) else key
    if len(key) == 0:
        message = "Empty key"
        raise KeyError(message)
    return tuple(key)


def get(d: Any, key: Any, default: Any = None) -> Any:
    """Value at a nested key path, ``default`` when a level is missing."""
    for k in _nested_key(d, key):
        if k not in d:
            return default
        d = d[k]
    return d


def getitem(d: Any, key: Any) -> Any:
    """Value at a nested key path; a missing level raises ``KeyError``."""
    for k in _nested_key(d, key):
        if k not in d:
            message = f"Level {k=} of nested {key=} not found in dictionary"
            raise KeyError(message)
        d = d[k]
    return d


def set_nested(d: Any, key: Any, value: Any) -> None:
    path = _nested_key(d, key)
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value


def unflatten(d: dict, *, split_keys: str | None = None) -> dict:
    out: dict = {}
    for k, v in d.items():
        keys = k.split(split_keys) if isinstance(k, str) and split_keys else k
        if not isinstance(keys, tuple | list):
            keys = (keys,)
        cur = out
        for key in keys[:-1]:
            cur = cur.setdefault(key, {})
        cur[keys[-1]] = v
    return out
