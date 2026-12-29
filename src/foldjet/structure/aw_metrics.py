"""Native stand-ins for what RFD4's inline metrics reach into atomworks / biotite for (providers are registered in :mod:`aw_providers`)."""

from __future__ import annotations

import contextlib
import logging
import os
import socket
import sys
import traceback
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

logger = logging.getLogger("atomworks.ml")


@contextlib.contextmanager
def error_context(
    msg: str,
    cleanup: Callable[[], None] = lambda: None,
    raise_error: bool = True,  # noqa: FBT001, FBT002
    log_level: int = logging.ERROR,
    exc_types: tuple = (Exception,),
    logger: logging.Logger = logger,  # noqa: A002
) -> Iterator[Any]:
    """Prefix an exception with host / pid and ``msg``, log it, optionally re-raise (``atomworks.ml.utils.error.context``)."""
    try:
        yield
    except exc_types as ex:
        text = f"[host={socket.gethostname()}, pid={os.getpid()}] " + (f"{msg}: {ex!s}" if str(ex) else msg)
        trace = "".join(traceback.format_exception(*sys.exc_info()))
        try:
            cleanup()
        except Exception as cleanup_ex:  # noqa: BLE001
            logger.error("Cleanup failed after error '%s': %s", text, cleanup_ex)  # noqa: TRY400
        logger.log(log_level, "Encountered error in context: \n\t%s\n\n%s", text, trace)
        if raise_error:
            ex.args = (text, *ex.args[1:])
            raise


_CHNO = frozenset({"C", "H", "N", "O"})
_CHNOPS = frozenset({"C", "H", "N", "O", "P", "S"})


def filter_bonds_by_distance(
    atom_array: Any,  # noqa: ANN401
    policy: str = "filter",
    chno_threshold: float = 1.7,
    chnops_threshold: float = 2.4,
    other_threshold: float = 3.6,
) -> Any:  # noqa: ANN401
    """Drop (or warn / raise on) bonds longer than the element-pair thresholds; bonds with NaN coordinates are kept."""
    import numpy as np  # noqa: PLC0415

    from foldjet.structure.atomarray import BondList  # noqa: PLC0415
    from foldjet.structure._aw_constants import STANDARD_AND_UNKNOWN_POLYMER_RESIDUES  # noqa: PLC0415

    if policy == "keep" or atom_array.bonds is None:
        return atom_array
    bonds = atom_array.bonds.as_array()
    if len(bonds) == 0:
        return atom_array
    i, j = bonds[:, 0], bonds[:, 1]
    coord = atom_array.coord
    dist = np.linalg.norm(coord[i] - coord[j], axis=1)
    has_nan = np.isnan(coord[i]).any(axis=1) | np.isnan(coord[j]).any(axis=1)
    e1 = np.char.upper(atom_array.element[i].astype(str))
    e2 = np.char.upper(atom_array.element[j].astype(str))
    limit = np.full(len(e1), other_threshold)
    chno = np.isin(e1, list(_CHNO)) & np.isin(e2, list(_CHNO))
    limit[chno] = chno_threshold
    chnops = np.isin(e1, list(_CHNOPS)) & np.isin(e2, list(_CHNOPS))
    limit[chnops & ~chno] = chnops_threshold
    long = (dist > limit) & ~has_nan
    if policy.endswith("_nonstandard_only"):
        names = atom_array.res_name
        both = np.isin(names[i], STANDARD_AND_UNKNOWN_POLYMER_RESIDUES) & np.isin(names[j], STANDARD_AND_UNKNOWN_POLYMER_RESIDUES)
        long &= ~both
    n_long = int(long.sum())
    if n_long == 0:
        return atom_array
    message = (
        f"Found {n_long} bonds exceeding distance thresholds "
        f"(CHNO: {chno_threshold}A, CHNOPS: {chnops_threshold}A, other: {other_threshold}A)"
    )
    action = policy.split("_")[0]
    if action == "raise":
        raise ValueError(message)
    if action == "warn":
        logger.warning(message)
        return atom_array
    if action == "filter":
        logger.warning(f"Filtering {n_long} long bonds. {message}")
        atom_array.bonds = BondList(atom_array.array_length(), bonds[~long])
        return atom_array
    message = f"Invalid policy: {policy}. Must be 'keep', 'filter', 'warn', 'raise', or one of their *_nonstandard_only variants."
    raise ValueError(message)


# ---------------------------------------------------------------------------------------------
# biotite.structure pieces the metrics call (own code; float32 in, float32 out like the library)
# ---------------------------------------------------------------------------------------------


def _coord(x: Any) -> Any:  # noqa: ANN401
    if hasattr(x, "coord"):
        return x.coord
    return np.asarray(x).astype(np.float32, copy=False) if isinstance(x, np.ndarray) else np.array(x, dtype=np.float32)


def vector_dot(v1: Any, v2: Any) -> Any:  # noqa: ANN401
    return (v1 * v2).sum(axis=-1)


def _norm_vector(v: Any) -> None:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    factor = np.linalg.norm(v, axis=-1)
    v /= factor[..., np.newaxis] if isinstance(factor, np.ndarray) else factor


def _displacement(a: Any, b: Any) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    v1, v2 = np.asarray(_coord(a)), np.asarray(_coord(b))
    return v2 - v1 if v1.ndim <= v2.ndim else -(v1 - v2)


def distance(a: Any, b: Any) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    diff = _displacement(a, b)
    return np.sqrt(vector_dot(diff, diff))


def angle(a: Any, b: Any, c: Any) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    v1, v2 = _displacement(a, b), _displacement(c, b)
    _norm_vector(v1)
    _norm_vector(v2)
    return np.arccos(vector_dot(v1, v2))


def dihedral(a: Any, b: Any, c: Any, d: Any) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    v1, v2, v3 = _displacement(a, b), _displacement(b, c), _displacement(c, d)
    for v in (v1, v2, v3):
        _norm_vector(v)
    n1, n2 = np.cross(v1, v2), np.cross(v2, v3)
    return np.arctan2(vector_dot(np.cross(n1, n2), v2), vector_dot(n1, n2))


def rmsd(reference: Any, subject: Any) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    ref, sub = np.asarray(_coord(reference)), np.asarray(_coord(subject))
    if ref.ndim != 2:
        message = "Expected an AtomArray or an ndarray with shape (n,3) as reference"
        raise TypeError(message)
    dif = sub - ref
    return np.sqrt(np.mean(vector_dot(dif, dif), axis=-1))


def amino_acid_names() -> tuple[str, ...]:
    import functools  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    @functools.cache
    def load() -> tuple[str, ...]:
        return tuple(json.loads((Path(__file__).parent / "aw_amino_acid_names.json").read_text()))

    return load()


def filter_amino_acids(array: Any) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    return np.isin(array.res_name, amino_acid_names())


# P-SEA (Labesse et al. 1997) on the C-alpha trace: thresholds are the published ones
_R_HELIX = (89 - 12, 89 + 12)
_A_HELIX = (50 - 20, 50 + 20)
_D3_HELIX, _D4_HELIX = (5.3 - 0.5, 5.3 + 0.5), (6.4 - 0.6, 6.4 + 0.6)
_R_STRAND = (124 - 14, 124 + 14)
_A_STRAND = (-180, -125, 145, 180)
_D2_STRAND, _D3_STRAND, _D4_STRAND = (6.7 - 0.6, 6.7 + 0.6), (9.9 - 0.9, 9.9 + 0.9), (12.4 - 1.1, 12.4 + 1.1)


def _consecutive(mask: Any, number: int) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    counts = np.zeros(len(mask) - (number - 1), dtype=int)
    for i in range(number):
        counts[mask[i : i + len(counts)]] += 1
    seed = counts == number
    out = np.zeros(len(mask), dtype=bool)
    for i in range(number):
        out[i : i + len(seed)] |= seed
    return out


def _extend(base: Any, extension: Any) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    change = np.diff(np.append([False], base))
    left = np.append((change & base)[1:], [False])
    right = change & ~base
    return base | ((left | right) & extension)


def _with_contacts(coord: Any, candidate: Any, min_contacts: int, min_distance: float, max_distance: float) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    from foldjet.structure.geom import CellList  # noqa: PLC0415

    valid = coord[~np.isnan(coord).any(axis=-1)]
    if len(valid) == 0:
        return np.zeros(len(candidate), dtype=bool)
    near = CellList(valid, max_distance).get_atoms(coord[candidate], max_distance)
    contacts = np.zeros(len(coord), dtype=int)
    for i, atom in enumerate(np.where(candidate)[0]):
        idx = near[i]
        idx = idx[idx != -1]
        contacts[atom] = np.count_nonzero(distance(coord[atom], valid[idx]) > min_distance)
    changes = np.append(np.where(np.diff(np.append([False], candidate)))[0], [len(coord)])
    out = np.zeros(len(candidate), dtype=bool)
    for a, b in zip(changes[:-1], changes[1:], strict=True):
        if np.sum(contacts[a:b]) >= min_contacts:
            out[a:b] = True
    return out


def annotate_sse(atom_array: Any) -> Any:  # noqa: ANN401
    """P-SEA secondary structure per residue: ``a`` helix, ``b`` strand, ``c`` coil, ``''`` without a C-alpha."""
    import numpy as np  # noqa: PLC0415

    starts = atom_array.get_residue_starts()
    ca = np.full((len(starts), 3), np.nan, dtype=np.float32)
    ca_idx = np.where(filter_amino_acids(atom_array) & (atom_array.atom_name == "CA"))[0]
    ca[np.searchsorted(starts, ca_idx, "right") - 1] = atom_array.coord[ca_idx]
    if len(ca) <= 5:
        sse = np.full(len(ca), "c", dtype="U1")
        sse[np.isnan(ca).any(axis=-1)] = ""
        return sse
    step = np.diff(atom_array.res_id)
    gaps = np.where((step != 0) & (step != 1))[0] + 1
    gap_res = np.searchsorted(starts, gaps, "right") - 1
    ca = np.insert(ca, gap_res, np.full((len(gap_res), 3), np.nan), axis=0)
    real = np.insert(np.ones(len(starts), dtype=bool), gap_res, False)
    n = len(ca)
    d2, d3, d4, ri, ai = (np.full(n, np.nan) for _ in range(5))
    d2[1 : n - 1] = distance(ca[0 : n - 2], ca[2:n])
    d3[1 : n - 2] = distance(ca[0 : n - 3], ca[3:n])
    d4[1 : n - 3] = distance(ca[0 : n - 4], ca[4:n])
    ri[1 : n - 1] = angle(ca[0 : n - 2], ca[1 : n - 1], ca[2:n])
    ai[1 : n - 2] = dihedral(ca[0 : n - 3], ca[1 : n - 2], ca[2 : n - 1], ca[3:n])
    rh = tuple(np.deg2rad(x) for x in _R_HELIX)
    ah = tuple(np.deg2rad(x) for x in _A_HELIX)
    rs = tuple(np.deg2rad(x) for x in _R_STRAND)
    as_ = tuple(np.deg2rad(x) for x in _A_STRAND)

    def within(x: Any, lo_hi: tuple) -> Any:  # noqa: ANN401
        return (x >= lo_hi[0]) & (x <= lo_hi[1])

    relaxed_helix = within(d3, _D3_HELIX) | within(ri, rh)
    strict_helix = (within(d3, _D3_HELIX) & within(d4, _D4_HELIX)) | (within(ri, rh) & within(ai, ah))
    relaxed_strand = within(d3, _D3_STRAND)
    strict_strand = (within(d2, _D2_STRAND) & within(d3, _D3_STRAND) & within(d4, _D4_STRAND)) | (
        within(ri, rs) & (within(ai, as_[:2]) | within(ai, as_[2:]))
    )
    helix = _extend(_consecutive(strict_helix, 5), relaxed_helix)
    strand = _consecutive(strict_strand, 4)
    short = _with_contacts(ca, _consecutive(strict_strand, 3), 5, 4.2, 5.2)
    strand = _extend(strand | short, relaxed_strand)
    sse = np.full(n, "c", dtype="U1")
    sse[helix] = "a"
    sse[strand] = "b"
    sse[np.isnan(ca).any(axis=-1)] = ""
    return sse[real]


def ensure_atom_array_stack(arrays: Any) -> Any:  # noqa: ANN401
    """A model stack from an array, a list of arrays, or a stack (``atomworks.io.transforms.atom_array``)."""
    from foldjet.structure.atomarray import AtomArray  # noqa: PLC0415
    from foldjet.structure.aw_prep import AtomArrayStack  # noqa: PLC0415

    if isinstance(arrays, list):
        return AtomArrayStack(arrays)
    if isinstance(arrays, AtomArray):
        return AtomArrayStack([arrays])
    if isinstance(arrays, AtomArrayStack):
        return arrays
    message = f"Expected AtomArray, AtomArrayStack, or list[AtomArray], got {type(arrays)}"
    raise TypeError(message)


# ---------------------------------------------------------------------------------------------
# group / segment helpers (``atomworks.io.utils.scatter``)
# ---------------------------------------------------------------------------------------------


def get_segments(*arrays: Any, add_exclusive_stop: bool = False) -> Any:  # noqa: ANN401
    """Start indices of the runs over which none of ``arrays`` changes."""
    import numpy as np  # noqa: PLC0415

    length = arrays[0].shape[0]
    if not all(a.shape[0] == length for a in arrays):
        message = "All arrays must have the same length"
        raise ValueError(message)
    if length == 0:
        return np.array([], dtype=int)
    differ = np.zeros(length - 1, dtype=bool)
    for a in arrays:
        differ |= a[1:] != a[:-1]
    starts = np.where(differ)[0] + 1
    if add_exclusive_stop:
        return np.concatenate(([0], starts, [length]))
    return np.concatenate(([0], starts))


def get_groups(*arrays: Any) -> Any:  # noqa: ANN401
    """Dense group index of each position, from the unique combinations of values."""
    import numpy as np  # noqa: PLC0415

    if not arrays:
        message = "At least one array must be provided."
        raise ValueError(message)
    for i, a in enumerate(arrays):
        if a.ndim != 1 or len(a) != len(arrays[0]):
            message = f"array {i} must be 1D and as long as array 0"
            raise ValueError(message)
    if len(arrays) == 1:
        return np.unique(arrays[0], return_inverse=True)[1]
    return np.unique(np.stack(arrays, axis=-1), axis=0, return_inverse=True)[1]


def apply_group_wise(group: Any, data: Any, func: Callable) -> Any:  # noqa: ANN401
    from foldjet.structure.tokens import apply_segment_wise  # noqa: PLC0415

    order = group.argsort(kind="mergesort")
    return apply_segment_wise(get_segments(group[order], add_exclusive_stop=True), data[order], func)


def spread_group_wise(group: Any, data: Any) -> Any:  # noqa: ANN401
    import numpy as np  # noqa: PLC0415

    unique, inverse = np.unique(group, return_inverse=True)
    if len(unique) != len(data):
        message = "Data length must match number of unique groups."
        raise ValueError(message)
    return data[inverse]


def apply_and_spread_group_wise(group: Any, data: Any, func: Callable) -> Any:  # noqa: ANN401
    return spread_group_wise(group, apply_group_wise(group, data, func))


def safe_scatter(source_values: Any, mapping: Any, target: Any) -> Any:  # noqa: ANN401
    """``target`` with ``source_values`` written at ``mapping`` (negative mappings skipped)."""
    import numpy as np  # noqa: PLC0415

    if len(source_values) != len(mapping):
        message = f"source_values ({len(source_values)}) and mapping ({len(mapping)}) must have the same length."
        raise ValueError(message)
    out = target.astype(np.result_type(target.dtype, np.asarray(source_values).dtype)) if target.dtype.kind in "US" else target.copy()
    ok = mapping >= 0
    out[mapping[ok]] = source_values[ok]
    return out


# ---------------------------------------------------------------------------------------------
# atom-level automorphisms of a structure (``atomworks.ml.transforms.symmetry``)
# ---------------------------------------------------------------------------------------------

_RESONANT = 1.5
_ORDER_OF_TYPE = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}
_AROMATIC_TYPES = frozenset({5, 6, 7, 8})
_RD_ORDER = {0: "UNSPECIFIED", 1: "SINGLE", 2: "DOUBLE", 3: "TRIPLE", 4: "QUADRUPLE", 5: "SINGLE", 6: "DOUBLE", 7: "TRIPLE", 8: "AROMATIC", 9: "DATIVE"}


def _bond_label(bond_type: int) -> float:
    if bond_type in _AROMATIC_TYPES:
        return _RESONANT
    return _ORDER_OF_TYPE.get(bond_type, -1.0 - float(bond_type))


def _conjugated_bonds(unit: Any) -> set[frozenset[int]]:  # noqa: ANN401
    """Bonds RDKit perceives as aromatic or conjugated single/double bonds in the sanitized unit."""
    from rdkit import Chem  # noqa: PLC0415

    mol = Chem.RWMol()
    charges = unit.get_annotation("charge") if "charge" in unit.get_annotation_categories() else None
    for i, element in enumerate(unit.element):
        atom = Chem.Atom(Chem.GetPeriodicTable().GetAtomicNumber(str(element).capitalize()))
        if charges is not None:
            atom.SetFormalCharge(int(charges[i]))
        atom.SetIntProp("rdkit_atom_id", i)
        mol.AddAtom(atom)
    for i, j, t in unit.bonds.as_array().tolist():
        mol.AddBond(int(i), int(j), getattr(Chem.BondType, _RD_ORDER[int(t)]))
    try:
        Chem.SanitizeMol(mol)
    except (Chem.rdchem.AtomValenceException, Chem.rdchem.KekulizeException, Chem.MolSanitizeException) as exc:
        message = f"a unit RDKit cannot sanitize ({type(exc).__name__}); the library's repair attempts are not ported"
        raise NotImplementedError(message) from exc
    out: set[frozenset[int]] = set()
    for b in mol.GetBonds():
        kind = b.GetBondType()
        if kind == Chem.BondType.AROMATIC or (b.GetIsConjugated() and kind in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE)):
            out.add(frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
    return out


def _normalized_orders(unit: Any, n_heavy: Any) -> dict[frozenset[int], float]:  # noqa: ANN401
    from collections import defaultdict  # noqa: PLC0415

    orders: dict[frozenset[int], float] = {}
    raw: dict[frozenset[int], float] = {}
    neighbours: dict[int, list[int]] = defaultdict(list)
    for i, j, t in unit.bonds.as_array().tolist():
        key = frozenset((i, j))
        orders[key] = raw[key] = _bond_label(int(t))
        neighbours[i].append(j)
        neighbours[j].append(i)
    for key in _conjugated_bonds(unit):
        orders[key] = _RESONANT
    for centre, adjacent in neighbours.items():
        by_element: dict[str, list[int]] = defaultdict(list)
        for n in adjacent:
            if n_heavy[n] == 1:
                by_element[unit.element[n]].append(n)
        for element, group in by_element.items():
            keys = [frozenset((centre, n)) for n in group]
            if len(group) < 2 or element == "C" or any(raw[k] == 3.0 for k in keys):  # noqa: PLR2004
                continue
            for k in keys:
                orders[k] = _RESONANT
    return orders


def _automorphisms(labels: list, edges: dict[tuple[int, int], float], limit: int) -> list[list[int]]:
    """All label- and bond-preserving permutations of a small graph (backtracking over neighbours of placed atoms)."""
    n = len(labels)
    adj: list[dict[int, float]] = [{} for _ in range(n)]
    for (i, j), w in edges.items():
        adj[i][j] = w
        adj[j][i] = w
    # visit order: grow connected from atom 0 so each new atom has a placed neighbour when possible
    order: list[int] = []
    seen = [False] * n
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        queue = [s]
        while queue:
            a = queue.pop(0)
            order.append(a)
            for b in sorted(adj[a]):
                if not seen[b]:
                    seen[b] = True
                    queue.append(b)
    degree = [len(a) for a in adj]
    out: list[list[int]] = []
    image = [-1] * n
    used = [False] * n

    def extend(k: int) -> bool:
        if k == n:
            out.append(list(image))
            return len(out) > limit
        a = order[k]
        for c in range(n):
            if used[c] or labels[c] != labels[a] or degree[c] != degree[a]:
                continue
            ok = True
            for b, w in adj[a].items():
                if image[b] >= 0 and adj[c].get(image[b]) != w:
                    ok = False
                    break
            if ok:
                # non-neighbours of a must map to non-neighbours of c among placed atoms
                for b in order[:k]:
                    if b not in adj[a] and image[b] in adj[c]:
                        ok = False
                        break
            if not ok:
                continue
            image[a], used[c] = c, True
            if extend(k + 1):
                return True
            image[a], used[c] = -1, False
        return False

    extend(0)
    return out


def find_automorphisms_with_networkx(atom_array: Any, max_automorphs: int = 1000) -> list:  # noqa: ANN401
    """Per automorphism unit (one residue of a polymer chain, else a whole molecule): global atom indices of the
    identity followed by every other automorphism, rows of ``[n_automorphisms, n_unit_atoms]``.

    The row order is not the library's (a graph matcher's search order); the set is the same.
    """
    import numpy as np  # noqa: PLC0415

    n_atoms = atom_array.array_length()
    if n_atoms == 0:
        return []
    bonds = atom_array.bonds
    heavy = ~np.isin(atom_array.element, ["H", "D"])
    n_heavy = np.zeros(n_atoms, dtype=int)
    if bonds is not None:
        b = bonds.as_array()[:, :2]
        both = heavy[b].all(axis=1)
        n_heavy = np.bincount(b[both].ravel(), minlength=n_atoms)
    starts = atom_array.get_residue_starts()
    residue_index = np.searchsorted(starts, np.arange(n_atoms), side="right")
    is_polymer = np.asarray(atom_array.is_polymer, dtype=bool)
    _, pn = np.unique(atom_array.pn_unit_iid, return_inverse=True)
    non_polymer = np.bincount(pn, weights=~is_polymer, minlength=pn.max() + 1)
    unit_of_atom = np.where((non_polymer == 0)[pn], residue_index, n_atoms + 1 + pn)
    by_unit = np.argsort(unit_of_atom, kind="stable")
    units = np.split(by_unit, np.flatnonzero(np.diff(unit_of_atom[by_unit])) + 1)
    charges = atom_array.get_annotation("charge") if "charge" in atom_array.get_annotation_categories() else None
    cache: dict = {}
    result = []
    for idx in units:
        ranks_src = residue_index[idx]
        ranks = np.zeros(len(idx), dtype=ranks_src.dtype) if ranks_src[0] == ranks_src[-1] else np.unique(ranks_src, return_inverse=True)[1]
        rank = np.where(is_polymer[idx], ranks, -1)
        sub = atom_array[idx]
        key = (
            tuple(sub.res_name.tolist()),
            tuple(sub.atom_name.tolist()),
            tuple(sorted((min(i, j), max(i, j), t) for i, j, t in sub.bonds.as_array().tolist())),
            tuple(n_heavy[idx].tolist()),
            tuple(rank.tolist()),
            tuple(int(c) for c in charges[idx]) if charges is not None else (),
        )
        perms = cache.get(key)
        if perms is None:
            orders = _normalized_orders(sub, n_heavy[idx])
            labels = list(zip(sub.element.tolist(), n_heavy[idx].tolist(), rank.tolist(), strict=True))
            edges = {(min(tuple(k)), max(tuple(k))): w for k, w in orders.items()}
            found = _automorphisms(labels, edges, max_automorphs)
            if len(found) > max_automorphs:
                message = f"more than {max_automorphs} automorphisms in one unit: the library's truncation order is not reproduced"
                raise NotImplementedError(message)
            identity = list(range(len(idx)))
            perms = np.array([identity] + sorted(p for p in found if p != identity))
            cache[key] = perms
        result.append(idx[perms])
    return result
