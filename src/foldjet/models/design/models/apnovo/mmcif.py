"""A small mmCIF reader for the design featuriser: the ``atom_site`` table of one input file and the blocks of a chemical-components file.

Own code (no gemmi, biotite, alphafold3): a tokenizer for the CIF subset these files use (``loop_`` tables and ``key value`` pairs, quoted strings, ``;`` text fields).
"""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"""'(?:[^']|'(?=\S))*'(?=\s|$)|"(?:[^"]|"(?=\S))*"(?=\s|$)|\S+""")


def _open(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open("rt")


def _tokens(line: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(line):
        out.append(t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"" else t)
    return out


def parse_block(lines: list[str]) -> dict[str, list[str]]:
    """One data block (the lines after ``data_X``): ``{"_cat.item": [values]}`` -- a ``key value`` pair is a one-element list."""
    data: dict[str, list[str]] = {}
    i, n = 0, len(lines)
    while i < n:
        line = lines[i].rstrip("\n")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
        elif stripped == "loop_":
            i += 1
            names = []
            while i < n and lines[i].strip().startswith("_"):
                names.append(lines[i].strip().split()[0])
                i += 1
            cols: list[list[str]] = [[] for _ in names]
            pending: list[str] = []
            while i < n:
                raw = lines[i].rstrip("\n")
                s = raw.strip()
                if s.startswith(("loop_", "_", "data_")) or s == "#":
                    break
                if raw.startswith(";"):  # a text field is one value
                    text = [raw[1:]]
                    i += 1
                    while i < n and not lines[i].startswith(";"):
                        text.append(lines[i].rstrip("\n"))
                        i += 1
                    pending.append("\n".join(text))
                    i += 1
                else:
                    pending.extend(_tokens(raw))
                    i += 1
                while len(pending) >= len(names):
                    row, pending = pending[: len(names)], pending[len(names) :]
                    for c, v in zip(cols, row, strict=True):
                        c.append(v)
            for name, c in zip(names, cols, strict=True):
                data[name] = c
        elif stripped.startswith("_"):
            parts = _tokens(line)
            key = parts[0]
            if len(parts) > 1:
                data[key] = [parts[1]]
                i += 1
            else:
                i += 1
                raw = lines[i].rstrip("\n") if i < n else ""
                if raw.startswith(";"):
                    text = [raw[1:]]
                    i += 1
                    while i < n and not lines[i].startswith(";"):
                        text.append(lines[i].rstrip("\n"))
                        i += 1
                    i += 1
                    data[key] = ["\n".join(text)]
                else:
                    data[key] = _tokens(raw)[:1]
                    i += 1
        else:
            i += 1
    return data


def read_blocks(
    path: str | Path, names: set[str] | None = None
) -> dict[str, dict[str, list[str]]]:
    """``{block name: table}`` of an mmCIF file; with ``names`` only those blocks (and the scan stops when all are found)."""
    path = Path(path)
    out: dict[str, dict[str, list[str]]] = {}
    current: str | None = None
    buf: list[str] = []
    with _open(path) as handle:
        for line in handle:
            if line.startswith("data_"):
                if current is not None and (names is None or current in names):
                    out[current] = parse_block(buf)
                    if names is not None and len(out) == len(names):
                        return out
                current = line[5:].strip()
                buf = []
            elif current is not None and (names is None or current in names):
                buf.append(line)
    if current is not None and (names is None or current in names):
        out[current] = parse_block(buf)
    return out


@dataclass
class AtomSite:
    """The first model of the ``atom_site`` table (heavy atoms; first alternate location of each atom)."""

    group: np.ndarray  # ATOM / HETATM
    element: np.ndarray
    atom: np.ndarray  # label_atom_id
    comp: np.ndarray  # label_comp_id
    chain: np.ndarray  # label_asym_id (the internal chain id)
    seq: np.ndarray  # label_seq_id as int, 0 for ``.`` (non-polymer)
    auth_chain: np.ndarray
    auth_seq: np.ndarray  # int
    xyz: np.ndarray  # [N, 3] float32
    occupancy: np.ndarray
    bfactor: np.ndarray

    def __len__(self) -> int:
        return len(self.atom)


def read_atom_site(path: str | Path) -> AtomSite:
    path = Path(path)
    (block,) = (
        read_blocks(path).values() if path.stat().st_size < 50_000_000 else (None,)
    )
    if block is None:
        message = f"{path}: too large for the design featuriser's reader"
        raise ValueError(message)
    g = lambda k, default=None: block.get("_atom_site." + k, default)
    atom = g("label_atom_id") or g("auth_atom_id")
    if atom is None:
        message = f"{path}: no atom_site table"
        raise ValueError(message)
    n = len(atom)
    model = g("pdbx_PDB_model_num", ["1"] * n)
    alt = g("label_alt_id", ["."] * n)
    elem = g("type_symbol", [a[0] for a in atom])
    keep = np.array([m == model[0] for m in model])  # first model
    keep &= np.array([e.upper() not in ("H", "D") for e in elem])
    first_alt = next((a for a in alt if a not in (".", "?")), None)
    keep &= np.array([a in (".", "?", first_alt) for a in alt])
    comp = g("label_comp_id") or g("auth_comp_id")
    keep &= np.array([c != "HOH" for c in comp])
    idx = np.flatnonzero(keep)

    def col(name: str, fallback: str | None = None) -> np.ndarray:
        v = g(name) or (g(fallback) if fallback else None)
        if v is None:
            message = f"atom_site.{name} missing"
            raise ValueError(message)
        return np.asarray(v, dtype=object)[idx]

    def to_int(v: np.ndarray) -> np.ndarray:
        return np.array([int(x) if x not in (".", "?") else 0 for x in v], np.int64)

    chain = col("label_asym_id", "auth_asym_id")
    seq_label = g("label_seq_id")
    seq = (
        to_int(np.asarray(seq_label, dtype=object)[idx])
        if seq_label
        else np.zeros(len(idx), np.int64)
    )
    auth_chain = (
        col("auth_asym_id", "label_asym_id")
        if g("auth_asym_id") or g("label_asym_id")
        else chain
    )
    auth_seq = to_int(col("auth_seq_id", "label_seq_id")) if g("auth_seq_id") else seq
    xyz = np.stack(
        [
            np.asarray(g(c), dtype=np.float32)[idx]
            for c in ("Cartn_x", "Cartn_y", "Cartn_z")
        ],
        axis=1,
    )
    occ = np.asarray(g("occupancy", ["1"] * n), dtype=np.float32)[idx]
    bfac = np.asarray(g("B_iso_or_equiv", ["0"] * n), dtype=np.float32)[idx]
    group = np.asarray(g("group_PDB", ["ATOM"] * n), dtype=object)[idx]
    return AtomSite(
        group,
        np.asarray(elem, dtype=object)[idx],
        col("label_atom_id", "auth_atom_id"),
        np.asarray(comp, dtype=object)[idx],
        chain,
        seq,
        auth_chain,
        auth_seq,
        xyz,
        occ,
        bfac,
    )
