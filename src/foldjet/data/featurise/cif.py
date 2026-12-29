"""A small CIF reader and writer for flat ``{"_category.item": [values]}`` mappings.

The reader follows the CIF 1.1 token rules (quoted tokens, ``;`` text fields,
``loop_`` tables); a mapping holds the block name under ``"data_"``. The writer
puts ``_entry`` first and ``_atom_site`` last, sorts every other category and its
items alphabetically, aligns loop columns, and writes a category with a single row
as key-value pairs (``_atom_site`` is always a loop).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_WHITESPACE = " \t"
_QUOTES = "'\""


def _split_line(line: str) -> list[str]:
    """Return one line's tokens (no comments); quotes open a token only at its start."""
    tokens: list[str] = []
    i, n = 0, len(line)
    while i < n:
        while i < n and line[i] in _WHITESPACE:
            i += 1
        if i == n or line[i] == "#":
            break
        if line[i] in _QUOTES:
            quote = line[i]
            i += 1
            start = i
            while True:
                while i < n and line[i] != quote:
                    i += 1
                if i == n:
                    message = f"Line ended with quote open: {line}"
                    raise ValueError(message)
                if i + 1 == n or line[i + 1] in _WHITESPACE:
                    break
                i += 1
            tokens.append(line[start:i])
            i += 1
        else:
            start = i
            i += 1
            while i < n and line[i] not in _WHITESPACE:
                i += 1
            tokens.append(line[start:i])
    return tokens


def tokenize(text: str) -> list[str]:
    """All tokens of a CIF text; a ``;`` text field is one token (lines joined)."""
    lines = text.split("\n")
    tokens: list[str] = []
    k = 0
    while k < len(lines):
        line = lines[k]
        k += 1
        if not line or line[0] == "#":
            continue
        if line[0] == ";":
            parts = [line[1:].rstrip()]
            while k < len(lines):
                more = lines[k].rstrip()
                k += 1
                if more and more[0] == ";":
                    break
                parts.append(more)
            tokens.append("\n".join(parts))
        else:
            tokens.extend(_split_line(line))
    return tokens


def parse_python(text: str) -> dict[str, list[str]]:
    """One data block as ``{"data_": [name], "_cat.item": [values], ...}``."""
    tokens = tokenize(text)
    if not tokens:
        message = "The CIF file must not be empty."
        raise ValueError(message)
    if not tokens[0].startswith("data_"):
        message = "The CIF file does not start with the data_ field."
        raise ValueError(message)
    cif: dict[str, list[str]] = {"data_": [tokens[0][len("data_") :]]}
    in_loop = False
    columns: list[list[str]] = []
    loop_index = 0
    key = ""
    for token in tokens[1:]:
        if token.lower() == "loop_":
            in_loop, columns, loop_index = True, [], 0
            continue
        if in_loop:
            column = loop_index % len(columns) if columns else 0
            if column == 0 and token.startswith("_"):
                if loop_index > 0:
                    in_loop = False  # the loop ended; this token is a key
                else:
                    cif[token] = []
                    columns.append(cif[token])
                    continue
            else:
                if column >= len(columns):
                    message = f"Too many columns at: {token!r}"
                    raise ValueError(message)
                columns[column].append(token)
                loop_index += 1
                continue
        if not key:
            key = token
        else:
            cif.setdefault(key, []).append(token)
            key = ""
    return cif


def parse_blocks(text: str) -> dict[str, Mapping[str, list[str]]]:
    """Every data block of a text, by block name (split on each ``data_``)."""
    if text and not text.startswith("data_"):
        message = "Invalid format. A multi-block CIF must start with 'data_'"
        raise ValueError(message)
    blocks: dict[str, dict[str, list[str]]] = {}
    for chunk in text.split("data_"):
        if chunk:
            block = parse("data_" + chunk)
            blocks[block["data_"][0]] = block
    return blocks


def parse(text: str) -> Mapping[str, list[str]]:
    """One data block as ``{"data_": [name], "_cat.item": [values], ...}``: the native parser's
    (:func:`foldjet.structure.cifdict.parse`, a lazy mapping equal to the dict :func:`parse_python` returns)."""
    from foldjet.structure import cifdict  # noqa: PLC0415

    return cifdict.parse(text)


def write(cif: Mapping[str, Sequence[str]]) -> str:
    """The CIF text of one block, written by :func:`foldjet.structure.cifdict.write` (natively formatted)."""
    from foldjet.structure import cifdict  # noqa: PLC0415

    return cifdict.write(cif)


def _quote(value: str) -> str:  # noqa: PLR0911 - one return per CIF quoting rule
    """Return the quote a value needs on one line ('' for none)."""
    if not value:
        return '"'
    if all(c.isascii() and (c.isalnum() or c in ".?-") for c in value):
        return ""
    lowered = value.lower()
    if lowered.startswith(("data_", "loop_", "save_", "stop_", "global_")):
        return '"'
    if value[0] in "_#$[];":
        return '"'
    for c in value:
        if c == '"':
            return "'"
        if c in "' \t":
            return '"'
    return ""


def _size(text: str) -> int:
    return len(text.encode())


def _category_order(category: str) -> tuple[int, str]:
    rank = 0 if category == "_entry" else 2 if category == "_atom_site" else 1
    return rank, category


_ATOM_SITE_ORDER = (
    "group_PDB",
    "id",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "B_iso_or_equiv",
    "pdbx_formal_charge",
    "auth_seq_id",
    "auth_comp_id",
    "auth_asym_id",
    "auth_atom_id",
    "pdbx_PDB_model_num",
)


def _atom_site_key(key: str) -> tuple[int, str]:
    item = key.split(".", 1)[1]
    rank = (
        _ATOM_SITE_ORDER.index(item)
        if item in _ATOM_SITE_ORDER
        else len(_ATOM_SITE_ORDER)
    )
    return rank, key


def write_python(cif: Mapping[str, Sequence[str]]) -> str:  # noqa: C901, PLR0912 - CIF layout rules
    """Return the CIF text of one block; ``cif["data_"]`` names it."""
    name = cif.get("data_")
    if not name:
        message = "The CIF must name its data block under 'data_'."
        raise ValueError(message)
    if any(c.isspace() for c in name[0]):
        message = (
            f"The CIF data block name must not contain whitespace, got {name[0]!r}."
        )
        raise ValueError(message)
    out = [f"data_{name[0]}\n#\n"]
    groups: dict[str, list[str]] = {}
    for key in cif:
        if key != "data_":
            groups.setdefault(key.split(".", 1)[0], []).append(key)
    for category in sorted(groups, key=_category_order):
        keys = groups[category]
        keys.sort(key=_atom_site_key if category == "_atom_site" else None)
        columns = [[str(v) for v in cif[k]] for k in keys]
        rows = len(columns[0])
        for k, column in zip(keys, columns, strict=True):
            if len(column) != rows:
                message = (
                    f"Values for key {k} have a different length ({len(column)})"
                    f" than the others ({rows})."
                )
                raise ValueError(message)
        if rows == 1 and category != "_atom_site":
            width = max(map(len, keys)) + 1
            for k, column in zip(keys, columns, strict=True):
                value = column[0]
                if "\n" in value:
                    out.append(f"{k.ljust(width)}\n;{value}\n;\n")
                else:
                    q = _quote(value)
                    out.append(f"{k.ljust(width)}{q}{value}{q}\n")
        else:
            out.append("loop_\n")
            out.extend(f"{k}\n" for k in keys)
            quotes = [
                [("" if "\n" in v else _quote(v)) for v in column] for column in columns
            ]
            # widths count UTF-8 bytes, as the column alignment of the format does
            widths = [
                max(
                    (
                        _size(v) + 2 * len(q)
                        for v, q in zip(column, qs, strict=True)
                        if "\n" not in v
                    ),
                    default=0,
                )
                + 1
                for column, qs in zip(columns, quotes, strict=True)
            ]
            last = len(columns) - 1
            for i in range(rows):
                for c, column in enumerate(columns):
                    value = column[i]
                    if "\n" in value:
                        if c == 0:
                            out.append(f";{value}\n;\n")
                        elif c == last:
                            out.append(f"\n;{value}\n;")
                        else:
                            out.append(f"\n;{value}\n;\n")
                    else:
                        q = quotes[c][i]
                        cell = f"{q}{value}{q}"
                        out.append(cell + " " * (widths[c] - _size(cell)))
                out.append("\n")
        out.append("#\n")
    return "".join(out)
