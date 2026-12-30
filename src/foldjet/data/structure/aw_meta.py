"""Metadata of an mmCIF block: ids, method, dates, resolution, crystallisation pH and ligand-of-interest records.

Written from the behaviour of the reference parser (what it returns for these categories), not from its code.
"""

from __future__ import annotations

import contextlib
import re
from datetime import datetime
from typing import Any

import numpy as np

_PH_SINGLE = re.compile(r"p[hH]\s*([0-9]+(?:\.[0-9]+)?)")
_PH_RANGE = re.compile(r"\s*(?:to|/|-)\s*")


def _col(block: Any, category: str, item: str) -> np.ndarray | None:
    if block is None or category not in block or not block.has(category, item):
        return None
    return block.strings(category, item)


def _item(block: Any, category: str, item: str) -> str | None:
    col = _col(block, category, item)
    return None if col is None or not len(col) else str(col[0])


def block_metadata(block: Any, fallback_id: str) -> dict:
    """``id`` (lower case), ``method``, deposition / release dates, ``resolution``."""
    if block is not None and "extra_metadata" in block:
        message = "native parse: the CIF extra_metadata category is not implemented"
        raise NotImplementedError(message)
    entry_id = _item(block, "entry", "id")
    meta: dict[str, Any] = {
        "id": (entry_id if entry_id is not None else fallback_id).lower()
    }
    method = _col(block, "exptl", "method")
    meta["method"] = (
        ",".join(method.tolist()).replace(" ", "_") if method is not None else None
    )
    meta["deposition_date"] = _item(
        block, "pdbx_database_status", "recvd_initial_deposition_date"
    )
    dates = _col(block, "pdbx_audit_revision_history", "revision_date")
    meta["release_date"] = (
        min(datetime.strptime(d, "%Y-%m-%d") for d in dates.tolist()).strftime(  # noqa: DTZ007
            "%Y-%m-%d"
        )
        if dates is not None
        else None
    )
    meta["resolution"] = None
    for cat, item in (
        ("refine", "ls_d_res_high"),
        ("em_3d_reconstruction", "resolution"),
    ):
        if meta["resolution"] is None and (v := _item(block, cat, item)) is not None:
            with contextlib.suppress(ValueError):
                meta["resolution"] = float(v)
    meta["extra_metadata"] = None
    return meta


def ligand_of_interest(block: Any) -> dict:
    """The ``has_ligand_of_interest`` flag and the components flagged as subjects of the investigation."""
    flag = _col(block, "pdbx_entry_details", "has_ligand_of_interest")
    has = bool(flag is not None and len(flag) and flag[0] == "Y")
    comp = _col(block, "pdbx_entity_instance_feature", "comp_id")
    kind = _col(block, "pdbx_entity_instance_feature", "feature_type")
    if comp is None:
        comp = np.array([], "<U3")
    names = comp[kind == "SUBJECT OF INVESTIGATION"] if kind is not None else comp[:0]
    return {
        "ligand_of_interest": list(names),
        "has_ligand_of_interest": np.bool_(has | (len(comp) > 0)),
    }


def _parse_ph_range(text: str) -> list[float] | None:
    s = str(text).strip().lower()
    m = _PH_SINGLE.search(s)
    if m:
        vals = [float(m.group(1))] * 2
        return vals if all(0 <= v <= 14 for v in vals) else None
    try:
        vals = [float(p) for p in _PH_RANGE.split(s) if p]
    except ValueError:
        return None
    return vals if all(0 <= v <= 14 for v in vals) else None


def crystallization_details(block: Any) -> dict:
    """The pH range of the crystal growth conditions (``{"pH": [lo, hi]}`` or ``{"pH": None}``)."""
    if block is None or "exptl_crystal_grow" not in block:
        return {"pH": None}
    ph = _col(block, "exptl_crystal_grow", "pH")
    ph_range = _item(block, "exptl_crystal_grow", "pdbx_pH_range") or ""
    details = _item(block, "exptl_crystal_grow", "pdbx_details") or ""
    try:
        if ph is not None and len(ph) > 1:
            vals = [float(min(ph.tolist())), float(max(ph.tolist()))]
        elif (ph is not None and ph.tolist() in (["?"], ["."])) or ph is None:
            if ph is None:
                raise IndexError
            vals = (
                _parse_ph_range(details)
                if ph_range in ("?", ".") or "+" in ph_range
                else _parse_ph_range(ph_range)
            )
        else:
            vals = [float(ph[0])] * 2
        return {"pH": [min(vals), max(vals)]} if vals else {"pH": None}
    except Exception:  # noqa: BLE001
        return {"pH": None}
