"""Chemical-component lookups behind the atomworks ``ccd`` names (types, polymerisation atoms).

Standard residues are answered from a table; any other code is looked up in the CCD file
(``FOLDJET_CCD_CIF``, else the first of :data:`_CANDIDATES` that exists) through
:class:`foldjet.structure.ccd.CcdIndex`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from foldjet import env as _env
from foldjet.structure import _aw_constants as K

_CANDIDATES = (
    "/home/psk6950/pxdesign-weights/release_data/components.v20240608.cif",
    "~/.cache/foldjet/components.cif",
)


CUSTOM_ONLY: set = set()  # the registered codes that have no dictionary entry (their templates carry only the authored columns)
CUSTOM: dict = {}  #components defined by the structure being parsed (code -> parsed block), see ``aw_comp``


class _Overlay:
    """The dictionary index with the file's own components added for the length of one parse."""

    def __init__(self, base) -> None:  # noqa: ANN001
        self._base = base

    def __contains__(self, code: object) -> bool:
        return code in CUSTOM or code in self._base

    def block(self, code: str):  # noqa: ANN201
        return CUSTOM[code] if code in CUSTOM else self._base.block(code)

    def chem_comp(self, code: str, item: str) -> str:
        block = self.block(code)
        if not block.has("chem_comp", item):
            raise KeyError(item)
        return block.text("chem_comp", item)

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._base, name)


def ccd_index():  # noqa: ANN201
    """The CCD block index, with the parsed file's own components while one is registered."""
    base = _base_index()
    return _Overlay(base) if CUSTOM else base


@lru_cache(maxsize=1)
def _base_index():  # noqa: ANN201
    """The CCD block index (first call scans or loads the sidecar)."""
    from foldjet.structure.ccd import CcdIndex  # noqa: PLC0415

    for cand in (_env.get_raw("FOLDJET_CCD_CIF"), *_CANDIDATES):
        if cand and Path(cand).expanduser().is_file():
            return CcdIndex(Path(cand).expanduser())
    message = "no CCD file found: set FOLDJET_CCD_CIF to components.cif"
    raise FileNotFoundError(message)


def _standard_types() -> dict[str, str]:
    out = {r: "L-PEPTIDE LINKING" for r in K.STANDARD_AA}
    out["GLY"] = "PEPTIDE LINKING"
    out.update(dict.fromkeys(K.STANDARD_DNA, "DNA LINKING"))
    out.update(dict.fromkeys(K.STANDARD_RNA, "RNA LINKING"))
    return out


_STD = _standard_types()


@lru_cache(maxsize=4096)
def get_chem_comp_type(code: str) -> str:
    """``_chem_comp.type`` of ``code`` in upper case."""
    if code in _STD:
        return _STD[code]
    return ccd_index().chem_comp(code, "type").upper()


def default_components_path() -> str | None:
    """The CCD file the adapter uses (``FOLDJET_CCD_COMPONENTS`` / ``FOLDJET_CCD_CIF`` / a known location)."""
    for cand in (_env.get_raw("FOLDJET_CCD_COMPONENTS"), _env.get_raw("FOLDJET_CCD_CIF"), *_CANDIDATES):
        if cand and Path(cand).expanduser().is_file():
            return str(Path(cand).expanduser())
    return None
