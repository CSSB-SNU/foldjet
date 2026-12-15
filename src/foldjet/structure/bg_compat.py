"""Run unmodified upstream BoltzGen on the native structure core: ``gemmi`` and ``biotite`` as modules.

``install()`` puts a ``gemmi`` module (and the ``biotite`` subset BoltzGen imports) into ``sys.modules`` before
upstream is imported.  Every name BoltzGen uses is implemented in ``bg_cif`` / ``bg_gemmi`` / ``bg_biotite``;
any other attribute raises :class:`~foldjet.structure.bg_gemmi.NotImplementedInCompat` when it is *used*,
not when it is imported.  No real gemmi or biotite is imported by this package.
"""

from __future__ import annotations

import sys
import types

from foldjet.structure import bg_biotite, bg_cif, bg_gemmi

__all__ = ["block_real_packages", "install", "uninstall"]

_NAMES = (
    "Asu",
    "Atom",
    "AtomAddress",
    "Chain",
    "Connection",
    "ConnectionType",
    "Element",
    "Entity",
    "EntityType",
    "HowToNameCopiedChain",
    "Model",
    "PolymerType",
    "Position",
    "Residue",
    "ResidueInfo",
    "ResidueKind",
    "ResidueSpan",
    "SeqId",
    "Structure",
    "find_tabulated_residue",
    "one_letter_code",
    "pdbx_one_letter_code",
    "sequence_kind",
)

_installed: list[str] = []


class _Missing:
    """A name that exists so that ``from pkg import name`` works, and fails with a clear error when called."""

    def __init__(self, qualname: str) -> None:
        self._qualname = qualname

    def _fail(self):
        raise bg_gemmi.NotImplementedInCompat(
            f"{self._qualname} is not implemented in foldjet.structure.bg_compat "
            "(upstream BoltzGen has not been seen calling it); add it with an equality test against the real package"
        )

    def __call__(self, *args, **kwargs):
        self._fail()

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        self._fail()

    def __repr__(self) -> str:
        return f"<not implemented: {self._qualname}>"


class _Strict(types.ModuleType):
    """A module whose unknown attributes are :class:`_Missing` stubs."""

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Missing(f"{self.__name__}.{name}")


def _gemmi_module() -> types.ModuleType:
    from foldjet.structure import bg_gemmi_read  # noqa: PLC0415

    m = _Strict("gemmi")
    m._FJ_COMPAT = True
    m.__version__ = "0.7.5"
    for n in _NAMES:
        setattr(m, n, getattr(bg_gemmi, n))
    cif = _Strict("gemmi.cif")
    for n in ("Document", "Block", "Loop", "Table", "quote", "read", "read_string"):
        setattr(cif, n, getattr(bg_cif, n))
    cif.as_string = bg_cif.unquote
    m.cif = cif
    for n in ("read_structure", "make_structure_from_block", "align_sequence_to_polymer", "AlignmentScoring"):
        setattr(m, n, getattr(bg_gemmi_read, n))
    return m


def install() -> None:
    """Register the ``gemmi`` module (idempotent)."""
    if getattr(sys.modules.get("gemmi"), "_FJ_COMPAT", False):
        return
    m = _gemmi_module()
    sys.modules["gemmi"] = m
    sys.modules["gemmi.cif"] = m.cif
    _installed.extend(["gemmi", "gemmi.cif"])
    _install_biotite()


def uninstall() -> None:
    for n in _installed:
        sys.modules.pop(n, None)
    _installed.clear()


def block_real_packages(names: tuple[str, ...] = ("biotite", "gemmi_ext")) -> None:
    """Make an import of the real packages fail (``sys.modules[name] = None``): the guard of the end-to-end test.

    Names already registered by :func:`install` are kept.
    """
    for n in names:
        if n not in sys.modules:
            sys.modules[n] = None  # type: ignore[assignment]


def _install_biotite() -> None:
    mods: dict[str, _Strict] = {}
    for name in bg_biotite.PACKAGES:
        mods[name] = _Strict(name)
        mods[name]._FJ_COMPAT = True
    for name, mod in mods.items():
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(mods[parent], child, mod)
    for name, mod in mods.items():
        sys.modules[name] = mod
        _installed.append(name)
    bg_biotite.populate(mods)


_SITE_DIR = str(__import__("pathlib").Path(__file__).parent / "_bg_site")


def geom_available() -> bool:
    """Whether the native sasa / hbond kernels (branch io-geom) can be used."""
    import importlib.util  # noqa: PLC0415
    import os  # noqa: PLC0415

    try:
        if importlib.util.find_spec("foldjet.structure.geom") is not None:
            return True
    except ImportError:
        pass
    return bool(os.environ.get("FJ_GEOM_SRC"))


def native_io_wanted() -> bool:
    """``FOLDJET_NATIVE_IO=0`` leaves upstream's gemmi / biotite; ``1`` forces the native core; unset: native when
    the geometry kernels it needs are available."""
    import os  # noqa: PLC0415

    flag = os.environ.get("FOLDJET_NATIVE_IO")
    if flag == "0":
        return False
    return True if flag == "1" else geom_available()


def enable(*, block_real: bool = False) -> None:
    """Register the modules here and in every child process this one starts (they inherit the environment)."""
    import os  # noqa: PLC0415

    install()
    os.environ["FOLDJET_BG_COMPAT"] = "1"
    from foldjet.structure import bg_fast  # noqa: PLC0415

    bg_fast.install_hooks()
    if block_real:
        os.environ["FOLDJET_BG_BLOCK"] = "1"
        block_real_packages()
    parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if _SITE_DIR not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([_SITE_DIR, *parts])


def native_io():
    """Context manager for the BoltzGen driver: native ``gemmi`` / ``biotite`` for the run, if wanted."""
    import contextlib  # noqa: PLC0415

    @contextlib.contextmanager
    def cm():
        if native_io_wanted():
            enable()
        yield

    return cm()
