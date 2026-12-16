# Heavy chemistry libraries load only when the selected database needs a view.
# ruff: noqa: PLC0415
"""One explicitly selected CCD database for every FoldJet predictor.

Like MiniWorld's CCDLookup, the database owns its entry caches. Model adapters
choose reference-coordinate policy; they never choose an independent database.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from biotite.structure.io.pdbx import CIFBlock

    from foldjet.data.featurise.ccd import ChemComps

from pydantic import BaseModel, ConfigDict

_CURRENT: ContextVar[CCDDatabase | None] = ContextVar("foldjet_ccd", default=None)


class CCDConfig(BaseModel):
    """Files generated from one CCD release, independent of model checkpoints."""

    model_config = ConfigDict(frozen=True)
    ccd_db: Path
    source_sha256: str


class CCDDatabase:
    """Shared chemistry source and instance-owned lazy caches."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        from foldjet.data.ccd.lmdb_store import READABLE_SCHEMAS, CCDLookup

        manifest = self.root / "manifest.json"
        data = json.loads(manifest.read_text())
        if data.get("schema") not in READABLE_SCHEMAS:
            msg = (
                f"{self.root} has CCD schema {data.get('schema')!r}; this FoldJet "
                f"reads {', '.join(sorted(READABLE_SCHEMAS))}. Move it away and run "
                "`foldjet ccd download`"
            )
            raise ValueError(msg)
        self.manifest = data
        self.config = CCDConfig(
            ccd_db=self.root, source_sha256=data["sources"]["components_sha256"]
        )
        for item in data["files"].values():
            path = (self.root / item["path"]).resolve()
            if not path.is_relative_to(self.root):
                msg = "CCD manifest paths must stay inside its database"
                raise ValueError(msg)
            if not path.is_file():
                raise FileNotFoundError(path)
        self.lookup = CCDLookup(self.root)
        self._caches: dict[str, dict] = {}

    def cache(self, name: str) -> dict:
        """Return a cache owned by this database, never another active source."""
        return self._caches.setdefault(name, {})

    @functools.cached_property
    def cif(self) -> Mapping:
        """Lazy CIF-shaped compatibility view of individual BioMol records."""
        return _CIFView(self)

    @functools.cached_property
    def component_records(self) -> Mapping:
        """Flat mmCIF mapping of components (``"_chem_comp_atom.atom_id": [..]``)."""
        return _FlatView(self)

    def chem_comps(self, user_ccd: str | None = None) -> ChemComps:
        """Return the featuriser's components: records, glycan sets, user overrides."""
        from foldjet.data.featurise.ccd import ChemComps

        return ChemComps.from_database(self, user_ccd)

    @property
    def chemical_component_sets(self) -> dict[str, frozenset[str]]:
        """Compute chemical component sets."""
        return {
            key: frozenset(value)
            for key, value in self.manifest["chemical_component_sets"].items()
        }

    def verify(self) -> None:
        """Verify all stored assets against the preparation manifest."""
        for item in self.manifest["files"].values():
            with (self.root / item["path"]).open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != item["sha256"]:
                message = f"CCD asset checksum mismatch: {item['path']}"
                raise ValueError(message)

    @contextmanager
    def activate(self) -> Iterator[CCDDatabase]:
        """Scope model feature preparation to this database; nesting is safe."""
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)

    def describe(self) -> dict:
        """Source identities recorded with every prediction."""
        return {
            "root": str(self.root),
            "schema": self.manifest["schema"],
            "lmdb_sha256": self.manifest["files"]["data"]["sha256"],
            "components_sha256": self.config.source_sha256,
        }


class _RecordView(Mapping):
    """Represent record view."""

    def __init__(self, database: CCDDatabase) -> None:
        self.database = database

    def __iter__(self) -> Iterator[str]:
        return iter(self.database.lookup)

    def __len__(self) -> int:
        return len(self.database.lookup)


class _FlatView(_RecordView):
    """Each component as a flat mmCIF mapping (``"_chem_comp_atom.atom_id": [..]``)."""

    def __getitem__(self, key: str) -> dict[str, list[str]]:
        metadata = self.database.lookup.ccdmol(key).metadata
        return {
            "data_": [key],
            **metadata["ccd_cif"],
            **metadata.get("af3_text_overrides", {}),
        }


class _CIFView(_RecordView):
    """Represent c i f view."""

    def __getitem__(self, key: str) -> CIFBlock:
        from biotite.structure.io.pdbx import CIFBlock, CIFCategory

        cache = self.database.cache("cif_block")
        if key not in cache:
            raw = self.database.lookup.ccdmol(key).metadata["ccd_cif"]
            categories = {}
            for column, values in raw.items():
                category, name = column[1:].split(".", 1)
                categories.setdefault(category, {})[name] = values
            block = CIFBlock()
            for category, columns in categories.items():
                block[category] = CIFCategory(columns)
            cache[key] = block
        return cache[key]


def current_database() -> CCDDatabase:
    """Return the caller-selected database or fail before a hidden fallback."""
    database = _CURRENT.get()
    if database is None:
        message = "CCD access requires an explicit CCDDatabase.activate() context"
        raise RuntimeError(message)
    return database


def database_cache(function: Callable | None = None, **_options: Any) -> Callable:
    """Cache a lookup inside the selected database, including missing entries."""

    def decorate(fn: Callable) -> Callable:
        """Compute decorate."""

        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            """Compute wrapped."""
            cache = current_database().cache(fn.__module__ + "." + fn.__qualname__)
            key = (args, tuple(sorted(kwargs.items())))
            if key not in cache:
                cache[key] = fn(*args, **kwargs)
            return cache[key]

        return wrapped

    return decorate(function) if function is not None else decorate


def default_path() -> Path:
    """Shared CLI default, independent of the selected model."""
    from foldjet import paths

    return paths.ccd_db()
