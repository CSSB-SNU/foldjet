"""``PrepareConfig`` / ``ParseConfig`` (the option records upstream passes to ``parse``) and ``parse``."""

from __future__ import annotations

import dataclasses
import os
import tempfile
from typing import Any

from foldjet.data.structure import _aw_constants as K


@dataclasses.dataclass(frozen=True)
class PrepareConfig:
    """Options for preparing a structure, whatever format it came in."""

    add_missing_atoms: bool = True
    add_bond_types_from_struct_conn: tuple[str, ...] = ("covale",)
    remove_ccds: tuple[str, ...] = tuple(K.CRYSTALLIZATION_AIDS)
    remove_waters: bool = True
    fix_ligands_at_symmetry_centers: bool = True
    fix_arginines: bool = True
    long_bond_policy: str = "warn"
    struct_conn_distance_policy: str = "filter"
    add_id_and_entity_annotations: bool = True
    convert_mse_to_met: bool = False
    hydrogen_policy: str = "keep"
    ccd_mirror_path: str | None = None
    return_atom_array_plus: bool = False

    def __post_init__(self) -> None:
        if self.ccd_mirror_path and not os.path.exists(self.ccd_mirror_path):
            message = f"Local mirror of the Chemical Component Dictionary does not exist: {self.ccd_mirror_path}"
            raise FileNotFoundError(message)

    def replace(self, **kwargs: Any) -> PrepareConfig:
        return dataclasses.replace(self, **kwargs)

    @classmethod
    def from_dict(cls, d: dict) -> PrepareConfig:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ParseConfig(PrepareConfig):
    """Options of :func:`parse`."""

    model: int | None = None
    build_assembly: Any = "all"
    extra_fields: Any = None
    file_type: str | None = None
    altloc: str = "first"
    altloc_seed: int | None = None
    load_standard_annotations: bool = False
    keep_cif_block: bool = False
    cache_dir: str | None = None
    save_to_cache: bool = False
    load_from_cache: bool = False
    cif_ccd_on_mismatch: str = "error_heavy"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.load_standard_annotations and self.add_missing_atoms:
            message = "load_standard_annotations=True is incompatible with add_missing_atoms=True."
            raise ValueError(message)
        if self.load_standard_annotations and self.convert_mse_to_met:
            message = "load_standard_annotations=True is incompatible with convert_mse_to_met=True."
            raise ValueError(message)
        if self.load_standard_annotations and not self.return_atom_array_plus:
            message = (
                "load_standard_annotations=True requires return_atom_array_plus=True."
            )
            raise ValueError(message)
        if (self.load_from_cache or self.save_to_cache) and not self.cache_dir:
            object.__setattr__(
                self,
                "cache_dir",
                os.path.join(tempfile.gettempdir(), "atomworks_parse_cache"),
            )


@dataclasses.dataclass
class CIFWriteConfig:
    """Options of the CIF writer (what is saved besides ``atom_site``)."""

    id: str = "unknown_id"
    author: str = "unknown_user"
    date: str | None = None
    time: str | None = None
    include_entity_categories: bool = False
    include_nan_coords: bool = True
    include_chem_comp: bool = True
    extra_fields: Any = dataclasses.field(default_factory=list)
    extra_categories: dict | None = None
    chain_disambiguation: str | None = None
    save_standard_annotations: bool = True
    ccd_entries: dict | None = None
    chem_comp_source: str = "ccd"
    warn_on_ccd_without_registry: bool = True

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}


CIF_LIKE_EXTENSIONS = frozenset(
    {
        ".mmjson.gz",
        ".bcif.zst",
        ".pdb.zst",
        ".pdb.gz",
        ".pdb",
        ".bcif.gzip",
        ".cif.zst",
        ".mmjson.zst",
        ".cif.gz",
        ".cif.gzip",
        ".cif",
        ".bcif",
        ".bcif.gz",
        ".mmjson.gzip",
        ".pdb.gzip",
        ".mmjson",
    }
)
