"""Native dataset, loader, and sampler implementations for ``aw_compat``.

Replaces ``atomworks.ml.datasets.*`` and ``atomworks.ml.samplers`` without importing
``atomworks`` or ``biotite``. CIF/structure loading goes directly through FoldJet's
native C++ parser (:func:`foldjet.data.structure.aw_parse.parse`).
"""

from __future__ import annotations

import copy
import functools
import itertools
import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import (
    ConcatDataset,
    Dataset,
    DistributedSampler,
    Sampler,
    WeightedRandomSampler,
)

from foldjet.data.structure import aw_parse, aw_prep
from foldjet.runtime.utils import seed as seeding

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MolecularDataset & PandasDataset
# ---------------------------------------------------------------------------


class MolecularDataset(Dataset):
    """Base dataset yielding one structure example per index."""

    def __init__(
        self,
        *,
        name: str = "dataset",
        transform: Callable | None = None,
        loader: Callable | None = None,
        save_failed_examples_to_dir: str | Path | None = None,
    ) -> None:
        self.name = name
        self.transform = transform
        self.loader = loader
        self.save_failed_examples_to_dir = save_failed_examples_to_dir

    def _apply_loader(self, raw_data: Any) -> Any:
        return self.loader(raw_data) if self.loader is not None else raw_data

    def _apply_transform(
        self, data: Any, *, example_id: Any = None, idx: int = 0
    ) -> Any:
        if self.transform is None:
            return data
        return self.transform(data)


class _MetadataIndex:
    """In-memory pandas metadata index supporting filtering and ID lookups."""

    def __init__(
        self,
        data: pd.DataFrame | Path | str,
        *,
        name: str = "dataset",
        id_column: str = "example_id",
        filters: list[str] | None = None,
        columns_to_load: list[str] | None = None,
        load_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.id_column = id_column
        if isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            p = Path(data)
            kw = dict(load_kwargs or {})
            if p.suffix.lower() in (".parquet", ".pq"):
                if columns_to_load is not None:
                    kw["columns"] = list(dict.fromkeys([*columns_to_load, id_column]))
                df = pd.read_parquet(p, **kw)
            else:
                if columns_to_load is not None:
                    kw["usecols"] = list(dict.fromkeys([*columns_to_load, id_column]))
                df = pd.read_csv(p, **kw)
        if filters:
            mask = np.ones(len(df), dtype=bool)
            for expr in filters:
                mask &= df.eval(expr).to_numpy(dtype=bool)
            df = df.loc[mask]
        self.data = df.reset_index(drop=True)
        if id_column in self.data.columns:
            self._ids = self.data[id_column].to_numpy()
        else:
            self._ids = np.arange(len(self.data)).astype(str)
        self._id_to_idx = {str(eid): i for i, eid in enumerate(self._ids)}

    def __len__(self) -> int:
        return len(self.data)

    def __contains__(self, example_id: object) -> bool:
        return str(example_id) in self._id_to_idx

    def get_row(self, idx: int) -> pd.Series:
        row = self.data.iloc[idx]
        if hasattr(self.data, "attrs") and self.data.attrs:
            row.attrs.update(self.data.attrs)
        return row

    def get_example_id(self, idx: int) -> Any:
        return self._ids[idx]

    def id_to_idx(self, example_id: str | list[str]) -> int | list[int]:
        if isinstance(example_id, list):
            return [self._id_to_idx[str(e)] for e in example_id]
        return self._id_to_idx[str(example_id)]

    def idx_to_id(self, idx: int | list[int]) -> Any:
        if isinstance(idx, list):
            return self._ids[idx]
        return self._ids[idx]


class PandasDataset(MolecularDataset):
    """Tabular dataset backed by a pandas DataFrame or Parquet/CSV file."""

    def __init__(
        self,
        *,
        data: pd.DataFrame | Path | str,
        name: str,
        id_column: str = "example_id",
        filters: list[str] | None = None,
        columns_to_load: list[str] | None = None,
        transform: Callable | None = None,
        loader: Callable | None = None,
        save_failed_examples_to_dir: str | Path | None = None,
        load_kwargs: dict | tuple | None = None,
        memory_map: bool = False,
        metadata: Any = None,
    ) -> None:
        super().__init__(
            name=name,
            transform=transform,
            loader=loader,
            save_failed_examples_to_dir=save_failed_examples_to_dir,
        )
        del memory_map
        if metadata is not None:
            self._metadata = metadata
        else:
            kw = dict(load_kwargs) if isinstance(load_kwargs, tuple) else load_kwargs
            self._metadata = _MetadataIndex(
                data=data,
                name=name,
                id_column=id_column,
                filters=filters,
                columns_to_load=columns_to_load,
                load_kwargs=kw,
            )

    @property
    def metadata(self) -> Any:
        return self._metadata

    @property
    def data(self) -> pd.DataFrame:
        return self._metadata.data

    def __getitem__(self, idx: int) -> Any:
        raw_data = self._metadata.get_row(idx)
        example_id = self._metadata.get_example_id(idx)
        data = self._apply_loader(raw_data)
        return self._apply_transform(data, example_id=example_id, idx=idx)

    def __len__(self) -> int:
        return len(self._metadata)

    def __contains__(self, example_id: object) -> bool:
        return example_id in self._metadata

    def id_to_idx(self, example_id: str | list[str]) -> int | list[int]:
        return self._metadata.id_to_idx(example_id)

    def idx_to_id(self, idx: int | list[int]) -> Any:
        return self._metadata.idx_to_id(idx)


class FileDataset(MolecularDataset):
    """Dataset loading one example per file path."""

    def __init__(
        self,
        *,
        file_paths: Sequence[str | Path],
        name: str = "file_dataset",
        filter_fn: Callable[[Path], bool] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.filter_fn = filter_fn or (lambda _p: True)
        paths = sorted(Path(p) for p in file_paths if self.filter_fn(Path(p)))
        if not paths:
            msg = "No files found after applying filters"
            raise ValueError(msg)
        self.file_paths = paths
        self.id_to_idx_map = {
            self._get_example_id(i): i for i in range(len(self.file_paths))
        }

    @classmethod
    def from_directory(
        cls,
        *,
        directory: str | Path,
        name: str = "file_dataset",
        max_depth: int = 3,
        **kwargs: Any,
    ) -> FileDataset:
        root = Path(directory)
        found: list[Path] = []
        for p in root.rglob("*"):
            if p.is_file() and len(p.relative_to(root).parts) <= max_depth:
                found.append(p)
        return cls(file_paths=found, name=name, **kwargs)

    def _get_example_id(self, idx: int) -> str:
        return self.file_paths[idx].stem

    def __len__(self) -> int:
        return len(self.file_paths)

    def __contains__(self, example_id: object) -> bool:
        return str(example_id) in self.id_to_idx_map

    def id_to_idx(self, example_id: str) -> int:
        return self.id_to_idx_map[str(example_id)]

    def idx_to_id(self, idx: int) -> str:
        return self._get_example_id(idx)

    def __getitem__(self, idx: int) -> Any:
        path = self.file_paths[idx]
        data = self._apply_loader(path)
        return self._apply_transform(
            data, example_id=self._get_example_id(idx), idx=idx
        )


class ConcatDatasetWithID(ConcatDataset):
    """``ConcatDataset`` supporting ``id_to_idx`` / ``idx_to_id`` across sub-datasets."""

    def __init__(self, datasets: list[Any]) -> None:
        super().__init__(datasets)

    @cached_property
    def _can_check_contains(self) -> bool:
        return all(hasattr(ds, "__contains__") for ds in self.datasets)

    @cached_property
    def _can_convert_ids_and_idx(self) -> bool:
        return (
            self._can_check_contains
            and all(hasattr(ds, "id_to_idx") for ds in self.datasets)
            and all(hasattr(ds, "idx_to_id") for ds in self.datasets)
        )

    def __contains__(self, example_id: object) -> bool:
        return any(example_id in ds for ds in self.datasets)

    def id_to_idx(self, example_id: str) -> int:
        offset = 0
        for ds in self.datasets:
            if example_id in ds:
                return offset + ds.id_to_idx(example_id)
            offset += len(ds)
        msg = f"Example ID {example_id} not found in any sub-dataset."
        raise ValueError(msg)

    def idx_to_id(self, idx: int) -> str:
        for ds in self.datasets:
            if idx < len(ds):
                return ds.idx_to_id(idx)
            idx -= len(ds)
        msg = f"Index {idx} out of bounds."
        raise ValueError(msg)

    def get_dataset_by_idx(self, idx: int) -> Dataset:
        for ds in self.datasets:
            if idx < len(ds):
                return ds
            idx -= len(ds)
        msg = f"Index {idx} out of bounds."
        raise ValueError(msg)

    def get_dataset_by_id(self, example_id: str) -> Dataset:
        return self.get_dataset_by_idx(self.id_to_idx(example_id))


def get_row_and_index_by_example_id(dataset: Any, example_id: str) -> dict[str, Any]:
    idx = dataset.id_to_idx(example_id)
    local_idx = copy.deepcopy(idx)
    cur = dataset
    while isinstance(cur, ConcatDatasetWithID):
        cur = cur.get_dataset_by_idx(local_idx)
        local_idx = cur.id_to_idx(example_id)
    row = cur.metadata.get_row(cur.id_to_idx(example_id))
    return {"row": row, "index": idx}


class FallbackDatasetWrapper(Dataset):
    """Dataset wrapper that retries fallback indices when loading/transform fails."""

    def __init__(self, dataset: Dataset, fallback_dataset: Dataset) -> None:
        self.dataset = dataset
        self.fallback_dataset = fallback_dataset

    def __getitem__(self, idxs: tuple[int, ...]) -> Any:
        errors: list[Exception] = []
        for i, idx in enumerate(idxs):
            ds = self.dataset if i == 0 else self.fallback_dataset
            try:
                return ds[idx]
            except (KeyboardInterrupt, StopIteration):
                raise
            except Exception as err:  # noqa: BLE001
                errors.append(err)
                logger.warning(
                    "FallbackDatasetWrapper error at idx %s (attempt %d): %s",
                    idx,
                    i,
                    err,
                )
        msg = f"All fallback attempts failed for indices {idxs}"
        raise RuntimeError(msg) from ExceptionGroup(
            "All fallback attempts failed", errors
        )

    def __len__(self) -> int:
        return len(self.dataset)


# ---------------------------------------------------------------------------
# Structure loaders (native C++ parser via aw_parse.parse)
# ---------------------------------------------------------------------------


def _apply_sharding(path: str, sharding_pattern: str | None) -> Path:
    if not sharding_pattern:
        return Path(path)
    parts = [p for p in sharding_pattern.strip("/").split("/") if p]
    stem = Path(path).stem
    subdirs = []
    for spec in parts:
        lo_s, hi_s = spec.split(":")
        subdirs.append(stem[int(lo_s) : int(hi_s)])
    return Path(*subdirs) / path


def _construct_structure_path(
    path: str,
    base_path: str | None,
    extension: str | None,
    sharding_pattern: str | None = None,
) -> Path:
    p = _apply_sharding(str(path), sharding_pattern)
    if base_path:
        p = Path(base_path) / p
    if extension:
        p = p.with_suffix(extension)
    return p


def _normalize_altloc_seed(value: Any) -> int | None:
    return None if pd.isna(value) else int(value)


def _apply_column_mapping(
    result: dict[str, Any],
    row: pd.Series | None,
    column_mapping: Mapping[str, str | Sequence[str] | None] | None,
) -> dict[str, Any]:
    if not column_mapping:
        return result
    if row is None:
        msg = "column_mapping requires a metadata row"
        raise ValueError(msg)
    for out_name, src in column_mapping.items():
        if src is None:
            result[out_name] = None
            continue
        cols = [src] if isinstance(src, str) else list(src)
        result[out_name] = (
            row[cols[0]] if isinstance(src, str) else [row[c] for c in cols]
        )
        for c in cols:
            result["extra_info"].pop(c, None)
    return result


def _resolve_parse_config(
    parser_args: Any,
    assembly_id: str,
    source: Any,
    file_type: str | None = None,
    altloc_seed: int | None = None,
) -> aw_parse.ParseConfig:
    if not isinstance(parser_args, aw_parse.ParseConfig):
        parser_args = aw_parse.ParseConfig.from_dict(dict(parser_args or {}))
    if file_type is not None:
        parser_args = parser_args.replace(file_type=file_type)
    ft = parser_args.file_type
    if ft is None and isinstance(source, (str, Path)):
        s = str(source).lower()
        ft = (
            "cif" if (s.endswith((".cif", ".cif.gz", ".mmcif", ".mmcif.gz"))) else "pdb"
        )
    if ft in ("cif", "bcif", "mmjson"):
        parser_args = parser_args.replace(build_assembly=(assembly_id,))
        if altloc_seed is not None:
            parser_args = parser_args.replace(
                altloc="random_clash_aware", altloc_seed=altloc_seed
            )
    return parser_args


def _base_loader_function(
    row: pd.Series,
    example_id_colname: str = "example_id",
    path_colname: str = "path",
    assembly_id_colname: str | None = "assembly_id",
    altloc_seed_colname: str | None = None,
    attrs: dict | None = None,
    base_path: str = "",
    extension: str = "",
    sharding_pattern: str | None = None,
    parser_args: Any = None,
    column_mapping: Mapping[str, str | Sequence[str] | None] | None = None,
) -> dict[str, Any]:
    loader_attrs = dict(attrs or {})
    if base_path and "base_path" not in loader_attrs:
        loader_attrs["base_path"] = base_path
    if extension and "extension" not in loader_attrs:
        loader_attrs["extension"] = extension
    extra_info = dict(getattr(row, "attrs", {}))
    extra_info.update(row.to_dict())
    extra_info.update(loader_attrs)

    if assembly_id_colname in (None, "None") or assembly_id_colname not in row:
        assembly_id = "1"
    else:
        val = row[assembly_id_colname]
        assembly_id = "1" if pd.isna(val) else str(val)
    altloc_seed = (
        _normalize_altloc_seed(row[altloc_seed_colname])
        if altloc_seed_colname not in (None, "None") and altloc_seed_colname in row
        else None
    )
    path = _construct_structure_path(
        row[path_colname],
        extra_info.get("base_path"),
        extra_info.get("extension"),
        sharding_pattern,
    )
    cfg = _resolve_parse_config(parser_args, assembly_id, path, altloc_seed=altloc_seed)
    from foldjet.models.design.shared.dataloader import get_structure_cache

    def _copy_parsed(p: dict[str, Any]) -> dict[str, Any]:
        return {
            "assemblies": {
                k: aw_prep.AtomArrayStack([v[0].copy()])
                if isinstance(v, aw_prep.AtomArrayStack)
                else v.copy()
                for k, v in p["assemblies"].items()
            },
            "chain_info": copy.deepcopy(p["chain_info"]),
            "ligand_info": copy.deepcopy(p["ligand_info"]),
            "metadata": copy.deepcopy(p["metadata"]),
        }

    parsed = get_structure_cache().get_or_parse(
        path,
        cfg,
        lambda: aw_prep.parse(path, config=cfg),
        _copy_parsed,
    )

    exclude = {example_id_colname, path_colname, "base_path", "extension"}
    if assembly_id_colname:
        exclude.add(assembly_id_colname)
    if altloc_seed_colname:
        exclude.add(altloc_seed_colname)
    extra_info = {k: v for k, v in extra_info.items() if k not in exclude}

    assemblies = parsed["assemblies"]
    asm_key = assembly_id if assembly_id in assemblies else next(iter(assemblies))
    result = {
        "example_id": row[example_id_colname],
        "path": path,
        "assembly_id": asm_key,
        "altloc_seed": altloc_seed,
        "extra_info": extra_info,
        "atom_array": assemblies[asm_key][0],
        "atom_array_stack": assemblies[asm_key],
        "chain_info": parsed["chain_info"],
        "ligand_info": parsed["ligand_info"],
        "metadata": parsed["metadata"],
    }
    return _apply_column_mapping(result, row, column_mapping)


def create_structure_loader(
    *,
    storage: str = "filesystem",
    example_id_colname: str = "example_id",
    path_colname: str = "path",
    assembly_id_colname: str | None = "assembly_id",
    altloc_seed_colname: str | None = None,
    attrs: dict | None = None,
    base_path: str = "",
    extension: str = "",
    sharding_pattern: str | None = None,
    parser_args: Any = None,
    column_mapping: Mapping[str, str | Sequence[str] | None] | None = None,
    **_extra: Any,
) -> Callable[[pd.Series], dict[str, Any]]:
    if storage != "filesystem":
        msg = f"aw_compat: create_structure_loader storage={storage!r} is not implemented natively yet"
        raise NotImplementedError(msg)
    return functools.partial(
        _base_loader_function,
        example_id_colname=example_id_colname,
        path_colname=path_colname,
        assembly_id_colname=assembly_id_colname,
        altloc_seed_colname=altloc_seed_colname,
        attrs=attrs,
        base_path=base_path,
        extension=extension,
        sharding_pattern=sharding_pattern,
        parser_args=parser_args,
        column_mapping=column_mapping,
    )


def create_base_loader(
    example_id_colname: str = "example_id",
    path_colname: str = "path",
    assembly_id_colname: str | None = "assembly_id",
    altloc_seed_colname: str | None = None,
    attrs: dict | None = None,
    base_path: str = "",
    extension: str = "",
    sharding_pattern: str | None = None,
    parser_args: Any = None,
) -> Callable[[pd.Series], dict[str, Any]]:
    return create_structure_loader(
        storage="filesystem",
        example_id_colname=example_id_colname,
        path_colname=path_colname,
        assembly_id_colname=assembly_id_colname,
        altloc_seed_colname=altloc_seed_colname,
        attrs=attrs,
        base_path=base_path,
        extension=extension,
        sharding_pattern=sharding_pattern,
        parser_args=parser_args,
    )


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


def _col_to_series(table: Any, column: str) -> pd.Series:
    col = table[column]
    return col.to_pandas() if hasattr(col, "to_pandas") else col


def _get_altloc_weights(
    dataset_df: Any, altloc_seed_column: str, pdb_id_column: str
) -> pd.Series:
    pdb_id_col = _col_to_series(dataset_df, pdb_id_column)
    altloc_col = _col_to_series(dataset_df, altloc_seed_column)
    tmp = pd.DataFrame({pdb_id_column: pdb_id_col, altloc_seed_column: altloc_col})
    n_alt = (
        tmp.groupby(pdb_id_column)[altloc_seed_column].nunique(dropna=False).to_dict()
    )
    return 1.0 / pdb_id_col.map(n_alt)


def _get_effective_cluster_sizes(
    dataset_df: Any,
    cluster_column: str,
    altloc_weights: pd.Series | None = None,
) -> pd.Series:
    cluster_col = _col_to_series(dataset_df, cluster_column)
    if altloc_weights is None:
        sizes = cluster_col.value_counts().to_dict()
    else:
        tmp = pd.DataFrame({"cluster": cluster_col, "altloc_weight": altloc_weights})
        sizes = tmp.groupby("cluster")["altloc_weight"].sum().to_dict()
    return cluster_col.map(sizes)


def calculate_weights_for_pdb_dataset_df(
    dataset_df: Any,
    alphas: dict[str, float],
    beta: float,
    cluster_column: str = "cluster",
    altloc_seed_column: str | None = None,
    pdb_id_column: str = "pdb_id",
) -> torch.Tensor:
    col_names = (
        dataset_df.schema.names
        if hasattr(dataset_df, "schema")
        else list(dataset_df.columns)
    )
    loi_col = "involves_loi" if "involves_loi" in col_names else "q_pn_unit_is_loi"
    needed = [cluster_column, "n_prot", "n_nuc", "n_ligand", "n_peptide", loi_col]
    df = pd.DataFrame({c: _col_to_series(dataset_df, c) for c in needed})
    alt_w = (
        _get_altloc_weights(dataset_df, altloc_seed_column, pdb_id_column)
        if altloc_seed_column
        else None
    )
    csize = _get_effective_cluster_sizes(dataset_df, cluster_column, alt_w)
    is_loi = df[loi_col].astype(int)
    w = (beta / csize) * (
        alphas.get("a_prot", 0) * df["n_prot"]
        + alphas.get("a_peptide", 0) * df["n_peptide"]
        + alphas.get("a_nuc", 0) * df["n_nuc"]
        + alphas.get("a_ligand", 0) * df["n_ligand"]
        + alphas.get("a_loi", 0) * is_loi
    )
    vals = w.to_numpy()
    if alt_w is not None:
        vals = vals * alt_w.to_numpy()
    return torch.tensor(vals)


def calculate_weights_by_inverse_cluster_size(
    dataset_df: Any,
    cluster_column: str = "cluster",
    altloc_seed_column: str | None = None,
    pdb_id_column: str = "pdb_id",
) -> torch.Tensor:
    alt_w = (
        _get_altloc_weights(dataset_df, altloc_seed_column, pdb_id_column)
        if altloc_seed_column
        else None
    )
    csize = _get_effective_cluster_sizes(dataset_df, cluster_column, alt_w)
    w = 1.0 / csize
    if alt_w is not None:
        w = w * alt_w
    return torch.tensor(w.to_numpy(), dtype=torch.float64)


def set_sampler_epoch(
    sampler: Sampler, epoch: int, add_random_offset: bool = False
) -> None:
    if add_random_offset:
        epoch += int(torch.randint(-int(1e12), int(1e12), (1,)).item())
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)
    elif hasattr(sampler, "generator"):
        sampler.generator = seeding.make_generator(epoch)


class DistributedMixedSampler(Sampler):
    """Distributed sampler mixing child samplers with configured probabilities."""

    def __init__(
        self,
        datasets_info: list[dict[str, Any]],
        num_replicas: int,
        rank: int,
        n_examples_per_epoch: int | None,
        shuffle: bool = True,
        drop_last: bool = True,
    ) -> None:
        self.datasets_info = datasets_info
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0
        self.samplers = [info["sampler"] for info in datasets_info]
        self.probabilities = [info["probability"] for info in datasets_info]
        self.dataset_lengths = [len(info["dataset"]) for info in datasets_info]
        self.cumulative_lengths = [0, *itertools.accumulate(self.dataset_lengths)][:-1]
        if n_examples_per_epoch is not None:
            self._set_num_examples_per_epoch(n_examples_per_epoch)

    def _set_num_examples_per_epoch(self, n_examples_per_epoch: int) -> None:
        self.n_examples_per_epoch = n_examples_per_epoch
        if self.drop_last and n_examples_per_epoch % self.num_replicas != 0:
            self.n_samples = math.ceil(
                (n_examples_per_epoch - self.num_replicas) / self.num_replicas
            )
        else:
            self.n_samples = math.ceil(n_examples_per_epoch / self.num_replicas)
        self.epoch = 0
        self.total_size = self.n_samples * self.num_replicas
        self.n_examples_per_dataset = [
            math.ceil(p * self.total_size) for p in self.probabilities
        ]
        for sampler, n_ex in zip(
            self.samplers, self.n_examples_per_dataset, strict=False
        ):
            if hasattr(sampler, "_set_num_examples_per_epoch"):
                sampler._set_num_examples_per_epoch(n_ex)
            if hasattr(sampler, "num_samples"):
                sampler.num_samples = n_ex

    def __iter__(self) -> Iterator[int]:
        iters = [iter(s) for s in self.samplers]
        nested = [
            list(itertools.islice(it, n))
            for it, n in zip(iters, self.n_examples_per_dataset, strict=False)
        ]
        for i in range(1, len(nested)):
            off = self.cumulative_lengths[i]
            nested[i] = [idx + off for idx in nested[i]]
        indices = [idx for sub in nested for idx in sub]
        pad = self.total_size - len(indices)
        if not self.drop_last and pad > 0:
            indices += (indices * math.ceil(pad / max(len(indices), 1)))[:pad]
        else:
            indices = indices[: self.total_size]
        if self.shuffle:
            t = torch.tensor(indices)
            g = seeding.make_generator(self.epoch)
            indices = t[torch.randperm(len(t), generator=g)].tolist()
        return iter(indices[self.rank : self.total_size : self.num_replicas])

    def __len__(self) -> int:
        return self.n_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        for sampler in self.samplers:
            set_sampler_epoch(sampler, epoch)


class MixedSampler(DistributedMixedSampler):
    """Single-rank variant of :class:`DistributedMixedSampler`."""

    def __init__(
        self,
        datasets_info: list[dict[str, Any]],
        n_examples_per_epoch: int | None = None,
        shuffle: bool = True,
    ) -> None:
        super().__init__(
            datasets_info=datasets_info,
            num_replicas=1,
            rank=0,
            n_examples_per_epoch=n_examples_per_epoch,
            shuffle=shuffle,
        )


class FallbackSamplerWrapper(Sampler):
    """Yields ``(primary_idx, fallback_idx_1, ...)`` tuples for :class:`FallbackDatasetWrapper`."""

    def __init__(
        self, sampler: Sampler, fallback_sampler: Sampler, n_fallback_retries: int = 2
    ) -> None:
        self.sampler = sampler
        self.fallback_sampler = fallback_sampler
        self.n_fallback_retries = n_fallback_retries

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        fallbacks = [
            itertools.cycle(iter(self.fallback_sampler))
            for _ in range(self.n_fallback_retries)
        ]
        return zip(iter(self.sampler), *fallbacks, strict=False)

    def __len__(self) -> int:
        return len(self.sampler)

    def set_epoch(self, epoch: int) -> None:
        set_sampler_epoch(self.sampler, epoch)
        set_sampler_epoch(self.fallback_sampler, epoch, add_random_offset=True)


class LazyWeightedRandomSampler(WeightedRandomSampler):
    """Inverse-CDF weighted sampler supporting >2^24 categories."""

    def __init__(
        self,
        weights: Sequence[float],
        num_samples: int,
        replacement: bool = True,
        generator: torch.Generator | None = None,
        prefetch_buffer_size: int = 1,
    ) -> None:
        super().__init__(weights, num_samples, replacement, generator)
        self.prefetch_buffer_size = prefetch_buffer_size
        w_np = (
            self.weights.cpu().numpy() if self.weights.is_cuda else self.weights.numpy()
        )
        csum = np.cumsum(w_np, dtype=np.float64)
        self.cumsum = csum / csum[-1]

    def __iter__(self) -> Iterator[int]:
        buf: list[int] = []
        for _ in range(self.num_samples):
            if not buf:
                rv = (
                    torch.rand(self.prefetch_buffer_size, generator=self.generator)
                    .cpu()
                    .numpy()
                )
                buf = np.searchsorted(self.cumsum, rv).tolist()
            yield buf.pop(0)


class LoadBalancedDistributedSampler(DistributedSampler):
    """DistributedSampler that stripes examples sorted descending by length."""

    def __init__(
        self,
        dataset: Dataset,
        key_to_balance: str,
        num_replicas: int | None = None,
        rank: int | None = None,
        drop_last: bool = False,
    ) -> None:
        super().__init__(
            dataset=dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=False,
            drop_last=drop_last,
        )
        self.length_key = key_to_balance

    def __iter__(self) -> Iterator[int]:
        sizes = self.dataset.data[self.length_key]  # type: ignore[attr-defined]
        indices = sorted(range(len(sizes)), key=lambda x: sizes[x], reverse=True)
        if not self.drop_last:
            pad = self.total_size - len(indices)
            if pad > 0:
                indices += indices[-pad:] if pad <= len(indices) else indices[-1:] * pad
        else:
            indices = indices[: self.total_size]
        return iter(indices[self.rank : self.total_size : self.num_replicas])
