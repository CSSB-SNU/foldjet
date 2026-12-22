"""``design sample`` / ``design score`` over many backbones: the files and the summary table.

What :mod:`foldjet.design.mpnn.batch` computes, written the way the single-structure
commands write it, one set of files per backbone in ``out_dir``:

``sample``  ``<name>.fa`` (the FASTA ``design sample --out`` writes), ``<name>.npz`` under
            ``tables_dir`` (what ``--probs`` writes);
``score``   ``<name>.npz`` under ``tables_dir`` (what ``--out`` writes);

and ``summary.tsv`` (one row per backbone, appended as backbones finish).
"""

from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from foldjet.design.inputs import Backbone, Options

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from foldjet.design.structure import Structure

SAMPLE_COLUMNS = (
    "index", "name", "path", "status", "residues", "bucket", "designed_residues",
    "ligand_atoms", "seed", "temperature", "sequences", "nll_min", "nll_mean", "recovery_mean",
    "fasta", "error",
)  # fmt: skip
SCORE_COLUMNS = (
    "index", "name", "path", "status", "residues", "bucket", "scored_residues",
    "ligand_atoms", "seed", "nll", "npz", "error",
)  # fmt: skip


class _Table:
    """``summary.tsv``, written row by row so an interrupted run leaves what it finished."""

    def __init__(self, path: Path, columns: tuple[str, ...], *, append: bool) -> None:
        fresh = not (append and path.exists() and path.stat().st_size)
        self.file = path.open("a" if append else "w", newline="")
        self.writer = csv.DictWriter(
            self.file, columns, delimiter="\t", restval="", extrasaction="ignore"
        )
        if fresh:
            self.writer.writeheader()
        self.rows = 0

    def add(self, row: dict[str, object]) -> None:
        self.writer.writerow(row)
        self.file.flush()
        self.rows += 1

    def close(self) -> None:
        self.file.close()


def _pending(backbones: list[Backbone], skip: Callable[[str], bool]) -> tuple[list[Backbone], int]:
    keep = [b for b in backbones if not skip(b.name)]
    return keep, len(backbones) - len(keep)


def _bucket(structure: object) -> int:
    from foldjet.design.generation.sequence_base import round_up  # noqa: PLC0415

    return round_up(len(structure.sequence))


def _workers(asked: int, *, most: int = 8) -> int:
    """``--read-workers``: 0 means half the cores this process may use, at least 2 and at most ``most``."""
    import os  # noqa: PLC0415

    if asked:
        return asked
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    return min(most, max(2, usable // 2))


def _load_checkpoint_state(checkpoint: Path) -> dict:
    """Load a checkpoint dict once on CPU so ``atom_context_num`` and model weights share one read."""
    if str(checkpoint).endswith(".npz"):  # BindCraft2 Haiku weights
        from foldjet.design.mpnn.haiku import released_state  # noqa: PLC0415

        return released_state(str(checkpoint))
    import torch  # noqa: PLC0415

    return torch.load(checkpoint, map_location="cpu", weights_only=True)


def _ligand_count(checkpoint: Path, state: dict | None = None) -> int | None:
    """The atom context size of a LigandMPNN checkpoint, None for ProteinMPNN."""
    loaded = _load_checkpoint_state(checkpoint) if state is None else state
    count = loaded.get("atom_context_num")
    return None if count is None else int(count)


def _ligand_hook(checkpoint: Path, state: dict | None = None):  # noqa: ANN202
    """For a LigandMPNN checkpoint, the reader-helper hook that picks each backbone's nearest ligand atoms."""
    from foldjet.design.mpnn import batch as mpnn_batch  # noqa: PLC0415

    count = _ligand_count(checkpoint, state)
    return None if count is None else mpnn_batch.prepare_ligand_atoms(count)


class SampleSink:
    """Write what a finished backbone becomes on disk.

    That is ``<name>.fa``, ``<name>.npz`` (with ``--probs``) and a ``summary.tsv`` row:
    one writer for the command over files (:func:`run_sample`) and for the sequence
    stage that follows a generator in the same process (:mod:`foldjet.design.fused`),
    so both write the same bytes. The FASTA and the tables are written by ``writer``
    (any
    object with ``submit(fn, *args)``), the summary row on the calling thread.
    """

    def __init__(
        self,
        table: _Table,
        writer: object,
        *,
        out_dir: Path,
        tables_dir: Path | None,
        temperature: float,
        options: dict[str, Options],
        where: dict[int, object],
    ) -> None:
        self.table, self.writer, self.out_dir, self.tables_dir = (
            table,
            writer,
            out_dir,
            tables_dir,
        )
        self.temperature, self.options, self.where = temperature, options, where
        self.futures: list = []
        self.ok = 0
        self.failures = 0

    @staticmethod
    def write_fasta(
        target: Path, structure: object, designs: list, name: str, temp: float
    ) -> None:
        """Write the FASTA of one backbone."""
        from foldjet.design.mpnn import generate as mpnn_generate  # noqa: PLC0415

        target.write_text(
            mpnn_generate.fasta(structure, designs, name=name, temperature=temp)
        )

    @staticmethod
    def write_tables(target: Path, structure: object, designs: list) -> None:
        """Write the probability tables of one backbone."""
        from foldjet.design.structure import ALPHABET  # noqa: PLC0415

        np.savez(
            target,
            probabilities=np.stack([d.probabilities for d in designs]),
            log_probabilities=np.stack([d.log_probabilities for d in designs]),
            decoding_order=np.stack([d.decoding_order for d in designs]),
            designed=designs[0].designed,
            alphabet=np.array(list(ALPHABET)),
            chain_id=structure.chain_id,
            residue_index=structure.residue_index,
        )

    def __call__(self, result: object) -> None:
        """Queue the writes of one result and add its summary row."""
        from foldjet.design.mpnn import batch as mpnn_batch  # noqa: PLC0415

        row: dict[str, object] = {
            "index": result.index,
            "name": result.name,
            "path": self.where[result.index],
        }
        if isinstance(result, mpnn_batch.Failure):
            self.failures += 1
            self.table.add(row | {"status": "error", "error": result.reason})
            return
        self.ok += 1
        structure, designs = result.structure, result.designs
        fasta = self.out_dir / f"{result.name}.fa"
        temperature = self.options[result.name].temperature or self.temperature
        self.futures.append(
            self.writer.submit(
                self.write_fasta, fasta, structure, designs, result.name, temperature
            )
        )
        if self.tables_dir:
            self.futures.append(
                self.writer.submit(
                    self.write_tables,
                    self.tables_dir / f"{result.name}.npz",
                    structure,
                    designs,
                )
            )
        scores = [d.negative_log_likelihood for d in designs]
        recovery = sum(d.recovery for d in designs) / len(designs)
        self.table.add(
            row
            | {
                "status": "ok",
                "residues": len(structure.sequence),
                "bucket": _bucket(structure),
                "designed_residues": int(designs[0].designed.sum()),
                "ligand_atoms": len(structure.ligand_types),
                "seed": result.seed,
                "temperature": temperature,
                "sequences": len(designs),
                "nll_min": f"{min(scores):.4f}",
                "nll_mean": f"{sum(scores) / len(scores):.4f}",
                "recovery_mean": f"{recovery:.4f}",
                "fasta": fasta,
            }
        )

    def wait(self) -> None:
        """Block until every queued write is done."""
        for future in self.futures:
            future.result()


def run_sample(  # noqa: PLR0913, PLR0915
    backbones: list[Backbone],
    *,
    checkpoint: Path,
    out_dir: Path,
    tables_dir: Path | None,
    summary: Path | None,
    skip_existing: bool,
    read_workers: int,
    items: int,
    backend: str,
    device: str,
    seed: int,
    num: int,
    temperature: float,
    chains: tuple[str, ...],
    fixed: tuple[str, ...],
    omit: str,
    amino_acids: dict[str, float],
    batch: int,
    argmax: bool,
    graph: bool,
    precision: str,
    warm: Callable[[str], object] | None = None,
    redesign: tuple[str, ...] = (),
    ligand: bool = True,
    fix_interface: float = 0.0,
    interface: str = "cbeta",
    record: dict[str, object] | None = None,
) -> dict[str, object]:
    """Sample every backbone of ``backbones`` and write the files; returns the run's own summary."""
    from foldjet.design.mpnn import batch as mpnn_batch  # noqa: PLC0415
    from foldjet.design.mpnn import core as mpnn  # noqa: PLC0415
    from foldjet.design.mpnn_backend import sample_backend  # noqa: PLC0415
    from foldjet.design.prefetch import Readahead  # noqa: PLC0415

    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    if tables_dir:
        tables_dir.mkdir(parents=True, exist_ok=True)
    backbones, skipped = _pending(
        backbones, (lambda name: (out_dir / f"{name}.fa").exists()) if skip_existing else (lambda _: False)
    )
    table = _Table(summary or out_dir / "summary.tsv", SAMPLE_COLUMNS, append=skip_existing)
    paths = [b.path for b in backbones]
    where = dict(enumerate(paths))
    opts = {b.name: b.options for b in backbones}
    loading = time.perf_counter()
    checkpoint_state = _load_checkpoint_state(checkpoint)
    reading = Readahead(paths, workers=_workers(read_workers), prepare=_ligand_hook(checkpoint, checkpoint_state))  # before any thread or CUDA context
    warming = warm(device) if warm else None
    backend = sample_backend(backend, device)
    model = mpnn.load_model(checkpoint, backend=backend, device=device, state=checkpoint_state)
    del checkpoint_state
    if warming is not None:
        warming.join(timeout=60)  # type: ignore[attr-defined]
    loaded = time.perf_counter() - loading
    writer = ThreadPoolExecutor(1, thread_name_prefix="foldjet-write")
    sink = SampleSink(
        table,
        writer,
        out_dir=out_dir,
        tables_dir=tables_dir,
        temperature=temperature,
        options=opts,
        where=where,
    )

    try:
        stream = (
            (
                i,
                backbones[i].name,
                _layered(
                    opts, backbones[i].name, s, ligand, redesign, fix_interface, chains, interface
                ),
            )
            for i, s in reading
        )
        timing = mpnn_batch.sample_many(
            model,
            stream,
            sink,
            seed=seed,
            sequences=num,
            temperature=temperature,
            designed_chains=chains,
            fixed=fixed,
            omit=omit,
            amino_acids=amino_acids or None,
            batch=batch,
            items=items,
            argmax=argmax,
            graph=graph,
            precision=precision,
            probabilities=tables_dir is not None,
            options=opts,
        )
        sink.wait()
    finally:
        reading.close()
        writer.shutdown(wait=True)
        table.close()
    wall = time.perf_counter() - started
    return {
        "model": type(model).__name__,
        "backend": backend,
        "backbones": len(paths) + skipped,
        "done": sink.ok,
        "failed": sink.failures,
        "skipped": skipped,
        "sequences_per_backbone": num,
        "temperature": temperature,
        "out_dir": str(out_dir),
        "summary": str(table.file.name),
        "seconds": round(wall, 3),
        "model_load_seconds": round(loaded, 3),
        "seconds_per_backbone": round(wall / max(1, sink.ok + sink.failures), 4),
        "timing": timing.as_dict(),
        **({"mpnn_settings": record} if record is not None else {}),
    }


def run_score(  # noqa: PLR0913
    backbones: list[Backbone],
    *,
    checkpoint: Path,
    out_dir: Path,
    tables_dir: Path | None,
    summary: Path | None,
    skip_existing: bool,
    read_workers: int,
    items: int,
    backend: str,
    device: str,
    seed: int,
    chains: tuple[str, ...],
    orders: int,
) -> dict[str, object]:
    """Score every backbone's own sequence; ``summary.tsv`` holds the negative log-likelihoods."""
    from foldjet.design.mpnn import batch as mpnn_batch  # noqa: PLC0415
    from foldjet.design.mpnn import core as mpnn  # noqa: PLC0415
    from foldjet.design.prefetch import Readahead  # noqa: PLC0415
    from foldjet.design.structure import ALPHABET  # noqa: PLC0415

    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    if tables_dir:
        tables_dir.mkdir(parents=True, exist_ok=True)
    done_before = (tables_dir or out_dir) / "{}.npz"
    done_names: set[str] = set()
    summary_path = summary or out_dir / "summary.tsv"
    if skip_existing and summary_path.exists():
        with summary_path.open(newline="") as handle:
            done_names = {
                row["name"] for row in csv.DictReader(handle, delimiter="\t") if row["status"] == "ok"
            }
    backbones, skipped = _pending(backbones, (lambda name: name in done_names) if skip_existing else (lambda _: False))
    del done_before
    table = _Table(summary_path, SCORE_COLUMNS, append=skip_existing)
    paths = [b.path for b in backbones]
    where = dict(enumerate(paths))
    opts = {b.name: b.options for b in backbones}
    loading = time.perf_counter()
    checkpoint_state = _load_checkpoint_state(checkpoint)
    fast = tables_dir is None and all(b.options == Options() for b in backbones)
    if fast:  # helpers fill shared slots; the parent never unpickles a backbone
        from foldjet.design.mpnn.fast import Arena, FastReader  # noqa: PLC0415

        count = _ligand_count(checkpoint, checkpoint_state)
        arena = Arena(768 if count else 2048, orders, count)
        reading = FastReader(
            paths, [b.name for b in backbones], arena,
            workers=_workers(read_workers, most=12 if count else 8), seed=seed, chains=chains,
        )  # fmt: skip
    else:
        ligand = _ligand_hook(checkpoint, checkpoint_state)
        draws = mpnn_batch.prepare_score_orders(
            [b.name for b in backbones], seed=seed, chains=chains, orders=orders,
            skip={b.name for b in backbones if b.options != Options()},
        )

        def prepare(index: int, structure: object) -> None:
            if ligand is not None:
                ligand(index, structure)
            draws(index, structure)

        reading = Readahead(paths, workers=_workers(read_workers), prepare=prepare)
    model = mpnn.load_model(checkpoint, backend=backend, device=device, state=checkpoint_state)
    del checkpoint_state
    loaded = time.perf_counter() - loading
    writer = ThreadPoolExecutor(1, thread_name_prefix="foldjet-write")
    futures = []
    ok = 0
    failures = 0

    def emit(result: object) -> None:
        nonlocal ok, failures
        row: dict[str, object] = {
            "index": result.index, "name": result.name, "path": where[result.index],
        }  # fmt: skip
        if isinstance(result, mpnn_batch.Failure):
            failures += 1
            table.add(row | {"status": "error", "error": result.reason})
            return
        ok += 1
        structure = result.structure
        npz = ""
        if tables_dir:
            npz = str(tables_dir / f"{result.name}.npz")
            futures.append(
                writer.submit(
                    np.savez,
                    npz,
                    log_probabilities=result.log_probabilities[None],
                    scored=result.scored,
                    alphabet=np.array(list(ALPHABET)),
                    chain_id=structure.chain_id,
                    residue_index=structure.residue_index,
                )
            )
        table.add(
            row
            | {
                "status": "ok",
                "residues": len(structure.sequence),
                "bucket": _bucket(structure),
                "scored_residues": int(np.sum(result.scored)),
                "ligand_atoms": len(structure.ligand_types),
                "seed": result.seed,
                "nll": f"{result.negative_log_likelihood:.6f}",
                "npz": npz,
            }
        )

    try:
        stream = ((i, backbones[i].name, s) for i, s in reading)
        timing = mpnn_batch.score_many(
            model,
            stream,
            emit,
            seed=seed,
            scored_chains=chains,
            orders=orders,
            items=items,
            probabilities=tables_dir is not None,
            options=opts,
            reader=reading if fast else None,
        )
        for future in futures:
            future.result()
    finally:
        reading.close()
        writer.shutdown(wait=True)
        table.close()
    wall = time.perf_counter() - started
    return {
        "model": type(model).__name__,
        "backend": backend,
        "backbones": len(paths) + skipped,
        "done": ok,
        "failed": failures,
        "skipped": skipped,
        "out_dir": str(out_dir),
        "summary": str(table.file.name),
        "seconds": round(wall, 3),
        "model_load_seconds": round(loaded, 3),
        "seconds_per_backbone": round(wall / max(1, ok + failures), 4),
        "timing": timing.as_dict(),
    }


def dumps(report: dict[str, object]) -> str:
    """The run summary as the JSON the command prints."""
    return json.dumps(report, indent=2, default=str)


def _layered(
    opts: dict[str, Options],
    name: str,
    structure: Structure,
    ligand: bool,  # noqa: FBT001
    redesign: tuple[str, ...],
    fix_interface: float,
    chains: tuple[str, ...],
    interface: str = "cbeta",
) -> Structure:
    """Put the run's per-design settings under the backbone's own options.

    The settings are: ligand off, redesign mask, interface fixing. ``structure`` is
    returned unchanged.
    """
    if ligand and not redesign and fix_interface <= 0:
        return structure
    from foldjet.design.mpnn import settings as mpnn_settings  # noqa: PLC0415

    opts[name] = mpnn_settings.layer_options(
        opts[name],
        structure,
        ligand=ligand,
        redesign=redesign,
        fix_interface=fix_interface,
        chains=chains,
        interface=interface,
    )
    return structure
