# ruff: noqa: D209, D400, D415
"""``design sample --model caliby`` and ``design generate ... --mpnn-model caliby``: the files and the summary table of the MPNN route, with the Potts
energy in place of the NLL.

One backbone is one :func:`foldjet.models.design.models.caliby.generate.generate` call (the Potts model of the structure and of its ensemble members, then
``--num`` sequences in one batch); ``<name>.fa`` and a row of ``summary.tsv`` come out as they do for ProteinMPNN / LigandMPNN. The per-backbone
statement is :class:`Plan` (the run's settings) and :func:`design_one`, shared by the command over files (:func:`run_sample`) and by the stage that
follows a generator in the same process (:class:`CalibyStage`, a :class:`foldjet.models.design.shared.fused.SequenceStage` whose sampler is this one).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from foldjet.models.design.generation.sequence_base import (
    SummaryTable,
    reader_workers,
    round_up,
    run_record,
)
from foldjet.models.design.shared.fused import SequenceStage
from foldjet.models.design.shared.inputs import Backbone, Options, backbone_seed

if TYPE_CHECKING:
    from collections.abc import Iterator

    from foldjet.models.design.models.caliby.generate import Design, Pending
    from foldjet.models.design.shared.structure import Structure

SUMMARY_COLUMNS = (
    "index", "name", "path", "status", "residues", "bucket", "designed_residues", "seed", "temperature", "sweeps", "sequences",
    "energy_min", "energy_mean", "recovery_mean", "ensemble", "fasta", "error",
)  # fmt: skip


@dataclass(frozen=True)
class Plan:
    """The run's settings that apply to every backbone (a backbone's own :class:`~foldjet.models.design.shared.inputs.Options` come first)."""

    seed: int = 0
    per_backbone_seed: bool = True
    num: int = 1
    temperature: float = 0.01
    sweeps: int = 500
    regularize: str = "lcp"
    chains: tuple[str, ...] = ()
    fixed: tuple[str, ...] = ()
    redesign: tuple[str, ...] = ()
    fix_interface: float = 0.0
    omit: str = "X"
    bias: dict[str, float] = field(default_factory=dict)
    graph: bool = True
    overlap: bool = True  # enqueue backbone k + 1 before waiting for k (False: one backbone at a time, the A/B reference)


def held_positions(structure: Structure, options: Options, plan: Plan) -> np.ndarray:
    """``[L]`` bool, the positions held at the structure's own residue: ``fixed`` (the run's and the backbone's own), everything outside the
    ``redesign`` entries and the interface residues ``fix_interface`` names. (Chains not designed are held by ``designed_chains``.)"""
    from foldjet.models.design.models.mpnn.generate import fixed_positions
    from foldjet.models.design.models.mpnn.settings import interface_mask

    held = np.zeros(len(structure.sequence), bool)
    entries = (*plan.fixed, *options.fixed)
    if entries:
        held |= fixed_positions(structure, entries)
    only = options.redesigned or plan.redesign
    if only:
        held |= ~fixed_positions(structure, only)
    if plan.fix_interface > 0:
        chains = options.chains if options.chains is not None else plan.chains
        held |= interface_mask(structure, chains, plan.fix_interface)
    return held


def start_one(
    model: Any,
    structure: Structure,
    name: str,
    options: Options,
    plan: Plan,
    members: tuple[Structure, ...],
) -> tuple[Pending, float, int]:
    """Enqueue the design of ``structure`` on the card: ``(the pending designs, the temperature used, the seed used)``."""
    from foldjet.models.design.models.caliby import generate

    seed = (
        options.seed
        if options.seed is not None
        else (backbone_seed(plan.seed, name) if plan.per_backbone_seed else plan.seed)
    )
    heat = options.temperature or plan.temperature
    pending = generate.start(
        model,
        structure,
        ensemble=members,
        sequences=options.num or plan.num,
        temperature=heat,
        sweeps=plan.sweeps,
        designed_chains=options.chains if options.chains is not None else plan.chains,
        fixed=held_positions(structure, options, plan),
        omit=options.omit if options.omit is not None else plan.omit,
        bias=options.bias or plan.bias or None,
        regularize=plan.regularize,
        seed=seed,
        graph=plan.graph,
    )
    return pending, heat, seed


def design_one(
    model: Any,
    structure: Structure,
    name: str,
    options: Options,
    plan: Plan,
    members: tuple[Structure, ...],
) -> tuple[list[Design], float, int]:
    """Design ``structure``: ``(designs, the temperature used, the seed used)``."""
    pending, heat, seed = start_one(model, structure, name, options, plan, members)
    return pending.result(), heat, seed


class Sink:
    """Write what a finished backbone becomes: ``<name>.fa`` (on ``writer``, anything with ``submit``) and a ``summary.tsv`` row."""

    def __init__(
        self, table: Any, writer: Any, out_dir: Path, plan: Plan, members: int
    ) -> None:
        self.table, self.writer, self.out_dir, self.plan, self.members = (
            table,
            writer,
            out_dir,
            plan,
            members,
        )
        self.futures: list = []
        self.ok = 0
        self.failures = 0

    def success(
        self,
        index: int,
        name: str,
        where: object,
        structure: Structure,
        designs: list[Design],
        heat: float,
        seed: int,
    ) -> None:
        from foldjet.models.design.models.caliby import generate

        target = self.out_dir / f"{name}.fa"
        self.futures.append(
            self.writer.submit(
                target.write_text,
                generate.fasta(structure, designs, name=name, temperature=heat),
            )
        )
        energies = [d.energy for d in designs]
        self.ok += 1
        self.table.add(
            {
                "index": index,
                "name": name,
                "path": where,
                "status": "ok",
                "residues": len(structure.sequence),
                "bucket": round_up(len(structure.sequence)),
                "designed_residues": int(designs[0].designed.sum()),
                "seed": seed,
                "temperature": heat,
                "sweeps": self.plan.sweeps,
                "sequences": len(designs),
                "energy_min": f"{min(energies):.4f}",
                "energy_mean": f"{sum(energies) / len(energies):.4f}",
                "recovery_mean": f"{sum(d.recovery for d in designs) / len(designs):.4f}",
                "ensemble": self.members + 1,
                "fasta": target,
            }
        )

    def failure(self, index: int, name: str, where: object, reason: object) -> None:
        self.failures += 1
        self.table.add(
            {
                "index": index,
                "name": name,
                "path": where,
                "status": "error",
                "error": str(reason),
            }
        )

    def wait(self) -> None:
        for future in self.futures:
            future.result()


class Overlap:
    """Designs the backbones one behind the other with the next one enqueued before the previous one is waited for.

    :meth:`submit` enqueues a backbone (its uploads, Potts model, sampling and the copy of its sequences are all stream-ordered, nothing blocks the host) and
    only then finishes the one before it, so the host work of backbone k + 1 (and the files of k) runs while the card still samples k. Rows reach the sink in
    submission order; a backbone that fails to start is recorded after the ones before it. :meth:`flush` finishes the last one.
    """

    def __init__(
        self, model: Any, plan: Plan, members: tuple[Structure, ...], sink: Sink
    ) -> None:
        self.model, self.plan, self.members, self.sink = model, plan, members, sink
        self._held: tuple[Any, ...] | None = None

    def submit(
        self,
        index: int,
        name: str,
        where: object,
        structure: Structure,
        options: Options,
    ) -> None:
        try:
            started = start_one(
                self.model, structure, name, options, self.plan, self.members
            )
        except (ValueError, RuntimeError) as error:
            self.flush()
            self.sink.failure(index, name, where, error)
            return
        held, self._held = self._held, (index, name, where, structure, *started)
        self._finish(held)
        if not self.plan.overlap:
            self.flush()

    def flush(self) -> None:
        held, self._held = self._held, None
        self._finish(held)

    def _finish(self, held: tuple[Any, ...] | None) -> None:
        if held is None:
            return
        index, name, where, structure, pending, heat, seed = held
        try:
            designs = pending.result()
        except (ValueError, RuntimeError) as error:
            self.sink.failure(index, name, where, error)
            return
        self.sink.success(index, name, where, structure, designs, heat, seed)


def run_sample(
    backbones: list[Backbone],
    *,
    checkpoint: Path | None,
    out_dir: Path,
    summary: Path | None,
    skip_existing: bool,
    read_workers: int,
    device: str,
    precision: str,
    backend: str,
    plan: Plan,
    ensemble: tuple[Path, ...] = (),
    random_weights: int | None = None,
    warm: Any = None,
    record: dict[str, object] | None = None,
) -> dict[str, object]:
    """Design every backbone and write the files; returns the run's own summary."""
    from foldjet.models.design.models.caliby import generate
    from foldjet.models.design.shared.prefetch import Readahead, ReadError
    from foldjet.models.design.shared.structure import read_structure

    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        b
        for b in backbones
        if not (skip_existing and (out_dir / f"{b.name}.fa").exists())
    ]
    table = SummaryTable(
        summary or out_dir / "summary.tsv", SUMMARY_COLUMNS, append=skip_existing
    )
    reading = Readahead(
        [b.path for b in pending], workers=reader_workers(read_workers)
    )  # before any thread or CUDA context
    warming = warm(device) if callable(warm) else None
    loading = time.perf_counter()
    model = generate.load_model(
        checkpoint,
        backend=backend,
        device=device,
        precision=precision,
        random_seed=random_weights,
    )
    members = tuple(read_structure(path) for path in ensemble)
    if warming is not None:
        warming.join(timeout=60)
    loaded = time.perf_counter() - loading
    writer = ThreadPoolExecutor(1, thread_name_prefix="foldjet-write")
    sink = Sink(table, writer, out_dir, plan, len(members))
    try:
        overlap = Overlap(model, plan, members, sink)
        for index, parsed in reading:
            backbone = pending[index]
            if isinstance(parsed, ReadError):
                overlap.flush()
                sink.failure(index, backbone.name, backbone.path, parsed)
                continue
            overlap.submit(
                index, backbone.name, backbone.path, parsed, backbone.options
            )
        overlap.flush()
        sink.wait()
    finally:
        reading.close()
        writer.shutdown(wait=True)
        table.close()
    wall = time.perf_counter() - started
    return run_record(
        model="caliby",
        backend=model.backend,
        backbones=len(backbones),
        done=sink.ok,
        failed=sink.failures,
        skipped=len(backbones) - len(pending),
        out_dir=out_dir,
        summary=table.file,
        wall=wall,
        loaded=loaded,
        settings=record,
        middle={
            "sequences_per_backbone": plan.num,
            "temperature": plan.temperature,
            "sweeps": plan.sweeps,
        },
    )


class CalibyStage(SequenceStage):
    """Caliby over the designs a generator hands over, in the generator's process: :class:`~foldjet.models.design.shared.fused.SequenceStage`'s pull and push
    forms, its writer and its back-pressure, with :func:`design_one` as the sampler (one backbone at a time: each is a batch of ``num`` sequences
    over one Potts model, one CUDA graph per 50 sweeps)."""

    def __init__(
        self,
        checkpoint: Path | None,
        out_dir: Path,
        *,
        caliby: dict[str, Any],
        model: Any = None,
        **keywords: Any,
    ) -> None:
        from foldjet.models.design.models.caliby import generate

        started = time.perf_counter()
        device = keywords.get("device", "cuda")
        loaded = (
            model
            if model is not None
            else generate.load_model(
                checkpoint,
                backend=keywords.get("backend") or "auto",
                device=device,
                precision=keywords.get("precision", "fp32"),
            )
        )
        super().__init__(
            checkpoint,
            out_dir,
            model=loaded,
            **{k: v for k, v in keywords.items() if k != "argmax"},
        )
        self.load_seconds = time.perf_counter() - started
        self.backend = loaded.backend
        self.plan = Plan(
            seed=keywords.get("seed", 0),
            per_backbone_seed=True,
            num=keywords.get("num", 1),
            temperature=keywords.get("temperature", 0.01),
            sweeps=caliby.get("sweeps") or generate.DEFAULT_SWEEPS,
            regularize=caliby.get("regularize") or "lcp",
            chains=tuple(keywords.get("chains", ())),
            fixed=tuple(keywords.get("fixed", ())),
            redesign=tuple(keywords.get("redesigned", ())),
            fix_interface=keywords.get("fix_interface", 0.0),
            omit=keywords.get("omit", "X"),
            bias=dict(keywords.get("amino_acids") or {}),
            graph=keywords.get("graph", True),
        )
        self.table.close()
        self.table = SummaryTable(
            keywords.get("summary") or out_dir / "summary.tsv",
            SUMMARY_COLUMNS,
            append=False,
        )
        self.caliby_sink = Sink(self.table, self.writer, out_dir, self.plan, 0)
        self.sink = (
            self.caliby_sink
        )  # the base class waits on it and reads ok / failures
        self.stage_name = "caliby"

    def _sample(self, stream: Iterator[tuple[int, str, Any]]) -> None:
        overlap = Overlap(self.model, self.plan, (), self.caliby_sink)
        for index, name, structure in stream:
            overlap.submit(
                index, name, self.where.get(index), structure, self.options[name]
            )
        overlap.flush()

    def report(self) -> dict[str, object]:
        out = super().report()
        out["model"] = "CalibyNetwork"
        return out | {"plan": json.loads(json.dumps(self.plan.__dict__, default=str))}
