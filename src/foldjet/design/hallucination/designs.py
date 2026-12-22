"""N designs of one target in one process: ``foldjet design hallucinate --num-designs N``.

A hallucination design is a hundred-odd small steps; what a campaign of hundreds pays
for is everything *around* them, so that is what this module removes:

* **the model, the features and the captured step are built once** and every design
  after the first starts with :meth:`Hallucination.restart`, which redraws only a
  design's own state (initial sequence, step counter, log, best) into the buffer the
  graph replays;
* **a captured step's host never waits for its row**: the loop runs with
  ``record(defer=True)`` and :meth:`Hallucination.flush` fills a stage's rows in one
  transfer (stage end, ``best_plddt``, ``finish``);
* **files are written by a helper process** started before CUDA exists, so formatting
  a structure and touching the disk never takes a turn of the thread that issues
  kernels; a design is handed over as plain arrays, and the writer verifies on close
  that every file it promised exists, is non-empty and parses;
* **nothing runs after the outputs are verified**: the command ends with
  :func:`foldjet.design.generation.leave` (the interpreter's own teardown frees a model
  and a CUDA context the operating system is about to reclaim).

Design ``i`` of a run draws from ``derive(seed, "trajectory", i)`` and nothing else, so
its initial sequence does not depend on how many designs the run asked for (the seed
contract, ``docs/guides/DESIGN_SEED.md``).
"""

from __future__ import annotations

import csv
import json
import multiprocessing
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foldjet.utils import seed as seeding
from foldjet.design.hallucination._nvtx import phase

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from foldjet.design.hallucination.loop import Hallucination, Trajectory
    from foldjet.design.hallucination.spec import Stage

__all__ = ["DesignWriter", "run_designs"]

#: AlphaFold's atom37 names and the one-letter -> three-letter residue names, spelled
#: out so the writer process needs neither torch nor the AF2 package.
_ATOM37 = (
    "N CA C CB O CG CG1 CG2 OG OG1 SG CD CD1 CD2 ND1 ND2 OD1 OD2 SD CE CE1 CE2 CE3 NE "
    "NE1 NE2 OE1 OE2 CH2 NH1 NH2 OH CZ CZ2 CZ3 NZ OXT"
).split()
_THREE = dict(
    zip(
        "ARNDCQEGHILKMFPSTWYV",
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
        strict=True,
    )
)

_FIELDS = (
    "design",
    "seed",
    "sequence",
    "loss",
    "plddt",
    "steps",
    "stages_run",
    "terminate",
    "failures",
    "seconds",
)


def atom_table(payload: dict[str, Any], *, decimals: int | None = None) -> Any:
    """Atom37 positions as an atom table: the target as chain A, the binder as chain B.

    The one table both the PDB file (:func:`_pdb_text`) and the in-process sequence hand-off
    (:mod:`foldjet.design.hallucination.handoff`) are made from, so they cannot differ. ``decimals``: round
    the coordinates as the file's text holds them (:func:`foldjet.design.fused.as_written`).
    """
    import numpy as np  # noqa: PLC0415

    from foldjet.structure import build_atom_table  # noqa: PLC0415

    positions = np.asarray(payload["positions"])
    mask = np.asarray(payload["atom_mask"]) > 0.5
    aatype = payload["aatype"]  # one-letter string over the whole complex
    target_len = int(payload["target_len"])
    # ColabDesign's protocols fold other layouts (one chain, copies of a chain, ...):
    # the loop says where each chain starts, otherwise it is target then binder
    lengths = [int(n) for n in payload.get("chain_lengths") or (target_len, len(aatype) - target_len)]
    starts = np.cumsum([0, *lengths])
    names = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    coord, chain_id, res_id, res_name, atom_name = [], [], [], [], []
    for r, letter in enumerate(aatype):
        which = int(np.searchsorted(starts, r, side="right")) - 1
        chain = names[which % len(names)]
        number = r - int(starts[which]) + 1
        three = _THREE.get(letter, "UNK")
        for a, name in enumerate(_ATOM37):
            if not mask[r, a]:
                continue
            coord.append(positions[r, a])
            chain_id.append(chain)
            res_id.append(number)
            res_name.append(three)
            atom_name.append(name)
    coords = np.asarray(coord, np.float32).reshape(-1, 3)
    if decimals is not None:
        from foldjet.design.fused import as_written  # noqa: PLC0415

        coords = as_written(coords, decimals)
    return build_atom_table(
        coord=coords,
        chain_id=np.asarray(chain_id),
        res_id=np.asarray(res_id, np.int32),
        res_name=np.asarray(res_name),
        atom_name=np.asarray(atom_name),
    )


def _pdb_text(payload: dict[str, Any]) -> str:
    """Atom37 positions as PDB text, written by FoldJet's own writer (:func:`foldjet.structure.pdb_bytes`), as every other design model's output is.

    Neither it nor this module needs torch or the AF2 package.
    """
    from foldjet.structure import pdb_bytes  # noqa: PLC0415

    return pdb_bytes(atom_table(payload)).decode()


def _serve(queue: Any, out: str, conn: Any) -> None:
    """The writer process: files for each design, then the summary and a verification."""
    import numpy as np  # noqa: PLC0415

    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    promised: list[Path] = []
    while True:
        item = queue.get()
        if item is None:
            break
        index, payload = item
        stem = root / f"design_{index:05d}"
        arrays = {
            key: np.asarray(value)
            for key, value in payload.items()
            if key in ("positions", "atom_mask", "atom_coords", "plddt", "params")
            and value is not None
        }
        arrays["sequence"] = np.array(payload["sequence"])
        with stem.with_suffix(".npz").open("wb") as handle:
            np.savez(handle, **arrays)
        promised.append(stem.with_suffix(".npz"))
        if payload.get("positions") is not None:
            with stem.with_suffix(".pdb").open("w") as handle:
                handle.write(_pdb_text(payload))
            promised.append(stem.with_suffix(".pdb"))
        rows.append({key: payload[key] for key in _FIELDS if key in payload})
    rows.sort(key=lambda row: row["design"])
    csv_path, json_path = root / "summary.csv", root / "summary.json"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w") as handle:
        json.dump(rows, handle, indent=1)
    promised += [csv_path, json_path]

    report: dict[str, Any] = {"designs": len(rows), "files": len(promised), "bad": []}
    for path in promised:
        try:
            if path.stat().st_size == 0:
                report["bad"].append(f"{path.name}: empty")
            elif path.suffix == ".npz":
                with np.load(path) as data:
                    _ = data["sequence"]
            elif path.suffix == ".pdb":
                if "ATOM" not in path.read_text():
                    report["bad"].append(f"{path.name}: no ATOM record")
            elif path.suffix == ".json":
                json.loads(path.read_text())
        except Exception as error:  # noqa: BLE001 - the report names the file
            report["bad"].append(f"{path.name}: {type(error).__name__}")
    conn.send(report)
    conn.close()


class DesignWriter:
    """Files for each design, written by a helper process forked before CUDA exists."""

    def __init__(self, out: str | Path, *, depth: int = 64) -> None:
        context = multiprocessing.get_context("fork")
        self._queue = context.Queue(maxsize=depth)
        parent, child = context.Pipe(duplex=False)
        self._report = parent
        self._process = context.Process(
            target=_serve, args=(self._queue, str(out), child), daemon=True
        )
        self._process.start()
        self.out = Path(out)

    def submit(self, index: int, payload: dict[str, Any]) -> None:
        """Hand a design over; returns when the queue has room."""
        self._queue.put((index, payload))

    def close(self) -> dict[str, Any]:
        """Finish the files, wait for the writer, and return its verification."""
        self._queue.put(None)
        report = self._report.recv() if self._process.is_alive() or self._report.poll(5) else {}
        self._process.join()
        if self._process.exitcode:
            report.setdefault("bad", []).append(f"writer exit {self._process.exitcode}")
        return report


def _payload(
    loop: Hallucination,
    trajectory: Trajectory,
    *,
    index: int,
    seed: int,
    seconds: float,
    stage_count: int,
    alphabet_complex: str | None,
) -> dict[str, Any]:
    """One design as plain numpy/Python values, ready to cross a pipe."""
    best = loop.best or loop.last
    positions = trajectory.positions
    row: dict[str, Any] = {
        "design": index,
        "seed": seed,
        "sequence": trajectory.sequence,
        "loss": float(best["loss"]),
        "plddt": trajectory.final_plddt,
        "steps": len(trajectory.log),
        "stages_run": stage_count,
        "terminate": trajectory.terminate,
        "failures": ";".join(trajectory.failures),
        "seconds": round(seconds, 3),
        "params": best["params"].float().cpu().numpy(),
    }
    if positions is not None and trajectory.atom_mask is None:
        # a model whose coordinates are not AlphaFold atom37 (ESMFold2: its own atom list)
        # has no PDB writer here: the coordinates stay in the npz, the sequence is the design
        row["atom_coords"] = positions.float().cpu().numpy()
    elif positions is not None:
        row["positions"] = positions.float().cpu().numpy()
        row["atom_mask"] = trajectory.atom_mask.float().cpu().numpy()
        row["plddt_per_residue"] = None
        row["target_len"] = loop.target_len
        row["chain_lengths"] = list(loop.chain_lengths)
        row["aatype"] = (alphabet_complex or "") + trajectory.sequence * loop.copies
    return row


def run_lockstep(
    loops: Sequence[Hallucination], stages: Sequence[Stage]
) -> list[Trajectory]:
    """Run one trajectory on each loop, their steps interleaved on separate streams.

    One captured step leaves the card idle between its small kernels; the replays of two
    independent designs issued back to back on two streams fill each other's gaps. The
    launch order is fixed (loop 0, loop 1, ... per step), so a run is reproducible for a
    given number of lanes.
    """
    import torch  # noqa: PLC0415

    device = loops[0].params.device
    main = torch.cuda.current_stream(device)
    streams = [torch.cuda.Stream(device=device) for _ in loops]
    for stream in streams:
        stream.wait_stream(main)
    generators = [loop.run_iter(stages) for loop in loops]
    results: list[Any] = [None] * len(loops)
    alive = set(range(len(loops)))
    while alive:
        for k in sorted(alive):
            with torch.cuda.stream(streams[k]):
                try:
                    next(generators[k])
                except StopIteration as done:
                    results[k] = done.value
                    alive.discard(k)
    for stream in streams:
        main.wait_stream(stream)
    return results


def run_designs(
    loop: Hallucination,
    stages: Sequence[Stage],
    *,
    count: int,
    seed: int,
    writer: DesignWriter,
    graph: bool = True,
    warmup: int | None = None,
    connect: Callable[[], Any] | None = None,
    judge: Callable[[Trajectory], Trajectory] | None = None,
    target_sequence: str | None = None,
    on_design: Callable[[int, dict[str, Any]], None] | None = None,
    timings: dict[str, float] | None = None,
    lanes: Sequence[tuple[Hallucination, Callable[[], Any] | None]] = (),
    validate: Callable[[int, Trajectory, Hallucination, int], Any] | None = None,
    sequence: Callable[[int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run ``count`` designs back to back against ``loop``'s one target.

    ``graph``: capture the gradient step once (before design 0) and replay it for every
    design; the loop refuses a run that draws a parameter set per step, and says so.
    ``connect``: the connector context to open inside the capture stream.
    ``judge``: a model's own verdict on a finished trajectory (BindCraft's).
    ``target_sequence``: the target's one-letter sequence, for the structure files.
    ``validate``: BindCraft2's validation stage, called with ``(index, trajectory, loop, seed)`` for each
    design whose trajectory passed its verdict.
    ``sequence``: the hand-off to the MPNN stage (:mod:`foldjet.design.hallucination.handoff`), called with ``(index, payload)`` for each
    design whose trajectory passed its verdict, right after its payload is built (before the files are queued, so the stage and the
    writer work on the same values).
    Returns the summary rows, in design order.
    """
    seeding.seed_all(seeding.derive(seed, "process"))
    every = [(loop, connect), *lanes]
    if graph and count > 0:
        # one graph per (shape, dropout): BindCraft2's harden stage runs the trunk without
        # the dropout its first three stages use, and that is a different program
        variants: dict[bool, Any] = {}
        for stage in stages:
            if stage.kind == "gradient":
                variants.setdefault(
                    bool(loop.spec.stage_dropout and stage.dropout), stage
                )
        if not variants:
            variants[False] = stages[0]
        with phase("design.capture"):
            kwargs = {} if warmup is None else {"warmup": warmup}
            for each, each_connect in every:
                for index, (dropout, first) in enumerate(variants.items()):
                    each.dropout = dropout
                    # the first variant's eager warm-up step already made everything the
                    # step builds lazily (kernel modules, handles, weight forms); the other
                    # variant shares its parameters and connector, so a second eager step
                    # (seconds at L=512, the card idle) only repeats that
                    each.capture(
                        first,
                        first.values(0),
                        connect=each_connect,
                        **({**kwargs, "warmup": 0} if index else kwargs),
                    )
                each.dropout = False
                if each.spec.mutation_weighting and any(
                    s.kind == "semigreedy" for s in stages
                ):
                    each.capture_predict()
    rows: list[dict[str, Any]] = []
    width = len(every)
    for first_index in range(0, count, width):
        wave = list(range(first_index, min(first_index + width, count)))
        started = time.perf_counter()
        children = {i: seeding.derive(seed, "trajectory", i) for i in wave}
        with phase("design.restart"):
            for slot, i in enumerate(wave):
                every[slot][0].restart(children[i])
        t_restart = time.perf_counter()
        with phase("design.run"):
            if len(wave) == 1:
                trajectories = [every[0][0].run(stages)]
            else:
                trajectories = run_lockstep([every[s][0] for s in range(len(wave))], stages)
        t_run = time.perf_counter()
        for slot, i in enumerate(wave):
            owner = every[slot][0]
            trajectory = trajectories[slot]
            t_a = time.perf_counter()
            if judge is not None:
                with phase("design.judge"):
                    trajectory = judge(trajectory)
            t_judge = time.perf_counter()
            if validate is not None and not trajectory.failures:
                with phase("design.validate"):
                    validate(i, trajectory, owner, children[i])
            t_validate = time.perf_counter()
            with phase("design.payload"):
                row = _payload(
                    owner,
                    trajectory,
                    index=i,
                    seed=children[i],
                    seconds=time.perf_counter() - started,
                    stage_count=len({r.stage for r in trajectory.log}),
                    alphabet_complex=target_sequence,
                )
            t_payload = time.perf_counter()
            if sequence is not None:  # the hook keeps accepted designs only (handoff.sequence_handoff)
                with phase("design.sequence"):
                    sequence(i, row)
            with phase("design.submit"):
                writer.submit(i, row)
            if timings is not None:
                t_end = time.perf_counter()
                for key, value in (
                    ("restart", (t_restart - started) / len(wave)),
                    ("run", (t_run - t_restart) / len(wave)),
                    ("judge", t_judge - t_a),
                    # the validation stage is a whole second pass over a design
                    # (redesign, refolds, filters), so it is its own row and not
                    # part of writing the payload out
                    ("validate", t_validate - t_judge),
                    ("payload", t_payload - t_validate),
                    ("submit", t_end - t_payload),
                ):
                    timings[key] = timings.get(key, 0.0) + value
            rows.append({key: row[key] for key in _FIELDS})
            if on_design is not None:
                on_design(i, rows[-1])
    return rows
