# ruff: noqa: E501
"""A generator followed by ProteinMPNN / LigandMPNN in ONE process, on the generator's card.

The two-command route is ``foldjet design generate ...`` (writes a structure file per design), then
``foldjet design sample ...`` (a second process: imports, a CUDA context, the checkpoint, then per backbone the file read, parse and
featurisation). This module is the other route, one shared implementation for every generator:

* :func:`structure_from_backbone` / :func:`structure_from_atom37` build the stage's input -- :class:`~foldjet.design.structure.Structure`,
  the object :func:`foldjet.design.mpnn.batch.sample_many` already consumes -- straight from the coordinates the generator holds
  (a tensor of the card or an array), never from a file;
* :class:`SequenceStage` loads the MPNN checkpoint once, in the generator's process, announces its backend
  (:func:`foldjet.design.mpnn.core.load_model`) and runs the *unchanged* batched sampler over whatever the generator yields, writing
  what ``design sample`` writes (:class:`foldjet.design.mpnn.run.SampleSink`: the same code, so the same bytes);
* :class:`BoundedWriter` is the pool that writes the generator's files (structure, FASTA, tables) while the card runs the next batch;
  it holds at most ``pending`` jobs, so memory stays flat whatever the run length.

**The contract of the hand-off (decided and tested, ``tests/design/test_fused.py``).** The two-command route reads the file the generator
wrote, and the file holds each coordinate as text with :data:`FILE_DECIMALS` decimals (PDB ``%8.3f``, mmCIF the same). The stage's
input is therefore *the file's value*, not the generator's float32: :func:`as_written` rounds each coordinate to the decimals the file
format keeps (round-half-even on the exact binary value, as the writer's ``printf`` does) and returns the float32 the reader gives back.
With that, every field of the :class:`Structure` the stage gets is **bit-identical** to ``read_structure(file)`` of the file the same
generator wrote (the test writes the file with FoldJet's own writer and compares ``array_equal`` field by field). Handing over the
unrounded float32 (``decimals=None``) is the alternative -- a hair closer to the generator's own numbers, but the sequences are then not
a function of the file on disk any more, so a user who re-runs ``design sample`` on the files would get different designs: not chosen.

The tensors are a few kilobytes per backbone (``4 x L x 3`` floats), so the hand-off does not keep them on the card: the batch's
coordinates come back in one device-to-host copy (none, when the generator has them on the host already, as AlphaProtein Novo's
postprocessing does) and the stage's own pinned upload sends them forward. What is removed is the file write on the critical path, the
second process, and the file read and parse; the device-side featuriser the brief allows is not needed because the encoder's inputs
*are* those four tensors -- the rest of the featuriser (decoding orders, noise, ligand atoms, masks) is seeded host work that is shared,
unchanged, with the file route.
"""

from __future__ import annotations

import dataclasses
import json
import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from foldjet.design.generation.sequence_base import SummaryTable
from foldjet.design.mpnn.settings import MpnnSettings as StageSettings
from foldjet.design.mpnn.settings import SettingsError
from foldjet.design.structure import ATOMIC_NUMBER, Structure, chain_order, renumbered

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

__all__ = [
    "FILE_DECIMALS",
    "UPSTREAM_DEFAULTS",
    "Ahead",
    "BoundedWriter",
    "Download",
    "SequenceStage",
    "SettingsError",
    "StageSettings",
    "as_written",
    "as_written_device",
    "fixed_entries",
    "structure_from_atom37",
    "structure_from_backbone",
    "structure_from_columns",
    "structure_from_design",
    "structure_from_trace",
]

#: Decimals of a coordinate in the structure files FoldJet's writers produce (PDB ``%8.3f``, mmCIF ``%.3f``).
FILE_DECIMALS = 3

#: atom37 slots of N, CA, C, O (``foldjet.design.apnovo.constants.ATOM37``; the AlphaFold ordering every atom37 user shares).
ATOM37_BACKBONE = (0, 1, 2, 4)

#: What each generator's own pipeline does after it (``~/design-refs/mpnn_handoff.md``): the defaults of ``--mpnn``. ``None`` entries
#: for a generator whose upstream has no MPNN stage (RFD4-Proteina co-designs the sequence): there the stage is our addition and
#: the ProteinMPNN defaults apply.
UPSTREAM_DEFAULTS: dict[str, dict[str, Any]] = {
    "pxdesign": {"model": "proteinmpnn", "variant": "v_48_020", "temperature": 0.0001, "num": 1, "omit": "XC", "note": "PXDesignBench: v_48_020, rm_aa C, T 1e-4"},
    "boltzgen": {"model": "proteinmpnn", "variant": "solublempnn_v_48_020", "temperature": 0.1, "num": 1, "omit": "X", "note": "SolubleMPNN, T 0.1, 1 sequence"},
    "apnovo": {"model": "ligandmpnn", "variant": "v_32_030_25", "temperature": 0.1, "num": 1, "omit": "X", "note": "run_ligandmpnn.py: T 0.1, 1 sequence, motif fixed"},
    "bindcraft": {"model": "proteinmpnn", "variant": "solublempnn_v_48_020", "temperature": 0.1, "num": 20, "omit": "XC", "fix_interface": 4.0, "interface": "atoms", "note": "BindCraft mpnn_gen_sequence: soluble v_48_020, T 0.1, 20 sampled, target + binder interface (heavy atoms <= 4 A) fixed, omit C; its keep 2 follows AlphaFold validation"},
    "bindcraft2": {"model": "proteinmpnn", "variant": "bindcraft2_negative_v_48_020.npz", "temperature": 0.1, "num": 10, "omit": "X", "fix_interface": 4.0, "interface": "atoms", "note": "BindCraft2 MPNN_stage: negative v_48_020, T 0.1, 10 candidates, binder residues within 4 A of the target held"},
    "mosaic": {"model": "proteinmpnn", "variant": "solublempnn_v_48_020", "temperature": 0.1, "num": 1, "omit": "XC", "note": "Mosaic boltzgen_pipeline example: SolubleMPNN, T 0.1, one sequence per backbone, C biased out (-1e6), target decoded first (the binder is the designed chain); a row for the port (kw-mos) to plug into the shared stage"},
    "colabdesign": {"model": "proteinmpnn", "variant": "v_48_020", "temperature": 0.1, "num": 8, "omit": "X", "note": "ColabDesign rf/designability_test.py: original weights (--use_soluble: soluble), mpnn_sampling_temp 0.1, num_seqs 8; a row for the port (kw-cdz) to plug into the shared stage"},
    "genie3": {"model": "proteinmpnn", "variant": "ca_v_48_020", "temperature": 0.1, "num": 8, "omit": "X", "note": "Genie 3 evaluation (ProteinMPNNWrapper): C-alpha-only v_48_020, T 0.1, 8 sequences, chain A, omit X"},
    "rfd4": {"model": "proteinmpnn", "variant": "v_48_020", "temperature": 0.1, "num": 1, "omit": "X", "note": "no upstream stage: ProteinMPNN defaults (ours)"},
}

_ONE_LETTER = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _host(value: Any, dtype: Any = None) -> np.ndarray:
    """``value`` as a numpy array: a tensor of the card is copied back (one copy), anything else is converted."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype)


def as_written_device(coordinates: Any, decimals: int | None = FILE_DECIMALS) -> Any:
    """:func:`as_written` on the card: the float32 tensor of the same values, no host copy.

    ``torch.round`` rounds half to even like ``np.rint``; the float32 -> float64 widening and the multiplication by ``10**decimals``
    are exact (24 + 20 bits < 53), so the rounded integer, the correctly rounded division and the cast to float32 are the host
    function's, value for value (negative zero kept). Tested against :func:`as_written` on ties, near ties, signed zeros and large values.
    """
    import torch  # noqa: PLC0415

    values = coordinates.detach().to(torch.float32)
    if decimals is None:
        return values
    scale = 10.0**decimals
    return (torch.round(values.double() * scale) / scale).to(torch.float32)


def as_written(coordinates: Any, decimals: int | None = FILE_DECIMALS) -> np.ndarray:
    """Return the float32 a structure file gives back for ``coordinates``: each value at ``decimals`` decimals, half to even.

    ``None`` leaves the values as they are. ``x * 10**d`` of a float32 is exact in float64 and ``rint`` rounds half to even on that exact
    value, which is what ``printf("%.3f")`` does; the division is the correctly rounded float64 nearest the decimal, i.e. what the parser
    reads, and the cast to float32 is the parser's.
    """
    values = _host(coordinates, np.float32)
    if decimals is None:
        return values
    scale = 10.0**decimals
    return (np.rint(values.astype(np.float64) * scale) / scale).astype(np.float32)


def structure_from_backbone(
    backbone: Any,
    *,
    chain_id: Any,
    residue_number: Any,
    sequence: str,
    residue_mask: Any = None,
    ligand_coordinates: Any = None,
    ligand_types: Any = None,
    decimals: int | None = FILE_DECIMALS,
    resident: bool = False,
) -> Structure:
    """Build the stage's input for one design from what the generator holds.

    ``backbone`` ``[L, 4, 3]`` N, CA, C, O (zero where an atom is absent); ``chain_id`` ``[L]`` the file's chain letters;
    ``residue_number`` ``[L]`` the file's residue numbers (a repeat is an insertion code, as in a file); ``sequence`` the one-letter
    residues (anything outside the twenty is ``X``, as the file reader names it); ``residue_mask`` ``[L]`` whether all four atoms exist
    (default: yes); ligand atoms as coordinates ``[A, 3]`` and atomic numbers ``[A]`` (hydrogens and unknown elements dropped, as the
    reader does). ``decimals``: see :func:`as_written`. ``resident``: ``backbone`` is a tensor on the card and stays there (rounded by
    :func:`as_written_device`; the structure has no host copy, :func:`foldjet.design.structure.host_backbone` makes one when something needs it).
    """
    on_card = resident and hasattr(backbone, "is_cuda") and backbone.is_cuda
    coordinates = as_written_device(backbone, decimals) if on_card else as_written(backbone, decimals)
    length = coordinates.shape[0]
    if len(sequence) != length:
        message = f"sequence of {len(sequence)} residues for a backbone of {length}"
        raise ValueError(message)
    chains = np.asarray(chain_id).astype(str)
    mask = np.ones(length, bool) if residue_mask is None else _host(residue_mask).astype(bool)
    types = np.zeros(0, np.int64) if ligand_types is None else _host(ligand_types, np.int64)
    ligand = np.zeros((0, 3), np.float32) if ligand_coordinates is None else as_written(ligand_coordinates, decimals)
    keep = types > 1  # no hydrogen, no unknown element
    return Structure(
        backbone=None if on_card else coordinates,
        device_backbone=coordinates if on_card else None,
        residue_mask=mask,
        residue_index=renumbered(_host(residue_number)),
        chain_index=chain_order(chains),
        chain_id=chains,
        sequence="".join(letter if letter in _ONE_LETTER else "X" for letter in sequence),
        ligand_coordinates=ligand[keep],
        ligand_types=types[keep],
    )


def structure_from_atom37(
    positions: Any,
    atom_mask: Any,
    *,
    chain_id: Any,
    residue_number: Any,
    sequence: str,
    ligand_coordinates: Any = None,
    ligand_elements: Iterable[str] = (),
    decimals: int | None = FILE_DECIMALS,
) -> Structure:
    """:func:`structure_from_backbone` for a generator that holds atom37 coordinates ``[L, 37, 3]`` and a mask ``[L, 37]``.

    A residue the file would not have (no CA) is dropped, as a reader drops it; a residue with a missing N, C or O is kept and masked.
    """
    atoms = _host(positions, np.float32)
    present = _host(atom_mask).astype(bool)[:, list(ATOM37_BACKBONE)]
    residues = present[:, 1]  # CA
    backbone = atoms[:, list(ATOM37_BACKBONE)] * present[..., None]
    chains = np.asarray(chain_id)
    numbers = _host(residue_number)
    return structure_from_backbone(
        backbone[residues],
        chain_id=chains[residues],
        residue_number=numbers[residues],
        sequence="".join(c for c, keep in zip(sequence, residues, strict=True) if keep),
        residue_mask=present[residues].all(1),
        ligand_coordinates=ligand_coordinates,
        ligand_types=[ATOMIC_NUMBER.get(str(e).upper(), 0) for e in ligand_elements] if ligand_coordinates is not None else None,
        decimals=decimals,
    )


class BoundedWriter:
    """A pool of writer threads that holds at most ``pending`` jobs: :meth:`submit` waits when they are all queued.

    The generator's file writing, the FASTA and the tables of the stage go through one of these, so they run beside the card (no CUDA in
    a worker) and a long run cannot pile up structures in memory. ``wait`` is the barrier; a failed job raises there.
    """

    def __init__(self, threads: int = 2, pending: int = 32, name: str = "foldjet-write") -> None:
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix=name)
        self._room = threading.Semaphore(pending)
        self._futures: list[Future] = []
        self.blocked = 0.0  # seconds a submit waited for room: the writers' lag, seen from the card's side

    def submit(self, function: Callable[..., Any], *arguments: Any) -> Future:
        """Queue ``function(*arguments)``; wait first while ``pending`` jobs are already queued."""
        started = time.perf_counter()
        self._room.acquire()
        self.blocked += time.perf_counter() - started
        future = self._pool.submit(function, *arguments)
        future.add_done_callback(lambda _: self._room.release())
        self._futures.append(future)
        return future

    def wait(self) -> None:
        """Wait for every queued job; a job that failed raises here."""
        for future in self._futures:
            future.result()
        self._futures.clear()

    def close(self) -> None:
        """Finish the queued jobs and stop the threads."""
        self._pool.shutdown(wait=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Ahead:
    """An iterator whose items are produced on a thread of their own, at most ``ahead`` items beyond the one the consumer holds.

    The generator's host work for batch k + 1 (features, uploads, the noise draw) runs beside the card while batch k is replayed, so the
    card never waits for the host between two batches. ``ahead`` bounds what is alive at once (one batch is a few GB of buffers): the
    producer needs a permit per item and the consumer gives one back each time it asks for the next. An error of the producer is raised
    in the consumer at the item it belongs to; :meth:`close` (or leaving the ``with``) stops the producer.
    """

    _END = object()

    def __init__(self, items: Iterable[Any], ahead: int = 1, name: str = "foldjet-ahead") -> None:
        self._items = iter(items)
        self._permits = threading.Semaphore(ahead + 1)
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._taken = False
        self._thread = threading.Thread(target=self._produce, name=name, daemon=True)
        self._thread.start()

    def _produce(self) -> None:
        try:
            while True:
                self._permits.acquire()
                if self._stop.is_set():
                    return
                try:
                    item = next(self._items)
                except StopIteration:
                    break
                self._queue.put((item, None))
        except BaseException as error:  # noqa: BLE001 -- re-raised by the consumer
            self._queue.put((None, error))
            return
        self._queue.put((self._END, None))

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> Any:
        if self._taken:
            self._permits.release()  # the consumer is done with the previous item: room for one more
        item, error = self._queue.get()
        if error is not None:
            raise error
        if item is self._END:
            self._taken = False
            raise StopIteration
        self._taken = True
        return item

    def close(self) -> None:
        """Stop producing (an item being built is finished first) and wait for the thread."""
        self._stop.set()
        self._permits.release()
        self._thread.join()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Download:
    """Tensors of the card on their way to the host: the copies are enqueued behind the work that produced them (pinned, not waited for) and :meth:`arrays` waits for them.

    What a blocking ``.cpu()`` does on the generator's thread -- it returns only when the card has drained -- the finishing thread does instead, so the thread that
    enqueues the next batch never stops for the previous one. The values are the ones ``.float().cpu().numpy()`` gives (floating tensors as float32, others as they are).
    """

    def __init__(self, *tensors: Any) -> None:
        import torch  # noqa: PLC0415

        self._host = []
        for x in tensors:
            x = x.float() if x.is_floating_point() else x  # noqa: PLW2901
            host = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
            host.copy_(x, non_blocking=True)
            self._host.append(host)
        self._event = torch.cuda.Event()
        self._event.record()

    def arrays(self) -> list[np.ndarray]:
        """Wait for the copies; the arrays."""
        self._event.synchronize()
        return [h.numpy() for h in self._host]


class _Pushed:
    """An iterator over a bounded queue: the stage's stream when the generator pushes (:meth:`SequenceStage.offer`)."""

    END = object()

    def __init__(self, depth: int) -> None:
        self.queue: queue.Queue = queue.Queue(maxsize=depth)

    def __iter__(self) -> Iterator[tuple]:
        while True:
            item = self.queue.get()
            if item is self.END:
                return
            yield item


#: Capabilities where the *fused* stage runs the MPNN family's portable Triton kernels although ``design sample`` (``mpnn_backend``) does
#: not: the H100 (sm_90). Measured there: 1.92x the pytorch reference on 768 designs, log-probabilities as close to fp32 as the reference is.
_FUSED_TRITON_CAPABILITIES = {(9, 0)}


def stage_backend_for_capability(capability: tuple[int, int] | None) -> str:
    """Return the fused stage's MPNN backend.

    ``triton`` on the H100 (portable kernels, no TMA) and wherever ``mpnn_backend`` says so.
    """
    from foldjet.design.mpnn_backend import mpnn_backend_for_capability  # noqa: PLC0415

    return "triton" if capability in _FUSED_TRITON_CAPABILITIES else mpnn_backend_for_capability(capability)


def stage_backend(device: Any) -> str:
    """:func:`stage_backend_for_capability` of ``device`` (``pytorch`` off CUDA)."""
    import torch  # noqa: PLC0415

    device = torch.device(device)
    return stage_backend_for_capability(torch.cuda.get_device_capability(device) if device.type == "cuda" else None)


class SequenceStage:
    """MPNN over the designs a generator hands over, in the generator's process and on its card.

    Pull form (the generator is a Python generator of ``(name, Structure[, Options])``, the stage consumes it on the calling thread, so
    the generator's next batch runs while the card still decodes the previous group)::

        stage = SequenceStage(checkpoint, out_dir, ...)
        report = stage.run(designs())

    Push form (the generator's own loop calls the stage, which runs on a thread of its own)::

        stage.start(); stage.offer(name, structure) ...; report = stage.finish()

    In both, the sampler is :func:`foldjet.design.mpnn.batch.sample_many` unchanged -- its grouping by bucket, its seeds
    (``backbone_seed(seed, name)``), its CUDA-graph decoding -- and the files are :class:`~foldjet.design.mpnn.run.SampleSink`'s, so for the
    same ``name`` and structure they are the bytes ``design sample`` writes. ``name`` must be what the file route's stem would be.
    """

    def __init__(
        self,
        checkpoint: Path | None,
        out_dir: Path,
        *,
        tables_dir: Path | None = None,
        seed: int = 0,
        num: int = 1,
        temperature: float = 0.1,
        chains: tuple[str, ...] = (),
        fixed: tuple[str, ...] = (),
        omit: str = "X",
        amino_acids: dict[str, float] | None = None,
        batch: int = 0,
        items: int = 0,
        argmax: bool = False,
        graph: bool = True,
        precision: str = "bf16",
        backend: str | None = None,
        device: str = "cuda",
        writer: BoundedWriter | None = None,
        depth: int = 64,
        source: Callable[[str], object] = lambda _: "in-process",
        model: Any = None,
        summary: Path | None = None,
        redesigned: tuple[str, ...] = (),
        fix_interface: float = 0.0,
        interface: str = "cbeta",
        ligand: bool = True,
        writer_threads: int | None = None,
        writer_pending: int | None = None,
        record: dict[str, Any] | None = None,
    ) -> None:

        from foldjet.design.inputs import Options  # noqa: PLC0415
        from foldjet.design.mpnn import core as mpnn  # noqa: PLC0415
        from foldjet.design.mpnn import run as mpnn_run  # noqa: PLC0415

        self._layer = {"ligand": ligand, "redesign": tuple(redesigned), "fix_interface": fix_interface, "interface": interface, "chains": tuple(chains)}
        self.record = record  # the effective settings (``MpnnSettings.record()``), written next to the summary and in the report
        self.settings: dict[str, Any] = {
            "seed": seed, "sequences": num, "temperature": temperature, "designed_chains": chains, "fixed": fixed, "omit": omit,
            "amino_acids": amino_acids or None, "batch": batch, "items": items, "argmax": argmax, "graph": graph, "precision": precision,
            "probabilities": tables_dir is not None,
        }  # fmt: skip
        started = time.perf_counter()
        self.backend = backend or stage_backend(device)
        self.model = model if model is not None else mpnn.load_model(checkpoint, backend=self.backend, device=device)
        self.load_seconds = time.perf_counter() - started
        out_dir.mkdir(parents=True, exist_ok=True)
        if tables_dir:
            tables_dir.mkdir(parents=True, exist_ok=True)
        self._own_writer = writer is None
        self.writer = writer or BoundedWriter(writer_threads or 1, writer_pending or depth, "foldjet-sequence")
        self.options: dict[str, Options] = defaultdict(Options)
        self.where: dict[int, object] = {}  # the summary's ``path`` column: the file route says where the structure was read from
        if record is not None:
            (out_dir / "mpnn_settings.json").write_text(json.dumps(record, indent=2) + "\n")
        self.table = SummaryTable(summary or out_dir / "summary.tsv", mpnn_run.SAMPLE_COLUMNS, append=False)
        self.sink = mpnn_run.SampleSink(
            self.table, self.writer, out_dir=out_dir, tables_dir=tables_dir, temperature=temperature,
            options=self.options, where=self.where,
        )  # fmt: skip
        self.out_dir = out_dir
        self.source = source
        self.paths: dict[str, object] = {}  # a generator's hook may record the file it wrote for a design: the summary's ``path`` column
        self.capture: dict[str, Structure] | None = None  # set to a dict to keep every structure handed in (the hand-off checks)
        self.timing: Any = None
        self._pushed: _Pushed | None = None
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._depth = depth
        self._started = time.perf_counter()

    @classmethod
    def from_settings(cls, settings: Any = None, *, generator: str | None = None, out_dir: Path | None = None, seed: int = 0, **extra: Any) -> Self:
        """Return the stage of a settings mapping / file / ``MpnnSettings``.

        This is the Python twin of ``--mpnn`` and ``--mpnn-config``.

        ``settings``: ``{key: value}`` with the keys of :data:`foldjet.design.mpnn.settings.SETTINGS` (``model``, ``variant``, ``checkpoint``, ``num``,
        ``temperature``, ``chains``, ``fix``, ``redesign``, ``fix_interface``, ``omit``, ``bias``, ``ligand``, ``seed``, ``batch``, ``items``,
        ``argmax``, ``graph``, ``backend``, ``precision``, ``device``, ``out``, ``tables``, ``summary``, ``writer_threads``, ``queue``), or a path of a
        .yaml / .toml / .json file with them. ``generator`` names the generator whose upstream defaults fill what is left out
        (``UPSTREAM_DEFAULTS``); ``seed`` is that generator's seed (the MPNN seed unless ``settings`` has its own). All problems are raised together as
        :class:`~foldjet.design.mpnn.settings.SettingsError` (its ``errors`` list). ``extra``: further :class:`SequenceStage` keywords (``writer``, ``source``, ...).
        """
        from foldjet.design.mpnn import settings as mpnn_settings  # noqa: PLC0415

        if isinstance(settings, mpnn_settings.MpnnSettings):
            resolved = settings
        else:
            file = settings if isinstance(settings, str | Path) else None
            mapping = None if file is not None else settings
            resolved = mpnn_settings.resolve(mapping, file=file, upstream=UPSTREAM_DEFAULTS.get(generator or ""))
        resolved = mpnn_settings.locate(resolved)
        if resolved.out is None and out_dir is not None:
            resolved = dataclasses.replace(resolved, out=out_dir)
        if resolved.out is None:
            raise mpnn_settings.SettingsError(["out: the directory for the sequences is not set"])
        keywords = resolved.stage_keywords(seed)
        keywords.pop("fix_motif")
        stage = stage_class(keywords) if cls is SequenceStage else cls
        return stage(**{**keywords, **extra})

    @classmethod
    def from_keywords(cls, settings: dict[str, Any]) -> Self:
        """Return the stage of the keywords ``MpnnSettings.stage_keywords`` made (``fix_motif`` is apnovo's and not a keyword here)."""
        return cls(**{key: value for key, value in settings.items() if key != "fix_motif"})

    # ------------------------------------------------------------------------------------------------ pull form

    def run(self, designs: Iterable[tuple]) -> dict[str, object]:
        """Sample every ``(name, structure[, options])`` of ``designs`` (consumed lazily) and finish the files."""
        from foldjet.design.mpnn import settings as mpnn_settings  # noqa: PLC0415

        def stream() -> Iterator[tuple[int, str, Structure]]:
            for index, item in enumerate(designs):
                name, structure = item[0], item[1]
                if len(item) > 2:  # noqa: PLR2004 -- the optional per-design Options
                    self.options[name] = item[2]
                refined = mpnn_settings.layer_options(self.options[name], structure, **self._layer)  # the run's per-design settings under the design's own
                if refined is not self.options[name]:
                    self.options[name] = refined
                self.where[index] = self.paths.get(name) or self.source(name)
                if self.capture is not None:
                    self.capture[name] = structure
                yield index, name, structure

        try:
            self.timing = self._sample(stream())
            self.sink.wait()
        finally:
            self.table.close()
            if self._own_writer:
                self.writer.close()
        return self.report()

    def _sample(self, stream: Iterator[tuple[int, str, Structure]]) -> Any:  # noqa: ANN401
        """Sample the stream into the sink with the sampler of the model the stage runs (MPNN here; :class:`foldjet.design.caliby.run.CalibyStage` overrides)."""
        from foldjet.design.mpnn import batch as mpnn_batch  # noqa: PLC0415

        return mpnn_batch.sample_many(self.model, stream, self.sink, options=self.options, **self.settings)

    # ------------------------------------------------------------------------------------------------ push form

    def start(self) -> None:
        """Run the stage on a thread: :meth:`offer` feeds it. Graph capture inside is thread-local (``capture_graph``'s default)."""
        pushed = self._pushed = _Pushed(self._depth)

        def work() -> None:
            try:
                self.run(pushed)
            except BaseException as error:  # noqa: BLE001 -- re-raised by finish()
                self._error = error
                while pushed.queue.get() is not pushed.END:  # keep draining so offer() never blocks on a dead stage
                    pass

        self._thread = threading.Thread(target=work, name="foldjet-mpnn-stage", daemon=True)
        self._thread.start()

    def offer(self, name: str, structure: Structure, options: Any = None) -> None:
        """Hand a design to the running stage; waits while ``depth`` designs are queued (the stage's back-pressure on the generator)."""
        self._pushed.queue.put((name, structure) if options is None else (name, structure, options))  # type: ignore[union-attr]

    def finish(self) -> dict[str, object]:
        """No more designs: wait for the stage and its files; the stage's report (raises what the stage raised)."""
        self._pushed.queue.put(_Pushed.END)  # type: ignore[union-attr]
        self._thread.join()  # type: ignore[union-attr]
        if self._error is not None:
            raise self._error
        return self.report()

    def report(self) -> dict[str, object]:
        """Return counts, the checkpoint load, the writers' back-pressure and the sampler's timing."""
        wall = time.perf_counter() - self._started
        return {
            **({"mpnn_settings": self.record} if self.record is not None else {}),
            "model": type(self.model).__name__,
            "backend": self.backend,
            "done": self.sink.ok,
            "failed": self.sink.failures,
            "model_load_seconds": round(self.load_seconds, 3),
            "writer_blocked_seconds": round(self.writer.blocked, 3),
            "seconds": round(wall, 3),
            "timing": self.timing.as_dict() if self.timing is not None else {},
        }


def stage_class(keywords: Any) -> type[SequenceStage]:  # noqa: ANN401
    """The stage of these keywords: Caliby's (:class:`foldjet.design.caliby.run.CalibyStage`) when they carry its settings, else the MPNN stage."""
    if "caliby" in keywords:
        from foldjet.design.caliby.run import CalibyStage  # noqa: PLC0415

        return CalibyStage
    return SequenceStage

def fixed_entries(structure: Structure, fixed: Any) -> tuple[str, ...]:
    """``CHAIN:n,n,...`` entries (the ``--fix`` / manifest spelling) for the residues of ``structure`` that ``fixed`` ``[L]`` marks."""
    mask = _host(fixed).astype(bool)
    entries = []
    for chain in dict.fromkeys(structure.chain_id):
        numbers = structure.residue_index[mask & (structure.chain_id == chain)]
        if len(numbers):
            entries.append(f"{chain}:{','.join(str(int(n)) for n in numbers)}")
    return tuple(entries)


def structure_from_design(design: Any, decimals: int | None = FILE_DECIMALS) -> Structure:
    """Build the stage's input from a ``generation.native.GeneratedDesign`` that carries atom37 coordinates (``coords_atom37`` and ``atom37_mask``).

    The generic hand-off of every native ``DesignBackend`` that holds all-atom coordinates; a backend that returns the C-alpha trace only
    (``coords_ca``, RFD4's native path) has no N, C or O for MPNN and is refused.
    """
    if design.coords_atom37 is None or design.atom37_mask is None:
        return structure_from_trace(design, decimals)
    count = len(design.coords_atom37)
    return structure_from_atom37(
        design.coords_atom37, design.atom37_mask,
        chain_id=np.asarray(design.chain_ids or ["A"] * count),
        residue_number=design.residue_indices if design.residue_indices is not None else np.arange(1, count + 1),
        sequence=design.sequence if len(design.sequence) == count else "G" * count,
        decimals=decimals,
    )  # fmt: skip


def structure_from_trace(design: Any, decimals: int | None = FILE_DECIMALS) -> Structure:
    """Build the stage's input from a design that holds a C-alpha trace only (Genie 3, the native RFD4): what the writer's CA-only mmCIF gives back.

    The backbone has the C-alpha in slot 1 and zeros elsewhere; every residue counts (the file route's reader takes the C-alpha for the residue when a file
    holds no N, C or O: :func:`foldjet.design.structure.structure_from_atoms`), so only a C-alpha-only MPNN checkpoint (``ca_v_48_020``) accepts it.
    Residue names are the writer's: the design's letter, ``G`` for anything it has no name for.
    """
    from foldjet.design.generation.sampler_base import _AA1_TO_AA3 as AA1_TO_AA3  # noqa: PLC0415, PLC2701

    count = len(design.coords_ca)
    backbone = np.zeros((count, 4, 3), np.float32)
    backbone[:, 1] = _host(design.coords_ca, np.float32)
    letters = design.sequence if len(design.sequence) == count else "G" * count
    return structure_from_backbone(
        backbone,
        chain_id=np.asarray(design.chain_ids if design.chain_ids and len(design.chain_ids) == count else ["A"] * count),
        residue_number=design.residue_indices if design.residue_indices is not None and len(design.residue_indices) == count else np.arange(1, count + 1),
        sequence="".join(c if c in AA1_TO_AA3 else "G" for c in letters),
        decimals=decimals,
    )


def structure_from_columns(
    coord: Any,
    *,
    chain_id: Any,
    res_id: Any,
    res_name: Any,
    atom_name: Any,
    element: Any,
    hetero: Any = False,
    ins_code: Any = "",
    occupancy: Any = 1.0,
    chains: tuple[str, ...] = (),
    decimals: int | None = FILE_DECIMALS,
) -> Structure:
    """Build the stage's input from the columns of a generator's all-atom array (PXDesign's and RFD4's atom arrays).

    The same function as the file route's, :func:`foldjet.design.structure.structure_from_atoms`, on the table the generator's file would
    hold: coordinates as written (:func:`as_written`), the generator's own atom names, residue names, chain letters and numbers.
    """
    from foldjet.design.structure import structure_from_atoms  # noqa: PLC0415
    from foldjet.structure import build_atom_table  # noqa: PLC0415

    table = build_atom_table(
        coord=as_written(coord, decimals), chain_id=np.asarray(chain_id).astype(str), res_id=np.asarray(res_id, np.int32),
        res_name=np.asarray(res_name).astype(str), atom_name=np.asarray(atom_name).astype(str), element=np.asarray(element).astype(str),
        hetero=hetero, ins_code=ins_code, occupancy=occupancy,
    )  # fmt: skip
    return structure_from_atoms(table, chains)
