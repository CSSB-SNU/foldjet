"""The shared base of the diffusion / flow structure generators: RFD4-Proteina, PXDesign, BoltzGen and AlphaProtein Novo.

What these models have in common is not their network but the statements around it, and those are written once here:

* the **design bucket** (:data:`BUCKET`, :func:`round_up`) and the plan that groups designs of one padded length
  (:func:`plan_designs`, :func:`group_by_bucket`);
* the **per-sample seeded streams** (:func:`sample_streams`): sample ``i`` of a run draws from a stream that is a function
  of ``(seed, i)`` and never of the batch it ran in (:mod:`foldjet.runtime.utils.seed`);
* the **graph-captured step loop** (:class:`StepGraph`): one step body, warmed up and captured through
  :func:`foldjet.models.design.shared.graphs.capture_step` (which is :func:`foldjet.models.execution.capture_graph`), replayed once per
  step, eager when there is no card;
* **progress and timing** (:func:`timed`): one ``<model>: <what> in <s> s`` line on stderr;
* **output writing** (:func:`write_design_cif`, :class:`DesignWriter`): the C-alpha mmCIF through :mod:`foldjet.data.structure`,
  written by a pair of threads while the card samples the next design;
* the **backend line** (:func:`announce_backends`, :func:`announced`): ``<model>: backends: ...; Triton: none`` before
  anything is timed, for the models that connect the engine under an upstream program (PXDesign, BoltzGen, RFD4).

What a model still supplies: its denoiser / network call and its conditioning (the ``body`` handed to :class:`StepGraph`,
the noise tensors it draws from :func:`sample_streams`), its schedule, and its own output format.

Adding a model to this family: build its step as a function of device buffers, wrap it in :class:`StepGraph`, draw its
noise from :func:`sample_streams`, pad to :func:`round_up`, say its backends with :func:`announce_backends`, time its
batches with :func:`timed`. A model that is run through an upstream program (a ``GenerationSpec``) gets the backend line
from :func:`announced` around the connector's ``enter``.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import sys
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from foldjet.models.design.shared import report
from foldjet.models.design.shared.connector import BUCKET, round_up, tight_rows
from foldjet.models.design.shared.residues import ATOM37, ATOM37_BACKBONE, ONE_TO_THREE
from foldjet.runtime.utils import seed as seeding

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from pathlib import Path

__all__ = [
    "BUCKET",
    "DesignWriter",
    "StepGraph",
    "announce_backends",
    "announced",
    "forget_announcements",
    "group_by_bucket",
    "plan_designs",
    "round_up",
    "sample_streams",
    "tight_rows",
    "timed",
    "write_design_cif",
]

# ----------------------------------------------------------------------------------------------------------- streams


def sample_streams(
    seed: int, indices: Iterable[int], device: torch.device | str, stream: object
) -> list[torch.Generator]:
    """One generator per sample: sample ``i`` is a function of ``(seed, i, stream)`` only, never of its batch."""
    return [
        seeding.sample_generator(seed, index, device, stream=stream)
        for index in indices
    ]


# --------------------------------------------------------------------------------------------------------- step graph


class StepGraph:
    """One step body replayed from a captured CUDA graph, or called eagerly (no card, or ``graph=False``).

    ``body`` reads and writes the model's static buffers (the state, the step counter, this step's noise row) and takes
    no arguments, so a replay is the step. The state changes at every replay, so a step loop is declared static for the WEIGHTS at most (``static="weights"``:
    the engine's weight packs are the eager ones); measured on AlphaProtein Novo and Genie 3 it changes nothing (no pack is re-run in a replay:
    1.0007x / 1.0001x), so the default is ``None`` (the scopes off). A model whose step reads nothing but conditioning that is fixed for the life
    of the graph passes ``static="inputs"`` (and calls :meth:`refresh` after refilling it); ``model`` names it for the ``design.static_models`` switches. :meth:`prepare` warms it up on a side stream and captures it
    (:func:`foldjet.models.design.shared.graphs.capture_step`); :meth:`run` replays it ``steps`` times.
    """

    def __init__(
        self,
        body: Callable[[], Any],
        *,
        device: torch.device,
        graph: bool = True,
        model: str = "",
        static: str | None = None,
    ) -> None:
        self.body = body
        self.model, self.static = model, static
        self.enabled = graph and device.type == "cuda"
        self.graph: torch.cuda.CUDAGraph | None = None

    @property
    def captured(self) -> bool:
        return self.graph is not None

    def prepare(self) -> None:
        """Warm the step up eagerly (cuBLAS handles, lazy kernels) and capture it; the caller restores its buffers after."""
        from foldjet.models.design.shared.graphs import (
            capture_step,
        )

        with torch.no_grad():
            self.graph, _ = capture_step(
                self.body, static=self.static, model=self.model
            )

    def refresh(self) -> int:
        """After the buffers the step reads (its conditioning / pair inputs) were refilled in place for a new batch: re-make the engine tables hoisted from them."""
        from foldjet.models.design.shared.graphs import refresh_static

        return 0 if self.graph is None else refresh_static(self.graph)

    def settle(self, load: Callable[[], Any]) -> None:
        """Load the buffers, capture the step on the first call (a capture leaves them moved on), load them again."""
        if self.enabled and not self.captured:
            load()
            self.prepare()
        load()

    def run(self, steps: int) -> None:
        """``steps`` steps: a replay each when captured, the eager body otherwise."""
        for _ in range(steps):
            if self.graph is not None:
                self.graph.replay()
            else:
                self.body()


# ---------------------------------------------------------------------------------------------------- progress / timing


@contextlib.contextmanager
def timed(model: str, what: str) -> Iterator[None]:
    """``<model>: <what> in <s> s`` on stderr when the block ends."""
    start = time.time()
    yield
    report.say(model, f"{what} in {time.time() - start:.1f} s")


# ------------------------------------------------------------------------------------------------------------- buckets


def plan_designs(
    *,
    num_designs: int,
    seed: int,
    binder_min_len: int,
    binder_max_len: int,
    target_len: int,
    bucket_size: int = BUCKET,
) -> list[tuple[int, int, int]]:
    """``(bucket_len, design_idx, binder_len)`` for every design, sorted by bucket so one graph serves it back to back.

    The binder length of design ``i`` is drawn from ``sample_seed(seed, i)``, so it does not depend on the other designs.
    """
    plan: list[tuple[int, int, int]] = []
    for index in range(num_designs):
        rng = seeding.numpy_generator(seeding.sample_seed(seed, index))
        binder_len = (
            binder_min_len
            if binder_min_len == binder_max_len
            else int(rng.integers(binder_min_len, binder_max_len + 1))
        )
        plan.append((round_up(target_len + binder_len, bucket_size), index, binder_len))
    plan.sort(key=lambda item: (item[0], item[1]))
    return plan


def group_by_bucket(
    plan: Sequence[tuple[int, int, int]], *, across_lengths: bool = False
) -> dict[tuple[int, int], list[int]]:
    """``{(bucket_len, binder_len): [design_idx, ...]}`` in plan order, for a backend that samples a group as one batch.

    ``across_lengths``: a backend that pads its designs to the bucket and masks them (Genie 3) batches every design of a bucket together; the key is ``(bucket_len, 0)``.
    """
    groups: dict[tuple[int, int], list[int]] = {}
    for bucket_len, design_idx, binder_len in plan:
        groups.setdefault((bucket_len, 0 if across_lengths else binder_len), []).append(
            design_idx
        )
    return groups


# ------------------------------------------------------------------------------------------------------ output writing

#: atom37 slots (N, CA, C, O) and their names / elements: what a design with all-atom coordinates writes (the residues' backbone, which is what the sequence stage reads back).
_BACKBONE = tuple((slot, ATOM37[slot], ATOM37[slot][0]) for slot in ATOM37_BACKBONE)


def write_design_cif(design: Any, path: Path) -> Path:
    """Write the design as mmCIF through FoldJet's own writer (:func:`foldjet.data.structure.write_cif`): the backbone atoms N, CA, C, O of every residue
    (those its ``atom37_mask`` holds) when the design carries atom37 coordinates, else its C-alpha trace.

    The backbone is what ``foldjet design sample`` reads back, so a design handed to the sequence stage in process (``structure_from_design``) and the
    file it writes give the stage the same input.
    """
    from foldjet.data.structure import build_atom_table, write_cif

    path.parent.mkdir(parents=True, exist_ok=True)
    full = design.coords_atom37 is not None and design.atom37_mask is not None
    n_res = design.coords_atom37.shape[0] if full else design.coords_ca.shape[0]
    seq = design.sequence if len(design.sequence) == n_res else ("G" * n_res)
    chains = np.asarray(
        design.chain_ids
        if design.chain_ids and len(design.chain_ids) == n_res
        else ["A"] * n_res
    )
    res_ids = np.asarray(
        design.residue_indices
        if design.residue_indices is not None and len(design.residue_indices) == n_res
        else np.arange(1, n_res + 1, dtype=np.int32),
        np.int32,
    )
    bfactors = np.asarray(
        design.plddt
        if design.plddt is not None and len(design.plddt) == n_res
        else np.full(n_res, 100.0, dtype=np.float32),
        np.float64,
    )
    names = np.array([ONE_TO_THREE.get(letter, "GLY") for letter in seq])
    if full:
        slots = [slot for slot, _, _ in _BACKBONE]
        held = np.asarray(design.atom37_mask, bool)[:, slots]  # [L, 4]
        residue = np.nonzero(held)[0]  # row-major: residue by residue, N, CA, C, O
        table = build_atom_table(
            coord=np.asarray(design.coords_atom37, np.float32)[:, slots][held].reshape(
                -1, 3
            ),
            chain_id=chains[residue],
            res_id=res_ids[residue],
            res_name=names[residue],
            atom_name=np.array([name for _, name, _ in _BACKBONE])[np.nonzero(held)[1]],
            element=np.array([element for _, _, element in _BACKBONE])[
                np.nonzero(held)[1]
            ],
            b_factor=bfactors[residue],
        )
    else:
        table = build_atom_table(
            coord=np.asarray(design.coords_ca, np.float32).reshape(-1, 3),
            chain_id=chains,
            res_id=res_ids,
            res_name=names,
            atom_name="CA",
            element="C",
            b_factor=bfactors,
        )
    return write_cif(path, table, block=str(design.design_id))


class DesignWriter:
    """Two threads that write designs to disk while the card samples the next ones; :meth:`paths` waits for all."""

    def __init__(self, write: Callable[[Any, Path], Path] = write_design_cif) -> None:
        self._write = write
        # imported here, before the card has work: left to the first writer thread the import (native libraries, ~0.2 s) holds the GIL while the next
        # batch is being prepared, and the card idles for as long
        from foldjet.data.structure import build_atom_table, write_cif  # noqa: F401

        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="foldjet-cif"
        )
        self._futures: list[concurrent.futures.Future[Path]] = []

    def __enter__(self) -> DesignWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self._pool.shutdown(wait=True)

    def submit(self, design: Any, path: Path) -> None:
        self._futures.append(self._pool.submit(self._write, design, path))

    def paths(self) -> list[Path]:
        return [future.result() for future in self._futures]


# ---------------------------------------------------------------------------------------------------------- backend line

_SAID: set[str] = set()


def forget_announcements() -> None:
    """A new command: its backend lines are printed again (:func:`announce_backends` prints each line once per command)."""
    _SAID.clear()


def announce_backends(
    model: str,
    parts: Mapping[str, str] | Iterable[str],
    backend: str | None = None,
    *,
    detail: str,
    triton_detail: str | None = None,
) -> None:
    """``<model>: backends: part=backend, ... (<detail>; Triton: none)``, once per command.

    ``parts``: the engine parts that connected, ``{part: backend}`` or names that all connected to ``backend``. A ``triton`` backend (the RTX 5090's) says so in the ``Triton:`` field
    (``triton_detail``) instead of ``none``: a Triton kernel in a run is never silent.
    """
    modules = (
        dict(parts)
        if isinstance(parts, Mapping)
        else dict.fromkeys(parts, backend or "none")
    )
    triton = (
        (triton_detail or "engine blocks of this card's measured backend")
        if "triton" in modules.values()
        else "none"
    )
    line = report.backends_line(model, modules, detail=detail, triton=triton)
    if line not in _SAID:
        _SAID.add(line)
        sys.stderr.write(line + "\n")


@contextlib.contextmanager
def announced(
    model: str,
    entered: contextlib.AbstractContextManager[Mapping[str, int]],
    backend: Callable[[], str],
    *,
    detail: str,
) -> Iterator[Mapping[str, int]]:
    """Enter a connector's context, then say which backend its parts connected to (``backend`` is read after the connection)."""
    with entered as moved:
        announce_backends(model, list(moved), backend(), detail=detail)
        yield moved
