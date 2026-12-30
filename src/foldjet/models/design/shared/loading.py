"""Start-up helpers shared by the design models that load a checkpoint (ESM3, ESM-IF1).

Two first-use costs of every such command are taken off its critical path here:

* :func:`meta_build` builds a network that is about to receive all of its values
  from a checkpoint without drawing any: on a meta tensor ``nn.init.normal_``
  (``nn.Embedding``) runs torch's Python reference implementation, which imports
  ``torch._dynamo``, ``torch._inductor``, ``torch.distributed.tensor`` and
  ``sympy`` -- 1.0 s of a command that never compiles anything;
* :func:`warm_the_card` creates the CUDA context (0.5-0.6 s) and loads the engine
  kernels' libraries on a thread, while the main thread builds the network and
  reads the checkpoint (file reads and ``Tensor.to`` release the GIL).

Neither computes anything, so no output and no random stream can change.
"""

from __future__ import annotations

import contextlib
import os
import threading
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

#: The ``torch.nn.init`` functions that draw from the global stream and write into a parameter or a persistent buffer: the ones a model
#: whose weights a strict checkpoint load replaces does not need to run (RFD4's and PXDesign's ``undrawn_weights``). The deterministic fills
#: (``zeros_``, ``ones_``, ``constant_``) cost nothing and are not here.
INIT_DRAWS = (
    "kaiming_uniform_",
    "kaiming_normal_",
    "xavier_uniform_",
    "xavier_normal_",
    "normal_",
    "uniform_",
)

_RANDOM_INITIALISERS = (
    "normal_",
    "trunc_normal_",
    "uniform_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "xavier_uniform_",
    "xavier_normal_",
)


@contextlib.contextmanager
def meta_build() -> Iterator[None]:
    """``torch.device("meta")`` with the random initialisers off.

    The network gets its shapes here and its values from the checkpoint
    (``load_state_dict(..., assign=True)``).
    """
    saved = {name: getattr(nn.init, name) for name in _RANDOM_INITIALISERS}
    try:
        for name in saved:
            setattr(nn.init, name, lambda tensor, *args, **kwargs: tensor)
        with torch.device("meta"):
            yield
    finally:
        for name, function in saved.items():
            setattr(nn.init, name, function)


def read_state(path: str | os.PathLike[str], **options: Any) -> Any:
    """``torch.load(path, map_location="cpu", weights_only=True)``, memory-mapped when the file allows it.

    The pages go straight to the card with the copy that follows (no second host copy of a multi-GB checkpoint), and it is safe from a thread
    while the card is busy. A checkpoint in the legacy (non-zip) format cannot be mapped and is read the plain way.
    """
    try:
        return torch.load(
            path, map_location="cpu", weights_only=True, mmap=True, **options
        )
    except RuntimeError:
        return torch.load(path, map_location="cpu", weights_only=True, **options)


@contextlib.contextmanager
def mmap_torch_load() -> Iterator[None]:
    """Inside, every ``torch.load`` of a file path (an upstream's, which this code does not call) is tried with ``mmap=True`` first."""
    orig_load = torch.load

    def fast_load(f: Any, *args: Any, **kwargs: Any) -> Any:
        if "mmap" not in kwargs and isinstance(f, (str, os.PathLike)):
            try:
                return orig_load(f, *args, mmap=True, **kwargs)
            except Exception:  # noqa: BLE001, S110
                pass
        return orig_load(f, *args, **kwargs)

    torch.load = fast_load
    try:
        yield
    finally:
        torch.load = orig_load


def create_cuda_context(device: str | torch.device = "cuda") -> None:
    """Create the primary CUDA context now (driver init, the context, torch's allocator): the one statement every warm-up thread starts with."""
    torch.zeros(1, device=device)


def warm_cublas(device: str | torch.device) -> None:
    """Load cuBLAS with one matmul (a loader for :func:`warm_the_card`); it draws from the device's default generator, as the hallucination runner always did."""
    a = torch.randn(256, 256, device=device)
    (a @ a).sum().item()


def warm_the_card(
    device: str | torch.device, *loaders: Callable[[], object]
) -> threading.Thread | None:
    """Create the CUDA context, then call ``loaders``, on a thread; None for a CPU run.

    Each loader loads one engine extension. The main thread's first card call
    waits for the context under torch's lazy-initialisation lock, so it needs no
    signal; ``join`` the thread before anything that must not race the loaders.
    A failure on the thread is left for the main thread to meet where it first
    needs the card or the library (a warm-up must never be the reason a command
    fails).
    """
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return None

    def work() -> None:
        try:
            create_cuda_context(device)
            from foldjet_engine.kernels._device import card_supported

            if not card_supported(device):
                return  # no prebuilt kernel image (sm120): the callers take the reference path
            for load in loaders:
                load()
        except Exception:  # noqa: BLE001, S110
            pass

    thread = threading.Thread(target=work, name="foldjet-warm-card", daemon=True)
    thread.start()
    return thread


def warm_first_step(device: str | torch.device) -> threading.Thread | None:
    """Start the first decoding step's one-off work behind the host's, or None for a CPU run.

    A captured decoding step pays about 0.26 s the first time in a process, and almost none of it is the sampler:
    modules Triton and torch import on demand inside the capture (0.094 s), cuBLAS choosing an algorithm for each of the
    step's GEMM shapes (0.048 s), and the process's first ``embedding`` (0.027 s), ``multinomial`` (0.024 s) and
    ``softmax``. The host meanwhile has to load the checkpoint and read the structure whatever happens, so the two are
    run together: measured 0.712 -> 0.615 s from the first call to the end of a 32-sequence ``generate`` at 68
    residues, and 3.556 -> 3.454 s at 3576 (RTX 5090), about 0.1 s either way.

    What does NOT transfer is said rather than hidden: a cuBLAS handle is per thread in torch, so the ``linear`` here
    warms this thread's and not the caller's; it is kept because the module load and the algorithm cache behind it are
    per context. Python imports hold the GIL, so the overlap is only as good as the host work's own GIL-releasing
    (``read_structure`` is numpy, ``torch.load`` is I/O).

    Nothing here draws from the default CUDA generator -- ``multinomial`` is given its own -- so no sampling stream
    moves, and a failure is swallowed: a warm-up must never be the reason a command fails.

    What is deliberately NOT warmed here is the engine's launch tables. The first launch of each kernel family
    JSON-decodes one file: 2 ms on a local disk, but **139 ms** on the A5000 box, whose home is NFS. Reading them from
    this thread moved the median 68-residue command by 22 ms there and by nothing on the 5090, because a JSON decode is
    Python holding the GIL and the host work it would hide behind needs the same GIL. Measured and dropped, rather than
    carried.
    """
    from foldjet.runtime.utils import seed as seeding

    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return None

    def warm() -> None:
        try:
            with torch.no_grad():
                create_cuda_context(device)
                width, rows, vocabulary = 128, 8, 21
                nodes = torch.zeros((rows, width), device=device)
                torch.nn.functional.linear(
                    nodes, torch.zeros((width, width), device=device)
                )
                torch.embedding(
                    torch.zeros((vocabulary, width), device=device),
                    torch.zeros(rows, dtype=torch.long, device=device),
                )
                drawn = torch.full((rows, vocabulary), 1.0 / vocabulary, device=device)
                torch.softmax(drawn, dim=-1)
                torch.multinomial(
                    drawn, 1, generator=seeding.sample_generator(0, 0, device)
                )
            torch.cuda.synchronize()
        except RuntimeError:  # pragma: no cover - a warm-up never fails a command
            return

    thread = threading.Thread(target=warm, name="foldjet-warm", daemon=True)
    thread.start()
    return thread
