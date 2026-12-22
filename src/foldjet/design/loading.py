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
import threading
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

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
            setattr(nn.init, name, lambda tensor, *args, **kwargs: tensor)  # noqa: ARG005
        with torch.device("meta"):
            yield
    finally:
        for name, function in saved.items():
            setattr(nn.init, name, function)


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
            torch.zeros(1, device=device)
            from foldjet_engine.kernels._device import card_supported  # noqa: PLC0415

            if not card_supported(device):
                return  # no prebuilt kernel image (sm120): the callers take the reference path
            for load in loaders:
                load()
        except Exception:  # noqa: BLE001, S110
            pass

    thread = threading.Thread(target=work, name="foldjet-warm-card", daemon=True)
    thread.start()
    return thread
