# ruff: noqa: E501, D401, FBT003
"""One seed contract for every ``foldjet design`` command.

The contract is written out in ``docs/guides/DESIGN_SEED.md``; this module is the whole
function surface it needs, and nothing else in the design code should touch a global
generator's seed directly:

``derive(seed, *keys)``
    A child seed, a pure function of the run seed and a path of keys
    (``derive(0, "sample", 3)``). Stable across processes, Python versions and
    machines -- it is a hash, not ``hash()``.
``seed_everything(seed)``
    Every RNG family a design run reads, set from one integer: Python's ``random``,
    NumPy's legacy global generator, torch's CPU generator and every CUDA device's
    (including the Philox state a captured CUDA graph reads on replay).
``fork_rng(seed=None)``
    A context in which all of that state is saved first and put back afterwards.
    Construction (building a network, initialising a throw-away weight) runs inside
    one, so it never consumes the stream a run's seed defines.
``sample_seed(seed, index)`` / ``sample_generator`` / ``sample_noise``
    The per-sample derivation: sample ``i`` of a run draws from a stream that is a
    function of ``(seed, i)`` only, never of how many samples the run asked for.
``deterministic()``
    The opt-in switch that trades speed for bit-reproducibility of kernels whose
    reductions are atomic.

Nothing here imports torch or NumPy at import time, so ``foldjet design --help`` stays
cheap.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import random
import struct
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import torch

__all__ = [
    "SEED_LIMIT",
    "derive",
    "deterministic",
    "fork_rng",
    "sample_generator",
    "sample_gumbel",
    "sample_noise",
    "sample_seed",
    "seeded_default_rng",
    "seed_everything",
]

#: Child seeds are below this, so one fits NumPy's legacy ``seed`` (32 bit) as well as
#: torch's and Python's.
SEED_LIMIT = 2**32


def _encode(key: object) -> bytes:
    """A canonical, type-tagged encoding, so ``1`` and ``"1"`` are different keys."""
    if isinstance(key, bool):
        return b"b" + (b"1" if key else b"0")
    if isinstance(key, int):
        return b"i" + str(key).encode()
    if isinstance(key, str):
        return b"s" + key.encode()
    if isinstance(key, float):
        return b"f" + struct.pack(">d", key)
    if isinstance(key, bytes):
        return b"y" + key
    message = f"a seed key is an int, str, float or bytes, not {type(key).__name__}"
    raise TypeError(message)


def derive(seed: int, *keys: object) -> int:
    """The child of ``seed`` named by ``keys``, in ``[0, 2**32)``.

    ``derive(s)`` is not ``s``: even the empty path is hashed, so a run's own seed is
    never reused verbatim as a child. Different paths give independent-looking
    values, and the same path gives the same value in every process on every machine.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        message = f"a seed is an int, not {type(seed).__name__}"
        raise TypeError(message)
    digest = hashlib.sha256()
    digest.update(b"foldjet.design.seed.v1")
    digest.update(_encode(int(seed)))
    for key in keys:
        digest.update(b"\x00")
        digest.update(_encode(key))
    return int.from_bytes(digest.digest()[:8], "big") % SEED_LIMIT


def seed_everything(seed: int) -> None:
    """Set every RNG family from ``seed`` (a child, as ``derive`` makes them, or the run's).

    Python, NumPy's global (legacy) generator, torch's CPU generator and every CUDA
    device's. ``torch.cuda.manual_seed_all`` also resets the Philox offset a captured
    CUDA graph reads at replay, so seeding AFTER a capture restarts the graph's random
    stream: the first replay after the call is the first replay of the seed. (A graph
    advances the offset by what it drew on every replay; that is verified in
    ``tests/design/test_seeding.py``.) NumPy is seeded only if it is imported already
    -- a run that never imported it has no NumPy stream to set.
    """
    import sys  # noqa: PLC0415

    import torch  # noqa: PLC0415

    value = int(seed) % SEED_LIMIT
    random.seed(value)
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        numpy.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


@contextlib.contextmanager
def fork_rng(
    seed: int | None = None, *, devices: Sequence[int] | None = None
) -> Iterator[None]:
    """Run a block, then put every RNG family back as it was.

    ``seed`` seeds the block (``seed_everything``); ``None`` leaves the streams where
    they are for the block's own use. Either way the block's draws do not move the
    stream outside it -- which is what makes construction free: a model built inside
    ``fork_rng()`` leaves the run's seeded stream exactly where ``seed_everything``
    put it, however many weights the build throws away. ``devices`` defaults to every
    visible CUDA device (torch's ``fork_rng`` default; its warning is silenced, the
    cost of saving one state a device being small next to a build).
    """
    import sys  # noqa: PLC0415
    import warnings  # noqa: PLC0415

    import torch  # noqa: PLC0415

    py_state = random.getstate()
    numpy = sys.modules.get("numpy")
    np_state = numpy.random.get_state() if numpy is not None else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kwargs: dict[str, Any] = {} if devices is None else {"devices": list(devices)}
        with torch.random.fork_rng(**kwargs):
            if seed is not None:
                seed_everything(seed)
            try:
                yield
            finally:
                random.setstate(py_state)
                if numpy is not None and np_state is not None:
                    numpy.random.set_state(np_state)


def sample_seed(seed: int, index: int) -> int:
    """The seed of sample ``index`` of a run: a function of ``(seed, index)`` only."""
    return derive(seed, "sample", int(index))


def sample_generator(
    seed: int, index: int, device: str | torch.device = "cpu"
) -> torch.Generator:
    """A generator private to sample ``index``, for models that take a ``generator``."""
    import torch  # noqa: PLC0415

    return torch.Generator(device=device).manual_seed(sample_seed(seed, index))


def sample_noise(
    seed: int,
    indices: Sequence[int],
    shape: Sequence[int],
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    stream: str = "noise",
) -> torch.Tensor:
    """Standard-normal noise, ``[len(indices), *shape]``, row ``i`` owned by sample ``indices[i]``.

    Each row is drawn from its own generator, ``derive(seed, "sample", index, stream)``,
    so a row does not depend on the other rows or on how many there are: a run of
    ``N_sample = 1`` and one of ``N_sample = 16`` hold the same first row. Drawing the
    whole ``[N, ...]`` block from one generator -- what a batched ``torch.randn`` does --
    does not in general have that property (nothing promises that row 0 of ``randn(16, ...)``
    is row 0 of ``randn(1, ...)``, least of all on CUDA). The draw is made on the CPU and
    moved, so a row is also the same on every device.
    """
    import torch  # noqa: PLC0415

    rows = []
    for index in indices:
        generator = torch.Generator().manual_seed(
            derive(seed, "sample", int(index), stream)
        )
        rows.append(torch.randn(*shape, generator=generator, dtype=torch.float32))
    out = torch.stack(rows)
    return out.to(device=device, dtype=dtype or out.dtype)


@contextlib.contextmanager
def deterministic(enabled: bool = True) -> Iterator[None]:  # noqa: FBT001, FBT002
    """Opt in to kernels whose result does not depend on thread scheduling.

    Sets torch's deterministic mode (``warn_only``: an op with no deterministic variant
    warns instead of failing) and the cuBLAS workspace variable it needs. It does NOT
    change the engine's own CUDA kernels; a kernel that reduces with ``atomicAdd``
    stays non-deterministic until its owner gives it a fixed-order path, and
    ``docs/guides/DESIGN_SEED.md`` lists which those are.
    """
    import torch  # noqa: PLC0415

    if not enabled:
        yield
        return
    before = torch.are_deterministic_algorithms_enabled()
    warn_before = torch.is_deterministic_algorithms_warn_only_enabled()
    variable = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before, warn_only=warn_before)
        if variable is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def sample_gumbel(
    seed: int,
    indices: Sequence[int],
    shape: Sequence[int],
    *,
    device: str | torch.device = "cpu",
    stream: str = "draw",
) -> torch.Tensor:
    """Gumbel(0, 1) noise, ``[len(indices), *shape]``, row ``i`` owned by sample ``indices[i]``.

    ``argmax(logits + gumbel)`` is a draw from ``softmax(logits)``, the same
    distribution ``torch.multinomial`` samples, but with the randomness handed in as
    a tensor: a CUDA-graph replay then reads its draws from a buffer instead of from
    the generator's moving Philox offset, and a sample's draws do not depend on
    which batch it was decoded in. Rows are drawn on the CPU from
    ``derive(seed, "sample", index, stream)``.
    """
    import torch  # noqa: PLC0415

    rows = []
    for index in indices:
        generator = torch.Generator().manual_seed(
            derive(seed, "sample", int(index), stream)
        )
        uniform = torch.rand(*shape, generator=generator, dtype=torch.float64)
        rows.append(-torch.log(-torch.log(uniform.clamp_(1e-300, 1 - 1e-16))))
    return torch.stack(rows).to(device=device, dtype=torch.float32)


@contextlib.contextmanager
def seeded_default_rng(seed: int) -> Iterator[None]:
    """Make ``numpy.random.default_rng(None)`` a function of ``seed`` inside the block.

    A release that builds its own ``np.random.default_rng(None)`` draws from OS
    entropy, which no global seeding reaches: BoltzGen's featuriser does it for every
    input item, so two runs of the same command design different binders. Inside this
    block each such call gets ``default_rng(derive(seed, "default_rng", k))`` for
    ``k`` the call's ordinal in the process, so a run is reproducible as long as it
    makes the calls in the same order (one thread, one process: BoltzGen's featuriser
    does). A call that passes its own seed is untouched. NumPy is restored on exit.
    """
    import itertools  # noqa: PLC0415
    import threading  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    original = np.random.default_rng
    counter = itertools.count()
    lock = threading.Lock()

    def default_rng(seed_arg: Any = None) -> np.random.Generator:  # noqa: ANN401
        if seed_arg is not None:
            return original(seed_arg)
        with lock:
            ordinal = next(counter)
        return original(derive(seed, "default_rng", ordinal))

    np.random.default_rng = default_rng  # type: ignore[assignment]
    try:
        yield
    finally:
        np.random.default_rng = original  # type: ignore[assignment]
