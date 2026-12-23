"""The one place a seed is turned into random state, for prediction and for design.

Prediction (``api.py``, ``models/*``) and ``foldjet design`` share this module; nothing
else in ``src/foldjet`` touches a global generator's seed or state directly.

Process state (what a run sets once, or a request sets for its duration)
    ``seed_all(seed)``                Python, NumPy, torch CPU and every CUDA device.
    ``seed_context(seed)``            save, seed, restore (``seed=None``: nothing, unless
                                      ``isolate=True``: save and restore around the block;
                                      ``deterministic=True``: torch's deterministic mode
                                      for the block, restored after).
    ``RNGState.capture()/restore()``  the snapshot those use, every CUDA device included.
    ``seed_everything(seed, deterministic=)``  ``seed_all`` plus the process-wide switches.
    ``conformer_seed(seed)``          the RDKit seed of a request.

Derivation (``docs/guides/DESIGN_SEED.md``: a ``--seed`` is one integer, everything else
is a pure function of it)
    ``derive(seed, *keys)``           child seed (SHA-256 of the typed key path).
    ``sample_seed(seed, i)``, ``sample_generator(seed, i, device)``,
    ``sample_noise(seed, indices, shape)``, ``sample_gumbel(seed, indices, shape)``:
                                      sample ``i`` draws from a stream that is a function of
                                      ``(seed, i)`` only, never of the number of samples.
    ``seeded_default_rng(seed)``      makes a release's ``numpy.random.default_rng(None)`` a
                                      function of ``seed``.

Validation is ``foldjet.data.inputs.validation.validate_inference_seed``. torch and NumPy
are imported inside the functions, so ``foldjet design --help`` stays cheap.
"""

# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 ByteDance and/or its affiliates.
# Copyright (c) 2026 Aureka AI Research
from __future__ import annotations

import contextlib
import hashlib
import os
import random
import struct
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import torch

#: Child seeds are below this, so one fits NumPy's legacy ``seed`` (32 bit) as well as
#: torch's and Python's.
SEED_LIMIT = 2**32


@dataclass
class RNGState:
    """Snapshot all process RNGs, including every visible CUDA device."""

    python: tuple[Any, ...]
    numpy: Any
    cpu: torch.Tensor
    cuda: list[torch.Tensor] | None

    @classmethod
    def capture(cls) -> RNGState:
        """Read random streams without advancing them."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        return cls(
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        )

    def restore(self) -> None:
        """Restore the captured streams after setup or repeated measurement."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        random.setstate(self.python)
        np.random.set_state(self.numpy)
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state_all(self.cuda)


def seed_all(seed: int) -> None:
    """Initialize Python, NumPy and Torch CPU/CUDA from one seed.

    ``torch.manual_seed`` also seeds every CUDA device and resets the Philox offset a
    captured CUDA graph reads on replay: seeding AFTER a capture restarts the graph's
    random stream.
    """
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    from foldjet.data.inputs.validation import validate_inference_seed  # noqa: PLC0415

    seed = validate_inference_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextmanager
def _deterministic_mode(enabled: bool) -> Iterator[None]:  # noqa: FBT001
    """torch's deterministic algorithms (warn only) and the cuBLAS workspace, restored after."""
    if not enabled:
        yield
        return
    import torch  # noqa: PLC0415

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


@contextmanager
def cpu_seed_context(seed: int) -> Iterator[None]:
    """Seed Python, NumPy and torch's CPU generator for the block, restore them after.

    For a data-loader worker (a forked process whose CUDA state must not be touched):
    :func:`seed_context` reads and writes every CUDA stream as well.
    """
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    saved = (random.getstate(), np.random.get_state(), torch.default_generator.get_state())
    random.seed(seed)
    np.random.seed(seed % (1 << 32))
    torch.default_generator.manual_seed(seed % (1 << 63))
    try:
        yield
    finally:
        random.setstate(saved[0])
        np.random.set_state(saved[1])
        torch.default_generator.set_state(saved[2])


@contextmanager
def seed_context(
    seed: int | None,
    *,
    isolate: bool = False,
    deterministic: bool = False,
) -> Iterator[None]:
    """Isolate a seeded request, a build or a feature builder from its caller's RNGs.

    ``seed`` given: save every stream, ``seed_all(seed)``, restore on exit.
    ``seed=None``: leave the streams alone, unless ``isolate``: then the block's draws
    are still undone on exit (construction: a model built inside leaves the run's seeded
    stream where it was, however many weights the build threw away).
    ``deterministic``: torch's deterministic mode for the block, restored after (it does
    not change the engine's own CUDA kernels).
    """
    with _deterministic_mode(deterministic):
        if seed is None and not isolate:
            yield
            return
        state = RNGState.capture()
        try:
            if seed is not None:
                seed_all(seed)
            yield
        finally:
            state.restore()


def conformer_seed(seed: int | None = None) -> int:
    """Supply RDKit a nonnegative signed seed from the request-controlled stream.

    Explicit 32-bit input seeds are folded into RDKit's signed 31-bit range.
    Without an explicit seed, draw once in the parent thread, before workers run.
    """
    import numpy as np  # noqa: PLC0415

    from foldjet.data.inputs.validation import validate_inference_seed  # noqa: PLC0415

    if seed is None:
        return int(np.random.randint(0, 2**31))
    return validate_inference_seed(seed) % (2**31)


def seed_everything(seed: int, *, deterministic: bool) -> None:
    """Seed everything."""
    import torch  # noqa: PLC0415

    seed_all(seed)
    # These are process-wide switches. Set both branches explicitly so a
    # non-deterministic run cannot inherit True from an earlier deterministic
    # run in a long-lived Python process.
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.use_deterministic_algorithms(bool(deterministic))
    if deterministic:
        torch.backends.cudnn.benchmark = False
        # https://docs.nvidia.com/cuda/cublas/index.html#cublasApi_reproducibility
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


# ---------------------------------------------------------------------------
# derivation: one run seed, every stream a pure function of it
# ---------------------------------------------------------------------------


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

    ``derive(s)`` is not ``s``: even the empty path is hashed. Different paths give
    independent-looking values; the same path gives the same value in every process on
    every machine (a hash, not Python's salted ``hash``).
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


def sample_seed(seed: int, index: int) -> int:
    """The seed of sample ``index`` of a run: a function of ``(seed, index)`` only."""
    return derive(seed, "sample", int(index))


def sample_generator(
    seed: int,
    index: int,
    device: str | torch.device = "cpu",
    stream: str | Sequence[str] | None = None,
) -> torch.Generator:
    """A generator private to sample ``index``, for models that take a ``generator``.

    ``stream`` names one of the sample's streams (``derive(seed, "sample", index, *stream)``,
    the one :func:`sample_noise` reads for the same name); a sequence names a nested stream
    (ESM3: ``("esm3", track)``); ``None``: the sample's own seed. A CUDA generator draws on
    the card with no host read, one launch per draw.
    """
    import torch  # noqa: PLC0415

    keys = () if stream is None else ((stream,) if isinstance(stream, str) else tuple(stream))
    child = sample_seed(seed, index) if not keys else derive(seed, "sample", int(index), *keys)
    return torch.Generator(device=device).manual_seed(child)


def sample_noise(
    seed: int,
    indices: Sequence[int],
    shape: Sequence[int],
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    stream: str = "noise",
) -> torch.Tensor:
    """Standard-normal noise ``[len(indices), *shape]``, row ``i`` owned by sample ``indices[i]``.

    Each row comes from its own generator ``derive(seed, "sample", index, stream)``, so
    a run of ``N_sample = 1`` and one of ``N_sample = 16`` hold the same first row.
    Drawn on the CPU and moved, so a row is also the same on every device.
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


def sample_gumbel(
    seed: int,
    indices: Sequence[int],
    shape: Sequence[int],
    *,
    device: str | torch.device = "cpu",
    stream: str = "draw",
) -> torch.Tensor:
    """Gumbel(0, 1) noise ``[len(indices), *shape]``, row ``i`` owned by sample ``indices[i]``.

    ``argmax(logits + gumbel)`` is a draw from ``softmax(logits)`` with the randomness
    handed in as a tensor: a CUDA-graph replay reads its draws from a buffer instead of
    the generator's moving Philox offset, and a sample's draws do not depend on the batch
    it was decoded in. Rows are drawn on the CPU from ``derive(seed, "sample", index, stream)``.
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


def numpy_rng(seed: int, *keys: object) -> Any:  # noqa: ANN401
    """A private ``numpy.random.Generator`` for ``derive(seed, *keys)`` (data loaders)."""
    import numpy as np  # noqa: PLC0415

    return np.random.default_rng(derive(seed, *keys))


def default_rng(seed: int) -> Any:  # noqa: ANN401
    """A ``numpy.random.Generator`` of ``seed`` ITSELF, not of a child of it.

    For a draw whose value has to stay a release's own (AlphaProtein Novo resamples a design's linker lengths from
    ``default_rng(the manifest's seed of that design)``, which is what its featuriser parity is measured against).
    Everything that is free to choose its own stream uses :func:`numpy_rng` instead.
    """
    import numpy as np  # noqa: PLC0415

    return np.random.default_rng(seed)


def legacy_random_state(seed: int | None) -> Any:  # noqa: ANN401
    """A private ``numpy.random.RandomState(seed)`` (the Mersenne-Twister stream a release's
    ``np.random.seed`` produces, without moving NumPy's global one); ``None``: the global one.
    """
    import numpy as np  # noqa: PLC0415

    return np.random.RandomState(seed) if seed is not None else np.random.mtrand._rand  # noqa: SLF001


_RNG_SCOPE = threading.local()


@contextlib.contextmanager
def rng_scope(*keys: object) -> Iterator[None]:
    """Inside :func:`seeded_default_rng`, number the unseeded ``default_rng`` calls from this scope.

    A call gets ``derive(seed, "default_rng", *keys, k)`` for ``k`` its ordinal *within the scope*
    instead of its ordinal in the process, so what an item (a dataset index) draws does not depend
    on how many calls other items, or the size of the run, made before it. Per thread.
    """
    import itertools  # noqa: PLC0415

    previous = getattr(_RNG_SCOPE, "state", None)
    _RNG_SCOPE.state = (keys, itertools.count())
    try:
        yield
    finally:
        _RNG_SCOPE.state = previous


@contextlib.contextmanager
def seeded_default_rng(seed: int) -> Iterator[None]:
    """Make ``numpy.random.default_rng(None)`` a function of ``seed`` inside the block.

    A release that builds its own ``np.random.default_rng(None)`` draws from OS entropy,
    which no global seeding reaches (BoltzGen's featuriser does it for every input
    item). Inside this block each such call gets ``default_rng(derive(seed,
    "default_rng", k))`` for ``k`` the call's ordinal in the process. A call that passes
    its own seed is untouched. NumPy is restored on exit.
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
        scope = getattr(_RNG_SCOPE, "state", None)
        if scope is not None:  # inside rng_scope: a function of the scope key and the call within it
            keys, calls = scope
            ordinal = next(calls)
            return original(derive(seed, "default_rng", *keys, ordinal))
        with lock:
            ordinal = next(counter)
        return original(derive(seed, "default_rng", ordinal))

    np.random.default_rng = default_rng  # type: ignore[assignment]
    try:
        yield
    finally:
        np.random.default_rng = original  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# a seed used as given (prediction code whose released seed must keep its meaning)
# ---------------------------------------------------------------------------


def make_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    """A private ``torch.Generator`` seeded with ``seed`` as given (no derivation)."""
    import torch  # noqa: PLC0415

    return torch.Generator(device=device).manual_seed(int(seed))


def numpy_generator(seed: int) -> Any:  # noqa: ANN401
    """A private ``numpy.random.Generator`` seeded with ``seed`` as given."""
    import numpy as np  # noqa: PLC0415

    return np.random.default_rng(int(seed))


def seed_cuda(seed: int) -> None:
    """Seed the current CUDA device's default generator (the stream a bare ``torch.randn(device="cuda")`` draws from)."""
    import torch  # noqa: PLC0415

    torch.cuda.manual_seed(seed)  # noqa: S311


def cuda_rng_state(device: int | str | torch.device | None = None) -> torch.Tensor:
    """One CUDA device's generator state (seed and Philox offset), read without advancing it."""
    import torch  # noqa: PLC0415

    return torch.cuda.get_rng_state(device if device is not None else "cuda")


def restore_cuda_rng_state(
    state: torch.Tensor, device: int | str | torch.device | None = None
) -> None:
    """Put back a state from :func:`cuda_rng_state` (a warm-up's draws are not the caller's)."""
    import torch  # noqa: PLC0415

    torch.cuda.set_rng_state(state, device if device is not None else "cuda")


def cuda_rng_offset(device: int | str | torch.device | None = None) -> int:
    """The Philox offset of one CUDA device's default generator (how far its stream has been drawn), read without advancing it."""
    import torch  # noqa: PLC0415

    state = cuda_rng_state(device)
    return int(state.view(torch.int64)[1])


def advance_cuda_offset(increment: int, device: int | str | torch.device | None = None) -> None:
    """Move one CUDA device's default generator ``increment`` further along its stream (the seed is kept): the state it would be in
    after draws of that size, without making them. Captured graphs registered with the generator read the new offset at their next replay."""
    import torch  # noqa: PLC0415

    state = cuda_rng_state(device).clone()
    if state.numel() != 16:  # noqa: PLR2004 - seed (8 bytes) and offset (8 bytes)
        msg = f"unexpected CUDA generator state of {state.numel()} bytes"
        raise RuntimeError(msg)
    state.view(torch.int64)[1] += int(increment)
    restore_cuda_rng_state(state, device)


def fork_torch_rng(devices: Sequence[int] = ()) -> Any:
    """``torch.random.fork_rng(devices=...)``: the block's torch draws (CPU and the listed CUDA devices) are undone on exit."""
    import torch  # noqa: PLC0415

    return torch.random.fork_rng(devices=list(devices))


def numpy_global_state() -> Any:
    """NumPy's global generator state, read without advancing it (pair of :func:`restore_numpy_global_state`)."""
    import numpy as np  # noqa: PLC0415

    return np.random.get_state()


def restore_numpy_global_state(state: Any) -> None:
    """Put back a state from :func:`numpy_global_state`."""
    import numpy as np  # noqa: PLC0415

    np.random.set_state(state)


def torch_cpu_state() -> torch.Tensor:
    """Torch's CPU generator state, read without advancing it."""
    import torch  # noqa: PLC0415

    return torch.get_rng_state()


def torch_cpu_state_unchanged(state: torch.Tensor) -> bool:
    """Whether torch's CPU generator is still at ``state`` (from :func:`torch_cpu_state`)."""
    import torch  # noqa: PLC0415

    return bool(torch.equal(state, torch.get_rng_state()))


def entropy_numpy_rng() -> Any:
    """Return a private ``numpy.random.Generator`` seeded from OS entropy (for a caller that deliberately has no seed)."""
    import numpy as np  # noqa: PLC0415

    return np.random.default_rng()
