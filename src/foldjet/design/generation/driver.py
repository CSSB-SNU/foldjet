"""Run an upstream diffusion-design program with its network on the engine.

One function. PXDesign, BoltzGen and RFD4-Proteina all reduce to the same statements --
build the command line, hold ``sys.argv``, enter what a release defers of its own
imports, import the program's entry point, enter the context that puts the engine's
stacks under whatever model the program builds, call that entry point, give ``sys.argv``
back, return what the context moved -- and the things that differ between them are rows
of :mod:`foldjet.design.generation.spec`.

Nothing is rewritten on the way through. The program reads its own inputs, runs its
own sampler, applies its own filters and writes its own output files; what FoldJet
changes is which kernels the transformers inside it run on.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
from typing import TYPE_CHECKING, Any

from foldjet.design.generation import sampler_base
from foldjet.utils import seed as seeding

if TYPE_CHECKING:
    from collections.abc import Sequence

    from foldjet.design.generation.spec import GenerationSpec

__all__ = ["entry_point", "generate", "leave"]

#: What ``sys.argv[0]`` is when this interpreter exists to run FoldJet's own command.
#: :func:`leave` does nothing under any other name -- a test, a notebook, a pipeline
#: that calls the CLI in process.
CONSOLE_SCRIPT = ("foldjet", "foldjet.exe")

#: The arguments of the running :func:`generate` call (model, argv, seed, options), so a program that
#: starts a sibling process of the same command (the BoltzGen stage pipeline's lanes) can repeat it.
CALL: dict[str, Any] = {}


def leave(code: int = 0) -> int:
    """End a generation command without the interpreter's own teardown.

    After the program has written its last file there are still seconds left in the
    process -- **3.3 s** for RFD4, 2.6 s for BoltzGen, 2.7 s for PXDesign, measured as
    the gap between the command returning and the shell getting its prompt back. They
    go on freeing a model, a caching allocator and a CUDA context that the operating
    system is about to reclaim anyway, and on a 20-43 s command that is 7-13 %.

    What a release registered still runs: ``atexit._run_exitfuncs`` is called first,
    which is what flushes a logger, a compile cache or a temporary directory. What is
    skipped is everything after the handlers -- the garbage collection of the model,
    the allocator and the driver teardown.

    Only when this interpreter **is** the command (:data:`CONSOLE_SCRIPT`). Called from
    anywhere else it returns ``code`` and the caller goes on, so a test or a library
    user never loses their process.
    """
    # the public atexit has no "run the handlers now", and os.exit is not os._exit
    from atexit import _run_exitfuncs  # noqa: PLC0415 -- only this function needs them
    from os import _exit  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    if Path(sys.argv[0]).name in CONSOLE_SCRIPT:
        sys.stdout.flush()
        sys.stderr.flush()
        _run_exitfuncs()
        _exit(code)  # the point of this function: nothing runs after the handlers
    return code


def start_cuda() -> Any:
    """Create the CUDA context on a thread while the main thread imports.

    A command's first seconds are host work -- the program's imports, its inputs read
    and parsed -- that never touches the card, and the card's context (the driver's
    ``cuInit``, the primary context, torch's allocator) is a second or more of calls
    that release the GIL. They are the same seconds. The thread does nothing else: no
    tensors are drawn, no generator is consumed, so no seeded stream moves.

    ``CUDA_DEVICE_ORDER`` is what the programs themselves set (PXDesign's runner does
    it in ``init_env``) and it only counts before the first CUDA call, so it is set
    here to the same value, which makes the early context the one the program would
    have made. Returns the thread, or ``None`` when there is no card; a failure is
    swallowed, because the program creates the context itself when asked.
    """
    import os  # noqa: PLC0415
    import threading  # noqa: PLC0415

    if switched_off("early_cuda"):
        return None
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    def create() -> None:
        try:
            import torch  # noqa: PLC0415

            from foldjet.design.loading import create_cuda_context  # noqa: PLC0415

            if torch.cuda.is_available():
                create_cuda_context("cuda")  # the primary context, now
        except Exception:  # noqa: BLE001, S110 -- a head start never fails a command
            return

    thread = threading.Thread(target=create, name="foldjet-cuda", daemon=True)
    thread.start()
    return thread


def switched_off(name: str) -> bool:
    """Return whether ``runtime.off`` (``runtime.off``) names this optimisation."""
    from foldjet.config import get_config  # noqa: PLC0415

    return name in get_config().runtime.off


@contextlib.contextmanager
def without_transformer_engine(spec: GenerationSpec) -> Any:
    """Do not let the program's package import Transformer Engine while it is imported.

    ``-X importtime`` over an RFD4 command: Transformer Engine is 7.3 s of 15.9 s of
    imports, reached through PEFT's TE adapter (and ``cuequivariance``), most of it
    ``dlopen`` of CUDA libraries, none of it used by a sampler. Those packages ask
    ``importlib.util.find_spec`` whether it exists and take the answer; with the name
    mapped to ``None`` in ``sys.modules`` the answer is no. The entry is removed again
    the moment the entry point is imported, so a run that does want Transformer Engine
    (upstream's fp8 path imports it itself) gets the real one. Only RFD4's row (it is
    the one that imports it for nothing), only when it is not imported already.
    """
    held = (
        spec.model == "rfd4"
        and "transformer_engine" not in sys.modules
        and not switched_off("te")
    )
    if held:
        sys.modules["transformer_engine"] = None  # type: ignore[assignment]
    try:
        yield
    finally:
        if held and sys.modules.get("transformer_engine", 0) is None:
            del sys.modules["transformer_engine"]


def entry_point(spec: GenerationSpec) -> Any:
    """Import a program's entry point, or say which project is not installed."""
    module_name, attribute = spec.entry
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        msg = (
            f"{spec.upstream} is not installed in this environment "
            f"({module_name}: {error}); see docs/guides/DESIGN.md"
        )
        raise ImportError(msg) from error
    return getattr(module, attribute)


def with_seed(spec: GenerationSpec, command: Sequence[str], seed: int) -> list[str]:
    """Give ``command`` the program's own seed flag, if it has one and none is there.

    PXDesign's is ``--seeds``; BoltzGen's ``run`` has none (the process seed covers it),
    and RFD4's is Hydra's ``seed=``, which :func:`foldjet.design.rfd4.arguments` sets.
    An explicit flag on the command line wins over ``--seed``.
    """
    flag = spec.seed_flag
    if flag is None or any(a == flag or a.startswith(f"{flag}=") for a in command):
        return list(command)
    return [*command, flag, str(seed)]


def generate(  # noqa: C901
    spec: GenerationSpec,
    argv: Sequence[str] = (),
    /,
    *,
    arguments: dict[str, Any] | None = None,
    seed: int | None = None,
    deterministic: bool = False,
    stage: Any = None,
    **options: Any,
) -> Any:
    """Run ``spec``'s program on ``argv``, its network on the engine.

    ``argv``: the program's own arguments. For a release FoldJet does not translate
    (:func:`~foldjet.design.generation.spec.passthrough`) they go through untouched;
    for RFD4 they are the positional inputs of
    :func:`foldjet.design.rfd4.arguments` and ``arguments`` its keywords.
    ``options`` go to the row's ``connect``.

    ``deterministic`` opts in to torch's deterministic algorithms and the cuBLAS
    workspace setting around the run
    (:func:`foldjet.utils.seed.deterministic`): without it a same-seed bf16 run is
    not bit-reproducible, upstream included. It costs speed.

    Returns whatever that context yielded -- ``{part: blocks moved}`` per model for
    the connectors, the trunk runners for RFD4 -- so a caller can report what ran on
    the engine.
    """
    if spec.connect is None:
        msg = f"{spec.model} declares no way to put the engine under it"
        raise ValueError(msg)
    command = spec.arguments(argv, **(arguments or {}))
    CALL.clear()
    sampler_base.forget_announcements()
    CALL.update(model=spec.model, argv=list(argv), arguments=arguments, seed=seed, deterministic=deterministic, options=options)
    start_cuda()
    if seed is not None:
        command = with_seed(spec, command, seed)
    held = sys.argv
    try:
        # entered before the program's own package is imported, which is what it is
        # about (:attr:`~foldjet.design.generation.spec.GenerationSpec.imports`), and
        # held open for the run, so a deferred import still happens when asked for
        with spec.imports():
            with without_transformer_engine(spec):
                entry = entry_point(spec)
            sys.argv = [spec.prog, *command]
            with (
                seeding.seed_context(None, deterministic=deterministic),
                spec.connect(**options) as moved,
                contextlib.ExitStack() as stack,
            ):
                if seed is not None:
                    # after the engine is connected, before the program draws:
                    # construction inside the program is deterministic, so a run is a
                    # function of the seed
                    seeding.seed_all(seeding.derive(seed, "process"))
                    # a release's unseeded numpy generator draws OS entropy (BoltzGen's
                    # featuriser): make it a function of the seed too
                    stack.enter_context(
                        seeding.seeded_default_rng(seeding.derive(seed, "numpy"))
                    )
                if stage is not None:
                    if spec.handoff is None:
                        raise ValueError(
                            spec.no_handoff
                            or f"{spec.model} has no hand-off to the sequence stage"
                        )
                    stack.enter_context(spec.handoff(stage))
                    stage.start()
                try:
                    if spec.invoke == "click":
                        entry.main(args=list(command), standalone_mode=False)
                    elif spec.invoke == "argv":
                        entry()
                    else:
                        msg = f"unknown invocation {spec.invoke!r}; use click or argv"
                        raise ValueError(msg)  # noqa: TRY301
                except BaseException:
                    if stage is not None:
                        with contextlib.suppress(Exception):
                            stage.finish()
                    raise
                if stage is not None:
                    stage.finish()
    finally:
        sys.argv = held
    return moved

