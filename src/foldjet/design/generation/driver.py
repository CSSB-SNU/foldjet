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

from foldjet.design import seeding

if TYPE_CHECKING:
    from collections.abc import Sequence

    from foldjet.design.generation.spec import GenerationSpec

__all__ = ["entry_point", "generate", "leave"]

#: What ``sys.argv[0]`` is when this interpreter exists to run FoldJet's own command.
#: :func:`leave` does nothing under any other name -- a test, a notebook, a pipeline
#: that calls the CLI in process.
CONSOLE_SCRIPT = ("foldjet", "foldjet.exe")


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


def generate(
    spec: GenerationSpec,
    argv: Sequence[str] = (),
    /,
    *,
    arguments: dict[str, Any] | None = None,
    seed: int | None = None,
    deterministic: bool = False,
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
    (:func:`foldjet.design.seeding.deterministic`): without it a same-seed bf16 run is
    not bit-reproducible, upstream included. It costs speed.

    Returns whatever that context yielded -- ``{part: blocks moved}`` per model for
    the connectors, the trunk runners for RFD4 -- so a caller can report what ran on
    the engine.
    """
    if spec.connect is None:
        msg = f"{spec.model} declares no way to put the engine under it"
        raise ValueError(msg)
    command = spec.arguments(argv, **(arguments or {}))
    if seed is not None:
        command = with_seed(spec, command, seed)
    held = sys.argv
    try:
        # entered before the program's own package is imported, which is what it is
        # about (:attr:`~foldjet.design.generation.spec.GenerationSpec.imports`), and
        # held open for the run, so a deferred import still happens when asked for
        with spec.imports():
            entry = entry_point(spec)
            sys.argv = [spec.prog, *command]
            with (
                seeding.deterministic(deterministic),
                spec.connect(**options) as moved,
                contextlib.ExitStack() as stack,
            ):
                if seed is not None:
                    # after the engine is connected, before the program draws:
                    # construction inside the program is deterministic, so a run is a
                    # function of the seed
                    seeding.seed_everything(seeding.derive(seed, "process"))
                    # a release's own default_rng(None) draws OS entropy (BoltzGen's
                    # featuriser): make it a function of the seed too
                    stack.enter_context(
                        seeding.seeded_default_rng(seeding.derive(seed, "numpy"))
                    )
                if spec.invoke == "click":
                    entry.main(args=list(command), standalone_mode=False)
                elif spec.invoke == "argv":
                    entry()
                else:
                    msg = f"unknown invocation {spec.invoke!r}; expected click or argv"
                    raise ValueError(msg)
    finally:
        sys.argv = held
    return moved
