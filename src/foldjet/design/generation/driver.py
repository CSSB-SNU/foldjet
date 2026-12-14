"""Run an upstream diffusion-design program with its network on the engine.

One function. PXDesign, BoltzGen and RFD4-Proteina all reduce to the same six
statements -- build the command line, hold ``sys.argv``, enter the context that puts
the engine's stacks under whatever model the program builds, call the program's own
entry point, give ``sys.argv`` back, return what the context moved -- and the three
things that differ between them are rows of
:mod:`foldjet.design.generation.spec`.

Nothing is rewritten on the way through. The program reads its own inputs, runs its
own sampler, applies its own filters and writes its own output files; what FoldJet
changes is which kernels the transformers inside it run on.
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from foldjet.design.generation.spec import GenerationSpec

__all__ = ["entry_point", "generate"]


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


def generate(
    spec: GenerationSpec,
    argv: Sequence[str] = (),
    /,
    *,
    arguments: dict[str, Any] | None = None,
    **options: Any,
) -> Any:
    """Run ``spec``'s program on ``argv``, its network on the engine.

    ``argv``: the program's own arguments. For a release FoldJet does not translate
    (:func:`~foldjet.design.generation.spec.passthrough`) they go through untouched;
    for RFD4 they are the positional inputs of
    :func:`foldjet.design.rfd4.arguments` and ``arguments`` its keywords.
    ``options`` go to the row's ``connect``.

    Returns whatever that context yielded -- ``{part: blocks moved}`` per model for
    the connectors, the trunk runners for RFD4 -- so a caller can report what ran on
    the engine.
    """
    if spec.connect is None:
        msg = f"{spec.model} declares no way to put the engine under it"
        raise ValueError(msg)
    command = spec.arguments(argv, **(arguments or {}))
    entry = entry_point(spec)
    held = sys.argv
    sys.argv = [spec.prog, *command]
    try:
        with spec.connect(**options) as moved:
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
