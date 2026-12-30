"""Start a design command without importing what it provably never uses.

Some upstream packages import, at module level, things a given command never touches:
``transformers`` loads its flex-attention integration (and with it ``torch._dynamo`` and
``torch._inductor``), a debugging helper that pulls in ``torch.distributed.tensor`` and
``sympy``, and object-detection losses that pull in ``scipy.optimize``; the ESMFold2
modelling file loads ``cuequivariance_torch`` (1.7 s) whether or not that backend is
selected. None of that can be deferred from outside by lazy loading, because the
importing line sits in code we do not own and may not edit on disk.

Two guarded tools, both scoped to a ``with`` block and both logged:

* :func:`blocked` makes ``import name`` raise :class:`ImportError` (and ``find_spec`` return None) for the duration, so an
  upstream ``try: import name ... except ImportError`` takes the path it already has for
  "not installed". Nothing is faked; the package is simply reported absent.
* :func:`stubbed` puts a stand-in module in :data:`sys.modules` for a module the caller
  has argued is never used on the command's path. Every name on the stand-in is a
  function that raises :class:`StubTouched` when it is *called*, so a wrong argument
  fails loudly with the module's name instead of producing a different result. The
  stand-ins are removed again on exit, so a later real import still gets the real
  module.

Neither touches a module that is already imported: if the real module is in
:data:`sys.modules` (or already blocked/stubbed state would hide it) the entry is skipped
and logged, because replacing a live module would change behaviour.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import sys
import threading
import types
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

log = logging.getLogger("foldjet.models.design.shared.lean_imports")

#: Stand-ins that were *called* since the process started (module, name). A command that
#: is correct about what it does not use leaves this empty; the tests assert so.
TOUCHED: list[tuple[str, str]] = []


class Value:
    """A stand-in attribute that is a plain value (``wandb.run = None``), not a function."""

    def __init__(self, value: object) -> None:
        self.value = value


class StubTouched(RuntimeError):
    """A function of a stand-in module was called: the module was needed after all."""


@contextlib.contextmanager
def blocked(*names: str) -> Iterator[list[str]]:
    """Make ``import name`` (and its submodules) fail for the duration of the block.

    Yields the names actually blocked. A name whose module is already imported is left
    alone. Use only where the importing code has an ``except ImportError`` path.
    """
    live = [n for n in names if n not in sys.modules]
    skipped = sorted(set(names) - set(live))
    if skipped:
        log.info("lean imports: already imported, not blocked: %s", ", ".join(skipped))
    # ``sys.modules[name] = None`` is the interpreter's own "this import fails" marker: ``import``
    # raises ImportError and ``importlib.util.find_spec(name)`` returns None, which is how
    # upstream probes for an optional package
    for name in live:
        sys.modules[name] = None  # type: ignore[assignment]
    log.info("lean imports: blocked %s", ", ".join(live) or "(nothing)")
    try:
        yield live
    finally:
        for name in live:
            if sys.modules.get(name, 0) is None:
                del sys.modules[name]


def _missing(attribute: str) -> object:
    raise AttributeError(attribute)


def _stub(
    name: str, attributes: Iterable[str] | Mapping[str, object] | str
) -> types.ModuleType:
    module = types.ModuleType(
        name, f"stand-in for {name} (foldjet.models.design.shared.lean_imports)"
    )
    module.__foldjet_stub__ = True  # type: ignore[attr-defined]

    def make(attribute: str):
        def touched(*args: object, **kwargs: object) -> None:
            TOUCHED.append((name, attribute))
            raise StubTouched(
                f"{name}.{attribute} was called, but this command was started with "
                f"{name} stubbed out as unused (foldjet.models.design.shared.lean_imports)"
            )

        touched.__name__ = attribute
        touched.__qualname__ = f"{name}.{attribute}"
        return touched

    if attributes == "*":
        # PEP 562: any name binds, every one raises when called (for a module whose import
        # statements bind many private helpers the caller shows are never run)
        module.__getattr__ = lambda attribute: (  # type: ignore[attr-defined]
            make(attribute) if not attribute.startswith("__") else _missing(attribute)
        )
        return module
    for attribute in attributes:
        # a mapping gives a name its own stand-in (a function the caller has shown to be
        # called on this path and to do nothing there); a bare name raises when called
        impl = attributes[attribute] if isinstance(attributes, dict) else None
        if isinstance(impl, Value):
            impl = impl.value
            setattr(module, attribute, impl)
        else:
            setattr(module, attribute, impl if impl is not None else make(attribute))
    return module


@contextlib.contextmanager
def stubbed(
    modules: Mapping[str, Iterable[str] | Mapping[str, object] | str],
) -> Iterator[list[str]]:
    """Stand in for ``{module: [names it is imported for]}`` for the duration.

    Yields the modules actually stubbed (those not already imported).
    """
    put: list[str] = []
    for name, attributes in modules.items():
        if name in sys.modules:
            log.info("lean imports: %s already imported, not stubbed", name)
            continue
        sys.modules[name] = _stub(name, attributes)
        put.append(name)
    log.info("lean imports: stubbed %s", ", ".join(put) or "(nothing)")
    try:
        yield put
    finally:
        for name in put:
            if getattr(sys.modules.get(name), "__foldjet_stub__", False):
                del sys.modules[name]
                parent, _, child = name.rpartition(".")
                holder = sys.modules.get(parent)
                if holder is not None and getattr(holder, child, None) is not None:
                    with contextlib.suppress(AttributeError):
                        if getattr(getattr(holder, child), "__foldjet_stub__", False):
                            delattr(holder, child)


def import_ahead(*names: str) -> list[threading.Thread]:
    """Start importing each of ``names`` on its own thread and return the threads.

    A command's imports are serial only because one thread runs them. Most of an import is the interpreter waiting on the file
    system (``stat`` over the search path, reading the byte code) or on the loader of a shared library, and those release the GIL,
    so independent packages (``cuequivariance_torch`` 3 s, ``lightning`` 1.7 s) overlap. The import system's per-module locks make
    the main thread's later ``import name`` wait for the thread that is already inside it; an import that fails is left to the main
    thread's own ``import`` to report (the thread swallows the error).
    """

    def run(name: str) -> None:
        with contextlib.suppress(Exception):
            importlib.import_module(name)

    threads = [
        threading.Thread(target=run, args=(n,), name=f"foldjet-import-{n}", daemon=True)
        for n in names
    ]
    for thread in threads:
        thread.start()
    return threads
