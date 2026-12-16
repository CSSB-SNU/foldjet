"""Module-name adapter: ``atomworks.*`` / ``biotite.*`` imports resolve to FoldJet's native structure core.

RFD4's upstream code imports atomworks and biotite by name (97 of its 195 files at module level, most of
it training-time surface that a generation run never calls). :func:`install` puts a finder on
``sys.meta_path`` that serves those names without loading the real packages:

* a name with an implementation (:data:`PROVIDERS`) resolves to it;
* every other name under the two packages resolves to a stub that *raises a clear error when called*
  (or instantiated, or used as a decorator factory), so an import never fails but a call that has no
  native implementation never silently does something else. Stubs can be subclassed.

The real packages are never imported; :func:`real_packages_loaded` reports it (checked by the end-to-end test).
"""

from __future__ import annotations

import abc
import importlib
import importlib.abc
import importlib.machinery
import os
import sys
import types
import typing
from collections.abc import Callable
from typing import Any

from foldjet import env as _env
from foldjet.structure.aw_patches import PATCHES

PREFIXES = ("atomworks", "biotite", "gemmi", "anarcii")  # anarcii imports gemmi; only an antibody metric (not selected here) would call it
# module name -> callable returning {attribute: object}; filled by ``provide`` (see aw_providers).
PROVIDERS: dict[str, Callable[[], dict[str, Any]]] = {}


def provide(module: str) -> Callable[[Callable[[], dict[str, Any]]], Callable[[], dict[str, Any]]]:
    """Register ``fn`` as the namespace of ``module``."""

    def deco(fn: Callable[[], dict[str, Any]]) -> Callable[[], dict[str, Any]]:
        PROVIDERS[module] = fn
        return fn

    return deco


class StubError(NotImplementedError):
    """A stubbed atomworks/biotite name was called."""


class _StubMeta(abc.ABCMeta):
    def _fail(cls) -> StubError:
        return StubError(
            f"{cls.__stub_name__} is not part of FoldJet's native structure core (atomworks/biotite are not "
            "loaded at runtime); this call has no native implementation yet"
        )

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if any(c.__dict__.get("__is_stub__") for c in cls.__mro__):
            raise cls._fail()
        return super().__call__(*args, **kwargs)

    def __getattr__(cls, name: str) -> Any:  # noqa: ANN401
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return make_stub(f"{cls.__stub_name__}.{name}")

    def __or__(cls, other: Any) -> Any:  # noqa: ANN401 - annotations like ``X | None``, isinstance checks
        return typing.Union[cls, other]  # noqa: UP007

    __ror__ = __or__

    def __getitem__(cls, item: Any) -> Any:  # noqa: ANN401 - ``Foo[...]`` in annotations
        return cls


def make_stub(name: str) -> type:
    """A subclassable stand-in for ``name`` whose call raises :class:`StubError`."""
    return _StubMeta(name.rsplit(".", 1)[-1], (), {"__stub_name__": name, "__is_stub__": True, "__module__": name.rpartition(".")[0]})


class _Module(types.ModuleType):
    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        full = f"{self.__name__}.{name}"
        if full in PROVIDERS or any(p.startswith(full + ".") for p in PROVIDERS):
            # `from pkg import submodule`: a provided submodule, not an attribute stub
            sub = importlib.import_module(full)
            setattr(self, name, sub)
            return sub
        obj = make_stub(f"{self.__name__}.{name}")
        setattr(self, name, obj)
        return obj


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name: str, path: Any = None, target: Any = None) -> importlib.machinery.ModuleSpec | None:  # noqa: ANN401
        if name.split(".")[0] not in PREFIXES:
            return None
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        mod = _Module(spec.name)
        mod.__path__ = []  # type: ignore[attr-defined]  # a package: any submodule import reaches this finder
        mod.__fj_native__ = True  # type: ignore[attr-defined]
        return mod

    def exec_module(self, module: types.ModuleType) -> None:
        provider = PROVIDERS.get(module.__name__)
        if provider is not None:
            for key, value in provider().items():
                setattr(module, key, value)


_FINDER = _Finder()


def install() -> None:
    """Serve ``atomworks.*`` and ``biotite.*`` from the native core (idempotent)."""
    for prefix in PREFIXES:
        real = sys.modules.get(prefix)
        if real is not None and not getattr(real, "__fj_native__", False):
            message = f"the real {prefix} is already imported; install the adapter before it"
            raise RuntimeError(message)
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
    if _PATCH_FINDER not in sys.meta_path:
        sys.meta_path.insert(1, _PATCH_FINDER)
    importlib.import_module("foldjet.structure.aw_providers")
    from foldjet.structure.aw_ccd import default_components_path  # noqa: PLC0415

    path = default_components_path()
    if path is not None:
        _env.set_default("FOLDJET_CCD_COMPONENTS", path)


def real_packages_loaded() -> list[str]:
    """Modules of the real atomworks / biotite that are loaded (empty when the adapter does its job)."""
    return sorted(
        n
        for n, m in sys.modules.items()
        if n.split(".")[0] in PREFIXES and m is not None and not getattr(m, "__fj_native__", False)
    )


class _PatchFinder(importlib.abc.MetaPathFinder):
    """Runs a stand-in patch on selected upstream modules right after they are imported (never the real atomworks/biotite)."""

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> importlib.machinery.ModuleSpec | None:  # noqa: ANN401
        patch = PATCHES.get(name)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        original = loader.exec_module

        def exec_module(module: types.ModuleType) -> None:
            original(module)
            patch(module)

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


_PATCH_FINDER = _PatchFinder()


def metrics_worker_init(*initargs: Any) -> None:  # noqa: ANN401
    """Initializer of upstream's spawn-context metrics workers: the adapter first, then upstream's own initializer.

    A spawned process starts without the adapter's import finder, and upstream's metrics module imports
    atomworks / biotite by name, so the finder has to be there before that module is imported.
    """
    if _env.flag_is_one("FOLDJET_DETERMINISTIC"):
        # the run asked for reproducible results: the worker's GPU metrics (contact molecular surface sums with scatter_add)
        # must not depend on atomic-add order
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch  # noqa: PLC0415

        torch.use_deterministic_algorithms(True, warn_only=True)
    install()
    from rfproteina.metrics.utils.metrics_utils import (
        initialize_metrics_worker,  # noqa: PLC0415
    )

    initialize_metrics_worker(*initargs)
