"""foldjet.models.design.shared.lean_imports: scoped, reversible, and loud when a stand-in is called."""

from __future__ import annotations

import importlib
import sys

import pytest

from foldjet.models.design.shared import lean_imports as lean


def test_blocked_makes_import_fail_then_restores() -> None:
    name = "foldjet_test_absent_pkg"
    with lean.blocked(name) as live:
        assert live == [name]
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)
    # the finder is gone: the failure is now the ordinary one
    with pytest.raises(ModuleNotFoundError) as info:
        importlib.import_module(name)
    assert "lean_imports" not in str(info.value)


def test_blocked_leaves_an_already_imported_module_alone() -> None:
    with lean.blocked("sys") as live:
        assert live == []
        assert importlib.import_module("sys") is sys


def test_stub_is_scoped_and_raises_when_called() -> None:
    name = "foldjet_test_stub_mod"
    before = list(lean.TOUCHED)
    with lean.stubbed({name: ["f"], name + "_b": {"g": lambda: 7}}):
        mod = importlib.import_module(name)
        assert callable(mod.f)
        assert importlib.import_module(name + "_b").g() == 7
        with pytest.raises(lean.StubTouched):
            mod.f()
        assert lean.TOUCHED[-1] == (name, "f")
    assert name not in sys.modules
    lean.TOUCHED[:] = before


def test_stub_skips_a_module_already_imported() -> None:
    with lean.stubbed({"json": ["dumps"]}) as put:
        assert put == []
        assert sys.modules["json"].dumps({}) == "{}"


def test_ef2inv_lean_imports_tables_name_only_stubs_and_blocks() -> None:
    from foldjet.models.design import ef2inv

    for module, names in ef2inv._STUBS.items():
        assert module.startswith("transformers.")
        assert list(names)
    assert set(ef2inv._ABSENT) == {
        "cuequivariance_torch",
        "cuequivariance_ops_torch",
        "transformer_engine",
    }
    with ef2inv.lean_imports():
        pass
    assert not [
        m
        for m in ef2inv._STUBS
        if getattr(sys.modules.get(m), "__foldjet_stub__", False)
    ]
    assert lean.TOUCHED == []


def test_import_ahead_imports_beside_the_caller_and_swallows_a_failure() -> None:
    sys.modules.pop("colorsys", None)
    threads = lean.import_ahead("colorsys", "foldjet_test_absent_pkg")
    for thread in threads:
        thread.join(timeout=30)
    assert not any(t.is_alive() for t in threads)
    assert (
        "colorsys" in sys.modules
    )  # the thread imported it; the absent one only failed inside its thread
    assert importlib.import_module("colorsys") is sys.modules["colorsys"]
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("foldjet_test_absent_pkg")
