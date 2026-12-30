"""Keep prediction-writing tests inside isolated temporary run roots."""

from dataclasses import replace
from pathlib import Path

import pytest

from foldjet import config


@pytest.fixture
def set_runs(monkeypatch):
    """Set the config field ``paths.runs`` for one test (``None``: unset)."""

    def apply(root: Path | str | None) -> None:
        cfg = config.get_config()
        paths = replace(cfg.paths, runs=None if root is None else Path(root))
        monkeypatch.setattr(config, "_CURRENT", replace(cfg, paths=paths))

    return apply


@pytest.fixture(autouse=True)
def isolated_run_root(tmp_path, set_runs):
    set_runs(tmp_path)


#: Every family reads a checkpoint and an input; a CLI test that is about
#: something else still has to say so. Spelt once here so a test's argument
#: list shows only what that test is actually about.
REQUIRED_CLI = ["--input", "input.json", "--checkpoint", "weights.pt"]


def cli(*extra: str) -> list[str]:
    """Return the required flags followed by whatever the test is testing."""
    return [*REQUIRED_CLI, *extra]


@pytest.fixture(autouse=True)
def fresh_engine_weight_caches():
    """Weights built by a test may reuse a freed address: no stale re-layout."""
    try:
        from foldjet.models.modules.engine.capture import clear_weight_caches

        clear_weight_caches()
    except ImportError:
        pass
