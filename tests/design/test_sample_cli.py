"""How `foldjet design sample` leaves its process.

The console script ends that one command with ``os._exit`` after flushing, which skips
interpreter finalisation and the CUDA context teardown (a fifth of a short run). The
risk of that shortcut is twofold -- output lost because it was still buffered, and the
list growing to a command that needs its ``atexit`` handlers -- so both are tested.
"""

import subprocess
import sys

import pytest
import torch

PYTHON = sys.executable


def test_only_design_sequence_commands_skip_finalisation():
    """The fence: ``fold`` and ``fold-batch`` shut a server and workers down at exit."""
    from foldjet import cli

    assert cli._FAST_EXIT_PREFIXES == (
        ("design", "sample"),
        ("design", "score"),
        ("design", "sequence"),
        ("design", "generate", "esm3"),
        ("design", "esm3"),
    )


def test_console_returns_normally_for_every_other_command(monkeypatch):
    from foldjet import cli

    monkeypatch.setattr(cli, "main", lambda: 7)
    monkeypatch.setattr(sys, "argv", ["foldjet", "fold", "af3"])
    assert cli.console() == 7


def test_the_warm_up_is_skipped_without_a_card():
    from foldjet.models.design.shared.loading import warm_first_step as _warm_the_card

    assert _warm_the_card("cpu") is None


def test_the_warm_up_leaves_the_sampling_stream_alone():
    """It runs `multinomial`, so it must not draw from the default CUDA generator."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from foldjet.models.design.shared.loading import warm_first_step as _warm_the_card

    torch.cuda.manual_seed(1234)
    before = torch.cuda.get_rng_state()
    thread = _warm_the_card("cuda")
    assert thread is not None
    thread.join(timeout=60)
    assert not thread.is_alive()
    assert torch.equal(torch.cuda.get_rng_state(), before)


def test_console_keeps_the_exit_code_and_the_output():
    """A usage error through the fast path: the code survives and so does stderr.

    ``design sample`` with no arguments fails in click, before torch is imported, so
    this is a cheap end-to-end check that ``os._exit`` is reached and that nothing
    written on the way out is lost to it.
    """
    source = (
        "import sys; from foldjet.cli import console; "
        "sys.argv = ['foldjet', 'design', 'sample']; console()"
    )
    done = subprocess.run(
        [PYTHON, "-c", source], capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 2, done.stderr
    assert "STRUCTURE" in done.stderr or "Missing argument" in done.stderr


def test_esm3_commands_skip_finalisation_and_other_generate_models_do_not(monkeypatch):
    """``design generate esm3`` and ``design esm3`` end with ``os._exit``; other models keep their handlers."""
    from foldjet import cli

    monkeypatch.setattr(cli, "main", lambda: 0)
    ended = []
    monkeypatch.setattr(cli.os, "_exit", ended.append)
    cases = (
        (["design", "generate", "esm3", "--help"], True),
        (["design", "esm3"], True),
        (["design", "generate", "boltzgen"], False),
        (["design", "generate"], False),
    )
    for argv, skipped in cases:
        ended.clear()
        monkeypatch.setattr(sys, "argv", ["foldjet", *argv])
        cli.console()
        assert bool(ended) is skipped, argv
