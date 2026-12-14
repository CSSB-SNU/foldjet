"""How `foldjet design sample` leaves its process.

The console script ends that one command with ``os._exit`` after flushing, which skips
interpreter finalisation and the CUDA context teardown (a fifth of a short run). The
risk of that shortcut is twofold -- output lost because it was still buffered, and the
list growing to a command that needs its ``atexit`` handlers -- so both are tested.
"""

import subprocess
import sys

PYTHON = sys.executable


def test_only_design_sample_skips_finalisation():
    """The fence: ``fold`` and ``fold-batch`` shut a server and workers down at exit."""
    from foldjet import cli

    assert cli._EXIT_WITHOUT_FINALISING == (("design", "sample"),)


def test_console_returns_normally_for_every_other_command(monkeypatch):
    from foldjet import cli

    monkeypatch.setattr(cli, "main", lambda: 7)
    monkeypatch.setattr(sys, "argv", ["foldjet", "fold", "af3"])
    assert cli.console() == 7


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
    done = subprocess.run(  # noqa: S603 - this interpreter, a literal program
        [PYTHON, "-c", source], capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 2, done.stderr
    assert "STRUCTURE" in done.stderr or "Missing argument" in done.stderr
