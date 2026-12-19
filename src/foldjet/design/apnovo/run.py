"""Run upstream's AlphaProtein Novo pipeline from the user's own installation.

Connect-only, like FoldJet's AlphaFold 3 path: the user installs ``alphaprotein_novo``
and ``alphafold3`` in their own environment and downloads the weights themselves;
FoldJet never fetches, copies or redistributes them. The weights' terms are printed
on every run and the run refuses to start until the user has passed
``--accept-apn-terms`` on that command line themselves. There is no environment
variable, config file or remembered answer that accepts for them.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

__all__ = [
    "TERMS_NOTICE",
    "ApnovoError",
    "build_command",
    "check_acknowledged",
    "locate",
    "run",
]

TERMS_URL = (
    "https://github.com/google-deepmind/alphaprotein-novo/blob/main/WEIGHTS_TERMS_OF_USE.md"
)
POLICY_URL = (
    "https://github.com/google-deepmind/alphaprotein-novo/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md"
)

TERMS_NOTICE = f"""\
AlphaProtein Novo -- model parameters terms of use (summary; the full text governs)
  {TERMS_URL}
  {POLICY_URL}

  * The AP Novo generator parameters and their Output are available ONLY for
    non-commercial use by, or on behalf of, non-commercial organizations
    (universities, non-profits, research institutes, educational, journalism and
    government bodies). Not for commercial activities, nor for research on behalf
    of a commercial organization.
  * You must not publish or share the parameters (sharing inside your own
    organization is allowed). FoldJet does not ship, download or copy them.
  * You must not use Output to train, fine-tune or distill models for de novo
    protein/enzyme design, structure generation or sequence design.
  * Output stays subject to the AP Novo Output Terms of Use.
  * The folding stage uses AlphaFold 3 parameters, under their own, separate terms.

FoldJet only runs your own installation. By passing --accept-apn-terms you state
that YOU have read these terms and are entitled to accept them. FoldJet never
accepts them for you.
"""

_FLAG = "--accept-apn-terms"


class ApnovoError(RuntimeError):
    """The run cannot start; the message says what to do."""


def check_acknowledged(accepted: bool, *, stream=None) -> None:
    """Print the notice, then refuse unless the user typed the flag on this command."""
    out = stream if stream is not None else sys.stderr
    out.write(TERMS_NOTICE)
    out.flush()
    if not accepted:
        message = (
            "AlphaProtein Novo's terms are shown above and have not been accepted: "
            f"read them, and if they apply to you rerun with {_FLAG}."
        )
        raise ApnovoError(message)


def locate(apn_dir: Path | None, apn_python: Path | None) -> tuple[Path, Path]:
    """``(checkout, interpreter)``: the flags, else $APN_DIR / $APN_PYTHON; never a search."""
    checkout = apn_dir or (Path(os.environ["APN_DIR"]) if "APN_DIR" in os.environ else None)
    python = apn_python or (Path(os.environ["APN_PYTHON"]) if "APN_PYTHON" in os.environ else None)
    if checkout is None or not (Path(checkout) / "run_pipeline.py").is_file():
        message = (
            "AlphaProtein Novo is not connected: give --apn-dir (or $APN_DIR) as your "
            "checkout of github.com/google-deepmind/alphaprotein-novo (the directory "
            "with run_pipeline.py)"
        )
        raise ApnovoError(message)
    if python is None or not Path(python).is_file():
        message = (
            "give --apn-python (or $APN_PYTHON): the interpreter of the environment "
            "where alphaprotein_novo, jax and alphafold3 are installed"
        )
        raise ApnovoError(message)
    return Path(checkout), Path(python)


def build_command(
    checkout: Path,
    python: Path,
    manifest: Path,
    out: Path,
    arguments: tuple[str, ...] = (),
) -> list[str]:
    """Upstream's ``run_pipeline.py`` command line; ``arguments`` are its own flags, untouched."""
    return [
        str(python),
        str(checkout / "run_pipeline.py"),
        f"--manifest={manifest}",
        f"--output_dir={out}",
        *arguments,
    ]


def run(
    *,
    manifest: Path,
    out: Path,
    accepted: bool,
    apn_dir: Path | None = None,
    apn_python: Path | None = None,
    arguments: tuple[str, ...] = (),
) -> int:
    """Show the terms, require the flag, then run upstream and return its exit code."""
    check_acknowledged(accepted)
    checkout, python = locate(apn_dir, apn_python)
    command = build_command(checkout, python, manifest, out, arguments)
    return subprocess.run(command, check=False, cwd=checkout).returncode  # noqa: S603
