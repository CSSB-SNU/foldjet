"""Resolve where a prediction is written.

``--out`` may be any directory: a relative path is taken from the current
directory, an absolute one as given. Without ``--out`` a prediction goes to
``foldjet_out/<target>`` under the current directory (or under the configured
``paths.runs`` when that is set), with ``_2``, ``_3``, ... appended when the directory
already holds files, so a rerun never overwrites an earlier result.
"""

from __future__ import annotations

from pathlib import Path

from foldjet.config import get_config

DEFAULT_PARENT = "foldjet_out"


def output_directory(value: str | Path) -> Path:
    """Resolve a library-owned destination relative to the caller's directory."""
    path = Path(value).expanduser().resolve()
    if path.exists() and not path.is_dir():
        message = (
            f"--out {value} is a file; give a directory (it is created if missing)"
        )
        raise ValueError(message)
    return path


def default_parent() -> Path:
    """The configured ``paths.runs`` if set, else ./foldjet_out (no env var is read)."""
    configured = get_config().paths.runs
    return configured.expanduser() if configured else Path.cwd() / DEFAULT_PARENT


def _unused(directory: Path) -> Path:
    """``directory`` itself if absent or empty, else the first free ``_N`` sibling."""
    candidate, number = directory, 1
    while candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        number += 1
        candidate = directory.with_name(f"{directory.name}_{number}")
    return candidate


def run_directory(
    value: str | Path | None = None,
    *,
    model: str = "prediction",
    name: str | None = None,
) -> Path:
    """Resolve an output directory without creating it.

    An explicit ``value`` is used as given (relative to the current directory).
    ``None`` gives ``<default parent>/<name or model>``, made unique.
    """
    if value is not None:
        return output_directory(value)
    return _unused((default_parent() / (name or model)).resolve())
