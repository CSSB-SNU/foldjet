"""The shared option set of ``foldjet design``: each option is defined ONCE here, every command takes it from here.

Torch-free (``foldjet design --help`` imports this module), and data first: a command asks for ``seed()`` or
``accept_terms("--i-have-read-the-esm3-terms", name="acknowledged", help=...)`` and gets the click option; the
spelling, default, type and ``show_default`` of a shared option can then only change in one place.  A model-specific
option (its own flag, its own choices) stays on its command.

Also here: :func:`user_errors`, the one place a library failure becomes a one-line click error.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import rich_click as click

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

__all__ = [
    "BUILD_ERRORS",
    "RUN_ERRORS",
    "accept_terms",
    "apply",
    "backend",
    "deterministic",
    "device",
    "graph",
    "num",
    "out_dir",
    "precision",
    "seed",
    "seed_parameter",
    "user_errors",
    "weights_dir",
]

#: What a model run may raise for a reason the user can act on (a missing file, a bad value, a library that is not
#: installed, a CUDA / engine failure): shown as one line instead of a traceback.
RUN_ERRORS: tuple[type[BaseException], ...] = (
    ImportError,
    OSError,
    ValueError,
    RuntimeError,
)
#: The same for the commands that only read and write files (data builders): a RuntimeError there is a bug and keeps
#: its traceback.
BUILD_ERRORS: tuple[type[BaseException], ...] = (ImportError, OSError, ValueError)

#: The one ``--seed`` (an option decorator for a command, a parameter object for a wrapped one).
_SEED: dict[str, Any] = {"default": 0, "show_default": True, "type": int}


@contextlib.contextmanager
def user_errors(*errors: type[BaseException]) -> Iterator[None]:
    """Turn ``errors`` (default :data:`RUN_ERRORS`) raised inside the block into ``click.ClickException(str(error))``.

    ``user_errors(*RUN_ERRORS, KeyError)`` adds to the default.  A ``click.ClickException`` raised inside passes through.
    """
    caught = errors or RUN_ERRORS
    try:
        yield
    except click.ClickException:
        raise
    except caught as error:
        raise click.ClickException(str(error)) from error


def apply(
    function: Callable[..., Any],
    *options: Callable[[Callable[..., Any]], Callable[..., Any]],
) -> Callable[..., Any]:
    """Apply ``options`` so that the first listed comes first in ``--help`` (decorators apply bottom-up)."""
    for option in reversed(options):
        function = option(function)
    return function


def seed(help: str | None = None) -> Callable[..., Any]:  # noqa: A002 - click's own keyword
    """``--seed``: default 0, the one meaning of ``foldjet.runtime.utils.seed`` (docs/guides/DESIGN_SEED.md)."""
    return click.option("--seed", **_SEED, help=help)


def deterministic(help: str) -> Callable[..., Any]:  # noqa: A002
    """``--deterministic/--no-deterministic`` (default: the model's row in :mod:`foldjet.models.design.shared.registry`)."""
    return click.option(
        "--deterministic/--no-deterministic", default=None, show_default=True, help=help
    )


def accept_terms(
    *aliases: str,
    name: str = "accept_terms",
    help: str,  # noqa: A002 - click's own keyword
) -> Callable[..., Any]:
    """``--accept-terms`` (:data:`foldjet.models.design.shared.terms.FLAG`) plus a model's older spellings of the same flag."""
    return click.option("--accept-terms", *aliases, name, is_flag=True, help=help)


def graph(help: str | None = None) -> Callable[..., Any]:  # noqa: A002
    """``--graph/--no-graph`` (CUDA-graph replay), on by default."""
    return click.option(
        "--graph/--no-graph", default=True, show_default=True, help=help
    )


def device(default: str = "cuda") -> Callable[..., Any]:
    """``--device``."""
    return click.option("--device", default=default, show_default=True)


def precision(
    choices: tuple[str, ...] = ("bf16", "fp32"), default: str = "bf16"
) -> Callable[..., Any]:
    """``--precision``."""
    return click.option(
        "--precision",
        type=click.Choice(list(choices)),
        default=default,
        show_default=True,
    )


def backend(
    choices: tuple[str, ...],
    default: str,
    help: str | None = None,  # noqa: A002 - click's own keyword
) -> Callable[..., Any]:
    """``--backend`` of the engine modules."""
    return click.option(
        "--backend",
        default=default,
        show_default=True,
        type=click.Choice(list(choices)),
        help=help,
    )


def num(help: str, default: int = 1, *flags: str) -> Callable[..., Any]:  # noqa: A002
    """``--num``: how many designs / sequences (at least 1)."""
    return click.option(
        *(flags or ("--num",)),
        default=default,
        show_default=True,
        type=click.IntRange(min=1),
        help=help,
    )


def out_dir(*, required: bool = False, help: str | None = None) -> Callable[..., Any]:  # noqa: A002
    """``--out``: an output directory (not required to exist)."""
    return click.option(
        "--out",
        required=required,
        type=click.Path(file_okay=False, path_type=Path),
        help=help,
    )


def weights_dir(help: str, *, required: bool = False) -> Callable[..., Any]:  # noqa: A002
    """``--weights``: a weights directory the user downloaded (must exist)."""
    return click.option(
        "--weights",
        required=required,
        type=click.Path(exists=True, file_okay=False, path_type=Path),
        help=help,
    )


def seed_parameter(help: str | None = None) -> click.Option:  # noqa: A002
    """The same ``--seed`` as a parameter object (a command that is wrapped after it was built gets it appended)."""
    return click.Option(["--seed"], **_SEED, help=help)
