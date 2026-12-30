"""The ``colabdesign`` options of ``foldjet design hallucinate``, defined once and torch-free.

:mod:`foldjet.models.design.cli.commands` applies :func:`colabdesign_options` and turns what they produce
into the runner's ``Options.extra`` with :func:`extras`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import rich_click as click

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["colabdesign_options", "extras", "runs_without_target"]

#: Kept literal so a command line imports no torch; tests assert these equal
#: ``colabdesign.PROTOCOLS`` / ``SCHEDULES`` and ``optim.OPTIMISERS``.
PROTOCOLS = ("fixbb", "hallucination", "binder", "partial")
SCHEDULES = (
    "design_3stage",
    "design_logits",
    "design_soft",
    "design_hard",
    "design_semigreedy",
    "design_pssm_semigreedy",
)
OPTIMISERS = ("sgd", "adam", "adagrad", "rmsprop")

_OPTIONS = (
    click.option(
        "--protocol",
        type=click.Choice(PROTOCOLS),
        default="binder",
        show_default=True,
        help="colabdesign: which AfDesign protocol (fixbb: --target structure; hallucination: "
        "--binder-length residues, no target; binder: --target + --binder-length, or "
        "--binder-chain to redesign; partial: --target + --pos).",
    ),
    click.option(
        "--schedule",
        type=click.Choice(SCHEDULES),
        default="design_3stage",
        show_default=True,
        help="colabdesign: the design_* entry point to run.",
    ),
    click.option(
        "--iters",
        help="colabdesign: iterations for --schedule (design_3stage: soft,temp,hard; "
        "design_pssm_semigreedy: soft,hard; the rest: N).",
    ),
    click.option(
        "--tries",
        default=10,
        show_default=True,
        help="colabdesign: semigreedy tries per step.",
    ),
    click.option(
        "--copies",
        default=1,
        show_default=True,
        help="colabdesign: copies of an oligomer or repeat.",
    ),
    click.option(
        "--homooligomer",
        is_flag=True,
        help="colabdesign: the structure's chains are copies of one.",
    ),
    click.option(
        "--repeat",
        is_flag=True,
        help="colabdesign: tie the sequence of a repeat within one chain.",
    ),
    click.option(
        "--binder-chain",
        help="colabdesign binder: redesign this chain of --target instead of hallucinating.",
    ),
    click.option(
        "--pos",
        help="colabdesign partial: residues the supervised losses read (1,2-10,B5).",
    ),
    click.option(
        "--fix-pos",
        help="colabdesign fixbb/partial: positions kept at their native amino acid.",
    ),
    click.option(
        "--fix-seq",
        is_flag=True,
        help="colabdesign partial: keep every supervised position native.",
    ),
    click.option(
        "--use-templates",
        is_flag=True,
        help="colabdesign fixbb/partial: also hand the structure to the template embedder.",
    ),
    click.option(
        "--omit-aas",
        default="",
        help="colabdesign: amino acids no design may use (rm_aa, e.g. C,W).",
    ),
    click.option(
        "--optimizer",
        type=click.Choice(OPTIMISERS),
        default="sgd",
        show_default=True,
        help="colabdesign: the optax optimiser at unit step.",
    ),
    click.option(
        "--learning-rate",
        default=0.1,
        show_default=True,
        help="colabdesign: learning rate.",
    ),
    click.option(
        "--num-models",
        default=1,
        show_default=True,
        help="colabdesign: parameter sets averaged per step.",
    ),
    click.option(
        "--dropout/--no-dropout",
        default=True,
        show_default=True,
        help="colabdesign: dropout in the gradient stages.",
    ),
    click.option(
        "--weight",
        "weight_overrides",
        multiple=True,
        help="colabdesign: a loss weight, NAME=VALUE (repeatable): con=1,i_con=0.5,dgram_cce=1,...",
    ),
)

#: The keyword names ``colabdesign_options`` adds to a command.
NAMES = (
    "protocol",
    "schedule",
    "iters",
    "tries",
    "copies",
    "homooligomer",
    "repeat",
    "binder_chain",
    "pos",
    "fix_pos",
    "fix_seq",
    "use_templates",
    "omit_aas",
    "optimizer",
    "learning_rate",
    "num_models",
    "dropout",
    "weight_overrides",
)


def colabdesign_options(command: Callable[..., Any]) -> Callable[..., Any]:
    """Add the ColabDesign options to a click command."""
    for option in reversed(_OPTIONS):
        command = option(command)
    return command


def extras(**given: Any) -> dict[str, Any]:
    """``Options.extra`` from the keyword arguments the options produced."""
    out = {name: given[name] for name in NAMES if name in given}
    raw = out.pop("weight_overrides", ())
    out["weights"] = _weights(raw)
    iters = out.pop("iters", None)
    out["iters"] = tuple(int(i) for i in iters.split(",")) if iters else None
    return out


def _weights(raw: tuple[str, ...]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for item in raw:
        name, _, value = item.partition("=")
        try:
            weights[name.strip()] = float(value)
        except ValueError as error:
            msg = f"--weight expects NAME=VALUE, got {item!r}"
            raise click.UsageError(msg) from error
    return weights


def runs_without_target(model: str, extra: dict[str, Any], out: object) -> bool:
    """A ColabDesign ``hallucination`` run has no target to trigger the run: ``--out`` does."""
    return (
        model == "colabdesign"
        and extra.get("protocol") == "hallucination"
        and out is not None
    )
