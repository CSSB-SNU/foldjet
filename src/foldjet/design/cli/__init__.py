"""``foldjet design <capability> <model>``: the command line of ``foldjet design``.

The shape is ``docs/guides/DESIGN_SEED.md`` section 5. ``foldjet.design.cli.commands`` holds the commands; every
command here is a wrapper around the command of the same behaviour there (so its options, defaults and
output are the existing ones), or the ``hallucinate`` command that dispatches to the hallucination models.

::

    foldjet design generate    pxdesign | boltzgen | rfd4 | apnovo | esm3 | genie3   (generated coordinates / tracks)
    foldjet design hallucinate bindcraft | bindcraft2 | boltzdesign1 | ef2inv | mosaic | colabdesign   (gradient through a predictor)
    foldjet design sequence score  | sample  [proteinmpnn | ligandmpnn | esmif1]
    foldjet design train       ...                              (as today)

and the old names -- ``score``, ``sample``, ``binder``, ``mpnn-train``, ``mpnn-prepare``,
``esm3``, ``esmif1``
-- keep working, listed in :data:`ALIASES` and hidden from ``--help``.

``--seed`` is on every command that draws a random number, with the one meaning
``foldjet.utils.seed`` defines: default 0 (a run is reproducible without asking),
and the same seed, settings, hardware and FoldJet version give the same output where the
model allows (``docs/guides/DESIGN_SEED.md`` section 2). What a wrapper does with it:

* a release that has its own seed flag gets it translated (PXDesign: ``--seeds N``);
* a release that has none (BoltzGen's ``run``) is run inside ``seed_all``;
* a command with a typed ``--seed`` already (``score``, ``sample``, ``generate rfd4``,
  ``mpnn-train``) gets the user's value unchanged, and the process is seeded as well, so
  an unseeded generator behind it is still covered.

It is the ``foldjet design`` of the console (``foldjet.cli`` adds ``design_group``); ``python -m foldjet.design.cli``
runs it without the rest of the CLI.
"""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any

import rich_click as click

from foldjet.design.cli import options
from foldjet.design.shared import registry

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = ["ALIASES", "CAPABILITIES", "design_group", "main"]

#: capability -> models. The first entry of each is the default of the old command.
CAPABILITIES: dict[str, tuple[str, ...]] = registry.capabilities()

#: every name ``foldjet design`` answers to today -> its place in the target shape.
ALIASES: dict[str, str] = {
    "score": "sequence score",
    "sample": "sequence sample",
    "generate": "generate <model>",
    "binder": "generate <model> -- <the release's own arguments>",
    "hallucinate": "hallucinate <model>",
    "esm3": "generate esm3",
    "esmif1": "sequence sample|score esmif1",
    "train": "train",
    "mpnn-train": "train --model proteinmpnn|ligandmpnn   (`mpnn-train` stays as a hidden alias)",
    "mpnn-prepare": "sequence prepare   (proposal; `mpnn-prepare` stays)",
    "train-smoke-data": "train-smoke-data   (BoltzGen smoke training set; no random draw)",
    "pxdesign-build-data": "pxdesign-build-data   (PXDesign training shards from raw CIFs; no random draw)",
    "pxdesign-smoke-data": "pxdesign-smoke-data   (PXDesign smoke training set; no random draw)",
    "apnovo-train-data": "apnovo-train-data   (AlphaProtein Novo atom37 training shards from CIFs; no random draw)",
}


_SEED_HELP = (
    "Run seed: the same seed and settings give the same designs "
    "(docs/guides/DESIGN_SEED.md)."
)


def _params(command: click.Command) -> list[click.Parameter]:
    return [copy.copy(parameter) for parameter in command.params]


def _wrapped(
    command: click.Command,
    *,
    name: str,
    translate: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    hidden: bool = False,
    model: Sequence[str] | None = None,
    cls: type[click.Command] = click.Command,
) -> click.Command:
    """``command`` with the contract's ``--seed`` and a seeded process around its body.

    ``translate`` rewrites the keyword arguments before the original body sees them (the
    place a seed becomes a release's own flag); ``--seed`` is removed from them when the
    original has no such parameter.
    """
    original = command.callback
    if original is None:
        message = f"{command.name} has no callback to wrap"
        raise ValueError(message)
    has_seed = any(parameter.name == "seed" for parameter in command.params)

    def callback(**kwargs: Any) -> Any:
        from foldjet.utils import seed as seeding

        seed = int(kwargs["seed"])
        # the process-wide families, from a child of the run seed: an unseeded
        # generator behind the release's own handling is covered too
        seeding.seed_all(seeding.derive(seed, "process"))
        if translate is not None:
            kwargs = translate(kwargs)
        if not has_seed:
            kwargs.pop("seed", None)
        return original(**kwargs)

    params = _params(command)
    if not has_seed:
        params.append(options.seed_parameter(_SEED_HELP))
    result = cls(
        name,
        params=params,
        callback=callback,
        help=command.help,
        short_help=command.short_help,
        context_settings=command.context_settings,
        hidden=hidden,
    )
    result.model_names = tuple(model or ())  # type: ignore[attr-defined]
    return result


def _px_seed(kwargs: dict[str, Any]) -> dict[str, Any]:
    """PXDesign's own ``--seeds``, from ``--seed``, unless the command line has one."""
    arguments = tuple(kwargs.get("arguments", ()))
    if kwargs.get("model") == "pxdesign" and "infer" in arguments:
        if any(a == "--seeds" or a.startswith("--seeds=") for a in arguments):
            click.echo(
                "pxdesign: --seeds on the command line wins; --seed is not used",
                err=True,
            )
        else:
            arguments = (*arguments, "--seeds", str(kwargs["seed"]))
    return {**kwargs, "arguments": arguments}


def _leading_model(
    models: Sequence[str], base: type[click.Command] = click.Command
) -> type[click.Command]:
    """A command class that takes an optional leading MODEL word, then the old command line.

    ``base`` is the class of the command in :mod:`foldjet.design.cli.commands` this one wraps: a model that has its own command
    line there (``sample esmif1``) is dispatched by that class, so its word is left for it instead of being eaten here.
    """

    class WithModel(base):  # type: ignore[valid-type, misc]
        def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
            dispatched = tuple(getattr(self, "delegate_models", ()))
            if args and args[0] in models and args[0] not in dispatched:
                ctx.meta["foldjet.design.model"] = args[0]
                args = args[1:]
            return super().parse_args(ctx, args)

    return WithModel


_HELP = """Design, by capability, with the model as a parameter.

    models: list all design models (--json / --plain / --capability).
    generate MODEL: diffusion / masked generation (pxdesign, boltzgen, rfd4, apnovo, esm3, genie3).
    hallucinate MODEL: gradient design through a predictor (bindcraft, bindcraft2, boltzdesign1, ef2inv, mosaic, colabdesign).
    sequence score|sample [MODEL]: fixed-backbone sequence design (proteinmpnn, ligandmpnn, esmif1).
    train: train a design model (rfd4, pxdesign, boltzgen, apnovo, proteinmpnn, ligandmpnn).

    Every command takes --seed (default 0). Quickstart: docs/guides/DESIGN-QUICKSTART.md.
    """


@click.command("models")
@click.option(
    "--capability",
    type=click.Choice(registry.CAPABILITY_ORDER, case_sensitive=False),
    default=None,
    help="Filter by capability (generate, hallucinate, sequence).",
)
@click.option(
    "--json", "as_json", is_flag=True, help="Print structured design model metadata."
)
@click.option("--plain", is_flag=True, help="Print tab-separated listing.")
def design_models_command(*, capability: str | None, as_json: bool, plain: bool) -> int:
    """List design models without loading Torch or weights."""
    if as_json and plain:
        message = "Choose --json or --plain."
        raise click.UsageError(message)
    rows = registry.describe_models(capability.lower() if capability else None)
    if as_json:
        click.echo(json.dumps(rows, indent=2))
    elif plain:
        for row in rows:
            click.echo(
                f"{row['model']}\t{row['capability']}\t{row['runtime']}\t{row['summary']}"
            )
    else:
        from rich.console import Console
        from rich.table import Table

        table = Table(title="FoldJet design models", header_style="bold cyan")
        table.add_column("Model", style="bold")
        table.add_column("Capability")
        table.add_column("Runtime")
        table.add_column("MPNN")
        table.add_column("Summary")
        for row in rows:
            table.add_row(
                row["model"],
                row["capability"],
                row["runtime"],
                row["mpnn"] or "-",
                row["summary"],
            )
        Console().print(table)
    return 0


def build() -> click.Group:
    """Assemble the group from the commands of ``foldjet.design.cli.commands`` as they are now."""
    from foldjet.design.cli import commands as impl

    commands = impl.design.commands  # the per-model commands, by name
    group = click.Group("design", help=_HELP)
    group.add_command(design_models_command)

    generate = _wrapped(
        commands["generate"],
        name="generate",
        translate=_px_seed,
        cls=type(commands["generate"]),
    )
    group.add_command(generate)

    sequence = click.Group("sequence", help="Sequence design on a fixed backbone.")
    for verb in ("score", "sample"):
        wrapped = _wrapped(
            commands[verb],
            name=verb,
            model=CAPABILITIES["sequence"],
            cls=_leading_model(CAPABILITIES["sequence"], type(commands[verb])),
        )
        sequence.add_command(wrapped)
    group.add_command(sequence)

    group.add_command(_wrapped(commands["hallucinate"], name="hallucinate"))
    group.add_command(_wrapped(commands["train"], name="train"))

    # the old names, hidden, behaving as they do today (plus the contract's --seed)
    # the verbs dispatch a model with its own command line (``sample esmif1 --checkpoint ...``): keep their class
    group.add_command(
        _wrapped(
            commands["score"], name="score", hidden=True, cls=type(commands["score"])
        )
    )
    group.add_command(
        _wrapped(
            commands["sample"], name="sample", hidden=True, cls=type(commands["sample"])
        )
    )
    group.add_command(
        _wrapped(commands["binder"], name="binder", translate=_px_seed, hidden=True)
    )
    group.add_command(_wrapped(commands["mpnn-train"], name="mpnn-train", hidden=True))
    for old_name in ("esm3", "esmif1"):  # the models' own older top-level spellings
        if old_name in commands:
            group.add_command(_wrapped(commands[old_name], name=old_name, hidden=True))
    group.add_command(commands["mpnn-prepare"])  # no random draw: no --seed
    if "train-smoke-data" in commands:
        group.add_command(
            commands["train-smoke-data"]
        )  # builds files from CIFs: no --seed
    for builder in ("pxdesign-build-data", "pxdesign-smoke-data", "apnovo-train-data"):
        if builder in commands:
            group.add_command(commands[builder])  # builds files from CIFs: no --seed
    return group


design_group = build()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the group (``python -m foldjet.design.cli ...``)."""
    try:
        design_group.main(
            args=list(argv) if argv is not None else None, standalone_mode=False
        )
    except click.exceptions.Exit as error:
        return int(error.exit_code)
    except click.ClickException as error:
        error.show()
        return int(error.exit_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
