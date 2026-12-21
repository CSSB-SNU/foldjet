# ruff: noqa: E501, D401
"""``foldjet design <capability> <model>``: the command line of ``foldjet design``.

The shape is ``docs/guides/DESIGN_SEED.md`` section 5. ``foldjet.design.cli`` holds the commands; every
command here is a wrapper around the command of the same behaviour there (so its options, defaults and
output are the existing ones), or the ``hallucinate`` command that dispatches to the hallucination models.

::

    foldjet design generate    pxdesign | boltzgen | rfd4 | apnovo | esm3   (generated coordinates / tracks)
    foldjet design hallucinate bindcraft | bindcraft2 | boltzdesign1 | ef2inv   (gradient through a predictor)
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

It is the ``foldjet design`` of the console (``foldjet.cli`` adds ``design_v2``); ``python -m foldjet.design.cli_v2``
runs it without the rest of the CLI.
"""

# ruff: noqa: PLC0415 - optional commands remain lazy

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import rich_click as click

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = ["ALIASES", "CAPABILITIES", "design_v2", "main"]

#: capability -> models. The first entry of each is the default of the old command.
CAPABILITIES: dict[str, tuple[str, ...]] = {
    "generate": ("pxdesign", "boltzgen", "rfd4", "apnovo", "esm3"),
    "hallucinate": ("bindcraft", "bindcraft2", "boltzdesign1", "ef2inv"),
    "sequence": ("proteinmpnn", "ligandmpnn", "esmif1"),
}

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


def seed_option(function: Callable[..., Any]) -> Callable[..., Any]:
    """The one ``--seed`` of the contract."""
    return click.option(
        "--seed", default=0, show_default=True, type=int, help=_SEED_HELP
    )(function)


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
        params.append(
            click.Option(
                ["--seed"],
                default=0,
                show_default=True,
                type=int,
                help=_SEED_HELP,
            )
        )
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

    ``base`` is the class of the command in :mod:`foldjet.design.cli` this one wraps: a model that has its own command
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

    generate MODEL: diffusion over coordinates (pxdesign, boltzgen, rfd4).
    hallucinate MODEL: gradient design through a predictor (bindcraft, bindcraft2, boltzdesign1, ef2inv).
    sequence score|sample [MODEL]: sequence design (proteinmpnn, ligandmpnn).

    Every command takes --seed (default 0). The old command names still work.
    """


def build() -> click.Group:
    """Assemble the group from the commands of ``foldjet.design.cli`` as they are now."""
    from foldjet.design import cli as old

    commands = old.design.commands
    group = click.Group("design", help=_HELP)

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

    # the owner's own command if cli.py has one; the skeleton below until then
    if "hallucinate" in commands:
        group.add_command(_wrapped(commands["hallucinate"], name="hallucinate"))
    else:
        group.add_command(hallucinate)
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


#: model -> ``(module, attribute)`` of the function that runs it from this command's
#: options. The hallucination owners fill these in; the contract for them is
#: ``run(**options) -> int`` with ``options["seed"]`` the RUN seed (not a child).
HALLUCINATION_HOOKS: dict[str, tuple[str, str]] = {
    "bindcraft": ("foldjet.design.hallucination.bindcraft", "run_from_cli"),
    "bindcraft2": ("foldjet.design.hallucination.bindcraft2", "run_from_cli"),
    "boltzdesign1": ("foldjet.design.hallucination.boltzdesign", "run_from_cli"),
    "ef2inv": ("foldjet.design.hallucination.ef2inv", "run_from_cli"),
}


@click.command("hallucinate")
@click.argument("model", type=click.Choice(CAPABILITIES["hallucinate"]))
@click.option(
    "--target",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="The target structure (PDB or mmCIF).",
)
@click.option("--binder-length", required=True, type=click.IntRange(min=1))
@click.option("--hotspot", help="Target residues the binder should contact: A56,A58.")
@click.option(
    "--settings",
    type=click.Path(exists=True, dir_okay=False),
    help="The release's own settings file (BindCraft's JSON).",
)
@click.option("--num", default=1, show_default=True, type=click.IntRange(min=1))
@click.option("--out", required=True, type=click.Path(file_okay=False))
@seed_option
def hallucinate(
    *,
    model: str,
    target: str,
    binder_length: int,
    hotspot: str | None,
    settings: str | None,
    num: int,
    out: str,
    seed: int,
) -> int:
    """Design a binder by gradient descent through MODEL's predictor.

    Trajectory ``i`` of a run is seeded from ``derive(seed, "trajectory", i)``, so a
    run of ``--num 1`` and one of ``--num 8`` start from the same first trajectory.
    """
    import importlib

    from foldjet.utils import seed as seeding

    module_name, attribute = HALLUCINATION_HOOKS[model]
    try:
        hook = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as error:
        message = (
            f"hallucinate {model} is a skeleton: {module_name}.{attribute}(**options) "
            "is not written yet (it belongs to that model's owner); the Python API "
            f"({module_name}) runs it today"
        )
        raise click.ClickException(message) from error
    return int(
        hook(
            target=target,
            binder_length=binder_length,
            hotspot=hotspot,
            settings=settings,
            num=num,
            out=out,
            seed=seed,
            trajectory_seed=lambda i: seeding.derive(seed, "trajectory", i),
        )
    )


design_v2 = build()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the group (``python -m foldjet.design.cli_v2 ...``)."""
    try:
        design_v2.main(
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
