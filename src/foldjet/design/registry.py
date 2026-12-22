# ruff: noqa: E501, D401
"""The design models of ``foldjet design``, one row each: the data every command layer reads.

A model is added to the command line by adding a row here (plus the command of its own options, if it has some). What
used to be four hand-kept tables -- the capability lists of ``cli_v2``, the per-model ``--deterministic`` default, the
generators wired to ``--mpnn`` and the ``generate``/``sample``/``score`` dispatch -- is derived from :data:`MODELS`.

Torch-free: ``foldjet design --help`` imports this module.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "CAPABILITY_ORDER",
    "MODELS",
    "Model",
    "capabilities",
    "deterministic_defaults",
    "dispatch_commands",
    "mpnn_handoff_models",
    "mpnn_stage_models",
]

CAPABILITY_ORDER = ("generate", "hallucinate", "sequence")


@dataclass(frozen=True)
class Model:
    """One design model as the command line sees it."""

    name: str
    #: ``generate`` (diffusion over coordinates / tracks), ``hallucinate`` (gradient through a predictor) or
    #: ``sequence`` (sequence design on a fixed backbone).
    capability: str
    #: ``--deterministic`` without being asked (docs/guides/DESIGN_SEED.md section 7.1); ``None``: the model has no row
    #: in that table (it takes the flag's default, off).
    deterministic: bool | None = None
    #: ``--mpnn``: ``stage`` = the generator runs the sequence stage itself on coordinates it holds;
    #: ``handoff`` = the program driver hands its sampled coordinates over (``GenerationSpec.handoff``).
    mpnn: str | None = None
    #: Verb -> name of the command in :mod:`foldjet.design.cli` that has this model's OWN options, dispatched when the
    #: verb's first word names the model (``design generate esm3 --help``).
    commands: tuple[tuple[str, str], ...] = ()


#: The first model of each capability is the default of the old command. Order = the order ``--help`` and the
#: ``CAPABILITIES`` table list them.
MODELS: tuple[Model, ...] = (
    Model("pxdesign", "generate", deterministic=False, mpnn="handoff"),
    Model("boltzgen", "generate", deterministic=False),
    Model("rfd4", "generate", deterministic=False, mpnn="handoff"),
    Model("apnovo", "generate", mpnn="stage"),
    Model("esm3", "generate", commands=(("generate", "esm3_command"),)),
    Model("genie3", "generate", mpnn="stage"),
    Model("bindcraft", "hallucinate", deterministic=False, mpnn="stage"),
    Model("bindcraft2", "hallucinate", deterministic=False, mpnn="stage"),
    Model("boltzdesign1", "hallucinate", deterministic=False),
    Model("ef2inv", "hallucinate", deterministic=False),
    Model("mosaic", "hallucinate"),
    Model("colabdesign", "hallucinate"),
    Model("proteinmpnn", "sequence"),
    Model("ligandmpnn", "sequence"),
    Model(
        "esmif1",
        "sequence",
        commands=(("sample", "esmif1_sample_command"), ("score", "esmif1_score_command")),
    ),
)


def capabilities() -> dict[str, tuple[str, ...]]:
    """Capability -> its models, in row order."""
    return {c: tuple(m.name for m in MODELS if m.capability == c) for c in CAPABILITY_ORDER}


def deterministic_defaults() -> dict[str, bool]:
    """Model -> whether ``--deterministic`` is on without being asked, for the models that have a row."""
    return {m.name: m.deterministic for m in MODELS if m.deterministic is not None}


def mpnn_stage_models() -> tuple[str, ...]:
    """The generators whose designs reach the sequence stage in this process (sorted by name)."""
    return tuple(sorted(m.name for m in MODELS if m.mpnn == "stage"))


def mpnn_handoff_models() -> tuple[str, ...]:
    """The generators run through the program driver whose sampled coordinates FoldJet holds (sorted by name)."""
    return tuple(sorted(m.name for m in MODELS if m.mpnn == "handoff"))


def dispatch_commands(verb: str) -> dict[str, str]:
    """Model -> name of its own command for ``verb`` (``design <verb> <model> ...``)."""
    return {m.name: attribute for m in MODELS for v, attribute in m.commands if v == verb}
