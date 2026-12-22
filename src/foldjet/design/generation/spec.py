"""One generation program, three releases: PXDesign, BoltzGen and RFD4-Proteina.

All three design by **diffusion over coordinates**, and in this repository all three
are run the same way: hold the process's command line, put the engine's stacks under
whatever model the upstream program builds, call that program's own entry point, and
give the command line back. :mod:`foldjet.design.generation.driver` is that sequence
written once; this module is the three rows it is driven by.

What the user asked, and what the code answers. The table this started from had
"binder design by diffusion" (PXDesign, BoltzGen) and "backbone generation" (RFD4) as
two capabilities. They are not. What separates them is **what a run conditions on**
and **what comes out** -- a target to bind against versus nothing, a motif or a
symmetry; a complex whose designed chain already carries a sequence versus a bare
backbone that still needs :mod:`foldjet.design.mpnn.generate` to put one on it. Both
of those are fields (:attr:`GenerationSpec.conditioning`,
:attr:`GenerationSpec.output`), and no statement of the driver reads either. The
sampler itself is upstream's in all three cases, so there is not even a loop to
reconcile: the engine is installed under it and it runs.

What genuinely differs, and is therefore a field:

* **the entry point** (:attr:`entry`) and **how a command line reaches it**
  (:attr:`invoke`): PXDesign's is a ``click`` group that takes its arguments as a
  parameter, BoltzGen's and RFD4's read ``sys.argv``. Both are set for every row;
  neither is a flag only one release uses.
* **how a run's options are spelled** (:attr:`arguments`). PXDesign and BoltzGen take
  their own command line through untouched, which is deliberate -- a release's options
  stay its own -- so their builder is the identity. RFD4's is Hydra's
  ``key=value`` form plus the engine's padded lengths, which is why it has a real one
  (:func:`foldjet.design.rfd4.arguments`).
* **what a release imports and a run does not use** (:attr:`imports`). RFD4's package
  imports PEFT at its own import, and PEFT imports Transformer Engine: 1.9 s of a 43 s
  command, for a LoRA path that generation never takes. The driver enters this context
  before the program is imported, which is the only moment at which an import can be
  deferred; the other two rows have nothing to declare here, which is why it is a field
  and not a step.
* **what installs the engine** (:attr:`connect`): PXDesign's and BoltzGen's connectors
  hook the model class at its first forward; RFD4's trunk runner also captures CUDA
  graphs and compiles blocks. Each is the model module's own function.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import contextlib
    from collections.abc import Callable, Sequence

__all__ = [
    "BOLTZGEN",
    "MODELS",
    "PXDESIGN",
    "RFD4",
    "SPECS",
    "GenerationSpec",
    "model_and_arguments",
    "spec_for",
]


def _nothing() -> contextlib.AbstractContextManager[None]:
    """No import of this release's is deferred: the default :attr:`imports`."""
    # contextlib is a TYPE_CHECKING import in this module, and this is the one place
    # that needs it at run time
    from contextlib import nullcontext  # noqa: PLC0415

    return nullcontext()


def passthrough(argv: Sequence[str], **options: Any) -> list[str]:
    """A release's own command line, neither read nor rewritten.

    PXDesign's and BoltzGen's: FoldJet does not translate their flags, so a release's
    options -- and their meanings, and their defaults -- stay the release's.
    """
    del options
    return list(argv)


@dataclass(frozen=True)
class GenerationSpec:
    """One upstream diffusion-design program, as the driver needs it.

    The base value is PXDesign; the other two are :func:`dataclasses.replace` of it.
    """

    model: str
    #: The upstream project's name, for a message.
    upstream: str
    #: ``(module, attribute)`` of the entry point, imported only when a run starts.
    entry: tuple[str, str]
    #: What the program expects as ``argv[0]``.
    prog: str
    #: How the command line reaches the entry point. ``"argv"``: the program reads
    #: ``sys.argv`` and the entry takes no arguments. ``"click"``: the entry is a
    #: ``click`` command and takes ``args=`` with ``standalone_mode=False``, so it
    #: returns instead of calling ``sys.exit``.
    invoke: str
    #: ``(argv, **options) -> the program's command line``. :func:`passthrough` for a
    #: release whose own flags FoldJet does not rewrite.
    arguments: Callable[..., list[str]] = passthrough
    #: ``(**options) -> a context that puts the engine under this program's model``.
    #: The model module's own; set per row below, because importing it here would pull
    #: torch into every ``--help``.
    connect: Callable[..., contextlib.AbstractContextManager[Any]] | None = None
    #: ``() -> a context entered BEFORE the program's own package is imported``, for
    #: what that import costs a run that does not use it (RFD4's
    #: :func:`foldjet.design.rfd4.deferred_lora`). The driver holds it open for the
    #: whole run, so a deferred import still happens if something asks for it.
    imports: Callable[[], contextlib.AbstractContextManager[Any]] = _nothing
    #: What a run conditions on: ``"target"`` (a target to bind against),
    #: ``"free"`` (nothing, or a motif or a symmetry the spec file carries).
    conditioning: str = "target"
    #: What comes out: ``"complex"`` (a complex whose designed chain carries a
    #: sequence) or ``"backbone"`` (coordinates that still need a sequence).
    output: str = "complex"
    #: Engine options this row's :attr:`connect` takes, for a CLI to refuse the rest.
    options: tuple[str, ...] = field(default_factory=tuple)
    #: The program's own flag for a run seed (``--seed`` of FoldJet becomes this), or
    #: ``None`` if it has none (BoltzGen's ``run``) or takes it another way (RFD4).
    seed_flag: str | None = None
    #: ``(stage) -> a context that hands every finished design of this program to a
    #: :class:`foldjet.design.fused.SequenceStage` `` (``--mpnn``),
    #: or ``None`` where FoldJet does not hold the program's sampled coordinates (then
    #: ``--mpnn`` is refused with the reason).
    handoff: Callable[[Any], contextlib.AbstractContextManager[Any]] | None = None
    #: Why :attr:`handoff` is ``None`` (the CLI prints it).
    no_handoff: str = ""


def _pxdesign_connect(**options: Any):  # noqa: ANN202
    from foldjet.design import pxdesign  # noqa: PLC0415 -- torch only when a run starts

    return pxdesign.connected_models(**options)


def _boltzgen_imports():  # noqa: ANN202
    """The native gemmi / biotite are registered BEFORE ``boltzgen`` is imported: its modules bind ``biotite`` at import."""
    from contextlib import nullcontext  # noqa: PLC0415

    from foldjet.design.boltzgen import lanes  # noqa: PLC0415
    from foldjet.structure import bg_compat  # noqa: PLC0415

    lanes.spawn_standby()  # the stage pipeline's other lanes import while this process does
    if bg_compat.native_io_wanted():
        bg_compat.enable()
    return nullcontext()


def _boltzgen_connect(**options: Any):  # noqa: ANN202
    from foldjet.design import boltzgen  # noqa: PLC0415

    return boltzgen.connected_models(**options)


def _rfd4_connect(**options: Any):  # noqa: ANN202
    from foldjet.design import rfd4  # noqa: PLC0415

    return rfd4.generation_context(**options)


def _rfd4_arguments(argv: Sequence[str], **options: Any) -> list[str]:
    from foldjet.design import rfd4  # noqa: PLC0415

    return rfd4.arguments(*argv, **options)


def _rfd4_imports():  # noqa: ANN202
    from foldjet.design import rfd4  # noqa: PLC0415

    return rfd4.deferred_lora()


def _pxdesign_handoff(stage: Any):  # noqa: ANN202
    from foldjet.design.pxdesign import handoff  # noqa: PLC0415

    return handoff.sequence_handoff(stage)


def _rfd4_handoff(stage: Any):  # noqa: ANN202
    from foldjet.design.rfd4 import handoff  # noqa: PLC0415

    return handoff.sequence_handoff(stage)


#: BoltzGen: why it has no hand-off (printed by ``--mpnn``). The design step's
#: coordinates exist only in the forked writer processes
#: (``foldjet.design.boltzgen.core.background_writers``), and the stage that follows
#: upstream's design step is BoltzGen's OWN inverse-folding
#: step -- SolubleMPNN / BoltzIF -- which FoldJet already runs in this process on the
#: engine's MPNN (``core.batched_inverse_folding``, features handed over by
#: ``boltzgen.handoff``), reading the design step's files for the folding steps that
#: depend on them. A second sequence stage would produce sequences no later
#: BoltzGen step reads, and the hook would have to move coordinates out of the frozen
#: inference path.
_BOLTZGEN_NO_HANDOFF = (
    "boltzgen already runs its own inverse-folding step (SolubleMPNN on the engine's "
    "MPNN) in this process, and its design coordinates exist only in the "
    "forked writer processes (foldjet.design.boltzgen.core.background_writers); use "
    "`foldjet design generate boltzgen -- run ...` and its own protocol"
)


#: PXDesign (ByteDance, Apache-2.0): a condition embedder and a Protenix diffusion
#: module, sampled against a target.
PXDESIGN = GenerationSpec(
    model="pxdesign",
    upstream="PXDesign",
    entry=("pxdesign.runner.cli", "cli"),
    prog="pxdesign",
    invoke="click",
    connect=_pxdesign_connect,
    conditioning="target",
    output="complex",
    options=("backend", "parts", "draw", "workers"),
    seed_flag="--seeds",
    handoff=_pxdesign_handoff,
)

#: BoltzGen (HannesStark/boltzgen, MIT): a Boltz-2 trunk over the design spec, then a
#: CUDA-graphed diffusion module.
BOLTZGEN = GenerationSpec(
    model="boltzgen",
    upstream="BoltzGen",
    entry=("boltzgen.cli.boltzgen", "main"),
    prog="boltzgen",
    invoke="argv",
    connect=_boltzgen_connect,
    imports=_boltzgen_imports,
    conditioning="target",
    output="complex",
    options=("backend", "parts", "graphs", "workers"),
    no_handoff=_BOLTZGEN_NO_HANDOFF,
)

#: RFD4-Proteina: the same diffusion, conditioned on a spec file rather than a target,
#: and producing a backbone that still needs a sequence. Its command line is Hydra's,
#: so it is the one row with an ``arguments`` builder that is not the identity.
RFD4 = GenerationSpec(
    model="rfd4",
    upstream="RFD4-Proteina",
    entry=("script_utils.entrypoints", "generate"),
    prog="rfd4-generate",
    invoke="argv",
    arguments=_rfd4_arguments,
    connect=_rfd4_connect,
    imports=_rfd4_imports,
    conditioning="free",
    output="backbone",
    options=("weights", "engine", "graph", "compile", "network", "draw"),
    handoff=_rfd4_handoff,
)

#: Every generation program, by name.
SPECS = {spec.model: spec for spec in (PXDESIGN, BOLTZGEN, RFD4)}

#: The names :func:`spec_for` takes, for a CLI's ``--help``.
MODELS = tuple(SPECS)


def spec_for(model: str) -> GenerationSpec:
    """The spec of ``model``, one of :data:`MODELS`."""
    try:
        return SPECS[model]
    except KeyError:
        msg = f"unknown generation model {model!r}; known: {list(MODELS)}"
        raise KeyError(msg) from None


def model_and_arguments(
    model: str, arguments: Sequence[str], *, default: str
) -> tuple[str, tuple[str, ...]]:
    """``(model, arguments)`` with a release's own first word put back where it belongs.

    A passthrough release takes its own command line after a ``--``, and the model name
    before it is optional -- so ``binder -- infer -i target.yaml`` reached click with
    one list of positionals and the first, ``infer``, filled MODEL: the command raised
    "unknown generation model 'infer'" on a line its own help gives. A first positional
    that is not one of :data:`MODELS` is the release's own first word: it goes back at
    the head of ``arguments`` and ``default`` is the model.

    Only a command whose ``default`` takes a release's own arguments may do this -- a
    model that is spelled in FoldJet's own options (rfd4) has nothing to pass through,
    so there an unknown name is an unknown name and :func:`spec_for` should say so.
    """
    if model in SPECS or SPECS[default].arguments is not passthrough:
        return model, tuple(arguments)
    return default, (model, *arguments)
