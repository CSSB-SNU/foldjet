"""The design models of ``foldjet design``, one row each: the data every command layer reads.

A model is added to the command line by adding a row here (plus the command of its own options, if it has some). What
used to be four hand-kept tables -- the capability lists of ``cli``, the per-model ``--deterministic`` default, the
generators wired to ``--mpnn`` and the ``generate``/``sample``/``score`` dispatch -- is derived from :data:`MODELS`.

Torch-free: ``foldjet design --help`` imports this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "CAPABILITY_ORDER",
    "MODELS",
    "Model",
    "capabilities",
    "describe_models",
    "deterministic_defaults",
    "dispatch_commands",
    "list_models",
    "mpnn_handoff_models",
    "mpnn_stage_models",
    "mpnn_stage_refusals",
    "native_models",
    "native_refusals",
    "upstream_mpnn_defaults",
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
    #: Verb -> name of the command in :mod:`foldjet.design.cli.commands` that has this model's OWN options, dispatched when the
    #: verb's first word names the model (``design generate esm3 --help``).
    commands: tuple[tuple[str, str], ...] = ()
    #: ``design generate`` serves the model by the native path (--spec/--weights/--out), or why it cannot (the release is not a registered folding family).
    native: bool = False
    not_native: str | None = None
    #: why ``--mpnn`` is not wired for a hallucination model (it holds no atom37 coordinates for the sequence stage).
    mpnn_refusal: str | None = None
    #: the generator's own post-design MPNN pipeline: the defaults of ``--mpnn`` (``fused.UPSTREAM_DEFAULTS``).
    mpnn_defaults: dict | None = None
    #: one-line user-facing description shown by ``foldjet design models``.
    summary: str = ""


#: The first model of each capability is the default of the old command. Order = the order ``--help`` and the
#: ``CAPABILITIES`` table list them.
MODELS: tuple[Model, ...] = (
    Model(
        "pxdesign",
        "generate",
        deterministic=False,
        mpnn="handoff",
        not_native=(
            "pxdesign_v0.1.0.pt holds a design-condition embedder and a Protenix diffusion module only (732 tensors, no trunk), "
            "which no registered folding family (protenix1 has the trunk) can load"
        ),
        mpnn_defaults={
            "model": "proteinmpnn",
            "variant": "v_48_020",
            "temperature": 0.0001,
            "num": 1,
            "omit": "XC",
            "note": "PXDesignBench: v_48_020, rm_aa C, T 1e-4",
        },
        summary="Protenix-based binder diffusion (upstream pxdesign + engine kernels)",
    ),
    Model(
        "boltzgen",
        "generate",
        deterministic=False,
        not_native=(
            "boltzgen1_*.ckpt is BoltzGen's own design model (4739 tensors: contact conditioning, design-mask and binding-type "
            "embeddings), not the boltz2 folding family; folding a poly-G binder with a folding model is not design"
        ),
        mpnn_defaults={
            "model": "proteinmpnn",
            "variant": "solublempnn_v_48_020",
            "temperature": 0.1,
            "num": 1,
            "omit": "X",
            "note": "SolubleMPNN, T 0.1, 1 sequence",
        },
        summary="All-atom binder/structure diffusion (upstream boltzgen + engine kernels)",
    ),
    Model(
        "rfd4",
        "generate",
        deterministic=False,
        mpnn="handoff",
        native=True,
        mpnn_defaults={
            "model": "proteinmpnn",
            "variant": "v_48_020",
            "temperature": 0.1,
            "num": 1,
            "omit": "X",
            "note": "no upstream stage: ProteinMPNN defaults (ours)",
        },
        summary="RFD4-Proteina flow-matching backbone generator (native)",
    ),
    Model(
        "apnovo",
        "generate",
        mpnn="stage",
        mpnn_defaults={
            "model": "ligandmpnn",
            "variant": "v_32_030_25",
            "temperature": 0.1,
            "num": 1,
            "omit": "X",
            "note": "run_ligandmpnn.py: T 0.1, 1 sequence, motif fixed",
        },
        summary="AlphaProtein Novo motif-scaffolding / backbone diffusion (native)",
    ),
    Model(
        "esm3",
        "generate",
        commands=(("generate", "esm3_command"),),
        summary="ESM3-open masked sequence/structure/function generation",
    ),
    Model(
        "genie3",
        "generate",
        mpnn="stage",
        native=True,
        mpnn_defaults={
            "model": "proteinmpnn",
            "variant": "ca_v_48_020",
            "temperature": 0.1,
            "num": 8,
            "omit": "X",
            "note": "Genie 3 evaluation (ProteinMPNNWrapper): C-alpha-only v_48_020, T 0.1, 8 sequences, chain A, omit X",
        },
        summary="Genie 3 C-alpha diffusion backbone generator (native)",
    ),
    Model(
        "bindcraft",
        "hallucinate",
        deterministic=False,
        mpnn="stage",
        mpnn_defaults={
            "model": "proteinmpnn",
            "variant": "solublempnn_v_48_020",
            "temperature": 0.1,
            "num": 20,
            "omit": "XC",
            "fix_interface": 4.0,
            "interface": "atoms",
            "note": "BindCraft mpnn_gen_sequence: soluble v_48_020, T 0.1, 20 sampled, target + binder interface (heavy atoms <= 4 A) fixed, omit C; its keep 2 follows AlphaFold validation",
        },
        summary="BindCraft binder hallucination through AF2-multimer (native)",
    ),
    Model(
        "bindcraft2",
        "hallucinate",
        deterministic=False,
        mpnn="stage",
        mpnn_defaults={
            "model": "proteinmpnn",
            "variant": "bindcraft2_negative_v_48_020.npz",
            "temperature": 0.1,
            "num": 10,
            "omit": "X",
            "fix_interface": 4.0,
            "interface": "atoms",
            "note": "BindCraft2 MPNN_stage: negative v_48_020, T 0.1, 10 candidates, binder residues within 4 A of the target held",
        },
        summary="BindCraft2 binder hallucination with negative-design MPNN stage (native)",
    ),
    Model(
        "boltzdesign1",
        "hallucinate",
        deterministic=False,
        mpnn_refusal=(
            "FoldJet's boltzdesign1 optimises the sequence on the Boltz distogram and never runs the structure module, so no coordinates "
            "exist for MPNN (upstream folds each design with Boltz first, then runs LigandMPNN on the CIF)"
        ),
        summary="BoltzDesign1 distogram-gradient hallucination through Boltz",
    ),
    Model(
        "ef2inv",
        "hallucinate",
        deterministic=False,
        mpnn_refusal=(
            "ef2inv has no MPNN stage upstream (the design is the argmax of the optimised logits) and its coordinates are ESMFold2's atom list, "
            "not atom37; nothing is written for a sequence stage to read"
        ),
        summary="ESMFold2 inverse-folding / hallucination (native)",
    ),
    Model(
        "mosaic",
        "hallucinate",
        mpnn_defaults={
            "model": "proteinmpnn",
            "variant": "solublempnn_v_48_020",
            "temperature": 0.1,
            "num": 1,
            "omit": "XC",
            "note": "Mosaic boltzgen_pipeline example: SolubleMPNN, T 0.1, one sequence per backbone, C biased out (-1e6), target decoded first (the binder is the designed chain); a row for the port (kw-mos) to plug into the shared stage",
        },
        summary="Mosaic gradient hallucination over Boltz / AF2 losses (native)",
    ),
    Model(
        "colabdesign",
        "hallucinate",
        mpnn_defaults={
            "model": "proteinmpnn",
            "variant": "v_48_020",
            "temperature": 0.1,
            "num": 8,
            "omit": "X",
            "note": "ColabDesign rf/designability_test.py: original weights (--use_soluble: soluble), mpnn_sampling_temp 0.1, num_seqs 8; a row for the port (kw-cdz) to plug into the shared stage",
        },
        summary="ColabDesign AF2 hallucination / fixbb / binder protocol (native)",
    ),
    Model(
        "proteinmpnn",
        "sequence",
        summary="ProteinMPNN fixed-backbone sequence sampling and scoring (native)",
    ),
    Model(
        "ligandmpnn",
        "sequence",
        summary="LigandMPNN ligand-aware sequence sampling and scoring (native)",
    ),
    Model(
        "esmif1",
        "sequence",
        commands=(
            ("sample", "esmif1_sample_command"),
            ("score", "esmif1_score_command"),
        ),
        summary="ESM-IF1 inverse folding sequence sampling and scoring (native)",
    ),
)


def capabilities() -> dict[str, tuple[str, ...]]:
    """Capability -> its models, in row order."""
    return {
        c: tuple(m.name for m in MODELS if m.capability == c) for c in CAPABILITY_ORDER
    }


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
    return {
        m.name: attribute for m in MODELS for v, attribute in m.commands if v == verb
    }


def native_models() -> frozenset[str]:
    """The models ``design generate`` serves by the native path."""
    return frozenset(m.name for m in MODELS if m.native)


def native_refusals() -> dict[str, str]:
    """Model -> why it has no native generation path."""
    return {m.name: m.not_native for m in MODELS if m.not_native}


def mpnn_stage_refusals() -> dict[str, str]:
    """Model -> why ``--mpnn`` is not wired for it."""
    return {m.name: m.mpnn_refusal for m in MODELS if m.mpnn_refusal}


def upstream_mpnn_defaults() -> dict[str, dict]:
    """Generator -> the defaults of its own post-design MPNN pipeline."""
    return {m.name: m.mpnn_defaults for m in MODELS if m.mpnn_defaults is not None}


def list_models(capability: str | None = None) -> tuple[Model, ...]:
    """Return registered design models, optionally filtered by ``capability``."""
    if capability is None:
        return MODELS
    if capability not in CAPABILITY_ORDER:
        valid = ", ".join(CAPABILITY_ORDER)
        message = f"unknown design capability {capability!r} (choose one of: {valid})"
        raise ValueError(message)
    return tuple(m for m in MODELS if m.capability == capability)


def describe_models(capability: str | None = None) -> list[dict[str, Any]]:
    """Structured metadata rows for ``foldjet design models`` and Python callers."""
    rows: list[dict[str, Any]] = []
    for m in list_models(capability):
        if m.capability == "sequence":
            command = f"foldjet design sequence sample {m.name}"
            runtime = "native"
        elif m.capability == "hallucinate":
            command = f"foldjet design hallucinate {m.name}"
            runtime = "native" if m.name != "boltzdesign1" else "upstream"
        else:
            command = f"foldjet design generate {m.name}"
            runtime = "upstream" if m.not_native else "native"
        rows.append(
            {
                "model": m.name,
                "capability": m.capability,
                "runtime": runtime,
                "mpnn": m.mpnn,
                "command": command,
                "summary": m.summary,
            }
        )
    return rows
