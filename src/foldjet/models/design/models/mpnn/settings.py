"""One table of settings for the MPNN stage: ``foldjet design sample`` and ``foldjet design generate ... --mpnn`` read the same one.

Every row of :data:`SETTINGS` is one setting: its key (also the key of a settings FILE and the field of :class:`MpnnSettings`), its type,
its range, its help text and its spelling on the command line. ``design sample`` declares the options as ``--num``, ``--temperature``,
...; ``design generate --mpnn`` declares the same rows with the prefix (``--mpnn-num``, ``--mpnn-temperature``, ...), so a name means one thing in both
commands (:func:`click_options`). :func:`resolve` layers

    built-in defaults  <  the generator's upstream defaults (fused only, ``fused.UPSTREAM_DEFAULTS``)  <  settings file  <  command line

validates the result (every error is collected: :class:`SettingsError` carries the list) and records where each value came from.
:func:`locate` turns ``model`` / ``variant`` / ``checkpoint`` into one released checkpoint file through FoldJet's checkpoint machinery
(:func:`foldjet.models.checkpoints.resolve`: ``<checkpoints>/<model>/<file>``, its registry, ``$paths.checkpoint_dir``).

**Seed rule.** ``seed`` is the MPNN run seed. ``design sample``: 0 unless given. ``--mpnn``: the generator's own ``--seed`` unless ``--mpnn-seed`` /
``seed:`` says otherwise; either way every backbone draws from ``foldjet.models.design.shared.inputs.backbone_seed(seed, name)`` through
``foldjet.runtime.utils.seed`` (the sampler's, unchanged), so a design's sequences are a function of (seed, its name) only.

Nothing here imports torch except :func:`checkpoint_kind` (it reads the checkpoint's contents).
"""

from __future__ import annotations

import dataclasses
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy as np

    from foldjet.models.design.shared.inputs import Options
    from foldjet.models.design.shared.structure import Structure

__all__ = [
    "SETTINGS",
    "MpnnSettings",
    "SettingsError",
    "click_options",
    "interface_mask",
    "layer_options",
    "load_file",
    "locate",
    "resolve",
]

MODELS = ("proteinmpnn", "ligandmpnn", "caliby")
INTERFACES = ("cbeta", "atoms")
BACKENDS = ("auto", "triton", "cuda", "pytorch")
PRECISIONS = ("bf16", "fp32")
_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYX")

#: The released variant each model uses when nothing says otherwise (``design sample``'s documented ones).
DEFAULT_VARIANTS = {
    "proteinmpnn": "v_48_020",
    "ligandmpnn": "v_32_010_25",
    "caliby": "caliby",
}


class SettingsError(ValueError):
    """Invalid MPNN settings; ``errors`` is the whole list (one string per problem)."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("invalid MPNN settings:\n  " + "\n  ".join(self.errors))


@dataclass(frozen=True)
class Setting:
    """One row: ``key`` (settings file key, field of :class:`MpnnSettings`), ``kind``, the ``design sample`` spelling and the rules."""

    key: str
    kind: str  # int | float | str | bool | choice | path | list | map
    help: str
    flags: tuple[
        str, ...
    ]  # design sample's spelling(s), click style; the prefixed spelling for --mpnn is derived
    default: Any = None  # the built-in default (design sample's); None: unset
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    open_minimum: bool = False
    aliases: tuple[
        str, ...
    ] = ()  # further spellings of the fused option only (older names)
    sample_dest: str | None = (
        None  # the click parameter of ``design sample`` when its option is declared elsewhere (``_many_options``)
    )
    declared_elsewhere: bool = (
        False  # ``design sample`` declares this option itself (``_many_options``)
    )
    fused_only: bool = False  # not an option of ``design sample``
    upstream: bool = False  # the generator's upstream default may supply it (``fused.UPSTREAM_DEFAULTS``)


SETTINGS: tuple[Setting, ...] = (
    Setting("model", "choice", "ProteinMPNN, LigandMPNN or Caliby (Potts sampling; see the caliby-only settings --sweeps, --regularize, --ensemble). Default: the generator's own pipeline (`--mpnn`; apnovo: ligandmpnn, PXDesign / RFD4: proteinmpnn), else what --checkpoint is.", ("--model",), choices=MODELS, upstream=True),
    Setting("variant", "str", "Released variant of --model, e.g. v_48_020 (ProteinMPNN) or v_32_010_25 (LigandMPNN); resolved to <checkpoints>/<model>/<file>. Default: the generator's upstream variant, else v_48_020 / v_32_010_25.", ("--variant",), upstream=True),
    Setting("checkpoint", "path", "Released ProteinMPNN or LigandMPNN .pt file (its contents say which model it is). Without it --model / --variant are looked up in FoldJet's checkpoint directory.", ("--checkpoint",)),
    Setting("num", "int", "Sequences per design.", ("--num",), default=1, minimum=1, aliases=("--mpnn-samples",), upstream=True),
    Setting("temperature", "float", "Sampling temperature (> 0).", ("--temperature",), default=0.1, minimum=0, open_minimum=True, upstream=True),
    Setting("chains", "list", "Design only this chain; the others keep their sequence. Repeatable.", ("--chain",)),
    Setting("fix", "list", "Keep these residues: CHAIN:1,5-9 (the file's numbers). Repeatable.", ("--fix",)),
    Setting("redesign", "list", "Design ONLY these residues (CHAIN:1,5-9), keep every other (LigandMPNN's redesigned_residues). Repeatable.", ("--redesign",)),
    Setting("fix_interface", "float", "Keep the designed residues whose C-beta lies within this many angstrom of another chain's C-beta or a ligand atom (BindCraft / PXDesignBench fix_interface; 0: off).", ("--fix-interface",), default=0.0, minimum=0, upstream=True),
    Setting("interface", "choice", "How --fix-interface measures: cbeta (C-beta to C-beta / ligand atom) or atoms (any heavy atom within the distance of another chain's atoms or a ligand atom: what BindCraft, BindCraft2 and BoltzDesign1 hold fixed). Default: the generator's own pipeline, else cbeta.", ("--interface",), default="cbeta", choices=INTERFACES, upstream=True),
    Setting("omit", "str", "Amino acids no sample may use.", ("--omit",), default="X", upstream=True),
    Setting("bias", "map", "Add VALUE to an amino acid's logits: A=-0.5. Repeatable (a mapping in a settings file).", ("--bias",)),
    Setting("ligand", "bool", "LigandMPNN's ligand atom context on/off (off: the ligand atoms are dropped).", ("--ligand/--no-ligand",), default=True),
    Setting("seed", "int", "MPNN seed (see the seed rule: --mpnn defaults to the generator's --seed).", ("--seed",), default=0),
    Setting("batch", "int", "Sequences decoded at once (0: all of them).", ("--batch",), default=0, minimum=0),
    Setting("items", "int", "Backbones of one 64-residue length bucket run together (0: about 256 sequences' worth).", ("--batch-size",), default=0, minimum=0, sample_dest="batch_size", declared_elsewhere=True),
    Setting("argmax", "bool", "Take the most probable amino acid at every step instead of a draw (--argmax / --sample).", ("--argmax/--sample",), default=False),
    Setting("graph", "bool", "Replay the decoding step from one CUDA graph.", ("--graph/--no-graph",), default=True),
    Setting("backend", "choice", "Engine backend of the MPNN modules. auto: --mpnn: Triton on the H100 and the family's cards, else the card's policy; design sample: the family's policy (Triton on sm_86 / sm_120, else pytorch).", ("--backend",), default="triton", choices=BACKENDS),
    Setting("precision", "choice", "fp32 is the original's arithmetic; the Triton kernels do not cover it.", ("--precision",), default="bf16", choices=PRECISIONS),
    Setting("device", "str", "Torch device of the MPNN stage.", ("--device",), default="cuda"),
    Setting("out", "path", "Where the FASTA files and summary.tsv go (--mpnn default: OUT/sequences).", ("--out-dir",), aliases=("--mpnn-out",), sample_dest="out_dir", declared_elsewhere=True),
    Setting("tables", "path", "Also write each design's per-position probability table (<name>.npz) here.", ("--tables-dir",), sample_dest="tables_dir", declared_elsewhere=True),
    Setting("summary", "path", "The summary table (default OUT/summary.tsv).", ("--summary",), sample_dest="summary", declared_elsewhere=True),
    Setting("sweeps", "int", "caliby: DLMC sweeps per sequence (default 500, the original's).", ("--sweeps",), minimum=1),
    Setting("regularize", "choice", "caliby: low-complexity penalty on the proposals (lcp, the original's default) or none.", ("--regularize",), choices=("lcp", "none")),
    Setting("ensemble", "list", "caliby: further conformations of the structure (aligned residue for residue) whose Potts models are averaged with its own; one structure only. Repeatable.", ("--ensemble",)),
    Setting("fix_motif", "bool", "apnovo: keep the manifest's motif residues fixed (what the release's run_ligandmpnn.py does).", ("--fix-motif/--no-fix-motif",), default=True, fused_only=True),
    Setting("writer_threads", "int", "Writer threads of the generator's file pool (default: the generator's own: apnovo 2, others 1).", ("--writer-threads",), minimum=1, fused_only=True),
    Setting("queue", "int", "Bound of the queues: designs waiting for the stage and jobs waiting for the writers (default: apnovo 32 writer jobs, 64 designs).", ("--queue",), minimum=1, fused_only=True),
)  # fmt: skip

_BY_KEY = {s.key: s for s in SETTINGS}


@dataclass(frozen=True)
class MpnnSettings:
    """The effective settings of an MPNN stage; ``None`` means "not set" (the generator's default, or the file's own choice)."""

    model: str | None = None
    variant: str | None = None
    checkpoint: Path | None = None
    num: int = 1
    temperature: float = 0.1
    chains: tuple[str, ...] = ()
    fix: tuple[str, ...] = ()
    redesign: tuple[str, ...] = ()
    fix_interface: float = 0.0
    interface: str = "cbeta"
    omit: str = "X"
    bias: dict[str, float] = field(default_factory=dict)
    ligand: bool = True
    seed: int | None = 0
    batch: int = 0
    items: int = 0
    argmax: bool = False
    graph: bool = True
    backend: str = "triton"
    precision: str = "bf16"
    device: str = "cuda"
    out: Path | None = None
    tables: Path | None = None
    summary: Path | None = None
    sweeps: int | None = None
    regularize: str | None = None
    ensemble: tuple[str, ...] = ()
    fix_motif: bool = True
    writer_threads: int | None = None
    queue: int | None = None
    sources: dict[str, str] = field(default_factory=dict, compare=False)

    def record(self) -> dict[str, Any]:
        """Return the effective settings as plain JSON (what is printed and written next to the summary), with where each value came from."""
        values = {}
        for setting in SETTINGS:
            value = getattr(self, setting.key)
            values[setting.key] = (
                str(value)
                if isinstance(value, Path)
                else list(value)
                if isinstance(value, tuple)
                else value
            )
        return {"settings": values, "sources": dict(self.sources)}

    def stage_keywords(self, generator_seed: int = 0) -> dict[str, Any]:
        """Return the keywords of :class:`foldjet.models.design.shared.fused.SequenceStage` for these settings (``out`` and ``checkpoint`` must be set)."""
        keywords: dict[str, Any] = {
            "checkpoint": self.checkpoint, "out_dir": self.out, "tables_dir": self.tables, "summary": self.summary,
            "seed": generator_seed if self.seed is None else self.seed, "num": self.num, "temperature": self.temperature,
            "chains": self.chains, "fixed": self.fix, "redesigned": self.redesign, "fix_interface": self.fix_interface, "interface": self.interface,
            "omit": self.omit, "amino_acids": dict(self.bias) or None, "ligand": self.ligand, "batch": self.batch, "items": self.items,
            "argmax": self.argmax, "graph": self.graph, "precision": self.precision, "device": self.device,
            "backend": None if self.backend == "auto" else self.backend, "fix_motif": self.fix_motif,
            "record": self.record(),
        }  # fmt: skip
        if self.model == "caliby" or str(self.checkpoint or "").endswith(".ckpt"):
            keywords["caliby"] = {"sweeps": self.sweeps, "regularize": self.regularize}
        if self.writer_threads is not None:
            keywords["writer_threads"] = self.writer_threads
        if self.queue is not None:
            keywords["depth"] = self.queue
            keywords["writer_pending"] = self.queue
        return keywords


# ---------------------------------------------------------------------------------------------------------------- coercion


def _invalid(name: str, value: object, kind: str, errors: list[str]) -> None:
    errors.append(f"{name}: {value!r} is not a valid {kind}")


def _coerce(setting: Setting, value: Any, where: str, errors: list[str]) -> Any:
    """``value`` (a command-line value or a settings-file value) as the setting's type; a problem is appended to ``errors``."""
    kind = setting.kind
    name = f"{where}{setting.key}"
    try:
        if kind == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in (
                "true",
                "false",
                "1",
                "0",
                "yes",
                "no",
            ):
                return value.lower() in ("true", "1", "yes")
            return _invalid(name, value, kind, errors)
        if kind in ("int", "float"):
            if isinstance(value, bool) or not isinstance(value, int | float | str):
                return _invalid(name, value, kind, errors)
            number = int(value) if kind == "int" else float(value)
            if kind == "int" and isinstance(value, float) and value != number:
                return _invalid(name, value, kind, errors)
            low = setting.minimum
            if low is not None and (
                number <= low if setting.open_minimum else number < low
            ):
                errors.append(
                    f"{name}: {number} is not {'>' if setting.open_minimum else '>='} {low}"
                )
                return None
            return number
        if kind == "choice":
            if value not in setting.choices:
                errors.append(
                    f"{name}: {value!r} is not one of {', '.join(setting.choices)}"
                )
                return None
            return value
        if kind == "path":
            return Path(str(value)).expanduser()
        if kind == "str":
            if not isinstance(value, str):
                return _invalid(name, value, kind, errors)
            return value
        if kind == "list":
            if isinstance(value, str):
                value = [v for v in value.replace(";", " ").split() if v]
            if not isinstance(value, list | tuple) or not all(
                isinstance(v, str) for v in value
            ):
                return _invalid(name, value, kind, errors)
            return tuple(value)
        if kind == "map":
            entries = (
                value.items()
                if isinstance(value, dict)
                else [
                    tuple(str(v).partition("=")[::2])
                    for v in (value if isinstance(value, list | tuple) else [value])
                ]
            )
            mapped = {}
            for letter, number in entries:
                if not str(number).strip():
                    errors.append(f"{name}: {letter!r}: a bias reads A=-0.5")
                    continue
                mapped[str(letter)] = float(number)
            return mapped
    except (TypeError, ValueError):
        errors.append(f"{name}: {value!r} is not a valid {kind}")
        return None
    errors.append(f"{name}: unknown kind {kind}")
    return None


def load_file(path: Path) -> dict[str, Any]:
    """Load the mapping of a settings file (``.yaml`` / ``.yml``, ``.toml`` or ``.json``), keys as written."""
    path = Path(path)
    try:
        text = path.read_text()
    except OSError as error:
        raise SettingsError(
            [f"settings file {path}: {error.strerror or error}"]
        ) from error
    if path.suffix.lower() not in (".yaml", ".yml", ".toml", ".json"):
        raise SettingsError(
            [f"settings file {path}: the suffix must be .yaml, .yml, .toml or .json"]
        )
    try:
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml

            loaded = yaml.safe_load(text)
        elif path.suffix.lower() == ".toml":
            loaded = tomllib.loads(text)
        else:
            loaded = json.loads(text)
    except Exception as error:  # three parsers, three exception families
        raise SettingsError(
            [f"settings file {path}: cannot be parsed: {error}"]
        ) from error
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise SettingsError(
            [f"settings file {path}: the top level must be a mapping of settings"]
        )
    return loaded


def _key(raw: str) -> str:
    return str(raw).strip().replace("-", "_")


def resolve(
    cli: Mapping[str, Any] | None = None,
    *,
    file: Path | Mapping[str, Any] | None = None,
    upstream: Mapping[str, Any] | None = None,
    fused: bool = True,
    seed_from_generator: bool = True,
) -> MpnnSettings:
    """Layer defaults < ``upstream`` < ``file`` < ``cli`` into validated :class:`MpnnSettings`.

    ``cli`` / ``file``: ``{key: value}`` (``file`` may also be a path; keys may be spelled with ``-``). An unknown key, a value of the wrong type
    or range, or (for ``design sample``, ``fused=False``) a key only ``--mpnn`` has, is an error; all errors of all layers are
    reported together in one :class:`SettingsError`. ``seed_from_generator``: leave ``seed`` unset when no layer sets it (``--mpnn``: the generator's).
    """
    errors: list[str] = []
    layers: list[tuple[str, str, Mapping[str, Any]]] = []
    if upstream:
        layers.append(
            (
                "upstream",
                "upstream default: ",
                {
                    k: v
                    for k, v in upstream.items()
                    if _key(k) in _BY_KEY and _BY_KEY[_key(k)].upstream
                },
            )
        )
    if file is not None:
        mapping = load_file(file) if isinstance(file, str | Path) else dict(file)
        label = (
            f"settings file {file}: " if isinstance(file, str | Path) else "settings: "
        )
        layers.append(("file", label, mapping))
    if cli:
        layers.append(("cli", "", dict(cli)))
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for setting in SETTINGS:
        if setting.default is not None:
            values[setting.key] = setting.default
        sources[setting.key] = "default"
    for source, where, mapping in layers:
        seen: set[str] = set()
        for raw, value in mapping.items():
            key = _key(raw)
            setting = _BY_KEY.get(key)
            if setting is None:
                errors.append(
                    f"{where}unknown setting {raw!r} (known: {', '.join(_BY_KEY)})"
                )
                continue
            if setting.fused_only and not fused:
                errors.append(
                    f"{where}{raw!r} is a --mpnn setting; `design sample` has no such option"
                )
                continue
            if key in seen:
                errors.append(f"{where}{raw!r} is given twice")
            seen.add(key)
            if value is None:
                continue
            coerced = _coerce(setting, value, where, errors)
            if coerced is not None:
                values[key] = coerced
                sources[key] = source
    if fused and seed_from_generator and sources["seed"] == "default":
        values["seed"] = None
        sources["seed"] = "generator --seed"
    if not fused and sources["backend"] == "default":
        values["backend"] = "triton"
    elif fused and sources["backend"] == "default":
        values["backend"] = "auto"
    if sources["variant"] == "upstream" and (
        values.get("checkpoint") is not None
        or values.get("model") != (upstream or {}).get("model")
    ):
        del values[
            "variant"
        ]  # the generator's variant belongs to its own model / is replaced by an explicit file
        sources["variant"] = "default"
    if values.get("model") == "caliby" or (
        values.get("checkpoint") is not None
        and str(values["checkpoint"]).endswith(".ckpt")
    ):
        # Caliby samples a Potts model at its own temperature and runs its encoder in fp32 unless asked: the MPNN defaults do not apply
        if sources["temperature"] in {
            "default",
            "upstream",
        }:  # a generator's MPNN temperature is not a Potts temperature
            values["temperature"] = 0.01
        if sources["precision"] == "default":
            values["precision"] = "fp32"
    _validate(values, errors)
    if errors:
        raise SettingsError(errors)
    return MpnnSettings(**values, sources=sources)


def _validate(values: dict[str, Any], errors: list[str]) -> None:
    """Cross-field rules."""
    bad = sorted(set(values.get("omit", "")) - _AMINO_ACIDS)
    if bad:
        errors.append(f"omit: {''.join(bad)!r} are not amino acid letters")
    unknown = sorted(set(values.get("bias", {})) - _AMINO_ACIDS)
    if unknown:
        errors.append(f"bias: {''.join(unknown)!r} are not amino acid letters")
    if values.get("variant") and values.get("checkpoint"):
        errors.append(
            "variant and checkpoint both set: the checkpoint is the file; drop one of them"
        )
    caliby = values.get("model") == "caliby" or str(
        values.get("checkpoint") or ""
    ).endswith(".ckpt")
    for key in ("sweeps", "regularize", "ensemble"):
        if values.get(key) and not caliby:
            errors.append(
                f"{key} is a Caliby setting (--model caliby); ProteinMPNN / LigandMPNN have no such option"
            )
    if caliby and values.get("argmax"):
        errors.append(
            "argmax: Caliby draws from a Potts model at a temperature; there is no argmax decoding"
        )
    for entry in (*values.get("fix", ()), *values.get("redesign", ())):
        chain, colon, numbers = str(entry).partition(":")
        if not colon or not chain or not numbers:
            errors.append(f"residues {entry!r}: spelled CHAIN:1,5-9")


# ---------------------------------------------------------------------------------------------------------------- checkpoints


def checkpoint_file(model: str, variant: str) -> str:
    """Return the released file name of ``variant``: ``v_48_020`` -> ``v_48_020.pt``, ``v_32_010_25`` -> ``ligandmpnn_v_32_010_25.pt``; a name ending in .pt is kept."""
    if model == "caliby":
        return variant if variant.endswith(".ckpt") else f"{variant}.ckpt"
    if variant.endswith((".pt", ".npz")):
        return variant
    if model == "ligandmpnn" and not variant.startswith("ligandmpnn_"):
        return f"ligandmpnn_{variant}.pt"
    return f"{variant}.pt"


def checkpoint_kind(path: Path) -> str:
    """``proteinmpnn`` or ``ligandmpnn``, from the checkpoint's contents."""
    if path.suffix == ".npz":  # BindCraft2's Haiku ProteinMPNN variants
        return "proteinmpnn"
    if (
        path.suffix == ".ckpt"
    ):  # the released Caliby file is a Lightning checkpoint (ProteinMPNN / LigandMPNN ship .pt)
        return "caliby"
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model_state_dict" not in state or "num_edges" not in state:
        message = f"{path}: not a released ProteinMPNN / LigandMPNN checkpoint"
        raise SettingsError([message])
    return "ligandmpnn" if "atom_context_num" in state else "proteinmpnn"


def locate(
    settings: MpnnSettings, *, kind_of: Callable[[Path], str] = checkpoint_kind
) -> MpnnSettings:
    """Return settings with ``checkpoint``, ``model`` and ``variant`` all filled in: the file either given or looked up.

    An explicit ``checkpoint`` must exist and (if ``model`` is set explicitly) be of that model. Otherwise the file is
    ``<checkpoints>/<model>/<variant file>`` of :func:`foldjet.models.checkpoints.resolve`; when it is not there the error lists every place that was searched.
    """
    from foldjet.models import checkpoints

    explicit_model = settings.sources.get("model") in ("file", "cli")
    model = settings.model
    if settings.checkpoint is not None:
        if not settings.checkpoint.is_file():
            raise SettingsError([f"checkpoint: {settings.checkpoint} does not exist"])
        found = kind_of(settings.checkpoint)
        if explicit_model and model != found:
            raise SettingsError(
                [
                    f"model {model}, but {settings.checkpoint.name} is a {found} checkpoint"
                ]
            )
        sources = (
            {**settings.sources, "model": "checkpoint contents"}
            if not explicit_model
            else settings.sources
        )
        return dataclasses.replace(
            settings, model=found, variant=settings.checkpoint.stem, sources=sources
        )
    model = model or "proteinmpnn"
    variant = settings.variant or DEFAULT_VARIANTS[model]
    name = checkpoint_file(model, variant)
    try:
        path = checkpoints.resolve(model, name)
    except FileNotFoundError as error:
        raise SettingsError(
            [
                f"no released {model} checkpoint {name!r} (model {model}, variant {variant}): {error}",
                "or give the file itself: --checkpoint FILE",
            ]
        ) from error
    found = kind_of(path)
    if found != model:
        raise SettingsError(
            [f"{path} is a {found} checkpoint, but model {model} was asked for"]
        )
    return dataclasses.replace(
        settings,
        model=model,
        variant=variant,
        checkpoint=path,
        sources={
            **settings.sources,
            "checkpoint": f"resolved <checkpoints>/{model}/{name}",
        },
    )


# ---------------------------------------------------------------------------------------------------------------- options


def click_options(
    function: Callable, *, fused: bool, skip: tuple[str, ...] = ()
) -> Callable:
    """Add the settings' options to a click command: ``design sample`` spelling (``fused=False``) or the ``--mpnn-`` spelling.

    Every option defaults to "not given" (``None`` / empty): :func:`resolve` applies the defaults, so a settings file can sit between them
    and the command line. A ``design sample`` option declared elsewhere (``_many_options``) is not declared again.
    """
    import click

    for setting in reversed(SETTINGS):
        if setting.key in skip or (
            fused is False and (setting.fused_only or setting.declared_elsewhere)
        ):
            continue
        names = [_prefixed(flag) if fused else flag for flag in setting.flags]
        if fused:
            names += list(setting.aliases)
        dest = f"mpnn_{setting.key}" if fused else setting.key
        parameters: dict[str, Any] = {"help": setting.help}
        if not fused and setting.default is not None:
            # design sample shows its defaults; the layering still sees only what the command line gave (``given`` reads click's parameter source)
            parameters["default"] = setting.default
            parameters["show_default"] = True
        if setting.kind == "bool":
            parameters.setdefault("default", None)
        elif setting.kind in ("list", "map"):
            parameters["multiple"] = True
        elif setting.kind == "int":
            parameters["type"] = (
                click.IntRange(min=int(setting.minimum))
                if setting.minimum is not None
                else int
            )
        elif setting.kind == "float":
            parameters["type"] = (
                click.FloatRange(min=setting.minimum, min_open=setting.open_minimum)
                if setting.minimum is not None
                else float
            )
        elif setting.kind == "choice":
            parameters["type"] = click.Choice(setting.choices)
        elif setting.kind == "path":
            is_file = setting.key in ("checkpoint", "summary")
            parameters["type"] = click.Path(
                path_type=Path,
                dir_okay=not is_file,
                file_okay=is_file,
                exists=setting.key == "checkpoint",
            )
        function = click.option(*names, dest, **parameters)(function)
    return function


def _prefixed(flag: str) -> str:
    """``--graph/--no-graph`` -> ``--mpnn-graph/--no-mpnn-graph`` (every piece of a pair)."""
    pieces = []
    for piece in flag.split("/"):
        body = piece[2:]
        pieces.append(
            f"--no-mpnn-{body[3:]}" if body.startswith("no-") else f"--mpnn-{body}"
        )
    return "/".join(pieces)


def given(*, fused: bool) -> dict[str, Any]:
    """``{key: value}`` of the settings the command line itself gave (not click's defaults), for :func:`resolve`'s ``cli``."""
    import click

    ctx = click.get_current_context()
    out: dict[str, Any] = {}
    for setting in SETTINGS:
        if fused:
            dest = f"mpnn_{setting.key}"
        elif setting.fused_only:
            continue
        else:
            dest = setting.sample_dest or setting.key
        if dest not in ctx.params:
            continue
        source = ctx.get_parameter_source(dest)
        if source is None or source.name not in ("COMMANDLINE", "ENVIRONMENT"):
            continue
        value = ctx.params[dest]
        if value is None or (setting.kind in ("list", "map") and not value):
            continue
        out[setting.key] = value
    return out


# ---------------------------------------------------------------------------------------------------------------- per-design layering


def interface_mask(
    structure: Structure, chains: tuple[str, ...], cutoff: float, metric: str = "cbeta"
) -> np.ndarray:
    """``[L]`` bool: the residues of ``chains`` (default: all) whose virtual C-beta is within ``cutoff`` angstrom of another chain's C-beta or a ligand atom.

    The C-beta is placed from N, CA, C as ProteinMPNN does (``-0.58273431 a + 0.56802827 b - 0.54067466 c + CA``).

    ``metric="atoms"``: a residue counts when any heavy atom of it lies within ``cutoff`` (<=) of a heavy atom of another chain's residue or of
    a ligand atom (BindCraft's ``hotspot_residues``, BindCraft2's ``binder_target_contact_masks``, BoltzDesign1's interface); it needs
    ``structure.atom_coordinates`` (every structure read from a file or built from a generator's atom table has them).
    """
    import numpy as np

    if metric == "atoms":
        return _atom_interface(structure, chains, cutoff)

    from foldjet.models.design.shared.structure import host_backbone

    backbone = host_backbone(structure).astype(np.float64)
    n, ca, c = backbone[:, 0], backbone[:, 1], backbone[:, 2]
    b, c_ = ca - n, c - ca
    a = np.cross(b, c_)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c_ + ca
    present = np.asarray(structure.residue_mask, bool)
    letters = np.asarray(structure.chain_id).astype(str)
    designed = present & (
        np.isin(letters, list(chains)) if chains else np.ones(len(letters), bool)
    )
    distances = np.linalg.norm(cb[:, None, :] - cb[None, :, :], axis=-1)
    other = (letters[:, None] != letters[None, :]) & present[None, :]
    near = (distances < cutoff) & other
    mask = near.any(1)
    if len(structure.ligand_types):
        toward = np.linalg.norm(
            cb[:, None, :]
            - np.asarray(structure.ligand_coordinates, np.float64)[None, :, :],
            axis=-1,
        )
        mask |= (toward < cutoff).any(1)
    return mask & designed


def _atom_interface(
    structure: Structure, chains: tuple[str, ...], cutoff: float
) -> np.ndarray:
    import numpy as np

    if structure.atom_coordinates is None:
        message = "interface atoms: the structure holds no atom coordinates (a backbone-only hand-off); use --interface cbeta"
        raise ValueError(message)
    atoms = np.asarray(structure.atom_coordinates, np.float64)
    row = np.asarray(structure.atom_residue)
    letters = np.asarray(structure.chain_id).astype(str)
    present = np.asarray(structure.residue_mask, bool)
    designed = present & (
        np.isin(letters, list(chains)) if chains else np.ones(len(letters), bool)
    )
    chain_of = letters[row]
    mask = np.zeros(len(letters), bool)
    targets = [(atoms, chain_of)]
    if len(structure.ligand_types):
        targets.append(
            (
                np.asarray(structure.ligand_coordinates, np.float64),
                np.full(len(structure.ligand_types), "\0"),
            )
        )
    limit = cutoff * cutoff
    mine = np.flatnonzero(designed[row])
    for start in range(0, len(mine), 1024):
        chunk = mine[start : start + 1024]
        hit = np.zeros(len(chunk), bool)
        for coordinates, owner in targets:
            squared = ((atoms[chunk][:, None, :] - coordinates[None, :, :]) ** 2).sum(
                -1
            )
            hit |= (
                (squared <= limit) & (chain_of[chunk][:, None] != owner[None, :])
            ).any(1)
        mask[row[chunk[hit]]] = True
    return mask


def layer_options(
    given: Options,
    structure: Structure,
    *,
    ligand: bool = True,
    redesign: tuple[str, ...] = (),
    fix_interface: float = 0.0,
    chains: tuple[str, ...] = (),
    interface: str = "cbeta",
) -> Options:
    """``given`` (a design's own options, e.g. the generator's) with the run's settings that are per-design underneath it.

    A design's own value wins (``ligand``, ``redesigned``, ``chains``); the interface residues are added to its ``fixed`` entries. Returns ``given``
    itself when the settings change nothing, so the default run is untouched.
    """
    changes: dict[str, Any] = {}
    if not ligand and given.ligand is None:
        changes["ligand"] = False
    if redesign and not given.redesigned:
        changes["redesigned"] = redesign
    if fix_interface > 0:
        from foldjet.models.design.shared.fused import fixed_entries

        entries = fixed_entries(
            structure,
            interface_mask(
                structure,
                given.chains if given.chains is not None else chains,
                fix_interface,
                interface,
            ),
        )
        if entries:
            changes["fixed"] = (*given.fixed, *entries)
    return dataclasses.replace(given, **changes) if changes else given
