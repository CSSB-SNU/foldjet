"""Central typed configuration for FoldJet (replaces ad-hoc environment variables).

Configuration is loaded once from ``~/.config/foldjet/config.toml`` (or the path in
``FOLDJET_CONFIG``), with built-in defaults for every field. Runtime code reads
:func:`get_config`; tests and CLI commands can override any nested field via
:func:`scoped_config` without touching ``os.environ``.

A documented ``FOLDJET_<NAME>`` environment variable still works:
:data:`ENV_OVERRIDES` maps each to its config field and :func:`load_config` is the
only place that reads them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import tomllib
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

#: Default user config file location.
DEFAULT_CONFIG_PATH = Path("~/.config/foldjet/config.toml")


@dataclass(frozen=True)
class PathsConfig:
    """Cache, weight, and data directory overrides."""

    home: Path | None = None
    checkpoint_dir: Path | None = None
    ccd_db: Path | None = None
    runs: Path | None = None
    release_root: Path | None = None
    benchmarks: Path | None = None
    ccd_cif: Path | None = None
    stereo_extra: Path | None = None


@dataclass(frozen=True)
class IOConfig:
    """Native structure I/O settings."""

    threads: int | None = None
    native_level: str = ""
    #: Native structure core under gemmi/biotite stand-ins (False: upstream's own,
    #: a debugging path).
    native: bool = True


@dataclass(frozen=True)
class RuntimeConfig:
    """Execution determinism, engine routing, and low-level kernel switches."""

    deterministic: bool = False
    engine_fp8: str = ""
    gather_grad: bool = True
    foreach_grad_accum: bool = True
    #: Optimisations to switch off for a measurement (names as in the code:
    #: sampler, overlap, writers, ...).
    off: tuple[str, ...] = ()


@dataclass(frozen=True)
class BoltzGenConfig:
    """BoltzGen inference and training settings."""

    single_precision: str = "fp32"
    diffusion_mode: str = "mixed"
    writers: int = 3
    if_workers: int = 6
    if_prefetch: int = 2
    analysis_procs: int = 2
    lanes: int = 2
    subbatches: int = 1
    max_graphs: int = 6
    max_evict: int = 4
    bucket_atoms: int = 512
    opt_in: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.single_precision not in ("fp32", "bf16"):
            msg = (
                "design.boltzgen.single_precision must be fp32 or bf16, "
                f"not {self.single_precision!r}"
            )
            raise ValueError(msg)
        if self.diffusion_mode not in ("mixed", "bf16", "fp32", "mixed32"):
            msg = (
                "design.boltzgen.diffusion_mode must be mixed, bf16, fp32 or "
                f"mixed32, not {self.diffusion_mode!r}"
            )
            raise ValueError(msg)


@dataclass(frozen=True)
class PXDesignConfig:
    """PXDesign inference settings."""

    ahead: int = 2
    pad_chunks: bool = True
    #: PXDesign on the native structure stand-ins (False: the real biotite, the
    #: reference build).
    compat: bool = True


@dataclass(frozen=True)
class RFD4Config:
    """RFD4-Proteina training and data pipeline settings."""

    main_threads: int = 1
    fast_data: bool = True
    parse_cache: bool = True
    fused_opt: bool = True
    validate_every: int = 64
    example_cache: Path | None = None
    example_variants: int = 4
    example_verify: int = 0


@dataclass(frozen=True)
class HallucinationConfig:
    """Hallucination loop settings."""

    warmup_steps: int = 1
    timings: bool = False
    nvtx: bool = False


@dataclass(frozen=True)
class DesignConfig:
    """Grouped design-model settings."""

    boltzgen: BoltzGenConfig = field(default_factory=BoltzGenConfig)
    pxdesign: PXDesignConfig = field(default_factory=PXDesignConfig)
    rfd4: RFD4Config = field(default_factory=RFD4Config)
    hallucination: HallucinationConfig = field(default_factory=HallucinationConfig)


@dataclass(frozen=True)
class FoldJetConfig:
    """Root FoldJet configuration."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    io: IOConfig = field(default_factory=IOConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    design: DesignConfig = field(default_factory=DesignConfig)


_SECTION_TYPES: dict[str, type] = {
    "paths": PathsConfig,
    "io": IOConfig,
    "runtime": RuntimeConfig,
    "design": DesignConfig,
    "boltzgen": BoltzGenConfig,
    "pxdesign": PXDesignConfig,
    "rfd4": RFD4Config,
    "hallucination": HallucinationConfig,
}

_PATH_FIELDS = frozenset(
    {
        "home",
        "checkpoint_dir",
        "ccd_db",
        "runs",
        "release_root",
        "benchmarks",
        "ccd_cif",
        "stereo_extra",
        "example_cache",
    }
)


def _coerce_value(name: str, value: Any) -> Any:
    if value is None:
        return None
    if name in _PATH_FIELDS:
        return Path(value).expanduser() if not isinstance(value, Path) else value
    if name in ("opt_in", "off"):
        if isinstance(value, str):
            return tuple(x.strip() for x in value.split(",") if x.strip())
        return tuple(str(x).strip() for x in value if str(x).strip())
    return value


def _build_dataclass(cls: type, data: dict[str, Any], prefix: str = "") -> Any:
    fields_by_name = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields_by_name)
    if unknown:
        where = f"{prefix}." if prefix else ""
        bad = ", ".join(sorted(f"{where}{k}" for k in unknown))
        msg = f"Unknown FoldJet config key(s): {bad}"
        raise ValueError(msg)
    kwargs: dict[str, Any] = {}
    for key, raw in data.items():
        sub_cls = _SECTION_TYPES.get(key)
        if sub_cls is not None and isinstance(raw, dict):
            sub_prefix = f"{prefix}.{key}" if prefix else key
            kwargs[key] = _build_dataclass(sub_cls, raw, sub_prefix)
        else:
            kwargs[key] = _coerce_value(key, raw)
    return cls(**kwargs)


def _apply_overrides(obj: Any, overrides: dict[str, Any]) -> Any:
    """Apply dot-path overrides (e.g. ``{"design.boltzgen.writers": 4}``)."""
    nested: dict[str, Any] = {}
    direct: dict[str, Any] = {}
    for key, value in overrides.items():
        if "." in key:
            head, tail = key.split(".", 1)
            nested.setdefault(head, {})[tail] = value
        else:
            direct[key] = _coerce_value(key, value)
    fields_by_name = {f.name for f in dataclasses.fields(obj)}
    bad = (set(direct) | set(nested)) - fields_by_name
    if bad:
        msg = f"Unknown config field(s) on {type(obj).__name__}: {sorted(bad)}"
        raise ValueError(msg)
    updates = dict(direct)
    for head, sub_overrides in nested.items():
        updates[head] = _apply_overrides(getattr(obj, head), sub_overrides)
    return dataclasses.replace(obj, **updates)


def load_config(path: Path | None = None) -> FoldJetConfig:
    """Load config from ``path``, ``FOLDJET_CONFIG``, or default TOML path."""
    if path is None:
        env_path = os.environ.get("FOLDJET_CONFIG", "").strip()
        candidate = (
            Path(env_path).expanduser()
            if env_path
            else DEFAULT_CONFIG_PATH.expanduser()
        )
    else:
        candidate = Path(path).expanduser()
    data: dict[str, Any] = {}
    if candidate.is_file():
        with candidate.open("rb") as handle:
            parsed = tomllib.load(handle)
        if not isinstance(parsed, dict):
            msg = f"Config file {candidate} must contain a TOML table"
            raise ValueError(msg)
        data = parsed
    cfg = _build_dataclass(FoldJetConfig, data)
    asked = env_overrides()
    if asked:
        cfg = _apply_overrides(cfg, asked)
    # Bootstrap fallback: FOLDJET_HOME (like HF_HOME) if paths.home is unset.
    if cfg.paths.home is None:
        env_home = os.environ.get("FOLDJET_HOME", "").strip()
        if env_home:
            cfg = _apply_overrides(cfg, {"paths.home": Path(env_home).expanduser()})
    return cfg


_CURRENT: FoldJetConfig | None = None


def get_config() -> FoldJetConfig:
    """Return the active :class:`FoldJetConfig` (loaded lazily once)."""
    global _CURRENT  # noqa: PLW0603
    if _CURRENT is None:
        _CURRENT = load_config()
    return _CURRENT


def reload_config(path: Path | None = None) -> FoldJetConfig:
    """Reload and replace the active global configuration."""
    global _CURRENT  # noqa: PLW0603
    _CURRENT = load_config(path)
    return _CURRENT


def set_config(cfg: FoldJetConfig) -> FoldJetConfig:
    """Replace the active global configuration in-process."""
    global _CURRENT  # noqa: PLW0603
    _CURRENT = cfg
    return cfg


@contextlib.contextmanager
def scoped_config(
    overrides: dict[str, Any] | None = None, **kwargs: Any
) -> Iterator[FoldJetConfig]:
    """Temporarily override config fields using dot-path keys."""
    global _CURRENT  # noqa: PLW0603
    merged = {**(overrides or {}), **kwargs}
    previous = _CURRENT
    base = get_config()
    _CURRENT = _apply_overrides(base, merged) if merged else base
    try:
        yield _CURRENT
    finally:
        _CURRENT = previous


#: Environment variables that override a config field, read here and nowhere else
#: (precedence: ``scoped_config`` > environment > ``config.toml`` > default).
#: One row per variable: the name it has always had, and the dotted config field
#: it sets. An empty value counts as unset. ``FOLDJET_CONFIG`` and
#: ``FOLDJET_HOME`` are bootstrap variables (:mod:`foldjet.env`).
ENV_OVERRIDES: dict[str, str] = {
    "FOLDJET_CHECKPOINT_DIR": "paths.checkpoint_dir",
    "FOLDJET_CCD_DB": "paths.ccd_db",
    "FOLDJET_RUNS": "paths.runs",
    "FOLDJET_RELEASE_ROOT": "paths.release_root",
    "FOLDJET_BENCHMARKS": "paths.benchmarks",
    "FOLDJET_CCD_CIF": "paths.ccd_cif",
    "FOLDJET_STEREO_EXTRA": "paths.stereo_extra",
    "FOLDJET_IO_THREADS": "io.threads",
    "FOLDJET_NATIVE_LEVEL": "io.native_level",
    "FOLDJET_NATIVE_IO": "io.native",
    "FOLDJET_DETERMINISTIC": "runtime.deterministic",
    "FOLDJET_ENGINE_FP8": "runtime.engine_fp8",
    "FOLDJET_GATHER_GRAD": "runtime.gather_grad",
    "FOLDJET_FOREACH_GRAD_ACCUM": "runtime.foreach_grad_accum",
    "FOLDJET_OFF": "runtime.off",
    "FOLDJET_ON": "design.boltzgen.opt_in",
    "FOLDJET_BOLTZGEN_SINGLE": "design.boltzgen.single_precision",
    "FOLDJET_BOLTZGEN_DIFFUSION": "design.boltzgen.diffusion_mode",
    "FOLDJET_WRITERS": "design.boltzgen.writers",
    "FOLDJET_IF_WORKERS": "design.boltzgen.if_workers",
    "FOLDJET_IF_PREFETCH": "design.boltzgen.if_prefetch",
    "FOLDJET_ANALYSIS_PROCS": "design.boltzgen.analysis_procs",
    "FOLDJET_LANES": "design.boltzgen.lanes",
    "FOLDJET_SUBBATCHES": "design.boltzgen.subbatches",
    "BGMAXGRAPHS": "design.boltzgen.max_graphs",
    "BGMAXEVICT": "design.boltzgen.max_evict",
    "BGBUCKET": "design.boltzgen.bucket_atoms",
    "FOLDJET_PX_AHEAD": "design.pxdesign.ahead",
    "FOLDJET_PX_PAD": "design.pxdesign.pad_chunks",
    "FOLDJET_PX_COMPAT": "design.pxdesign.compat",
    "FOLDJET_MAIN_THREADS": "design.rfd4.main_threads",
    "FOLDJET_FAST_DATA": "design.rfd4.fast_data",
    "FOLDJET_PARSE_CACHE": "design.rfd4.parse_cache",
    "FOLDJET_FUSED_OPT": "design.rfd4.fused_opt",
    "FOLDJET_VALIDATE_EVERY": "design.rfd4.validate_every",
    "FOLDJET_EXAMPLE_CACHE": "design.rfd4.example_cache",
    "FOLDJET_EXAMPLE_VARIANTS": "design.rfd4.example_variants",
    "FOLDJET_EXAMPLE_VERIFY": "design.rfd4.example_verify",
    "FOLDJET_DESIGN_WARMUP": "design.hallucination.warmup_steps",
    "FOLDJET_DESIGN_TIMINGS": "design.hallucination.timings",
    "FOLDJET_NVTX": "design.hallucination.nvtx",
}

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def _field_type(dotted: str) -> str:
    """Return the annotation (as written) of the config field at ``dotted``."""
    cls: type = FoldJetConfig
    parts = dotted.split(".")
    for part in parts[:-1]:
        cls = typing.get_type_hints(cls)[part]
    return str({f.name: f for f in dataclasses.fields(cls)}[parts[-1]].type)


def _parse_env(name: str, dotted: str, raw: str) -> Any:
    kind = _field_type(dotted)
    text = raw.strip()
    try:
        if kind.startswith("bool"):
            if text.lower() in _TRUE:
                return True
            if text.lower() in _FALSE:
                return False
            msg = "expected 0/1, true/false, on/off"
            raise ValueError(msg)  # noqa: TRY301
        if kind.startswith("int"):
            return int(text)
    except ValueError as error:
        msg = f"{name}={raw!r} is not valid for config field {dotted}: {error}"
        raise ValueError(msg) from None
    return text  # str / Path / tuple: coerced by field name


def env_overrides(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return the config overrides the environment asks for (dotted field -> value)."""
    environ = os.environ if environ is None else environ
    found: dict[str, Any] = {}
    for name, dotted in ENV_OVERRIDES.items():
        raw = environ.get(name, "")
        if raw.strip():
            found[dotted] = _parse_env(name, dotted, raw)
    return found
