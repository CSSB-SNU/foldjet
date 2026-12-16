"""Central typed configuration for FoldJet (replaces ad-hoc environment variables).

Configuration is loaded once from ``~/.config/foldjet/config.toml`` (or the path in
``FOLDJET_CONFIG``), with built-in defaults for every field. Runtime code reads
:func:`get_config`; tests and CLI commands can override any nested field via
:func:`scoped_config` without touching ``os.environ``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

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


@dataclass(frozen=True)
class RuntimeConfig:
    """Execution determinism, engine routing, and low-level kernel switches."""

    deterministic: bool = False
    engine_fp8: str = ""
    gather_grad: bool = True
    foreach_grad_accum: bool = True


@dataclass(frozen=True)
class BoltzGenConfig:
    """BoltzGen inference and training settings."""

    single_precision: str = "fp32"
    diffusion_mode: str = "mixed"
    writers: int = 3
    if_workers: int = 6
    if_prefetch: int = 2
    analysis_procs: int = 2
    max_graphs: int = 6
    max_evict: int = 4
    bucket_atoms: int = 512
    opt_in: tuple[str, ...] = ()


@dataclass(frozen=True)
class PXDesignConfig:
    """PXDesign inference settings."""

    ahead: int = 2
    pad_chunks: bool = True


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
    if name == "opt_in":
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
