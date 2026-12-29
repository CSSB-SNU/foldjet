"""Central typed configuration for FoldJet (replaces ad-hoc environment variables).

Configuration is loaded once from ``~/.config/foldjet/config.toml`` (or the path in
``FOLDJET_CONFIG``), with built-in defaults for every field. Runtime code reads
:func:`get_config`; tests and CLI commands can override any nested field via
:func:`scoped_config` without touching ``os.environ``.

No environment variable changes behaviour: a variable that used to (:data:`REMOVED_ENVIRONMENT`)
still set raises, naming the config field. Only the bootstrap variables ``FOLDJET_CONFIG`` and
``FOLDJET_HOME`` are read (:mod:`foldjet.env`).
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
    gather_grad: bool = True
    foreach_grad_accum: bool = True
    #: Optimisations to switch off for a measurement (names as in the code:
    #: sampler, overlap, writers, ...).
    off: tuple[str, ...] = ()
    #: ColabFold-compatible MMseqs2 server for ``--msa-server`` ("": the public one).
    msa_server: str = ""
    #: Longest wait for one MSA search in seconds (None: 600).
    msa_timeout: float | None = None
    #: Keep the downloaded release files after a weight conversion.
    keep_originals: bool = False
    #: Show the traceback of a user-input error instead of one line.
    debug: bool = False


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
    #: Steps the host runs in front of the card in the last chunk of a seed that is not the last of its command (the next seed's host work is queued behind them).
    ahead_last: int = 48
    pad_chunks: bool = True
    #: PXDesign on the native structure stand-ins (False: the real biotite, the
    #: reference build).
    compat: bool = True
    #: The atom encoder builds its noise-independent atom conditioning and trunked pair once a call (False: at every step, as upstream; an A/B switch).
    encoder_once: bool = True
    #: The conditioning computes its noise-dependent single once for the samples of a step that share one noise level (False: per sample, as upstream).
    one_noise: bool = True
    #: The step graph is captured under the engine's static weights + static inputs (False: a replay re-makes them).
    hoist_static: bool = True
    #: One step graph serves every seed of a command: a new seed writes its inputs into the graph's static copy and rebuilds the hoists in place (False: a capture per seed).
    graph_reuse: bool = True
    #: The sampler's own arithmetic of a step (augmentation, noise, the Euler update) is captured in the step graph, so a step is one graph launch (False: ~15 small kernels per step outside the graph, ~2 % of the card's time).
    fused_step: bool = True
    #: The two chunks of a seed run in ONE step graph, as two branches on two streams (the gaps between a branch's dependent kernels are filled by the other's). Only with an even number of chunks and the fused step; False: the chunks run one after the other, each replaying the same single-chunk graph.
    pair_graph: bool = True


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
    #: The sampler step's statements outside the trunk graph (time embedding, packed features, pair distances; the Euler update) are two engine kernels (rfd4_step_glue step_pre / step_post); False runs the PyTorch statements.  Default off: same-process A/B on H100 (CUDA graph, 60 steps): 1.020x at bucket 128, 1.006x at 256 (<1.05x), coords differ by bf16 rounding (max 0.2 A).
    step_fuse: bool = False


@dataclass(frozen=True)
class HallucinationConfig:
    """Hallucination loop settings."""

    warmup_steps: int = 1
    timings: bool = False
    nvtx: bool = False
    #: Capture every graph the stages will need before the first step (random streams kept as the lazy capture left them); False captures a stage's graph where its first step is.
    capture_ahead: bool = True
    #: The distogram folds' trunk plan: "always" checkpoints every Pairformer block, "never" keeps every block's activations, "auto" keeps as many as fit `activation_share`.
    trunk_ckpt: str = "auto"
    #: False runs the single track too (a distogram reads the pair only).
    pair_only: bool = True
    #: Saved activation bytes of one un-checkpointed pair-track block per pair entry (L * L), measured on the Boltz-2 trunk.
    saved_bytes_per_pair_entry: int = 6000
    #: Share of the free device memory the kept activations may take.
    activation_share: float = 0.5
    #: Rows of the ragged attention of the ef2inv sequence transformer.
    ragged_rows: int = 16
    #: AF2 shallow-MSA stack parts ("all", "col", "transition"); empty: the full stack.
    af2_shallow_msa: tuple[str, ...] = ()


@dataclass(frozen=True)
class DesignConfig:
    """Grouped design-model settings."""

    #: The token DiT's tight extent inside a design bucket (False: the whole bucket).
    tight_extent: bool = True
    #: Capture scopes declared static (False: switched off for every model).
    static: bool = True
    #: Per-model static scope: entries "model=0" (off) or "model=weights" (weights only).
    static_models: tuple[str, ...] = ()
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
    if name in ("opt_in", "off", "static_models", "af2_shallow_msa"):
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
    reject_removed_environment()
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




#: Environment variables that used to override a config field and are no longer read.
#: One row per variable: the name it had, and the dotted config field that replaced it.
#: A variable that is still set raises (:func:`reject_removed_environment`): the run would
#: otherwise differ from what its environment says. ``FOLDJET_ENGINE_FP8`` is the engine's
#: own switch and is not listed.
REMOVED_ENVIRONMENT: dict[str, str] = {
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
    "FOLDJET_PX_ENCODER_ONCE": "design.pxdesign.encoder_once",
    "FOLDJET_PX_ONE_NOISE": "design.pxdesign.one_noise",
    "FOLDJET_PX_STATIC": "design.pxdesign.hoist_static",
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
    "FOLDJET_DESIGN_TIGHT_EXTENT": "design.tight_extent",
    "FOLDJET_STATIC": "design.static",
    "FJ_DESIGN_CKPT": "design.hallucination.trunk_ckpt",
    "FJ_DESIGN_PAIR_ONLY": "design.hallucination.pair_only",
    "FJ_DESIGN_SAVED_BPE": "design.hallucination.saved_bytes_per_pair_entry",
    "FJ_DESIGN_ACT_SHARE": "design.hallucination.activation_share",
    "FJ_EF2_RAGGED": "design.hallucination.ragged_rows",
    "FJ_AF2_SHALLOW_MSA": "design.hallucination.af2_shallow_msa",
    "FOLDJET_MSA_SERVER": "runtime.msa_server",
    "FOLDJET_MSA_TIMEOUT": "runtime.msa_timeout",
    "FOLDJET_KEEP_ORIGINALS": "runtime.keep_originals",
    "FOLDJET_DEBUG": "runtime.debug",
}

#: ``FOLDJET_STATIC_<MODEL>`` (one model's capture scope) became ``design.static_models``.
REMOVED_ENVIRONMENT_PREFIXES: dict[str, str] = {
    "FOLDJET_STATIC_": "design.static_models",
}


def removed_environment_set(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return ``{name: config field}`` for every removed variable that is set."""
    environ = os.environ if environ is None else environ
    found = {n: f for n, f in REMOVED_ENVIRONMENT.items() if n in environ}
    for name in environ:
        for prefix, dotted in REMOVED_ENVIRONMENT_PREFIXES.items():
            if name.startswith(prefix) and name not in found:
                found[name] = dotted
    return found


def reject_removed_environment(environ: Mapping[str, str] | None = None) -> None:
    """Raise when a variable that used to change behaviour is still set."""
    stale = removed_environment_set(environ)
    if stale:
        lines = "; ".join(f"{n}: set `{f}` in the config" for n, f in sorted(stale.items()))
        msg = f"environment variables no longer read (docs/guides/ENV_FLAGS.md) -- {lines}"
        raise RuntimeError(msg)


def _toml_value(value: Any) -> str:
    import json  # noqa: PLC0415

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (tuple, list)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return json.dumps(str(value))


def dump_toml(cfg: FoldJetConfig | None = None) -> str:
    """Return ``cfg`` (default: the active config) as the TOML text :func:`load_config` reads."""
    cfg = get_config() if cfg is None else cfg
    lines: list[str] = []

    def walk(obj: Any, prefix: str) -> None:
        scalars = []
        subs = []
        for f in dataclasses.fields(obj):
            value = getattr(obj, f.name)
            if dataclasses.is_dataclass(value):
                subs.append((f.name, value))
            elif value is not None:
                scalars.append(f"{f.name} = {_toml_value(value)}")
        if prefix and scalars:
            lines.append(f"[{prefix}]")
        lines.extend(scalars)
        if prefix and scalars:
            lines.append("")
        for name, sub in subs:
            walk(sub, f"{prefix}.{name}" if prefix else name)

    walk(cfg, "")
    return "\n".join(lines) + "\n"


def child_environment() -> dict[str, str]:
    """Return the environment a child process needs to run on the active config.

    ``{}`` when the active config is what the config file gives (the child loads the
    same file); otherwise ``FOLDJET_CONFIG`` names a TOML written from the active
    config (programmatic ``scoped_config`` / ``set_config`` overrides reach children
    this way; an environment variable no longer carries them).
    """
    import hashlib  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    active = get_config()
    if active == load_config():
        return {}
    text = dump_toml(active)
    name = hashlib.sha1(text.encode()).hexdigest()[:12]  # noqa: S324 -- a file name
    path = Path(tempfile.gettempdir()) / f"foldjet-config-{os.getuid()}-{name}.toml"
    if not path.is_file():
        path.write_text(text)
    return {"FOLDJET_CONFIG": str(path)}
