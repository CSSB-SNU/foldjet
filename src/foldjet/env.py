# ruff: noqa: E501, FBT003
"""Central registry of every FoldJet environment variable.

Every ``FOLDJET_*`` variable (and the small set of internal ``BG*`` / ``FJ_*`` / ``FF_*``
debugging knobs) is declared once in :data:`FLAGS` with its type, default, area and a
one-line description. Runtime code reads them through the typed accessors below instead of
touching ``os.environ`` directly; ``tests/runtime/test_env_flags.py`` enforces that.

Pre-rename ``FOLDFORGE_*`` variables are mapped to ``FOLDJET_*`` at package import time by
:mod:`foldjet._envcompat` and keep working with no change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

FlagKind = Literal["str", "bool", "int", "set", "path"]


@dataclass(frozen=True)
class EnvFlag:
    """One environment variable declared by FoldJet."""

    name: str
    kind: FlagKind
    default: str | bool | int | frozenset[str] | None
    area: str
    description: str


_FLAG_LIST: tuple[EnvFlag, ...] = (
    # ---- paths -------------------------------------------------------------------------
    EnvFlag(
        "FOLDJET_HOME",
        "path",
        "~/.cache/foldjet",
        "paths",
        "Base cache directory (falls back to ~/.cache/foldforge if present).",
    ),
    EnvFlag(
        "FOLDJET_CHECKPOINT_DIR",
        "path",
        None,
        "paths",
        "Override converted-weights directory (<home>/checkpoints).",
    ),
    EnvFlag(
        "FOLDJET_CCD_DB",
        "path",
        None,
        "paths",
        "Override preprocessed CCD LMDB path (<home>/ccd/preprocessed_CCD.lmdb).",
    ),
    EnvFlag(
        "FOLDJET_RUNS",
        "path",
        None,
        "paths",
        "Override default prediction runs directory (<home>/runs).",
    ),
    EnvFlag(
        "FOLDJET_RELEASE_ROOT",
        "path",
        None,
        "paths",
        "Override released-implementations environments directory (<home>/releases).",
    ),
    EnvFlag(
        "FOLDJET_BENCHMARKS",
        "path",
        None,
        "paths",
        "Override benchmark input sets directory (<home>/benchmarks).",
    ),
    # ---- structure / native I/O --------------------------------------------------------
    EnvFlag(
        "FOLDJET_NATIVE_IO",
        "bool",
        True,
        "structure",
        "Use native C++ structure core (0 restores upstream biotite/gemmi/atomworks for debugging).",
    ),
    EnvFlag(
        "FOLDJET_NATIVE_LEVEL",
        "str",
        "",
        "structure",
        "Force native library ISA level (x86-64 or x86-64-v3) with no fallback.",
    ),
    EnvFlag(
        "FOLDJET_IO_THREADS",
        "int",
        None,
        "structure",
        "Thread count for native CIF/PDB parallel reader/writer.",
    ),
    EnvFlag(
        "FOLDJET_IO_TIMING",
        "bool",
        False,
        "structure",
        "Emit C++ native CIF I/O timing breakdown (read in fjstruct_fast.cpp).",
    ),
    EnvFlag(
        "FOLDJET_CCD_CIF",
        "path",
        None,
        "structure",
        "Path to CCD components.cif for native AtomWorks adapter.",
    ),
    EnvFlag(
        "FOLDJET_CCD_COMPONENTS",
        "path",
        None,
        "structure",
        "Path to CCD components.cif for native writers and BoltzGen/AtomWorks stand-ins.",
    ),
    EnvFlag(
        "FOLDJET_STEREO_EXTRA",
        "path",
        None,
        "structure",
        "Optional JSON file supplying stereochemistry reference for file-defined ligands.",
    ),
    EnvFlag(
        "FOLDJET_COPY_FALLBACK",
        "bool",
        False,
        "structure",
        "1 forces upstream token loop in aw_copy instead of native copy.",
    ),
    EnvFlag(
        "FOLDJET_BG_COMPAT",
        "bool",
        False,
        "structure",
        "Internal: 1 activates BoltzGen native stand-in modules in spawned children (sitecustomize).",
    ),
    EnvFlag(
        "FOLDJET_BG_BLOCK",
        "bool",
        False,
        "structure",
        "Internal: 1 makes real biotite/gemmi_ext imports fail in spawned children (sitecustomize).",
    ),
    EnvFlag(
        "FOLDJET_PX_COMPAT",
        "bool",
        True,
        "structure",
        "0 disables FoldJet's native biotite stand-in for PXDesign.",
    ),
    EnvFlag(
        "FJ_GEOM_SRC",
        "path",
        None,
        "structure",
        "Development override: path to native geometry library source/binary.",
    ),
    EnvFlag(
        "BG_NO_FAST_PARSE",
        "bool",
        False,
        "structure",
        "Presence disables BoltzGen native fast CIF parser hook.",
    ),
    # ---- runtime / determinism / engine ------------------------------------------------
    EnvFlag(
        "FOLDJET_DETERMINISTIC",
        "bool",
        False,
        "runtime",
        "1 enables deterministic algorithms and deterministic CUBLAS workspace in design commands.",
    ),
    EnvFlag(
        "FOLDJET_ENGINE_FP8",
        "str",
        "",
        "runtime",
        "Engine 3.x FP8 route spec; when set, batch worker logs FP8 route counters and rescale retries.",
    ),
    EnvFlag(
        "FOLDJET_OFF",
        "set",
        frozenset(),
        "runtime",
        "Comma-separated list of design start-up/runtime optimisations to switch off for A/B measurement.",
    ),
    EnvFlag(
        "FOLDJET_ON",
        "set",
        frozenset(),
        "runtime",
        "Comma-separated list of opt-in design parts to enable (e.g. diffusion, confidence).",
    ),
    EnvFlag(
        "FOLDJET_NVTX",
        "bool",
        False,
        "runtime",
        "Non-empty enables NVTX host-phase ranges in hallucination loop.",
    ),
    EnvFlag(
        "FOLDJET_GATHER_GRAD",
        "bool",
        True,
        "runtime",
        "0 disables custom Triton gather-backward kernel (uses PyTorch backward).",
    ),
    EnvFlag(
        "FF_ALLOW_SIZE_MISMATCH",
        "bool",
        False,
        "runtime",
        "Non-empty allows batch worker to proceed when target size mismatches.",
    ),
    EnvFlag(
        "FF_PREFETCH_DEBUG",
        "bool",
        False,
        "runtime",
        "Non-empty enables dense_atoms prefetch debug payload.",
    ),
    # ---- design / general CLI & hallucination ------------------------------------------
    EnvFlag(
        "FOLDJET_DESIGN_WARM",
        "bool",
        True,
        "design/hallucination",
        "0 skips background CUDA context warm-up during design CLI startup.",
    ),
    EnvFlag(
        "FOLDJET_DESIGN_WARMUP",
        "int",
        1,
        "design/hallucination",
        "Number of warm-up steps before hallucination CUDA graph capture.",
    ),
    EnvFlag(
        "FOLDJET_DESIGN_TIMINGS",
        "bool",
        False,
        "design/hallucination",
        "Non-empty records and prints wall-clock phase timestamps in hallucination.",
    ),
    # ---- design / boltzgen -------------------------------------------------------------
    EnvFlag(
        "FOLDJET_BOLTZGEN_SINGLE",
        "str",
        "fp32",
        "design/boltzgen",
        "Pairformer single/pair stream precision on H100 (fp32 default; bf16 opts both tracks out).",
    ),
    EnvFlag(
        "FOLDJET_BOLTZGEN_DIFFUSION",
        "str",
        "mixed",
        "design/boltzgen",
        "Engine BoltzGen denoiser stream mode: mixed / bf16 / fp32 / mixed32.",
    ),
    EnvFlag(
        "FOLDJET_BG_TRACE",
        "bool",
        False,
        "design/boltzgen",
        "Non-empty enables verbose BoltzGen denoiser step tracing.",
    ),
    EnvFlag(
        "FOLDJET_WRITERS",
        "int",
        3,
        "design/boltzgen",
        "Number of forked writer processes for BoltzGen design outputs.",
    ),
    EnvFlag(
        "FOLDJET_IF_WORKERS",
        "int",
        6,
        "design/boltzgen",
        "Number of forked dataloader workers for BoltzGen inverse folding.",
    ),
    EnvFlag(
        "FOLDJET_IF_PREFETCH",
        "int",
        2,
        "design/boltzgen",
        "Prefetch queue depth for BoltzGen inverse-folding batches.",
    ),
    EnvFlag(
        "FOLDJET_IF_CHECK",
        "bool",
        False,
        "design/boltzgen",
        "Non-empty compares BoltzGen inverse-folding graph decode against upstream sample once per run.",
    ),
    EnvFlag(
        "FOLDJET_ANALYSIS_PROCS",
        "int",
        2,
        "design/boltzgen",
        "Number of worker processes for BoltzGen early analysis.",
    ),
    EnvFlag(
        "FJ_TOK_FP32",
        "str",
        None,
        "design/boltzgen",
        "Development switch for BoltzGen token DiT hybrid fp32 mode.",
    ),
    EnvFlag(
        "BGMAXGRAPHS",
        "int",
        6,
        "design/boltzgen",
        "Maximum cached CUDA graphs per BoltzGen training graph wrapper.",
    ),
    EnvFlag(
        "BGMAXEVICT",
        "int",
        4,
        "design/boltzgen",
        "Maximum graph evictions before BoltzGen training falls back to eager on shape churn.",
    ),
    EnvFlag(
        "BGGRAPH_SHARE",
        "str",
        "",
        "design/boltzgen",
        "BoltzGen training graph sharing mode (e.g. 'stream').",
    ),
    EnvFlag(
        "BGBUCKET",
        "int",
        512,
        "design/boltzgen",
        "Atom-count padding bucket multiple for BoltzGen training structure graph (0 disables).",
    ),
    EnvFlag(
        "BGFAST_SKIP",
        "set",
        frozenset(),
        "design/boltzgen",
        "Comma-separated BoltzGen training engine parts to skip for ablation.",
    ),
    EnvFlag(
        "BGNOTRUNKGRAD",
        "bool",
        False,
        "design/boltzgen",
        "Non-empty disables BoltzGen training trunk forward+backward CUDA graph.",
    ),
    # ---- design / pxdesign -------------------------------------------------------------
    EnvFlag(
        "FOLDJET_PX_AHEAD",
        "int",
        2,
        "design/pxdesign",
        "Maximum host run-ahead replays for PXDesign sampler (0 unbounded).",
    ),
    EnvFlag(
        "FOLDJET_PX_PAD",
        "bool",
        True,
        "design/pxdesign",
        "0 disables PXDesign fixed-chunk row padding (runs exact sample count).",
    ),
    EnvFlag(
        "FOLDJET_PX_MARKS",
        "bool",
        False,
        "design/pxdesign",
        "Non-empty prints MARK stage timestamps during PXDesign runs.",
    ),
    # ---- design / rfd4 -----------------------------------------------------------------
    EnvFlag(
        "FOLDJET_RFD4_PSK",
        "bool",
        False,
        "design/rfd4",
        "Non-zero enables experimental rfd4-proteina-psk architecture variant.",
    ),
    EnvFlag(
        "FOLDJET_GRADS_IN_PLACE",
        "bool",
        True,
        "design/rfd4",
        "0 disables in-place parameter gradient accumulation in RFD4 engine trunk.",
    ),
    EnvFlag(
        "FOLDJET_HEADS",
        "bool",
        True,
        "design/rfd4",
        "0 disables fused RFD4 output heads/losses.",
    ),
    EnvFlag(
        "FOLDJET_AE_ENGINE",
        "bool",
        True,
        "design/rfd4",
        "0 disables engine CUDA kernels in RFD4 autoencoder training.",
    ),
    EnvFlag(
        "FOLDJET_FAST_DATA",
        "bool",
        True,
        "design/rfd4",
        "0 keeps upstream RFD4 training data pipeline unchanged.",
    ),
    EnvFlag(
        "FOLDJET_MAIN_THREADS",
        "int",
        1,
        "design/rfd4",
        "CPU thread count for torch ops in RFD4 training main process.",
    ),
    EnvFlag(
        "FOLDJET_PARSE_CACHE",
        "bool",
        True,
        "design/rfd4",
        "0 disables RFD4 training parse cache.",
    ),
    EnvFlag(
        "FOLDJET_HYDRA_POLICY_CACHE",
        "bool",
        True,
        "design/rfd4",
        "0 disables RFD4 Hydra policy namespace cache.",
    ),
    EnvFlag(
        "FOLDJET_VALIDATE_EVERY",
        "int",
        1,
        "design/rfd4",
        "Validate every N-th RFD4 training example (default 1 = every example).",
    ),
    EnvFlag(
        "FOLDJET_EXAMPLE_CACHE",
        "path",
        None,
        "design/rfd4",
        "Optional on-disk RFD4 training example pool directory.",
    ),
    EnvFlag(
        "FOLDJET_EXAMPLE_VARIANTS",
        "int",
        4,
        "design/rfd4",
        "Number of cached variants per example when FOLDJET_EXAMPLE_CACHE is set.",
    ),
    EnvFlag(
        "FOLDJET_EXAMPLE_VERIFY",
        "int",
        0,
        "design/rfd4",
        "Verify first N cache hits per worker against fresh rebuild.",
    ),
    EnvFlag(
        "FOLDJET_FUSED_NS",
        "bool",
        True,
        "design/rfd4",
        "0 replaces fused Newton-Schulz kernel with torch.baddbmm in RFD4 Muon.",
    ),
    EnvFlag(
        "FOLDJET_FUSED_OPT",
        "bool",
        True,
        "design/rfd4",
        "0 disables fused optimizer kernels in RFD4 training.",
    ),
    EnvFlag(
        "FOLDJET_FUSED_EMA",
        "bool",
        True,
        "design/rfd4",
        "0 disables fused EMA updates inside RFD4 optimizer kernel.",
    ),
    EnvFlag(
        "FOLDJET_PRECAPTURE",
        "bool",
        True,
        "design/rfd4",
        "0 skips upfront recycle CUDA graph precapture in RFD4 training.",
    ),
    EnvFlag(
        "FOLDJET_PAIR_EMBED",
        "bool",
        True,
        "design/rfd4",
        "0 disables fused pair-embedding kernel in RFD4 training.",
    ),
    EnvFlag(
        "FOLDJET_SEQ_FEATS",
        "bool",
        True,
        "design/rfd4",
        "0 disables fused sequence-feature kernels in RFD4 training.",
    ),
    EnvFlag(
        "FOLDJET_PACKED_TRANSFER",
        "bool",
        False,
        "design/rfd4",
        "1 opts in to packed host->device batch transfer in RFD4 training.",
    ),
    # ---- design / mpnn -----------------------------------------------------------------
    EnvFlag(
        "FJ_PROFILE_PRODUCER",
        "path",
        None,
        "design/mpnn",
        "Optional cProfile output path for MPNN batched producer process.",
    ),
    # ---- train -------------------------------------------------------------------------
    EnvFlag(
        "FOLDJET_FOREACH_GRAD_ACCUM",
        "bool",
        True,
        "train",
        "0 disables foreach gradient accumulation in train/step.py.",
    ),
    EnvFlag(
        "FF_BENCH_PASSES_SEQ",
        "str",
        None,
        "train",
        "Comma-separated sequence of recycle pass counts for training benchmark.",
    ),
    EnvFlag(
        "FF_STEP_GRAPH_DEBUG",
        "bool",
        False,
        "train",
        "Non-empty enables step-graph debug logging.",
    ),
)

FLAGS: dict[str, EnvFlag] = {flag.name: flag for flag in _FLAG_LIST}
if len(FLAGS) != len(_FLAG_LIST):
    _dup_msg = "duplicate environment flag name in _FLAG_LIST"
    raise RuntimeError(_dup_msg)


def _spec(name: str) -> EnvFlag:
    try:
        return FLAGS[name]
    except KeyError as exc:
        msg = f"undeclared FoldJet environment variable: {name!r}"
        raise KeyError(msg) from exc


def get_raw(name: str) -> str | None:
    """Return ``os.environ.get(name)`` for declared variable ``name``."""
    _spec(name)
    return os.environ.get(name)


def get_str(name: str, default: str | None = None) -> str | None:
    """Return the raw string value of declared variable ``name`` (or its default)."""
    spec = _spec(name)
    fallback = spec.default if default is None else default
    if fallback is None:
        return os.environ.get(name)
    return os.environ.get(name, str(fallback))


def get_int(name: str, default: int | None = None) -> int:
    """Return the integer value of declared variable ``name``."""
    spec = _spec(name)
    fallback = spec.default if default is None else default
    raw = os.environ.get(name)
    if raw is None:
        if fallback is None:
            msg = f"{name} has no integer default"
            raise ValueError(msg)
        return int(fallback)
    return int(raw)


def get_optional_int(name: str) -> int | None:
    """Return ``int(value)`` when declared variable ``name`` is set, else ``None``."""
    _spec(name)
    raw = os.environ.get(name)
    return int(raw) if raw else None


def flag_enabled(name: str) -> bool:
    """Return True unless declared variable ``name`` is set to ``"0"``."""
    _spec(name)
    return os.environ.get(name, "1") != "0"


def flag_set(name: str) -> bool:
    """Return True when declared variable ``name`` is set to a non-empty string."""
    _spec(name)
    return bool(os.environ.get(name))


def flag_is_one(name: str) -> bool:
    """Return True only when declared variable ``name`` equals ``"1"``."""
    _spec(name)
    return os.environ.get(name) == "1"


def flag_nonzero(name: str) -> bool:
    """Return True when declared variable ``name`` is set and not ``"0"``."""
    _spec(name)
    return os.environ.get(name, "0") != "0"


def is_present(name: str) -> bool:
    """Return whether declared variable ``name`` exists in ``os.environ``."""
    _spec(name)
    return name in os.environ


def get_set(name: str) -> set[str]:
    """Comma-separated set of non-empty stripped tokens from declared variable ``name``."""
    _spec(name)
    raw = os.environ.get(name, "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def is_off(feature: str) -> bool:
    """Whether ``FOLDJET_OFF`` names ``feature``."""
    return feature in get_set("FOLDJET_OFF")


def is_on(feature: str) -> bool:
    """Whether ``FOLDJET_ON`` names ``feature``."""
    return feature in get_set("FOLDJET_ON")


def set_value(name: str, value: str) -> None:
    """Set a declared environment variable (for child-process propagation)."""
    _spec(name)
    os.environ[name] = value


def set_default(name: str, value: str) -> str:
    """``os.environ.setdefault`` for a declared environment variable."""
    _spec(name)
    return os.environ.setdefault(name, value)
