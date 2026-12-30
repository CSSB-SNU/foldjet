"""Which GPUs this machine has and how FoldJet will run on them (``foldjet gpu``).

Read before anything heavy happens, so a machine that cannot run FoldJet is told
why, and what to do, before gigabytes of weights are downloaded.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

#: Architectures foldjet-engine ships prebuilt CUDA kernels for (its kernel wheels).
PREBUILT = {
    (8, 0): "sm80",
    # RTX A5000 / A6000: the sm_80 cubins run there; kernels whose tiles need more
    # than its 99 KB of shared memory fall to Triton.
    (8, 6): "sm80",
    (9, 0): "sm90",
    (10, 0): "sm100",
    (12, 0): "sm120",
}
#: The CUDA build the prebuilt kernels were compiled with.
PREBUILT_CUDA = "12.9"
CU129_INSTALL = (
    "pip install torch==2.13.0+cu129 "
    "--extra-index-url https://download.pytorch.org/whl/cu129"
)
#: The cards FoldJet and its kernels were developed, tuned and validated on:
#: (label, pattern in the device name, compute capability).
DEVELOPED = (
    ("H100", re.compile(r"\bH100\b"), (9, 0)),
    ("A100", re.compile(r"\bA100\b"), (8, 0)),
    ("B200", re.compile(r"\bB200\b"), (10, 0)),
    ("RTX 5090", re.compile(r"\bRTX 5090\b"), (12, 0)),
)
#: Cards that run FoldJet but are only partly tuned and validated:
#: (label, pattern in the device name, compute capability).
#: The sm_80 CUDA kernels serve the modules that fit their 99 KB of shared
#: memory, Triton the rest.
PARTIAL = (
    ("RTX A5000", re.compile(r"\bA5000\b"), (8, 6)),
    ("RTX A6000", re.compile(r"\bA6000\b"), (8, 6)),
)
ISSUES = "https://github.com/CSSB-SNU/foldjet/issues"


def developed(gpu: Gpu) -> bool:
    """Tell whether ``gpu`` is one of the cards FoldJet was developed on."""
    return any(
        pattern.search(gpu.name) and gpu.capability == capability
        for _, pattern, capability in DEVELOPED
    )


def partial(gpu: Gpu) -> bool:
    """Tell whether ``gpu`` runs FoldJet with partial tuning (RTX A5000 / A6000)."""
    return any(
        pattern.search(gpu.name) and gpu.capability == capability
        for _, pattern, capability in PARTIAL
    )


def untested_warning(gpu: Gpu, kernels: str) -> str:
    """Write the warning for a card FoldJet was not developed on."""
    if partial(gpu):
        return (
            f"NOTE: {gpu.name} ({gpu.arch}) is supported but only partly tuned.\n"
            f"Kernels: {kernels}.\n"
            "  - modules whose CUDA kernels need more than this card's 99 KB of\n"
            "    shared memory run on Triton, slower than on the developed cards;\n"
            "  - launch tables for this card are still being completed;\n"
            "  - memory is 24 GB (A5000) / 48 GB (A6000): large inputs may not fit.\n"
            f"Report problems at {ISSUES}."
        )
    cards = ", ".join(label for label, _, _ in DEVELOPED)
    return (
        f"WARNING: {gpu.name} ({gpu.arch}) is NOT a GPU FoldJet was developed on "
        f"({cards}).\n"
        f"It will try to run ({kernels}), but nothing has been tested on this card:\n"
        "  - kernels may fail, or fall back to much slower paths;\n"
        "  - speed and memory use are unknown (it may run out of memory where the\n"
        "    tested cards do not);\n"
        "  - structures have not been checked against the released models here.\n"
        f"Check results before relying on them; report problems at {ISSUES}."
    )


@dataclass(frozen=True)
class Gpu:
    """One visible CUDA device."""

    index: int
    name: str
    capability: tuple[int, int]
    total_gb: float
    free_gb: float

    @property
    def arch(self) -> str:
        """``sm90`` style name."""
        major, minor = self.capability
        return f"sm{major}{minor}"


@dataclass(frozen=True)
class Report:
    """The machine as FoldJet sees it."""

    torch_cuda: str | None  # CUDA version torch was built for (None: CPU build)
    driver: str | None  # driver version from nvidia-smi
    driver_cuda: str | None  # newest CUDA the driver runs, from nvidia-smi
    gpus: tuple[Gpu, ...]
    problem: str | None  # why FoldJet cannot run here, with the fix

    def kernels(self, gpu: Gpu) -> str:
        """How the engine runs on ``gpu``."""
        arch = PREBUILT.get(gpu.capability)
        if arch is None:
            return "Triton kernels (no prebuilt CUDA kernels for this GPU)"
        if gpu.capability == (8, 6) and not _engine_serves_sm86():
            return (
                "Triton kernels (this foldjet-engine release has no CUDA "
                "kernels for sm86; a later release does)"
            )
        fits = (
            ", where they fit the card's 99 KB of shared memory"
            if gpu.capability == (8, 6)
            else ""
        )
        if self.torch_cuda != PREBUILT_CUDA:
            return (
                f"CUDA kernels compiled on first use (torch is CUDA {self.torch_cuda}, "
                f"the prebuilt kernels are CUDA {PREBUILT_CUDA}; needs nvcc)"
            )
        wheel_state = _kernel_wheel_state(arch)
        if wheel_state == "missing":
            # the card's own limit belongs in this line too: the kernels that do not
            # fit run on Triton whether they were fetched, installed or compiled
            return f"{_without_wheel(arch)}{fits}"
        if fits:
            suffix = " (cached)" if wheel_state == "cached" else ""
            return f"{arch} CUDA kernels{suffix}{fits}, Triton elsewhere"
        if wheel_state == "cached":
            return f"prebuilt {arch} CUDA kernels (cached)"
        return "prebuilt CUDA kernels"

    def best(self) -> Gpu | None:
        """Return the GPU with the most free memory."""
        return max(self.gpus, key=lambda g: g.free_gb, default=None)


#: The `foldjet-engine` extra that installs each architecture's prebuilt kernels; the
#: engine keeps the same table (``foldjet_engine.wheels.BUNDLES[arch].extra``), and
#: only the architectures `PREBUILT` maps to are reachable here.
KERNEL_EXTRA = {
    "sm80": "a100",
    "sm90": "h100",
    "sm100": "b200",
    "sm120": "rtx5090",
}
#: Engine variables that forbid fetching the prebuilt kernels on first use. The engine
#: reads them as set unless they are empty or "0"; `_download_off` follows it.
NO_KERNEL_DOWNLOAD = ("FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD", "FOLDJET_ENGINE_NO_DOWNLOAD")


def _download_off() -> bool:
    """Tell whether the engine is forbidden to fetch a kernels wheel, as it reads it."""
    return any(os.environ.get(name, "") not in ("", "0") for name in NO_KERNEL_DOWNLOAD)


def _without_wheel(arch: str) -> str:
    """Say how the engine obtains ``arch``'s kernels when no wheel is installed or cached."""
    if _download_off():
        return f"{arch} CUDA kernels compiled on first use (download off; needs nvcc)"
    return f"prebuilt {arch} CUDA kernels, fetched into the engine cache on first use"


def _uses_triton_only(gpu: Gpu) -> bool:
    """Whether ``gpu`` cannot use prebuilt CUDA kernels with the installed engine."""
    if PREBUILT.get(gpu.capability) is None:
        return True
    return gpu.capability == (8, 6) and not _engine_serves_sm86()


def kernel_footnote(report: Report) -> str | None:
    """Say how to install the prebuilt kernels of the GPUs that have none, or None.

    The per-GPU line stays one line; the command belongs here, with the version this
    release of FoldJet pins, so that `pip install` cannot drag the engine forward.
    """
    if report.torch_cuda != PREBUILT_CUDA:
        return None  # a CUDA mismatch: no wheel of theirs fits, compiling is the way
    reason = (
        "their download is turned off"
        if _download_off()
        else "they are fetched into the engine cache on first use"
    )
    extras = sorted(
        {
            KERNEL_EXTRA[arch]
            for gpu in report.gpus
            if (arch := PREBUILT.get(gpu.capability)) is not None
            and arch in KERNEL_EXTRA
            and _kernel_wheel_state(arch) == "missing"
            and not _uses_triton_only(gpu)
        }
    )
    if not extras:
        return None
    try:
        pin = f"=={importlib.metadata.version('foldjet-engine')}"
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - engine absent
        pin = ""
    joined = ",".join(extras)
    return (
        f"Prebuilt CUDA kernels are not installed for this GPU ({reason}). To install "
        f'them with the package: pip install "foldjet-engine[{joined}]{pin}"'
    )


#: Newest foldjet-engine release without sm86 (RTX A5000 / A6000) CUDA kernels.
LAST_ENGINE_WITHOUT_SM86 = (1, 0, 5)


def _engine_serves_sm86() -> bool:
    """Tell whether the installed foldjet-engine has sm86 CUDA kernels (after 1.0.5)."""
    try:
        text = importlib.metadata.version("foldjet-engine")
    except importlib.metadata.PackageNotFoundError:
        return False
    parts = tuple(int(p) for p in re.findall(r"\d+", text)[:3])
    return parts > LAST_ENGINE_WITHOUT_SM86


def _kernel_wheel_state(arch: str) -> str:
    """Return ``'installed'``, ``'cached'``, or ``'missing'`` for ``arch``'s prebuilt kernels."""
    try:
        public_wheels = importlib.import_module("foldjet_engine.wheels")
        if bool(public_wheels.is_installed(arch)):
            return "installed"
        if bool(public_wheels.is_cached(arch)):
            return "cached"
        return "missing"
    except (ImportError, AttributeError, KeyError):
        return "installed" if _kernel_wheel(arch) else "missing"


def _kernel_wheel(arch: str) -> bool:
    """Tell whether ``arch``'s prebuilt kernels are installed, as the engine tells it.

    sm90 and sm100 ship in two wheels (PyPI's per-file limit) and the engine uses a
    bundle only when every wheel of it is there at the engine's own version, so one
    half, or a half left behind by an older engine, is not "installed": it fetches or
    compiles after all. The engine is asked rather than guessed at; where this release
    of it keeps the table elsewhere, the first wheel's name is the old check.
    """
    try:
        public_wheels = importlib.import_module("foldjet_engine.wheels")
        return bool(public_wheels.is_installed(arch))
    except (ImportError, AttributeError, KeyError):
        pass
    try:
        # fallback for older foldjet-engine releases before public foldjet_engine.wheels
        wheels = importlib.import_module("foldjet_engine.kernels._kernel_wheels")

        bundle = wheels.BUNDLES[arch]
        return all(
            importlib.metadata.version(wheel.dist) == wheels.VERSION
            for wheel in bundle.wheels
        )
    except importlib.metadata.PackageNotFoundError:
        return False
    except (ImportError, AttributeError, KeyError):  # pragma: no cover - older engine
        try:
            importlib.metadata.version(f"foldjet-engine-kernels-{arch}-cu129")
        except importlib.metadata.PackageNotFoundError:
            return False
        return True


def _nvidia_smi() -> tuple[str | None, str | None]:
    """(driver version, newest CUDA the driver runs), when nvidia-smi is present."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None, None
    try:
        text = subprocess.run(  # noqa: S603 - fixed executable, no user input
            [exe],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    driver = cuda = None
    words = text.replace("|", " ").split()
    for i, word in enumerate(words[:-2]):
        if word == "Driver" and words[i + 1] == "Version:":
            driver = words[i + 2]
        if word == "CUDA" and words[i + 1] == "Version:":
            cuda = words[i + 2]
    return driver, cuda


def _older(a: str, b: str) -> bool:
    """Tell whether CUDA version ``a`` is older than ``b`` (``"12.9" < "13.0"``)."""

    def parse(v: str) -> tuple[int, ...]:
        return tuple(int(p) for p in v.split(".")[:2] if p.isdigit())

    return parse(a) < parse(b)


def detect(*, driver_info: bool = True) -> Report:
    """Inspect torch, the driver and every visible GPU (imports torch).

    ``driver_info=False`` asks nvidia-smi (a subprocess, ~0.3 s) only when torch
    reaches no GPU, which is when the driver version is needed for the message.
    """
    import torch

    driver = driver_cuda = None
    if driver_info or torch.version.cuda is None or not torch.cuda.is_available():
        driver, driver_cuda = _nvidia_smi()
    built = torch.version.cuda
    gpus: list[Gpu] = []
    problem = None
    if built is None:
        problem = (
            "This torch is a CPU-only build. Install the CUDA build: " + CU129_INSTALL
        )
    elif not torch.cuda.is_available():
        if driver is None:
            problem = (
                "No NVIDIA driver found (nvidia-smi is missing). FoldJet needs an "
                "NVIDIA GPU with its driver installed."
            )
        elif driver_cuda and _older(driver_cuda, built):
            problem = (
                f"torch is built for CUDA {built}, but the driver ({driver}) runs CUDA "
                f"up to {driver_cuda}. Install the CUDA 12.9 build: " + CU129_INSTALL
            )
        else:
            problem = (
                "torch cannot reach a GPU (check CUDA_VISIBLE_DEVICES and nvidia-smi)."
            )
    else:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            try:
                free, total = torch.cuda.mem_get_info(index)
            except RuntimeError:
                free, total = 0, props.total_memory
            gpus.append(
                Gpu(
                    index=index,
                    name=props.name,
                    capability=(props.major, props.minor),
                    total_gb=total / 1e9,
                    free_gb=free / 1e9,
                )
            )
    return Report(built, driver, driver_cuda, tuple(gpus), problem)


def _status_tag(gpu: Gpu) -> str:
    """Return the support-tier badge appended to a ``foldjet gpu`` device line."""
    if developed(gpu):
        return ""
    if partial(gpu):
        return "  [PARTLY TUNED]"
    return "  [UNTESTED CARD]"


def describe(report: Report) -> list[str]:
    """Lines for ``foldjet gpu``."""
    lines = [
        f"torch CUDA build: {report.torch_cuda or 'none (CPU build)'}",
        f"NVIDIA driver:    {report.driver or 'not found'}"
        + (f" (runs CUDA up to {report.driver_cuda})" if report.driver_cuda else ""),
    ]
    lines.extend(
        f"cuda:{gpu.index}  {gpu.name} ({gpu.arch}), "
        f"{gpu.free_gb:.0f} of {gpu.total_gb:.0f} GB free: {report.kernels(gpu)}"
        f"{_status_tag(gpu)}"
        for gpu in report.gpus
    )
    footnote = kernel_footnote(report)
    if footnote:
        lines.append(footnote)
    if report.problem:
        lines.append(f"Cannot run: {report.problem}")
    else:
        lines.append("Ready.")
    return lines


def as_dict(report: Report) -> dict[str, Any]:
    """Structured machine report for ``foldjet gpu --json``."""
    return {
        "ready": report.problem is None,
        "torch_cuda": report.torch_cuda,
        "driver": report.driver,
        "driver_cuda": report.driver_cuda,
        "problem": report.problem,
        "footnote": kernel_footnote(report),
        "gpus": [
            {
                "index": gpu.index,
                "name": gpu.name,
                "arch": gpu.arch,
                "capability": list(gpu.capability),
                "total_gb": round(gpu.total_gb, 2),
                "free_gb": round(gpu.free_gb, 2),
                "kernels": report.kernels(gpu),
                "developed": developed(gpu),
                "partial": partial(gpu),
            }
            for gpu in report.gpus
        ],
    }


def warn_if_untested(report: Report, gpu: Gpu) -> bool:
    """Print the untested-card warning, boxed and in red, on stderr; True if shown."""
    if developed(gpu):
        return False
    import click

    rule = "!" * 78
    text = untested_warning(gpu, report.kernels(gpu))
    click.secho(f"{rule}\n{text}\n{rule}", fg="red", bold=True, err=True)
    return True
