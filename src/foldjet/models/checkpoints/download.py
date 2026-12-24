"""Explicit, hash-checked weight provisioning, independent of inference.

A release is converted straight to the file inference loads and then deleted; only
fully verified conversion products are published into the checkpoint tree. Converters
run in a separate interpreter.
"""
# ruff: noqa: PLC0415 - downloading never imports Torch in the caller

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foldjet import paths
from foldjet.models.checkpoints import DEFAULT_FILES, NATIVE_FILES
from foldjet.models.checkpoints.lock import (
    CheckpointMismatchError,
    Pin,
    accepted_pins,
    sha256,
)
from foldjet.progress import bar, spinner

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

_CATALOG = Path(__file__).with_name("sources.json")


@dataclass(frozen=True)
class Artifact:
    """Immutable source file, with its expected byte count and SHA-256."""

    name: str
    sha256: str
    size: int
    url: str = ""
    repo: str | None = None
    revision: str | None = None


def catalog() -> dict[str, Any]:
    """Read the packaged, revision-pinned source manifest without network I/O."""
    return json.loads(_CATALOG.read_text())


def manual_models() -> list[str]:
    """Models whose official weights the user fetches and registers themselves."""
    return [name for name, spec in catalog()["models"].items() if spec.get("manual")]


def manual_instructions(model: str) -> str:
    """Say how to get the weights of ``model``, which FoldJet does not download."""
    spec = catalog()["models"][model]
    manual = spec["manual"]
    item = spec["files"][0]
    link = manual["download"]
    lines = [
        f"The {model} weights are not installed, and FoldJet does not download them.",
        "Get the official file yourself and register it once:",
        f"  1. Official page: {manual['page']}",
        f"     File: {item['name']} ({item['size'] / 1e9:.2f} GB, "
        f"SHA-256 {item['sha256']})",
    ]
    if link:
        lines.append(f"     Direct link: {link}")
    lines += [
        f"  2. Terms: {manual['terms']}",
        "     FoldJet does not accept any terms for you.",
        "  3. Register the file (checked and converted once; your file is kept):",
        f"     foldjet weights register {model} /path/to/{item['name']}",
    ]
    return "\n".join(lines)


class NetworkUnavailableError(RuntimeError):
    """The download host cannot be reached; the message says what to do."""


_NETWORK_NAMES = {
    "ConnectionError",
    "ConnectTimeout",
    "ReadTimeout",
    "Timeout",
    "MaxRetryError",
    "NameResolutionError",
    "NewConnectionError",
    "ProxyError",
    "SSLError",
    "LocalEntryNotFoundError",
    "OfflineModeIsEnabled",
    "gaierror",
}
OFFLINE_HELP = (
    "https://github.com/CSSB-SNU/foldjet/blob/main/docs/guides/WEIGHTS.md#offline"
)


def is_network_error(error: BaseException | None) -> bool:
    """Whether ``error`` (or what it was raised from) is a connection failure.

    An HTTP error answer (404, 403, ...) is no connection failure.
    """
    import socket
    import urllib.error

    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, urllib.error.HTTPError):
            return False
        if (
            isinstance(
                error,
                (urllib.error.URLError, socket.gaierror, ConnectionError, TimeoutError),
            )
            or type(error).__name__ in _NETWORK_NAMES
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


def network_error(url: str) -> NetworkUnavailableError:
    """Build the one message for an unreachable host, with the offline route."""
    from urllib.parse import urlsplit

    host = urlsplit(url).hostname or "huggingface.co"
    message = (
        f"cannot reach {host}: check your network/proxy, or install offline: "
        f"see {OFFLINE_HELP}"
    )
    return NetworkUnavailableError(message)


class ManualWeightsError(RuntimeError):
    """Weights the user has to fetch and register; the message says how."""


def hosted_files(model: str) -> list[Artifact]:
    """Ready-to-load files FoldJet hosts for ``model``; the loaded file first.

    Empty for a model that is not hosted, and until ``hosted_weights.revision`` in
    ``sources.json`` names the published revision.
    """
    data = catalog()
    source = data.get("hosted_weights") or {}
    revision = source.get("revision")
    if not revision:
        return []
    repo = source["repo"]
    return [
        Artifact(
            **item,
            url=f"https://huggingface.co/{repo}/resolve/{revision}/{item['name']}",
            repo=repo,
            revision=revision,
        )
        for item in data["models"][model].get("hosted", [])
    ]


def source_artifacts(
    model: str, *, official: bool = False
) -> dict[str, dict[str, Any]]:
    """Every pinned source file installing ``model`` fetches, by SHA-256.

    Its own weights (the hosted copy, else the release files), its extra files and
    the shared language models it needs. A model you register yourself has no
    download of its own: ``official=True`` counts the official file you fetch too.
    """
    data = catalog()
    spec = data["models"][model]
    artifacts: dict[str, dict[str, Any]] = {}
    if not spec.get("manual") or official:
        files = [vars(item) for item in hosted_files(model)] or spec["files"]
        artifacts.update((item["sha256"], item) for item in files)
    artifacts.update(
        (item["sha256"], item)
        for item in spec.get("extras", [])
        if item.get("url") or item.get("repo")
    )
    for dependency in spec["aux"]:
        artifacts.update((item["sha256"], item) for item in data["aux"][dependency])
    return artifacts


def download_size(models: Sequence[str], *, official: bool = False) -> int:
    """Bytes of the pinned source files of ``models``; a shared file counts once."""
    artifacts: dict[str, dict[str, Any]] = {}
    for model in models:
        artifacts.update(source_artifacts(model, official=official))
    return sum(item["size"] for item in artifacts.values())


def model_pin(model: str) -> Pin:
    """Resolve a public model name to its locked converted file."""
    return accepted_pins(DEFAULT_FILES[model])[-1]


def _verify(path: Path, artifact: Artifact | Pin) -> None:
    if path.stat().st_size != artifact.size or sha256(path) != artifact.sha256:
        message = f"Checksum mismatch: {path}; expected SHA-256 {artifact.sha256}"
        raise CheckpointMismatchError(message)


def _verify_existing(path: Path, artifact: Artifact | Pin) -> None:
    if isinstance(artifact, Pin) and artifact in accepted_pins(path.name):
        alternatives = [p for p in accepted_pins(path.name) if p.path == artifact.path]
        for candidate in alternatives:
            if (
                path.stat().st_size == candidate.size
                and sha256(path) == candidate.sha256
            ):
                return
    _verify(path, artifact)


@contextlib.contextmanager
def _locked(cache: Path) -> Iterator[None]:
    """Serialize provisioning across processes sharing this checkpoint root."""
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "provision.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _copy(source: Path, destination: Path, artifact: Artifact | Pin) -> None:
    """Publish a checked copy without replacing an existing unknown file."""
    if destination.exists():
        _verify_existing(destination, artifact)
        return
    if isinstance(artifact, Pin):
        for version in accepted_pins(Path(artifact.path).name):
            if (
                version.path == artifact.path
                and source.stat().st_size == version.size
                and sha256(source) == version.sha256
            ):
                artifact = version
                break
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".weights-", dir=destination.parent)
    staging = Path(temporary)
    os.close(descriptor)
    try:
        shutil.copyfile(source, staging)
        _verify(staging, artifact)
        # link is atomic and refuses an existing destination, including a race.
        os.link(staging, destination)
    finally:
        staging.unlink(missing_ok=True)


def _cache_copy(source: Path, destination: Path, artifact: Artifact) -> None:
    """Share immutable cached release bytes where the filesystem permits it."""
    if destination.exists():
        _verify(destination, artifact)
        return
    _verify(source, artifact)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source.resolve(), destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        _copy(source, destination, artifact)


_HEARTBEAT_SECONDS = 10.0


@contextlib.contextmanager
def _reachable(artifact: Artifact) -> Iterator[None]:
    """Turn a connection failure while fetching ``artifact`` into one clear message."""
    try:
        yield
    except Exception as error:
        if is_network_error(error):
            url = artifact.url or f"https://huggingface.co/{artifact.repo}"
            raise network_error(url) from None
        raise


@contextlib.contextmanager
def _heartbeat(
    artifact: Artifact,
    received: Callable[[], int],
    report: Callable[[str], None],
) -> Iterator[None]:
    """Report bytes and rate at a steady interval where no live bar is drawn (a log)."""
    if sys.stderr.isatty():
        yield
        return
    name = Path(artifact.name).name
    total = artifact.size
    done = threading.Event()

    def run() -> None:
        start = last_time = time.monotonic()
        last = 0
        while not done.wait(_HEARTBEAT_SECONDS):
            have = min(received(), total)
            now = time.monotonic()
            rate = max(have - last, 0) / 1e6 / max(now - last_time, 1e-6)
            last, last_time = have, now
            report(
                f"  {name}: {have / 1e9:.2f} of {total / 1e9:.2f} GB "
                f"({100 * have / max(total, 1):.0f}%), {rate:.1f} MB/s, "
                f"{(now - start) / 60:.1f} min"
            )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def _size(path: Path) -> int:
    with contextlib.suppress(OSError):
        return path.stat().st_size
    return 0


def _hub_received(artifact: Artifact, hub: Path) -> int:
    """Bytes of the file huggingface_hub is writing now (its newest ``.incomplete``)."""
    blobs = hub / ("models--" + str(artifact.repo).replace("/", "--")) / "blobs"
    newest = (0.0, 0)
    for path in blobs.glob("*.incomplete"):
        with contextlib.suppress(OSError):
            status = path.stat()
            newest = max(newest, (status.st_mtime, status.st_size))
    return newest[1]


def _fetch(artifact: Artifact, cache: Path, report: Callable[[str], None]) -> Path:
    destination = cache / "downloads" / artifact.sha256 / Path(artifact.name).name
    if destination.exists():
        _verify(destination, artifact)
        return destination
    report(f"Downloading {artifact.name} ({artifact.size / 1e9:.2f} GB)")
    if artifact.repo:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            message = (
                "huggingface-hub, a FoldJet dependency, is not importable. Reinstall "
                "FoldJet: pip install foldjet "
                "--extra-index-url https://download.pytorch.org/whl/cu129"
            )
            raise RuntimeError(message) from error
        hub = cache / "huggingface"
        with (
            _reachable(artifact),
            _heartbeat(artifact, lambda: _hub_received(artifact, hub), report),
        ):
            source = Path(
                hf_hub_download(
                    artifact.repo,
                    artifact.name,
                    revision=artifact.revision,
                    cache_dir=hub,
                )
            )
        _cache_copy(source, destination, artifact)
    else:
        if not artifact.url.startswith("https://"):
            message = "Weight sources must use HTTPS."
            raise ValueError(message)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        # Public HTTPS sources receive no Hugging Face credentials. A failed or
        # interrupted transfer stays uninstalled; the next run resumes it.
        with (
            _reachable(artifact),
            _heartbeat(artifact, lambda: _size(partial), report),
        ):
            _download(artifact, partial)
        received = partial.stat().st_size
        if received < artifact.size:
            # http.client returns a short body when the connection drops: keep
            # what arrived, or the next run would download it all again.
            message = (
                f"Download of {Path(artifact.name).name} stopped at "
                f"{received / 1e9:.2f} of {artifact.size / 1e9:.2f} GB (the connection "
                "closed). Run the same command again to continue where it stopped."
            )
            raise CheckpointMismatchError(message)
        report(f"Checking {Path(artifact.name).name} (SHA-256)")
        try:
            _verify(partial, artifact)
        except CheckpointMismatchError:
            partial.unlink()  # a bad resume must not poison the next attempt
            raise
        partial.replace(destination)
    return destination


def _download(artifact: Artifact, partial: Path) -> None:
    """Fetch ``artifact.url`` into ``partial``, resuming what an earlier run left."""
    have = partial.stat().st_size if partial.exists() else 0
    if have > artifact.size:
        partial.unlink()
        have = 0
    headers = {"User-Agent": "foldjet/0.2.2"}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(  # noqa: S310 - HTTPS checked by the caller
        artifact.url, headers=headers
    )
    if have == artifact.size:
        return
    with urllib.request.urlopen(request, timeout=60) as incoming:  # noqa: S310
        resumed = have and incoming.status == 206  # noqa: PLR2004 - Partial Content
        if not resumed:
            have = 0
        name = Path(artifact.name).name
        with (
            partial.open("ab" if resumed else "wb") as outgoing,
            bar(f"Downloading {name}", artifact.size) as progress,
        ):
            task = progress.tasks[0].id
            progress.update(task, completed=have)
            try:
                while chunk := incoming.read(1 << 20):
                    outgoing.write(chunk)
                    progress.update(task, advance=len(chunk))
            except KeyboardInterrupt:
                progress.console.print(
                    f"Download of {name} interrupted; run the same command again "
                    "to continue where it stopped."
                )
                raise


def _run(model: str, command: list[str], output: Path) -> None:
    """Run one conversion in its own interpreter, logging to ``output``."""
    log_file = output / "conversion.log"
    with (
        log_file.open("w") as log,
        spinner(f"Converting {model} (CPU, a few minutes)"),
    ):
        try:
            subprocess.run(  # noqa: S603 - fixed modules and explicit arguments
                [sys.executable, "-m", *command],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        except subprocess.CalledProcessError as error:
            message = f"Conversion failed for {model}; see {log_file}."
            raise RuntimeError(message) from error


def _convert(model: str, source: Path, output: Path) -> None:
    """Write ``model``'s miniworld-format file in ``output``, from its release files.

    One step: the intermediate ``<model>.bin.zst`` is hashed against its pin in memory
    and never written. FoldJet's own converters: nothing is fetched.
    """
    command = [
        "foldjet.models.checkpoints.convert",
        "--model",
        catalog()["models"][model]["converter"],
        "--checkpoint",
        str(source),
        "--out",
        str(output),
        "--native",
        str(output / NATIVE_FILES[model]),
        "--registered",
        model,
    ]
    _run(model, command, output)


def _convert_blob(model: str, blob: Path, output: Path) -> None:
    """Write ``model``'s miniworld-format file in ``output``, from a verified blob."""
    command = [
        "foldjet.models.checkpoints.miniworld",
        "convert",
        model,
        "--blob",
        str(blob),
        "--out",
        str(output / NATIVE_FILES[model]),
    ]
    _run(model, command, output)


def _extras(model: str) -> list[Artifact]:
    return [Artifact(**item) for item in catalog()["models"][model].get("extras", [])]


def native_path(model: str, root: Path) -> Path:
    """Return the file inference loads for ``model``, under checkpoint root ``root``."""
    return root / Path(model_pin(model).path).parent / NATIVE_FILES[model]


def _publish(staged: Path, native: Path) -> None:
    """Give a finished conversion its final name: the last step of an install."""
    native.parent.mkdir(parents=True, exist_ok=True)
    record = staged.with_name(staged.name + ".sha256")
    if record.exists():
        record.replace(native.with_name(record.name))
    staged.replace(native)


def _place(
    artifact: Artifact, destination: Path, cache: Path, report: Callable[[str], None]
) -> None:
    """Install a downloaded file that is loaded as it is: a link, not a second copy."""
    if destination.exists():
        _verify(destination, artifact)
        return
    source = _fetch(artifact, cache, report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source.resolve(), destination)
    except OSError:
        _copy(source, destination, artifact)


def _cached(artifact: Artifact, cache: Path) -> list[Path]:
    """Every name under ``cache`` that holds (or points at) ``artifact``'s bytes."""
    names = [cache / "downloads" / artifact.sha256]
    if artifact.repo and artifact.revision:
        repo = cache / "huggingface" / ("models--" + artifact.repo.replace("/", "--"))
        link = repo / "snapshots" / artifact.revision / artifact.name
        if link.is_symlink() or link.exists():
            # the hub keeps the bytes in blobs/ and a symlink to them per revision
            names += dict.fromkeys([link, link.resolve()])
    return [path for path in names if path.is_symlink() or path.exists()]


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def originals(model: str, root: Path) -> list[Path]:
    """List what installing ``model`` left under ``root`` that inference never reads.

    Release files and their download-cache names (every hard link, or no space is
    freed), conversion scratch, and the second names of files that are loaded as
    downloaded. Empty until the model's miniworld-format file exists. A release file
    another, not yet converted model needs is not listed.
    """
    if not native_path(model, root).exists():
        return []
    data = catalog()
    spec = data["models"][model]
    cache = root / ".weights"
    needed = {
        item["sha256"]
        for name, other in data["models"].items()
        if name != model and not native_path(name, root).exists()
        for item in other["files"]
    }
    found = [cache / "releases" / model, cache / "converted" / model]
    for item in spec["files"]:
        if item["sha256"] not in needed:
            found += _cached(Artifact(**item), cache)
    placed = [
        (root / dependency / item["name"], Artifact(**item))
        for dependency in spec["aux"]
        for item in data["aux"][dependency]
    ]
    target = root / model_pin(model).path
    placed += [(target.parent / item.name, item) for item in _extras(model)]
    placed += [
        (target.parent / Path(item.name).name, item) for item in hosted_files(model)
    ]
    for destination, artifact in placed:
        if destination.exists() and destination.stat().st_size == artifact.size:
            found += _cached(artifact, cache)
    return [p for p in dict.fromkeys(found) if p.is_symlink() or p.exists()]


def freed_bytes(paths_: Sequence[Path]) -> int:
    """Bytes that deleting ``paths_`` frees: a file with a name left elsewhere is 0."""
    names: dict[tuple[int, int], list[os.stat_result]] = {}
    for path in paths_:
        files = path.rglob("*") if path.is_dir() and not path.is_symlink() else [path]
        for file in files:
            status = file.lstat()
            if stat.S_ISREG(status.st_mode):
                names.setdefault((status.st_dev, status.st_ino), []).append(status)
    return sum(s[0].st_size for s in names.values() if len(s) >= s[0].st_nlink)


def clean_weights(
    models: Sequence[str], *, root: Path | None = None, dry_run: bool = False
) -> dict[str, int]:
    """Delete what installed models no longer need; bytes freed per model.

    Besides :func:`originals`, this removes a ``<model>.bin.zst`` an older FoldJet
    left next to the miniworld-format file, when it is exactly the pinned blob.
    """
    root = (root or paths.checkpoints()).expanduser().resolve()
    freed = {}
    with _locked(root / ".weights"):
        found: dict[str, list[Path]] = {}
        for model in models:
            found[model] = originals(model, root)
            blob = root / model_pin(model).path
            if (
                native_path(model, root).exists()
                and blob.is_file()
                and not blob.is_symlink()
                and any(
                    blob.stat().st_size == pin.size and sha256(blob) == pin.sha256
                    for pin in accepted_pins(blob.name)
                )
            ):
                found[model].append(blob)
        claimed: set[Path] = set()
        for model, items in found.items():
            mine = [p for p in items if p not in claimed]
            claimed.update(mine)
            freed[model] = freed_bytes(mine)
        if not dry_run:
            for path in claimed:
                _remove(path)
    return freed


def _auxiliary(
    model: str,
    root: Path,
    cache: Path,
    source_dir: Path | None,
    report: Callable[[str], None],
) -> None:
    data = catalog()
    for dependency in data["models"][model]["aux"]:
        for item in data["aux"][dependency]:
            artifact = Artifact(**item)
            destination = root / dependency / artifact.name
            if source_dir is not None:
                _copy(source_dir / dependency / artifact.name, destination, artifact)
            else:
                _place(artifact, destination, cache, report)


def _from_release(
    model: str, root: Path, cache: Path, report: Callable[[str], None]
) -> None:
    spec = catalog()["models"][model]
    pin = model_pin(model)
    native = native_path(model, root)
    raw = cache / "releases" / model
    for item in spec["files"]:
        artifact = Artifact(**item)
        _cache_copy(_fetch(artifact, cache, report), raw / artifact.name, artifact)
    output = cache / "converted" / model
    output.mkdir(parents=True, exist_ok=True)
    report(f"Converting {model} on CPU; log: {output / 'conversion.log'}")
    source = raw / spec["checkpoint"]
    if spec.get("format") == "converted":
        # First-party releases already in the blob format need no key map.
        _verify(source, pin)
        _convert_blob(model, source, output)
    else:
        _convert(model, source, output)
    for artifact in _extras(model):
        if not artifact.url and not artifact.repo:
            _copy(output / artifact.name, native.parent / artifact.name, artifact)
    _publish(output / NATIVE_FILES[model], native)


def _from_hosted(
    model: str, root: Path, cache: Path, report: Callable[[str], None]
) -> None:
    """Install the hosted miniworld-format file of ``model``: nothing is converted."""
    artifact = hosted_files(model)[0]
    native = native_path(model, root)
    output = cache / "converted" / model
    output.mkdir(parents=True, exist_ok=True)
    staged = output / native.name
    staged.unlink(missing_ok=True)
    _place(artifact, staged, cache, report)
    # what `foldjet checkpoints verify` checks the installed file against
    record = staged.with_name(staged.name + ".sha256")
    record.write_text(f"{artifact.sha256} {artifact.size}\n")
    _publish(staged, native)


def register_weights(
    model: str,
    path: Path,
    *,
    root: Path | None = None,
    report: Callable[[str], None] = lambda _: None,
) -> Path:
    """Install ``model`` from the official weight file the user downloaded.

    ``path`` must be the pinned official release file, or the model's locked
    ``<model>.bin.zst``; it is recognised by SHA-256, whatever its name, read in place
    and never modified or deleted. Returns the file inference loads.
    """
    spec = catalog()["models"].get(model)
    if spec is None:
        message = f"Unknown model: {model}"
        raise ValueError(message)
    if not spec.get("manual"):
        message = (
            f"{model} needs no registration: foldjet downloads its weights "
            f"(foldjet weights download {model})"
        )
        raise ValueError(message)
    source = path.expanduser().resolve()
    if not source.is_file():
        message = f"{source} is not a file; give the weight file itself"
        raise FileNotFoundError(message)
    root = (root or paths.checkpoints()).expanduser().resolve()
    cache = root / ".weights"
    release = Artifact(**spec["files"][0])
    native = native_path(model, root)
    with _locked(cache):
        if native.exists():
            report(f"{model} is already registered: {native}")
            return native
        report(f"Checking {source.name} (SHA-256)")
        digest = sha256(source)
        blobs = accepted_pins(DEFAULT_FILES[model])
        if digest == release.sha256:
            name = release.name
            is_blob = spec.get("format") == "converted"
        elif any(digest == pin.sha256 for pin in blobs):
            name, is_blob = DEFAULT_FILES[model], True
        else:
            message = (
                f"{source} is not the {model} release FoldJet runs.\n"
                f"  expected {release.name}: {release.size} bytes, "
                f"SHA-256 {release.sha256}\n"
                f"  this file: {source.stat().st_size} bytes, SHA-256 {digest}\n"
                f"Official page: {spec['manual']['page']}"
            )
            raise CheckpointMismatchError(message)
        output = cache / "converted" / model
        output.mkdir(parents=True, exist_ok=True)
        # the converters see the file under its official name, wherever it is
        staged = cache / "register" / model
        _remove(staged)
        staged.mkdir(parents=True)
        (staged / name).symlink_to(source)
        report(f"Converting {model} on CPU; log: {output / 'conversion.log'}")
        try:
            if is_blob:
                _convert_blob(model, staged / name, output)
            else:
                _convert(model, staged / name, output)
            _publish(output / NATIVE_FILES[model], native)
        finally:
            _remove(staged)
        _remove(output)
    return native


def _from_blob(
    model: str,
    blob: Path,
    root: Path,
    cache: Path,
    report: Callable[[str], None],
) -> None:
    """Install from a ``<model>.bin.zst`` already on disk; the blob is left alone."""
    _verify_existing(blob, model_pin(model))
    output = cache / "converted" / model
    output.mkdir(parents=True, exist_ok=True)
    report(f"Converting {model} on CPU; log: {output / 'conversion.log'}")
    _convert_blob(model, blob, output)
    _publish(output / NATIVE_FILES[model], native_path(model, root))


def _ensure_native(
    model: str,
    root: Path,
    cache: Path,
    source_dir: Path | None,
    report: Callable[[str], None],
) -> None:
    """Make the file inference loads exist: from a blob, the hub, or the release."""
    pin = model_pin(model)
    target = root / pin.path
    if native_path(model, root).exists():
        return
    if target.exists():
        _from_blob(model, target, root, cache, report)
    elif source_dir is not None:
        _from_blob(model, source_dir / pin.path, root, cache, report)
    elif catalog()["models"][model].get("manual"):
        raise ManualWeightsError(manual_instructions(model))
    elif hosted_files(model):
        _from_hosted(model, root, cache, report)
    else:
        _from_release(model, root, cache, report)


def _install(
    model: str,
    root: Path,
    cache: Path,
    source_dir: Path | None,
    report: Callable[[str], None],
) -> None:
    target = root / model_pin(model).path
    extras = _extras(model)
    if source_dir is not None:
        for artifact in extras:
            _copy(
                source_dir / target.parent.name / artifact.name,
                target.parent / artifact.name,
                artifact,
            )
    _ensure_native(model, root, cache, source_dir, report)
    # An installed model can still need its LM sidecar or shared language model.
    hosted = {Path(item.name).name: item for item in hosted_files(model)}
    for artifact in extras:
        destination = target.parent / artifact.name
        if artifact.url or artifact.repo:
            _place(artifact, destination, cache, report)
        elif not destination.exists() and artifact.name in hosted:
            _place(hosted[artifact.name], destination, cache, report)
        elif destination.exists():
            _verify(destination, artifact)
        else:
            message = f"Missing sidecar {destination}; supply it with --from-dir."
            raise FileNotFoundError(message)
    _auxiliary(model, root, cache, source_dir, report)


def _to_download(model: str, root: Path, cache: Path) -> list[Artifact]:
    """List the files installing ``model`` will fetch (not what is already here)."""
    spec = catalog()["models"][model]
    target = root / model_pin(model).path
    needed = []
    hosted = hosted_files(model)
    if not (native_path(model, root).exists() or target.exists() or spec.get("manual")):
        needed += hosted[:1] or [Artifact(**item) for item in spec["files"]]
    placed = [
        (target.parent / item.name, item)
        for item in _extras(model)
        if item.url or item.repo
    ]
    placed += [(target.parent / Path(item.name).name, item) for item in hosted[1:]]
    placed += [
        (root / dependency / item["name"], Artifact(**item))
        for dependency in spec["aux"]
        for item in catalog()["aux"][dependency]
    ]
    needed += [item for destination, item in placed if not destination.exists()]
    missing = {
        item.sha256: item
        for item in needed
        if not (cache / "downloads" / item.sha256 / Path(item.name).name).exists()
    }
    return list(missing.values())


@dataclass(frozen=True)
class DownloadResult:
    """Per-model completion, including dependency checks and useful errors."""

    model: str
    installed: bool
    message: str
    #: not installed because the user has to register it; ``message`` says how
    manual: bool = False
    #: not installed because the download host cannot be reached
    network: bool = False


def _keep_originals() -> bool:
    value = os.environ.get("FOLDJET_KEEP_ORIGINALS", "").strip().lower()
    return value not in {"", "0", "false", "no"}


def download_weights(
    models: Sequence[str],
    *,
    root: Path | None = None,
    source_dir: Path | None = None,
    report: Callable[[str], None] = lambda _: None,
    keep_originals: bool = False,
) -> list[DownloadResult]:
    """Provision models explicitly, continuing after per-model failures.

    Each model ends as the one file inference loads (``<model>.miniworld.pt``) plus
    whatever it loads as downloaded (language models, sidecars). Once that file is
    written and verified, the release files are deleted, unless ``keep_originals``
    (or ``FOLDJET_KEEP_ORIGINALS=1``). A failed or interrupted conversion deletes
    nothing: the next run starts from the same download.

    ``source_dir`` is an authorized local checkpoint tree in the locked layout;
    it is verified and read without accessing the network, and never modified.
    """
    names = list(dict.fromkeys(models))
    unknown = set(names) - catalog()["models"].keys()
    if unknown:
        message = f"Unknown models: {', '.join(sorted(unknown))}"
        raise ValueError(message)
    root = (root or paths.checkpoints()).expanduser().resolve()
    source_dir = source_dir.expanduser().resolve() if source_dir is not None else None
    keep = keep_originals or _keep_originals()
    results = []
    with _locked(root / ".weights"):
        for model in names:
            report(f"Checking {model}")
            try:
                if source_dir is None and (
                    files := _to_download(model, root, root / ".weights")
                ):
                    total = sum(item.size for item in files) / 1e9
                    noun = "file" if len(files) == 1 else "files"
                    report(f"{model} downloads {total:.1f} GB ({len(files)} {noun})")
                _install(model, root, root / ".weights", source_dir, report)
                if not keep:
                    for path in originals(model, root):
                        _remove(path)
            except NetworkUnavailableError as error:
                results.append(
                    DownloadResult(
                        model, installed=False, message=str(error), network=True
                    )
                )
            except ManualWeightsError as error:
                results.append(
                    DownloadResult(
                        model, installed=False, message=str(error), manual=True
                    )
                )
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as error:
                results.append(
                    DownloadResult(model, installed=False, message=str(error))
                )
            else:
                results.append(
                    DownloadResult(
                        model,
                        installed=True,
                        message="Verified weights and dependencies",
                    )
                )
    return results
