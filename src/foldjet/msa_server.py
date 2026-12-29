"""MSAs from the ColabFold MMseqs2 server (``foldjet fold ... --msa-server``).

Opt-in: the protein sequences of the input are sent to the server
(https://api.colabfold.com unless ``runtime.msa_server`` names another
instance, e.g. a local ColabFold MSA server). Each distinct protein sequence
gets an unpaired MSA (UniRef30 + the environmental databases); a complex with
two or more distinct protein sequences also gets paired rows, row-aligned across
the chains, as AlphaFold 3's ``pairedMsa``. Chains that already carry an MSA
are left alone. The A3M files are kept under ``<out>/msa/`` and reused when the
same sequence is folded into the same output directory again.

The server is a shared academic service: please cite ColabFold (Mirdita et al.,
Nature Methods 2022) and MMseqs2 when you publish results that use it, and
run your own server for large batches. A search that is not finished after 600 s
(``runtime.msa_timeout``) or an HTTP 429 / RATELIMIT answer stops with a message; there
are no automatic retries.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foldjet.errors import FoldJetError, InputError

if TYPE_CHECKING:
    from collections.abc import Callable

DEFAULT_SERVER = "https://api.colabfold.com"
USER_AGENT = "foldjet"
POLL_SECONDS = 5
TIMEOUT_SECONDS = 600
LOG_SECONDS = 15
RATE_LIMITED = 429
_FIRST_ID = 101  # the server's query numbering


class MSAServerError(FoldJetError, RuntimeError):
    """The MSA server is unreachable, rate-limiting, failing or too slow."""


def server() -> str:
    """Return the MMseqs2 server URL (config ``runtime.msa_server`` overrides it)."""
    from foldjet.config import get_config  # noqa: PLC0415

    return (get_config().runtime.msa_server or DEFAULT_SERVER).rstrip("/")


def _request(url: str, data: dict[str, str] | None = None) -> bytes:
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    request = urllib.request.Request(  # noqa: S310 - https URL of the MSA server
        url, data=body, headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code == RATE_LIMITED:
            raise MSAServerError(_rate_limited(f"HTTP {RATE_LIMITED}")) from error
        message = f"MSA server {server()} answered HTTP {error.code}: {error.reason}"
        raise MSAServerError(message) from error
    except (urllib.error.URLError, TimeoutError) as error:
        message = f"MSA server {server()} unreachable: {error}"
        raise MSAServerError(message) from error


def _rate_limited(what: str) -> str:
    return (
        f"MSA server {server()} is rate-limiting this client ({what}). FoldJet does "
        "not retry automatically: wait a few minutes and run again, run your own "
        "server (`runtime.msa_server`), or give an a3m with `>A|protein|file.a3m`"
    )


def _submit(sequences: list[str], endpoint: str, mode: str) -> str:
    query = "".join(f">{_FIRST_ID + i}\n{s}\n" for i, s in enumerate(sequences))
    reply = json.loads(_request(f"{server()}/{endpoint}", {"q": query, "mode": mode}))
    status = reply.get("status")
    if status == "RATELIMIT":
        raise MSAServerError(_rate_limited("status RATELIMIT"))
    if status in {"ERROR", "MAINTENANCE", "UNKNOWN"} or "id" not in reply:
        message = (
            f"MSA server refused the request (status {status}); try again later or "
            "run your own server (`runtime.msa_server`)"
        )
        raise MSAServerError(message)
    return reply["id"]


def timeout_seconds() -> float:
    """Longest wait for one MSA search (config ``runtime.msa_timeout``, default 600 s)."""
    from foldjet.config import get_config  # noqa: PLC0415

    configured = get_config().runtime.msa_timeout
    return TIMEOUT_SECONDS if configured is None else float(configured)


def _wait(ticket: str, log: Callable[[str], object]) -> None:
    start = time.monotonic()
    last, last_log = None, start
    limit = timeout_seconds()
    while True:
        status = json.loads(_request(f"{server()}/ticket/{ticket}")).get("status")
        elapsed = time.monotonic() - start
        if status == "COMPLETE":
            log(f"MSA search complete ({elapsed:.0f} s)")
            return
        if status == "RATELIMIT":
            raise MSAServerError(_rate_limited("status RATELIMIT"))
        if status not in {"PENDING", "RUNNING"}:
            message = f"MSA search failed on the server (status {status})"
            raise MSAServerError(message)
        if elapsed > limit:
            message = (
                f"MSA search did not finish within {limit:.0f} s (server {server()}, "
                "busy or slow). Try again later, raise `runtime.msa_timeout`, or give "
                "an a3m with `>A|protein|file.a3m`"
            )
            raise MSAServerError(message)
        if status != last or time.monotonic() - last_log >= LOG_SECONDS:
            log(f"MSA search {status.lower()}... ({elapsed:.0f} s elapsed)")
            last, last_log = status, time.monotonic()
        time.sleep(POLL_SECONDS)


def _blocks(archive: bytes, names: tuple[str, ...]) -> dict[int, str]:
    """Per query id, the concatenated A3M text of the named result files."""
    found: dict[int, list[str]] = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for name in names:
            try:
                member = tar.extractfile(name)
            except KeyError:
                continue
            if member is None:
                continue
            current, new_block = None, True
            for raw in member.read().decode().splitlines(keepends=True):
                line = raw.replace("\x00", "")
                if line != raw:
                    new_block = True
                if not line:
                    continue
                if line.startswith(">") and new_block:
                    current, new_block = int(line[1:].split()[0]), False
                    found.setdefault(current, [])
                if current is not None:
                    found[current].append(line)
    return {k: "".join(v) for k, v in found.items()}


def search(
    sequences: list[str], *, paired: bool, log: Callable[[str], object] = print
) -> tuple[list[str], list[str] | None]:
    """Unpaired A3M per sequence, and paired A3M per sequence when ``paired``."""
    log(f"Searching MSAs for {len(sequences)} sequence(s) on {server()}")
    ticket = _submit(sequences, "ticket/msa", "env")
    _wait(ticket, log)
    blocks = _blocks(
        _request(f"{server()}/result/download/{ticket}"),
        ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"),
    )
    unpaired = [blocks.get(_FIRST_ID + i, "") for i in range(len(sequences))]
    if not paired:
        return unpaired, None
    ticket = _submit(sequences, "ticket/pair", "paircomplete")
    _wait(ticket, log)
    blocks = _blocks(_request(f"{server()}/result/download/{ticket}"), ("pair.a3m",))
    return unpaired, [blocks.get(_FIRST_ID + i, "") for i in range(len(sequences))]


#: `fold`, `fold-batch` and `add_msas` refuse a YAML spec in the same words
NO_MSA_SERVER_FOR_YAML = (
    "--msa-server works with FASTA / AF3 JSON inputs, not YAML specs (a YAML input "
    "names its MSA files itself)"
)


def _payload(inputs: Any) -> dict[str, Any]:
    if isinstance(inputs, dict):
        return deepcopy(inputs)
    if isinstance(inputs, Path) and inputs.suffix.lower() == ".json":
        data = json.loads(inputs.read_text())
        # MSA / template paths in the JSON stay relative to its own directory
        for chain in data.get("sequences", []):
            body = next(iter(chain.values())) if isinstance(chain, dict) else {}
            for key in ("unpairedMsaPath", "pairedMsaPath"):
                if isinstance(body, dict) and body.get(key):
                    body[key] = str((inputs.parent / body[key]).resolve())
        return data
    raise InputError(NO_MSA_SERVER_FOR_YAML)


def _key(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()[:16]


def add_msas(
    inputs: Any, *, cache: Path, log: Callable[[str], object] = print
) -> dict[str, Any]:
    """Fill ``unpairedMsa`` / ``pairedMsa`` of protein chains that have none."""
    data = _payload(inputs)
    proteins = [
        c["protein"]
        for c in data.get("sequences", [])
        if isinstance(c, dict) and isinstance(c.get("protein"), dict)
    ]
    missing = [
        p for p in proteins if not p.get("unpairedMsa") and not p.get("unpairedMsaPath")
    ]
    if not missing:
        return data
    distinct = list(dict.fromkeys(p["sequence"] for p in proteins))
    paired = len(distinct) > 1
    files = {s: cache / f"{_key(s)}.a3m" for s in distinct}
    pair_files = {s: cache / f"{_key(s)}.paired.a3m" for s in distinct}
    if all(f.is_file() for f in files.values()) and (
        not paired or all(f.is_file() for f in pair_files.values())
    ):
        log(f"Reusing MSAs in {cache}")
    else:
        unpaired, pairs = search(distinct, paired=paired, log=log)
        cache.mkdir(parents=True, exist_ok=True)
        for sequence, text in zip(distinct, unpaired, strict=True):
            files[sequence].write_text(text)
        for sequence, text in zip(distinct, pairs or [], strict=False):
            pair_files[sequence].write_text(text)
    for protein in missing:
        sequence = protein["sequence"]
        protein["unpairedMsa"] = files[sequence].read_text()
        protein["pairedMsa"] = (
            pair_files[sequence].read_text() if paired else protein.get("pairedMsa", "")
        )
    return data
