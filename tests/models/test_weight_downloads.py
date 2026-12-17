"""Weight provisioning exercises real files and HTTP without multi-GB fixtures."""

from __future__ import annotations

import hashlib
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from http.client import HTTPResponse

import pytest
from click.testing import CliRunner

from foldjet.cli import app
from foldjet.models.checkpoints import download as weights
from foldjet.models.checkpoints.lock import CheckpointMismatchError, Pin


def artifact(name, content, **kwargs: Any):
    return {
        "name": name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
        **kwargs,
    }


@pytest.fixture
def tiny_catalog(monkeypatch):
    blob = b"validated converted weights"
    lm = b"language model"
    sidecar = b"model-specific adapter"
    raw = b"published checkpoint"
    data = {
        "models": {
            "boltz2": {
                "reason": None,
                "converter": "boltz2",
                "checkpoint": "raw.pt",
                "files": [artifact("raw.pt", raw, url="https://example.test/raw.pt")],
                "aux": ["tower"],
                "extras": [artifact("adapter.npz", sidecar)],
            },
            "af3": {
                "reason": "Request authorized weights",
                "converter": None,
                "checkpoint": ".",
                "files": [],
                "aux": [],
            },
        },
        "aux": {"tower": [artifact("model.bin", lm, url="https://example.test/tower")]},
    }
    pins = {
        name: Pin(hashlib.sha256(blob).hexdigest(), len(blob), f"{name}/{name}.bin.zst")
        for name in data["models"]
    }
    monkeypatch.setattr(weights, "catalog", lambda: data)
    monkeypatch.setattr(weights, "model_pin", pins.__getitem__)

    def from_blob(model, path, output) -> None:
        native = output / weights.NATIVE_FILES[model]
        native.write_bytes(b"native:" + path.read_bytes())

    monkeypatch.setattr(weights, "_convert_blob", from_blob)
    return data, pins, blob, lm, sidecar, raw


def populate_source(root, fixture):
    _, pins, blob, lm, sidecar, _ = fixture
    for pin in pins.values():
        path = root / pin.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    (root / "tower").mkdir()
    (root / "tower/model.bin").write_bytes(lm)
    (root / "boltz2/adapter.npz").write_bytes(sidecar)


def test_offline_import_verifies_every_dependency_and_is_repeatable(
    tmp_path, tiny_catalog, monkeypatch
):
    source, target = tmp_path / "source", tmp_path / "installed"
    populate_source(source, tiny_catalog)
    monkeypatch.setattr(
        weights, "_fetch", lambda *_: pytest.fail("offline import used network")
    )
    results = weights.download_weights(
        ["boltz2", "af3", "boltz2"], root=target, source_dir=source
    )
    assert [r.model for r in results] == ["boltz2", "af3"]
    assert all(r.installed for r in results)
    native = target / "boltz2/boltz2.miniworld.pt"
    assert native.read_bytes() == b"native:" + tiny_catalog[2]
    assert not (target / "boltz2/boltz2.bin.zst").exists()  # no second copy
    assert (source / "boltz2/boltz2.bin.zst").exists()  # the source is not ours
    stamp = native.stat().st_mtime_ns
    assert weights.download_weights(["boltz2"], root=target, source_dir=source)[
        0
    ].installed
    assert native.stat().st_mtime_ns == stamp
    assert (target / "boltz2/adapter.npz").read_bytes() == tiny_catalog[4]
    assert (target / "tower/model.bin").read_bytes() == tiny_catalog[3]


@pytest.mark.parametrize(
    "damaged", ["boltz2/boltz2.bin.zst", "boltz2/adapter.npz", "tower/model.bin"]
)
def test_corrupted_import_is_never_success(tmp_path, tiny_catalog, damaged):
    source, target = tmp_path / "source", tmp_path / "installed"
    populate_source(source, tiny_catalog)
    (source / damaged).write_bytes(b"corrupted")
    result = weights.download_weights(["boltz2"], root=target, source_dir=source)[0]
    assert not result.installed
    assert "Checksum mismatch" in result.message
    assert not list(target.rglob(".weights-*"))


def test_existing_unknown_blob_is_not_replaced(tmp_path, tiny_catalog):
    source, target = tmp_path / "source", tmp_path / "installed"
    populate_source(source, tiny_catalog)
    target_file = target / "boltz2/boltz2.bin.zst"
    target_file.parent.mkdir(parents=True)
    target_file.write_bytes(b"someone else's weights")
    assert not weights.download_weights(["boltz2"], root=target, source_dir=source)[
        0
    ].installed
    assert target_file.read_bytes() == b"someone else's weights"


def test_manual_failure_does_not_stop_other_models(tmp_path, tiny_catalog, monkeypatch):
    _, _, blob, lm, sidecar, raw = tiny_catalog

    def fetch(item, cache, _report) -> Path:
        cache.mkdir(parents=True, exist_ok=True)
        result = cache / Path(item.name).name
        result.write_bytes(raw if item.name == "raw.pt" else lm)
        return result

    def convert(_model, source, output) -> None:
        assert (source).read_bytes() == raw
        (output / "boltz2.miniworld.pt").write_bytes(blob)
        (output / "adapter.npz").write_bytes(sidecar)

    monkeypatch.setattr(weights, "_fetch", fetch)
    monkeypatch.setattr(weights, "_convert", convert)
    results = weights.download_weights(["af3", "boltz2"], root=tmp_path)
    assert not results[0].installed
    assert "Request authorized" in results[0].message
    assert results[1].installed


def test_invalid_conversion_stays_out_of_inference_tree(
    tmp_path, tiny_catalog, monkeypatch
):
    source = tmp_path / "download"
    source.write_bytes(tiny_catalog[-1])
    monkeypatch.setattr(weights, "_fetch", lambda *_: source)

    def convert(_model, _source, output) -> None:
        message = "wrong converter output"
        raise RuntimeError(message)

    monkeypatch.setattr(weights, "_convert", convert)
    result = weights.download_weights(["boltz2"], root=tmp_path / "root")[0]
    assert not result.installed
    assert not (tmp_path / "root/boltz2/boltz2.bin.zst").exists()
    assert (tmp_path / "root/.weights/releases/boltz2/raw.pt").exists()


def test_unknown_model_has_no_filesystem_side_effect(tmp_path, tiny_catalog):
    assert tiny_catalog
    target = tmp_path / "unused"
    with pytest.raises(ValueError, match="Unknown"):
        weights.download_weights(["typo"], root=target)
    assert not target.exists()


def test_http_transfer_checks_hash_retries_and_reuses_cache(tmp_path, monkeypatch):
    content = b"raw HTTP fixture"
    state = {"content": b"truncated", "requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state["requests"] += 1
            self.send_response(200)
            self.end_headers()
            self.wfile.write(state["content"])

        def log_message(self, *_args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    original = urllib.request.urlopen

    def routed(request, **kwargs: Any) -> HTTPResponse:
        assert request.full_url == "https://example.test/weights.pt"
        assert not request.has_header("Authorization")
        assert request.get_header("User-agent") == "foldjet/0.2.1"
        return original(f"http://127.0.0.1:{server.server_port}/weights.pt", **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", routed)
    item = weights.Artifact(
        **artifact("weights.pt", content, url="https://example.test/weights.pt")
    )
    try:
        with pytest.raises(CheckpointMismatchError):
            weights._fetch(item, tmp_path, lambda _: None)
        assert not (tmp_path / "downloads" / item.sha256 / item.name).exists()
        state["content"] = content
        result = weights._fetch(item, tmp_path, lambda _: None)
        assert result.read_bytes() == content
        assert weights._fetch(item, tmp_path, lambda _: None) == result
        assert state["requests"] == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_huggingface_download_passes_immutable_revision(tmp_path, monkeypatch):
    import types

    content = b"HF source fixture"
    source = tmp_path / "hub-file"
    source.write_bytes(content)
    calls = []

    def download(repo, name, **kwargs: Any) -> str:
        calls.append((repo, name, kwargs))
        return str(source)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=download)
    )
    item = weights.Artifact(
        **artifact("weights.pt", content, repo="owner/repo", revision="a" * 40)
    )
    result = weights._fetch(item, tmp_path / "cache", lambda _: None)
    assert result.read_bytes() == content
    assert calls[0][2]["revision"] == "a" * 40


@pytest.mark.parametrize("args", [["--all", "boltz2"], [], ["typo"]])
def test_cli_rejects_ambiguous_or_unknown_models(args, tmp_path, tiny_catalog):
    assert tiny_catalog
    target = tmp_path / "unused"
    result = CliRunner().invoke(
        app, ["weights", "download", *args, "--root", str(target)]
    )
    assert result.exit_code == 2
    assert not target.exists()


def test_cli_dry_run_does_not_access_network_or_create_root(
    tmp_path, tiny_catalog, monkeypatch
):
    assert tiny_catalog
    monkeypatch.setattr(
        weights,
        "download_weights",
        lambda *_args, **_kwargs: pytest.fail("dry run executed"),
    )
    result = CliRunner().invoke(
        app,
        [
            "weights",
            "download",
            "--all",
            "--dry-run",
            "--root",
            str(tmp_path / "unused"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "BLOCKED" in result.output
    assert "tower" in result.output
    assert not (tmp_path / "unused").exists()


def test_cli_reports_partial_failure_and_nonzero_exit(tmp_path, tiny_catalog):
    source = tmp_path / "source"
    populate_source(source, tiny_catalog)
    (source / "af3/af3.bin.zst").unlink()
    result = CliRunner().invoke(
        app,
        [
            "weights",
            "download",
            "--all",
            "--from-dir",
            str(source),
            "--root",
            str(tmp_path / "target"),
        ],
    )
    assert result.exit_code == 1
    assert "OK boltz2" in result.output
    assert "FAILED af3" in result.output


def test_real_catalog_covers_lock_and_pins_all_remote_assets():
    data = weights.catalog()
    assert set(data["models"]) == weights.DEFAULT_FILES.keys()
    assert sum(not item["reason"] for item in data["models"].values()) == 13
    assert len({weights.model_pin(name).path for name in data["models"]}) == 14
    for item in [
        *(f for m in data["models"].values() for f in m["files"]),
        *(f for group in data["aux"].values() for f in group),
    ]:
        assert len(item["sha256"]) == 64
        assert item["size"] > 0
        assert item["url"].startswith("https://")
        if "repo" in item:
            assert len(item["revision"]) == 40
    for name in ("esmfold2", "esmfold2-fast", "chai1"):
        assert data["models"][name]["extras"]


def test_all_public_selects_only_automatic_releases(tmp_path, tiny_catalog):
    assert tiny_catalog
    result = CliRunner().invoke(
        app,
        [
            "weights",
            "download",
            "--all-public",
            "--dry-run",
            "--root",
            str(tmp_path / "unused"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "boltz2:" in result.output
    assert "af3:" not in result.output
    assert not (tmp_path / "unused").exists()


def test_fresh_offline_import_accepts_an_original_qualified_release(
    tmp_path, tiny_catalog, monkeypatch
):
    source, target = tmp_path / "source", tmp_path / "target"
    populate_source(source, tiny_catalog)
    original = tiny_catalog[1]["boltz2"]
    newer = weights.Pin(
        hashlib.sha256(b"new release").hexdigest(), len(b"new release"), original.path
    )
    monkeypatch.setattr(
        weights,
        "model_pin",
        lambda name: newer if name == "boltz2" else tiny_catalog[1][name],
    )
    monkeypatch.setattr(
        weights,
        "accepted_pins",
        lambda filename: (
            (original, newer) if filename == Path(original.path).name else ()
        ),
    )
    result = weights.download_weights(["boltz2"], root=target, source_dir=source)[0]
    assert result.installed, result.message
    assert (target / "boltz2/boltz2.miniworld.pt").exists()


@pytest.mark.parametrize("corrupt", [False, True])
def test_ready_release_is_verified_and_installed_without_conversion(
    tmp_path, tiny_catalog, monkeypatch, corrupt
):
    data, pins, blob, *_ = tiny_catalog
    spec = data["models"]["af3"]
    spec.update(
        reason=None,
        converter=None,
        format="converted",
        checkpoint="af3.bin.zst",
        files=[artifact("af3.bin.zst", blob, url="https://example.test/af3.bin.zst")],
    )
    source = tmp_path / "upstream"
    source.write_bytes(b"corrupt" if corrupt else blob)
    monkeypatch.setattr(weights, "_fetch", lambda *_: source)
    monkeypatch.setattr(
        weights,
        "_convert",
        lambda *_: pytest.fail("converted an already-ready release"),
    )
    target = tmp_path / "installed"
    result = weights.download_weights(["af3"], root=target)[0]
    assert result.installed is not corrupt
    if corrupt:
        assert not (target / "af3/af3.miniworld.pt").exists()
    else:
        assert (target / "af3/af3.miniworld.pt").read_bytes() == b"native:" + blob
        assert not (target / pins["af3"].path).exists()


def test_missing_external_language_model_is_repaired_without_reconversion(
    tmp_path, tiny_catalog, monkeypatch
):
    data, _, blob, lm, adapter, _ = tiny_catalog
    data["models"]["boltz2"]["extras"][0]["url"] = "https://example.test/adapter.npz"
    target = tmp_path / "installed"
    weight = target / "boltz2/boltz2.miniworld.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(blob)

    def fetch(item, cache, _report) -> Path:
        path = cache / Path(item.name).name
        path.write_bytes(adapter if item.name == "adapter.npz" else lm)
        return path

    monkeypatch.setattr(weights, "_fetch", fetch)
    monkeypatch.setattr(
        weights, "_convert", lambda *_: pytest.fail("reconverted a verified checkpoint")
    )
    result = weights.download_weights(["boltz2"], root=target)[0]
    assert result.installed, result.message
    assert (weight.parent / "adapter.npz").read_bytes() == adapter
    assert (target / "tower/model.bin").read_bytes() == lm


# --- what stays on disk -------------------------------------------------------------


@pytest.fixture
def hub_release(tmp_path, tiny_catalog, monkeypatch):
    """A model whose release comes through a hub cache: blobs/ + snapshot symlink."""
    data, _, _, lm, _, raw = tiny_catalog
    data["models"]["boltz2"]["files"][0].update(repo="owner/repo", revision="a" * 40)
    data["models"]["boltz2"]["extras"] = []
    del data["models"]["af3"]
    contents = {"raw.pt": raw, "model.bin": lm}

    def urlopen_free_download(item, partial) -> None:
        partial.write_bytes(contents[Path(item.name).name])

    def hub(_repo, name, *, revision, cache_dir) -> str:
        repo = Path(cache_dir) / "models--owner--repo"
        stored = repo / "blobs" / "etag"
        link = repo / "snapshots" / revision / name
        stored.parent.mkdir(parents=True, exist_ok=True)
        link.parent.mkdir(parents=True, exist_ok=True)
        stored.write_bytes(raw)
        if not link.exists():
            link.symlink_to(Path("../../blobs/etag"))
        return str(link)

    def convert(model, source, output) -> None:
        assert source.read_bytes() == raw
        (output / weights.NATIVE_FILES[model]).write_bytes(b"native")

    import types

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hub)
    )
    monkeypatch.setattr(weights, "_download", urlopen_free_download)
    monkeypatch.setattr(weights, "_convert", convert)
    monkeypatch.delenv("FOLDJET_KEEP_ORIGINALS", raising=False)
    return tmp_path / "root"


def files_with(root: Path, content: bytes) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and p.read_bytes() == content]


def test_every_name_of_the_release_is_gone_after_conversion(hub_release, tiny_catalog):
    root = hub_release
    result = weights.download_weights(["boltz2"], root=root)[0]
    assert result.installed, result.message
    assert (root / "boltz2/boltz2.miniworld.pt").read_bytes() == b"native"
    assert not files_with(root, tiny_catalog[-1])
    assert not list(root.rglob("*.bin.zst"))
    # a file loaded as downloaded is kept, under one name
    kept = files_with(root, tiny_catalog[3])
    assert kept == [root / "tower/model.bin"]
    assert kept[0].stat().st_nlink == 1


@pytest.mark.parametrize("how", ["argument", "environment"])
def test_originals_can_be_kept(hub_release, tiny_catalog, monkeypatch, how):
    root = hub_release
    if how == "environment":
        monkeypatch.setenv("FOLDJET_KEEP_ORIGINALS", "1")
    result = weights.download_weights(
        ["boltz2"], root=root, keep_originals=how == "argument"
    )[0]
    assert result.installed, result.message
    assert files_with(root, tiny_catalog[-1])
    freed = weights.clean_weights(["boltz2"], root=root, dry_run=True)
    assert freed["boltz2"] >= len(tiny_catalog[-1])
    assert files_with(root, tiny_catalog[-1])
    assert weights.clean_weights(["boltz2"], root=root) == freed
    assert not files_with(root, tiny_catalog[-1])
    assert (root / "tower/model.bin").read_bytes() == tiny_catalog[3]


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_failed_or_interrupted_conversion_deletes_nothing(
    hub_release, tiny_catalog, monkeypatch, error
):
    root = hub_release
    finished = weights._convert

    def stopped(model, _source, output) -> None:
        (output / (weights.NATIVE_FILES[model] + ".part")).write_bytes(b"half")
        raise error

    monkeypatch.setattr(weights, "_convert", stopped)
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            weights.download_weights(["boltz2"], root=root)
    else:
        assert not weights.download_weights(["boltz2"], root=root)[0].installed
    assert not (root / "boltz2/boltz2.miniworld.pt").exists()
    assert files_with(root, tiny_catalog[-1])
    assert weights.clean_weights(["boltz2"], root=root) == {"boltz2": 0}
    assert files_with(root, tiny_catalog[-1])
    monkeypatch.setattr(weights, "_convert", finished)
    monkeypatch.setattr(
        sys.modules["huggingface_hub"],
        "hf_hub_download",
        lambda *_, **__: pytest.fail("downloaded the release again"),
    )
    assert weights.download_weights(["boltz2"], root=root)[0].installed


def test_clean_removes_an_older_installs_pinned_blob_only(tmp_path, tiny_catalog):
    blob = tiny_catalog[2]
    folder = tmp_path / "boltz2"
    folder.mkdir()
    (folder / "boltz2.bin.zst").write_bytes(blob)
    assert weights.clean_weights(["boltz2"], root=tmp_path) == {"boltz2": 0}
    assert (folder / "boltz2.bin.zst").exists()  # not converted yet
    (folder / "boltz2.miniworld.pt").write_bytes(b"native")
    (folder / "boltz2.bin.zst").write_bytes(b"not the pinned blob")
    assert weights.clean_weights(["boltz2"], root=tmp_path) == {"boltz2": 0}
    assert (folder / "boltz2.bin.zst").exists()  # someone else's file


def test_clean_removes_the_pinned_blob_of_a_converted_model(
    tmp_path, tiny_catalog, monkeypatch
):
    _, pins, blob, *_ = tiny_catalog
    monkeypatch.setattr(weights, "accepted_pins", lambda _name: (pins["boltz2"],))
    folder = tmp_path / "boltz2"
    folder.mkdir()
    (folder / "boltz2.bin.zst").write_bytes(blob)
    (folder / "boltz2.miniworld.pt").write_bytes(b"native")
    assert weights.clean_weights(["boltz2"], root=tmp_path) == {"boltz2": len(blob)}
    assert sorted(p.name for p in folder.iterdir()) == ["boltz2.miniworld.pt"]


def test_verify_checks_a_model_whose_blob_is_gone(tmp_path, monkeypatch):
    from foldjet.models.checkpoints import lock

    pin = Pin("0" * 64, 5, "boltz2/boltz2.bin.zst")
    monkeypatch.setattr(lock, "pins", lambda: {"boltz2.bin.zst": pin})
    assert lock.verify(tmp_path) == ["missing  boltz2/boltz2.bin.zst"]
    native = tmp_path / "boltz2" / "boltz2.miniworld.pt"
    native.parent.mkdir()
    native.write_bytes(b"native")
    record = native.with_name(native.name + ".sha256")
    record.write_text(f"{hashlib.sha256(b'native').hexdigest()} 6\n")
    assert lock.verify(tmp_path) == []
    native.write_bytes(b"nAtive")
    assert lock.verify(tmp_path, quick=True) == []
    assert lock.verify(tmp_path) == ["sha256   boltz2/boltz2.miniworld.pt"]


def test_saved_miniworld_file_is_read_back_and_recorded(tmp_path):
    import torch

    from foldjet.models.checkpoints import miniworld

    out = tmp_path / "x.miniworld.pt"
    state = {"a": torch.randn(3, 4), "b": torch.tensor([float("nan"), -0.0])}
    miniworld.save(
        {"format": "miniworld", "version": 1, "family": "t", "state_dict": state}, out
    )
    back = miniworld.read(out)["state_dict"]
    assert all(miniworld._same_bits(state[k], back[k]) for k in state)
    digest, size = miniworld.record_path(out).read_text().split()
    assert int(size) == out.stat().st_size
    assert digest == hashlib.sha256(out.read_bytes()).hexdigest()
    assert not list(tmp_path.glob("*.part"))


def test_dropped_http_connection_keeps_the_partial_file_and_resumes(
    tmp_path, monkeypatch
):
    content = bytes(range(256)) * 64
    cut = len(content) // 3
    ranges: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked = self.headers.get("Range")
            ranges.append(asked)
            start = int(asked[len("bytes=") : -1]) if asked else 0
            body = content[start:]
            self.send_response(206 if asked else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            # the first answer promises the whole file and closes after a third
            self.wfile.write(body if asked else body[:cut])

        def log_message(self, *_args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    original = urllib.request.urlopen

    def routed(request, **kwargs: Any) -> HTTPResponse:
        local = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/weights.pt",
            headers=dict(request.header_items()),
        )
        return original(local, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", routed)
    item = weights.Artifact(
        **artifact("weights.pt", content, url="https://example.test/weights.pt")
    )
    partial = tmp_path / "downloads" / item.sha256 / "weights.pt.partial"
    try:
        with pytest.raises(CheckpointMismatchError, match="Run the same command"):
            weights._fetch(item, tmp_path, lambda _: None)
        assert partial.read_bytes() == content[:cut]
        assert weights._fetch(item, tmp_path, lambda _: None).read_bytes() == content
        assert ranges == [None, f"bytes={cut}-"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
