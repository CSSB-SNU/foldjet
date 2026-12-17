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
                "converter": "boltz2",
                "checkpoint": "raw.pt",
                "files": [artifact("raw.pt", raw, url="https://example.test/raw.pt")],
                "aux": ["tower"],
                "extras": [artifact("adapter.npz", sidecar)],
            },
            "af3": {
                "manual": {
                    "page": "https://example.test/af3-page",
                    "download": None,
                    "terms": "Request authorized weights",
                },
                "converter": None,
                "checkpoint": ".",
                "files": [artifact("af3.official", b"official af3")],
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
    assert results[0].manual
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
    assert "foldjet weights register af3" in result.output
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
    assert sum(not item.get("manual") for item in data["models"].values()) == 8
    assert sorted(weights.manual_models()) == [
        "af3",
        "mol1",
        "opendde",
        "openfold3",
        "openfold3-preview2",
        "protenix2",
    ]
    assert len({weights.model_pin(name).path for name in data["models"]}) == 14
    for item in [
        *(f for m in data["models"].values() for f in m["files"]),
        *(f for group in data["aux"].values() for f in group),
    ]:
        assert len(item["sha256"]) == 64
        assert item["size"] > 0
        assert item.get("url", "https://").startswith("https://")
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
def test_a_ready_release_is_verified_and_registered_without_conversion(
    tmp_path, tiny_catalog, monkeypatch, corrupt
):
    data, pins, blob, *_ = tiny_catalog
    data["models"]["af3"].update(
        converter=None,
        format="converted",
        checkpoint="af3.bin.zst",
        files=[artifact("af3.bin.zst", blob)],
    )
    source = tmp_path / "upstream"
    source.write_bytes(b"corrupt" if corrupt else blob)
    monkeypatch.setattr(
        weights,
        "_convert",
        lambda *_: pytest.fail("converted an already-ready release"),
    )
    target = tmp_path / "installed"
    if corrupt:
        with pytest.raises(CheckpointMismatchError):
            weights.register_weights("af3", source, root=target)
        assert not (target / "af3/af3.miniworld.pt").exists()
    else:
        weights.register_weights("af3", source, root=target)
        assert (target / "af3/af3.miniworld.pt").read_bytes() == b"native:" + blob
        assert not (target / pins["af3"].path).exists()
    assert source.exists()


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


# --- weights the user registers, weights FoldJet hosts -------------------------------


@pytest.fixture
def official(tmp_path, tiny_catalog, monkeypatch):
    """The manual model's official file, in the user's own directory."""
    content = b"official release of af3"
    data = tiny_catalog[0]
    data["models"]["af3"]["files"] = [artifact("official.pt", content)]
    data["models"]["af3"]["checkpoint"] = "official.pt"
    path = tmp_path / "Downloads" / "whatever-name.pt"
    path.parent.mkdir()
    path.write_bytes(content)

    def convert(model, source, output) -> None:
        assert source.name == "official.pt"  # converters see the official name
        (output / weights.NATIVE_FILES[model]).write_bytes(
            b"native:" + source.read_bytes()
        )

    monkeypatch.setattr(weights, "_convert", convert)
    monkeypatch.setattr(
        weights, "_fetch", lambda *_: pytest.fail("registering used the network")
    )
    return path, content


def test_register_converts_the_official_file_and_keeps_it(tmp_path, official):
    path, content = official
    root = tmp_path / "root"
    native = weights.register_weights("af3", path, root=root)
    assert native == root / "af3/af3.miniworld.pt"
    assert native.read_bytes() == b"native:" + content
    assert path.read_bytes() == content
    assert path.stat().st_nlink == 1
    assert not files_with(root, content)
    weights.clean_weights(["af3"], root=root)
    assert path.read_bytes() == content
    # again: nothing to do
    stamp = native.stat().st_mtime_ns
    assert weights.register_weights("af3", path, root=root) == native
    assert native.stat().st_mtime_ns == stamp


def test_register_accepts_the_locked_blob(
    tmp_path, official, tiny_catalog, monkeypatch
):
    assert official
    _, pins, blob, *_ = tiny_catalog
    monkeypatch.setattr(weights, "accepted_pins", lambda _name: (pins["af3"],))
    path = tmp_path / "mine.bin.zst"
    path.write_bytes(blob)
    native = weights.register_weights("af3", path, root=tmp_path / "root")
    assert native.read_bytes() == b"native:" + blob
    assert path.read_bytes() == blob


def test_register_refuses_another_file(tmp_path, official):
    path, _ = official
    path.write_bytes(b"some other release")
    root = tmp_path / "root"
    with pytest.raises(CheckpointMismatchError, match="is not the af3 release"):
        weights.register_weights("af3", path, root=root)
    assert path.read_bytes() == b"some other release"
    assert not (root / "af3/af3.miniworld.pt").exists()


def test_a_failed_registration_installs_nothing(tmp_path, official, monkeypatch):
    path, content = official

    def fail(*_: Any) -> None:
        message = "converter broke"
        raise RuntimeError(message)

    monkeypatch.setattr(weights, "_convert", fail)
    root = tmp_path / "root"
    with pytest.raises(RuntimeError, match="converter broke"):
        weights.register_weights("af3", path, root=root)
    assert path.read_bytes() == content
    assert not (root / "af3/af3.miniworld.pt").exists()
    assert not (root / ".weights/register/af3").exists()


def test_cli_register(tmp_path, official):
    path, content = official
    runner = CliRunner()
    root = tmp_path / "root"
    how = runner.invoke(app, ["weights", "register", "af3"])
    assert how.exit_code == 0, how.output
    assert "https://example.test/af3-page" in how.output
    assert "foldjet weights register af3" in how.output
    automatic = runner.invoke(app, ["weights", "register", "boltz2", str(path)])
    assert automatic.exit_code == 2
    assert "needs no registration" in automatic.output
    missing = runner.invoke(
        app, ["weights", "register", "af3", str(tmp_path / "nope"), "--root", str(root)]
    )
    assert missing.exit_code == 1
    done = runner.invoke(
        app, ["weights", "register", "af3", str(path), "--root", str(root)]
    )
    assert done.exit_code == 0, done.output
    assert "OK af3" in done.output
    assert (root / "af3/af3.miniworld.pt").read_bytes() == b"native:" + content


def test_manual_model_is_never_downloaded(tmp_path, tiny_catalog, monkeypatch):
    tiny_catalog[0]["models"]["af3"]["files"][0]["url"] = "https://example.test/af3"
    monkeypatch.setattr(
        weights, "_fetch", lambda *_: pytest.fail("downloaded a manual model")
    )
    (result,) = weights.download_weights(["af3"], root=tmp_path)
    assert not result.installed
    assert result.manual
    assert "Terms: Request authorized weights" in result.message
    assert "foldjet weights register af3 /path/to/af3.official" in result.message


def test_fold_without_registered_weights_says_how(tmp_path, tiny_catalog, monkeypatch):
    from foldjet import paths as fj_paths
    from foldjet.errors import WeightsNotFoundError
    from foldjet.models import checkpoints, inference

    assert tiny_catalog
    monkeypatch.setattr(fj_paths, "checkpoints", lambda: tmp_path)
    monkeypatch.setattr(checkpoints, "DEFAULT_DIR", tmp_path)
    monkeypatch.setattr(checkpoints, "REGISTRY", tmp_path / "registry.yaml")
    with pytest.raises(WeightsNotFoundError) as error:
        inference.provision("af3", weights=True, ccd=True)
    assert isinstance(error.value, FileNotFoundError)
    assert str(error.value) == weights.manual_instructions("af3")


def test_download_all_lists_the_models_to_register(tmp_path, tiny_catalog, monkeypatch):
    def install(model, *_: Any) -> None:
        if model == "af3":
            raise weights.ManualWeightsError(weights.manual_instructions(model))

    assert tiny_catalog
    monkeypatch.setattr(weights, "_install", install)
    monkeypatch.setattr(weights, "_to_download", lambda *_: [])
    monkeypatch.setattr(weights, "originals", lambda *_: [])
    runner = CliRunner()
    everything = runner.invoke(
        app, ["weights", "download", "--all", "--root", str(tmp_path)]
    )
    assert everything.exit_code == 0, everything.output
    assert "OK boltz2" in everything.output
    assert "you download and register these yourself" in everything.output
    named = runner.invoke(app, ["weights", "download", "af3", "--root", str(tmp_path)])
    assert named.exit_code == 1
    assert "FAILED af3" in named.output


def test_verify_does_not_fail_on_an_unregistered_model(tmp_path, monkeypatch, capsys):
    from foldjet.models.checkpoints import lock

    monkeypatch.setattr(
        lock,
        "pins",
        lambda: {"af3.bin.zst": Pin("0" * 64, 5, "af3/af3.bin.zst")},
    )
    monkeypatch.setattr(
        lock,
        "accepted_pins",
        lambda _name: (Pin("0" * 64, 5, "af3/af3.bin.zst"),),
    )
    monkeypatch.setattr(
        weights, "model_pin", lambda _name: Pin("0" * 64, 5, "af3/af3.bin.zst")
    )
    monkeypatch.setattr(weights, "manual_models", lambda: ["af3"])
    assert lock.main(["verify", "--root", str(tmp_path)]) == 0
    assert "not registered  af3" in capsys.readouterr().out


@pytest.fixture
def stand_in_hub(tmp_path, tiny_catalog, monkeypatch):
    """A published hosted revision, served from a local directory."""
    import types

    data, _, _, lm, sidecar, _ = tiny_catalog
    native = b"hosted miniworld file"
    revision = "b" * 40
    data["hosted_weights"] = {"repo": "owner/hosted", "revision": revision}
    data["models"]["boltz2"]["hosted"] = [
        artifact("boltz2/boltz2.miniworld.pt", native),
        artifact("boltz2/adapter.npz", sidecar),
    ]
    remote = tmp_path / "remote" / "boltz2"
    remote.mkdir(parents=True)
    (remote / "boltz2.miniworld.pt").write_bytes(native)
    (remote / "adapter.npz").write_bytes(sidecar)
    calls: list[tuple[str, str, str]] = []

    def hub(repo, name, *, revision, cache_dir) -> str:
        calls.append((repo, name, revision))
        folder = Path(cache_dir) / "models--owner--hosted"
        stored = folder / "blobs" / name.replace("/", "-")
        link = folder / "snapshots" / revision / name
        stored.parent.mkdir(parents=True, exist_ok=True)
        link.parent.mkdir(parents=True, exist_ok=True)
        stored.write_bytes((tmp_path / "remote" / name).read_bytes())
        if not link.exists():
            link.symlink_to(Path("../../../blobs") / stored.name)
        return str(link)

    def tower(item, partial) -> None:
        assert Path(item.name).name == "model.bin", "fetched a release file"
        partial.write_bytes(lm)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hub)
    )
    monkeypatch.setattr(weights, "_download", tower)
    monkeypatch.setattr(
        weights, "_convert", lambda *_: pytest.fail("converted a hosted model")
    )
    monkeypatch.delenv("FOLDJET_KEEP_ORIGINALS", raising=False)
    return data, native, calls


def test_hosted_weights_install_without_conversion(tmp_path, stand_in_hub):
    from foldjet.models.checkpoints import lock

    _, native, calls = stand_in_hub
    root = tmp_path / "root"
    (result,) = weights.download_weights(["boltz2"], root=root)
    assert result.installed, result.message
    target = root / "boltz2/boltz2.miniworld.pt"
    assert target.read_bytes() == native
    assert target.stat().st_nlink == 1  # no second name left in the cache
    assert (root / "boltz2/adapter.npz").exists()
    assert (root / "tower/model.bin").exists()
    assert lock._native_problem(target, quick=False) == ""
    assert calls == [
        ("owner/hosted", "boltz2/boltz2.miniworld.pt", "b" * 40),
        ("owner/hosted", "boltz2/adapter.npz", "b" * 40),
    ]
    # installed: nothing is fetched again
    assert weights.download_weights(["boltz2"], root=root)[0].installed
    assert len(calls) == 2


def test_hosted_file_with_the_wrong_hash_is_not_installed(tmp_path, stand_in_hub):
    (tmp_path / "remote/boltz2/boltz2.miniworld.pt").write_bytes(b"tampered")
    root = tmp_path / "root"
    (result,) = weights.download_weights(["boltz2"], root=root)
    assert not result.installed
    assert "Checksum mismatch" in result.message
    assert not (root / "boltz2/boltz2.miniworld.pt").exists()


def test_without_a_pinned_revision_the_release_is_converted(stand_in_hub):
    data = stand_in_hub[0]
    data["hosted_weights"]["revision"] = None
    assert weights.hosted_files("boltz2") == []
    files = weights._to_download("boltz2", Path("/nonexistent"), Path("/nonexistent"))
    assert "raw.pt" in {item.name for item in files}


# Automatic but not hosted: downloaded from the publisher, converted locally.
PUBLISHER_DOWNLOADS = {"opendde-v2"}


def test_real_catalog_hosts_exactly_the_automatic_models():
    data = weights.catalog()
    assert data["hosted_weights"]["repo"] == "PSK1123/foldjet-weights"
    for model, spec in data["models"].items():
        hosted = spec.get("hosted", [])
        if model in PUBLISHER_DOWNLOADS:  # converted on the user's machine
            assert not hosted
            assert not spec.get("manual")
            continue
        assert bool(hosted) is not bool(spec.get("manual")), model
        if hosted:
            expected = {f"{model}/{weights.NATIVE_FILES[model]}"} | {
                f"{model}/{item['name']}"
                for item in spec.get("extras", [])
                if not item.get("url") and not item.get("repo")
            }
            assert {item["name"] for item in hosted} == expected
            assert hosted[0]["name"].endswith(".miniworld.pt")
            assert all(len(i["sha256"]) == 64 and i["size"] > 0 for i in hosted)
