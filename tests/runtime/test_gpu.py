"""GPU detection: the verdict and the advice, without needing a GPU."""

from __future__ import annotations

import json

import pytest
import torch

from foldjet import cli, gpu
from foldjet.gpu import Gpu, Report

H100 = Gpu(0, "NVIDIA H100 80GB HBM3", (9, 0), 85.0, 80.0)
A5000 = Gpu(1, "NVIDIA RTX A5000", (8, 6), 25.0, 24.0)
A6000 = Gpu(2, "NVIDIA RTX A6000", (8, 6), 51.0, 48.0)
L40S = Gpu(3, "NVIDIA L40S", (8, 9), 48.0, 46.0)


def test_older_compares_cuda_versions() -> None:
    assert gpu._older("12.9", "13.0")
    assert not gpu._older("13.0", "12.9")
    assert not gpu._older("12.9", "12.9")


def test_kernels_per_card_and_torch_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu, "_kernel_wheel_state", lambda _arch: "installed")
    ready = Report("12.9", "575.51", "12.9", (H100, A5000), None)
    assert ready.kernels(H100) == "prebuilt CUDA kernels"
    monkeypatch.setattr(gpu, "_engine_serves_sm86", lambda: True)
    assert ready.kernels(A5000) == (
        "sm80 CUDA kernels, where they fit the card's 99 KB of shared memory, "
        "Triton elsewhere"
    )
    monkeypatch.setattr(gpu, "_engine_serves_sm86", lambda: False)
    assert ready.kernels(A5000).startswith(
        "Triton kernels (this foldjet-engine release has no CUDA kernels for sm86"
    )
    assert ready.kernels(L40S).startswith("Triton kernels")
    cu13 = Report("13.0", "580.95", "13.0", (H100, A5000), None)
    assert "compiled on first use" in cu13.kernels(H100)
    monkeypatch.setattr(gpu, "_engine_serves_sm86", lambda: True)
    assert "compiled on first use" in cu13.kernels(A5000)

    monkeypatch.setattr(gpu, "_kernel_wheel_state", lambda _arch: "cached")
    assert ready.kernels(H100) == "prebuilt sm90 CUDA kernels (cached)"
    assert gpu.kernel_footnote(ready) is None


def test_best_is_the_gpu_with_most_free_memory() -> None:
    assert Report("12.9", None, None, (A5000, H100), None).best() == H100
    assert Report("12.9", None, None, (), None).best() is None


def test_detect_explains_a_torch_newer_than_the_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(gpu, "_nvidia_smi", lambda: ("575.51.03", "12.9"))
    report = gpu.detect()
    assert report.problem is not None
    assert "CUDA 13.0" in report.problem
    assert "cu129" in report.problem
    assert gpu.describe(report)[-1].startswith("Cannot run:")


def test_detect_without_a_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(gpu, "_nvidia_smi", lambda: (None, None))
    assert "No NVIDIA driver" in (gpu.detect().problem or "")


@pytest.mark.parametrize(
    ("name", "capability", "expected"),
    [
        ("NVIDIA H100 80GB HBM3", (9, 0), True),
        ("NVIDIA H100 PCIe", (9, 0), True),
        ("NVIDIA A100-SXM4-80GB", (8, 0), True),
        ("NVIDIA A100 80GB PCIe", (8, 0), True),
        ("NVIDIA B200", (10, 0), True),
        ("NVIDIA GeForce RTX 5090", (12, 0), True),
        ("NVIDIA H200", (9, 0), False),  # same arch, never tested
        ("NVIDIA H800", (9, 0), False),
        ("NVIDIA RTX A5000", (8, 6), True),
        ("NVIDIA RTX A6000", (8, 6), True),
        ("NVIDIA L40S", (8, 9), False),
        ("NVIDIA GeForce RTX 4090", (8, 9), False),
    ],
)
def test_developed_cards(
    name: str,
    capability: tuple[int, int],
    expected: bool,
) -> None:
    assert gpu.developed(Gpu(0, name, capability, 80.0, 80.0)) is expected


@pytest.mark.parametrize("card", [A5000, A6000])
def test_a5000_a6000_are_fully_supported(
    card: Gpu, capsys: pytest.CaptureFixture[str]
) -> None:
    report = Report("12.9", "575.51", "12.9", (card,), None)
    assert gpu.developed(card)
    assert not gpu.partial(card)
    assert "[PARTLY TUNED]" not in gpu.describe(report)[2]
    assert "[UNTESTED CARD]" not in gpu.describe(report)[2]
    assert not gpu.warn_if_untested(report, card)
    assert capsys.readouterr().err == ""


def test_untested_card_warns_loudly(capsys: pytest.CaptureFixture[str]) -> None:
    report = Report("12.9", "575.51", "12.9", (H100, L40S), None)
    assert not gpu.warn_if_untested(report, H100)
    assert capsys.readouterr().err == ""
    assert gpu.warn_if_untested(report, L40S)
    err = capsys.readouterr().err
    assert "NOT a GPU FoldJet was developed on" in err
    assert "L40S" in err
    assert "[UNTESTED CARD]" in gpu.describe(report)[3]


@pytest.mark.parametrize(
    ("version", "served"),
    [
        ("1.0.5", False),
        ("1.0.4", False),
        ("1.0.6", True),
        ("1.1.0", True),
        ("2.0.0", True),
    ],
)
def test_engine_serves_sm86_after_1_0_5(
    monkeypatch: pytest.MonkeyPatch, version: str, *, served: bool
) -> None:
    monkeypatch.setattr(gpu.importlib.metadata, "version", lambda _name: version)
    assert gpu._engine_serves_sm86() is served


def test_gpu_as_dict_and_cli_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gpu, "_kernel_wheel", lambda _arch: True)
    monkeypatch.setattr(gpu, "_engine_serves_sm86", lambda: True)
    ready = Report("12.9", "575.51", "12.9", (H100, A5000, L40S), None)
    monkeypatch.setattr(gpu, "detect", lambda: ready)

    code = cli.main(["gpu", "--json"])
    assert code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["ready"] is True
    assert payload["torch_cuda"] == "12.9"
    assert len(payload["gpus"]) == 3
    assert payload["gpus"][0]["arch"] == "sm90"
    assert payload["gpus"][0]["developed"] is True
    assert payload["gpus"][1]["developed"] is True
    assert payload["gpus"][1]["partial"] is False
    assert payload["gpus"][2]["developed"] is False

    broken = Report(None, None, None, (), "CPU-only build")
    monkeypatch.setattr(gpu, "detect", lambda: broken)
    code_err = cli.main(["gpu", "--json"])
    assert code_err == 1
    payload_err = json.loads(capsys.readouterr().out)
    assert payload_err["ready"] is False
    assert payload_err["problem"] == "CPU-only build"


def test_kernel_wheel_prefers_public_wheels_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    calls: list[str] = []
    fake_wheels = types.ModuleType("foldjet_engine.wheels")
    fake_wheels.is_installed = lambda arch: (calls.append(arch), arch == "sm90")[1]  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("foldjet_engine")
    fake_pkg.wheels = fake_wheels  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "foldjet_engine", fake_pkg)
    monkeypatch.setitem(sys.modules, "foldjet_engine.wheels", fake_wheels)
    assert gpu._kernel_wheel("sm90") is True
    assert gpu._kernel_wheel("sm80") is False
    assert calls == ["sm90", "sm80"]
