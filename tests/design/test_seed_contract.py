"""``--seed`` has one meaning in every connected command (docs/guides/DESIGN_SEED.md).

Goes to tests/design/test_seed_contract.py WITH patches 01-07 (it fails without them).
CPU, random weights: the same seed gives the same designs run to run, a different seed
gives different ones, a sample does not depend on how many were asked for or in which
batches they were decoded, the bucket's padding moves no draw, and the generation driver
turns the seed into the release's own flag and seeds the process (including a release's
``default_rng(None)``) before the program draws.
"""

import contextlib
import dataclasses
import sys
import types

import numpy as np
import pytest

from foldjet.design.shared.structure import read_structure


@pytest.fixture
def structure(tmp_path):
    rng = np.random.default_rng(0)
    lines = []
    residues = [("ALA", "A", i + 1) for i in range(6)] + [
        ("GLY", "B", i + 1) for i in range(6)
    ]
    for index, (residue, chain, number) in enumerate(residues):
        for name in ("N", "CA", "C", "O"):
            x, y, z = np.array([3.8 * index, 0.0, 0.0]) + rng.normal(0, 0.8, 3)
            head = f"ATOM  {len(lines) + 1:>5}  {name:<3} {residue:>3} "
            lines.append(
                f"{head}{chain}{number:>4}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {name[0]:>2}"
            )
    path = tmp_path / "toy.pdb"
    path.write_text("\n".join(lines) + "\n")
    return read_structure(path)


def _model():
    torch = pytest.importorskip("torch")
    pytest.importorskip("foldjet_engine.modules.mpnn")
    from foldjet.design.models import mpnn

    torch.manual_seed(0)
    return mpnn.ProteinMPNN(
        mpnn.ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30)
    ).eval()


def _sequences(model, structure, **kwargs):
    from foldjet.design import mpnn_generate

    kwargs.setdefault("graph", False)
    kwargs.setdefault("temperature", 0.5)
    return [d.sequence for d in mpnn_generate.generate(model, structure, **kwargs)]


def test_same_seed_same_designs_run_to_run_in_one_process(structure):
    """The amino-acid draws are the seed's, not torch's moving global stream."""
    model = _model()
    first = _sequences(model, structure, sequences=6, seed=3)
    again = _sequences(model, structure, sequences=6, seed=3)
    assert first == again


def test_a_different_seed_gives_different_designs(structure):
    model = _model()
    assert _sequences(model, structure, sequences=6, seed=3) != _sequences(
        model, structure, sequences=6, seed=4
    )


def test_a_sample_does_not_depend_on_how_many_were_asked_for(structure):
    model = _model()
    many = _sequences(model, structure, sequences=6, seed=3)
    assert _sequences(model, structure, sequences=1, seed=3) == many[:1]
    assert _sequences(model, structure, sequences=6, seed=3, batch=2) == many


def test_the_global_stream_does_not_reach_the_designs(structure):
    import torch

    model = _model()
    torch.manual_seed(1)
    one = _sequences(model, structure, sequences=4, seed=3)
    torch.manual_seed(2)
    torch.rand(100)
    assert _sequences(model, structure, sequences=4, seed=3) == one


def test_the_bucket_moves_no_draw(structure, monkeypatch):
    from foldjet.design import mpnn_generate
    from foldjet.design.models import mpnn

    model = _model()
    padded = _sequences(model, structure, sequences=4, seed=5)
    for module in (mpnn, mpnn_generate):
        monkeypatch.setattr(module, "bucketed", lambda s, multiple=64: s)
    assert _sequences(model, structure, sequences=4, seed=5) == padded


def _fake_release(monkeypatch, record):
    """A release that reads its own flag, torch's and NumPy's streams, like the three do."""
    torch = pytest.importorskip("torch")
    from foldjet.design.generation import spec as spec_module

    def entry(args=None, standalone_mode=False):
        record.append(
            (
                tuple(args),
                float(torch.rand(())),
                float(np.random.default_rng(None).random()),
            )
        )

    module = types.ModuleType("fake_release_for_the_seed_contract")
    module.cli = types.SimpleNamespace(main=entry)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return spec_module.GenerationSpec(
        model="fake",
        upstream="fake",
        entry=(module.__name__, "cli"),
        prog="fake",
        invoke="click",
        connect=lambda **_: contextlib.nullcontext({}),
        seed_flag="--seeds",
    )


def test_the_driver_gives_the_release_its_flag_and_seeds_the_process(monkeypatch):
    from foldjet.design.generation import driver

    record: list = []
    spec = _fake_release(monkeypatch, record)
    driver.generate(spec, ["infer"], seed=9)
    driver.generate(spec, ["infer"], seed=9)
    driver.generate(spec, ["infer"], seed=10)
    assert record[0] == record[1]  # flag, torch draw and default_rng(None) draw
    assert record[0][0] == ("infer", "--seeds", "9")
    assert record[2][1:] != record[0][1:]


def test_an_explicit_release_flag_wins(monkeypatch):
    from foldjet.design.generation import driver

    record: list = []
    spec = _fake_release(monkeypatch, record)
    driver.generate(spec, ["infer", "--seeds", "101"], seed=9)
    assert record[0][0] == ("infer", "--seeds", "101")


def test_a_release_without_a_flag_still_gets_a_seeded_process(monkeypatch):
    from foldjet.design.generation import driver

    record: list = []
    spec = dataclasses.replace(_fake_release(monkeypatch, record), seed_flag=None)
    driver.generate(spec, ["run"], seed=1)
    driver.generate(spec, ["run"], seed=1)
    assert record[0] == record[1]
    assert record[0][0] == ("run",)


def test_without_a_seed_the_driver_seeds_nothing(monkeypatch):
    from foldjet.design.generation import driver

    record: list = []
    spec = _fake_release(monkeypatch, record)
    driver.generate(spec, ["infer"])
    assert record[0][0] == ("infer",)


def test_deterministic_is_opt_in_and_only_for_the_run(monkeypatch):
    """Off by default (speed, and the release's own behaviour); on inside the run only."""
    torch = pytest.importorskip("torch")
    from foldjet.design.generation import driver

    seen: list = []
    spec = _fake_release(monkeypatch, [])
    module = sys.modules["fake_release_for_the_seed_contract"]
    module.cli.main = lambda args=None, standalone_mode=False: seen.append(
        torch.are_deterministic_algorithms_enabled()
    )
    before = torch.are_deterministic_algorithms_enabled()
    driver.generate(spec, ["infer"], seed=1)
    driver.generate(spec, ["infer"], seed=1, deterministic=True)
    assert seen == [before, True]
    assert torch.are_deterministic_algorithms_enabled() == before
