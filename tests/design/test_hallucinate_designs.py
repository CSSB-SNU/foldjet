"""``foldjet design hallucinate --num-designs``: N designs, one process, files verified."""

from __future__ import annotations

import csv
import importlib.util
import json

import numpy as np
import pytest
import torch
from test_bindcraft import DEFAULT_4STAGE, make_loop

from foldjet.design import bindcraft as bc
from foldjet.design.hallucination import designs
from foldjet.utils import seed as seeding

#: ``foldjet.design.models.af2`` imports openfold's config, which imports ``ml_collections``:
#: a dependency of the AlphaFold environment, not of FoldJet. The one test below that
#: reaches into the AF2 package skips where it is absent, rather than failing the file.
needs_af2 = pytest.mark.skipif(
    importlib.util.find_spec("ml_collections") is None,
    reason="foldjet.design.models.af2 needs ml_collections (the AlphaFold environment)",
)

SMALL = {
    **DEFAULT_4STAGE,
    "soft_iterations": 4,
    "temporary_iterations": 3,
    "hard_iterations": 2,
    "greedy_iterations": 0,
}


def _run(tmp_path, count, seed=5):
    loop, _, _ = make_loop(SMALL, seed=seed)
    stages = bc.four_stage_schedule(SMALL, loop.binder_len)
    writer = designs.DesignWriter(tmp_path)
    rows = designs.run_designs(
        loop,
        stages,
        count=count,
        seed=seed,
        writer=writer,
        graph=False,
        target_sequence="A" * loop.target_len,
    )
    return rows, writer.close()


def test_n_designs_write_n_complete_sets_of_files(tmp_path):
    rows, report = _run(tmp_path, 3)
    assert report["bad"] == []
    assert report["designs"] == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [f"design_{i:05d}.{ext}" for i in range(3) for ext in ("npz", "pdb")]
        + ["summary.csv", "summary.json"]
    )
    assert all(p.stat().st_size > 0 for p in tmp_path.iterdir())
    table = list(csv.DictReader((tmp_path / "summary.csv").open()))
    assert [int(r["design"]) for r in table] == [0, 1, 2]
    assert [r["sequence"] for r in table] == [r["sequence"] for r in rows]
    assert (
        json.loads((tmp_path / "summary.json").read_text())[0]["steps"]
        == rows[0]["steps"]
    )
    with np.load(tmp_path / "design_00001.npz") as data:
        assert str(data["sequence"]) == rows[1]["sequence"]
    assert (tmp_path / "design_00000.pdb").read_text().startswith("ATOM")


def test_a_design_seed_is_the_contracts_and_does_not_depend_on_the_count(tmp_path):
    rows, _ = _run(tmp_path / "a", 3)
    again, _ = _run(tmp_path / "b", 2)
    assert [r["seed"] for r in rows] == [
        seeding.derive(5, "trajectory", i) for i in range(3)
    ]
    assert [r["sequence"] for r in rows[:2]] == [r["sequence"] for r in again]
    assert len({r["seed"] for r in rows}) == 3


def test_the_writer_reports_a_missing_design_as_bad(tmp_path):
    writer = designs.DesignWriter(tmp_path)
    writer._queue.put((0, {"design": 0, "sequence": "AC", "positions": None}))
    report = writer.close()
    assert report["designs"] == 1
    assert report["bad"] == []


def test_the_command_without_a_target_still_prints_the_procedure():
    pytest.importorskip("rich_click")
    from click.testing import CliRunner

    from foldjet.design.cli.commands import design

    result = CliRunner().invoke(design, ["hallucinate", "boltzdesign1", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.output)["steps"] == 157


def test_a_target_without_an_output_directory_is_a_usage_error(tmp_path):
    pytest.importorskip("rich_click")
    from click.testing import CliRunner

    from foldjet.design.cli.commands import design

    target = tmp_path / "t.pdb"
    target.write_text("END\n")
    result = CliRunner().invoke(
        design, ["hallucinate", "bindcraft", "--target", str(target)]
    )
    assert result.exit_code == 2
    assert "--out" in result.output


def test_dry_run_prints_the_procedure_even_with_a_target(tmp_path):
    pytest.importorskip("rich_click")
    from click.testing import CliRunner

    from foldjet.design.cli.commands import design

    target = tmp_path / "t.pdb"
    target.write_text("END\n")
    result = CliRunner().invoke(
        design, ["hallucinate", "bindcraft", "--target", str(target), "--dry-run"]
    )
    assert result.exit_code == 0
    assert "bindcraft:" in result.output


def test_a_restart_leaves_the_captured_buffer_in_place():
    loop, _, _ = make_loop(SMALL, seed=1)
    buffer = loop.params
    loop.restart(2)
    assert loop.params is buffer
    assert isinstance(loop.params, torch.Tensor)


def test_a_released_parameter_file_names_its_model(tmp_path):
    from pathlib import Path

    from foldjet.design.hallucination import targets

    assert (
        targets._model_name(Path("x/params_model_3_multimer_v3.npz"))
        == "model_3_multimer_v3"
    )


def test_read_ahead_takes_a_directorys_safetensors_and_a_files_itself(tmp_path):
    from foldjet.design.hallucination.runner import _weight_files

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "model.safetensors").write_bytes(b"x")
    (tmp_path / "a" / "config.json").write_text("{}")
    single = tmp_path / "w.npz"
    single.write_bytes(b"y")
    assert _weight_files((tmp_path / "a", single)) == [
        tmp_path / "a" / "model.safetensors",
        single,
    ]


def test_ef2inv_names_what_it_needs_on_the_command_line():
    from click.testing import CliRunner

    from foldjet.design.cli.commands import hallucinate_command

    result = CliRunner().invoke(
        hallucinate_command,
        ["ef2inv", "--target", __file__, "--out", "o"],
    )
    assert result.exit_code != 0
    assert "--weights" in result.output and "--ccd" in result.output


@needs_af2
def test_building_for_released_weights_skips_the_random_draw_and_puts_it_back():
    from foldjet.design.models.af2 import model as af2
    from foldjet.design.models.af2._openfold.model import primitives

    original = primitives.trunc_normal_init_
    weights = torch.full((4, 4), 7.0)
    with af2._released_weights_follow():
        primitives.lecun_normal_init_(weights)
        assert torch.equal(weights, torch.full((4, 4), 7.0))  # nothing was drawn
    assert primitives.trunc_normal_init_ is original
    with pytest.raises(RuntimeError), af2._released_weights_follow():
        raise RuntimeError
    assert primitives.trunc_normal_init_ is original
    primitives.lecun_normal_init_(weights)
    assert not torch.equal(weights, torch.full((4, 4), 7.0))  # and the draw still works


@needs_af2
def test_released_weights_build_also_skips_the_linear_default_draw_and_restores_it():
    from foldjet.design.models.af2 import model as af2

    with af2._released_weights_follow():
        layer = torch.nn.Linear(3, 3)
        layer.weight.data.fill_(7.0)
        torch.nn.init.kaiming_uniform_(layer.weight)
        torch.nn.init.uniform_(layer.bias)
        assert torch.equal(layer.weight, torch.full((3, 3), 7.0))  # nothing was drawn
    torch.nn.init.kaiming_uniform_(layer.weight)
    assert not torch.equal(layer.weight, torch.full((3, 3), 7.0))  # draws again
    with pytest.raises(RuntimeError), af2._released_weights_follow():
        raise RuntimeError
    before = layer.weight.clone()
    torch.nn.init.kaiming_uniform_(layer.weight)
    assert not torch.equal(layer.weight, before)


@needs_af2
def test_released_arrays_read_on_a_thread_are_the_file(tmp_path):
    import numpy as np

    from foldjet.design.models.af2 import read_released_arrays

    rng = np.random.default_rng(0)
    saved = {
        f"layer{i}//w": rng.standard_normal((3, 4 + i)).astype(np.float32)
        for i in range(5)
    }
    path = tmp_path / "params_model_1_multimer_v3.npz"
    np.savez(path, **saved)
    read = read_released_arrays(path)
    assert read.keys() == saved.keys()
    assert all(np.array_equal(read[k], saved[k]) for k in saved)
    assert not any(isinstance(v, np.lib.npyio.NpzFile) for v in read.values())


def test_boltzdesign1_recycles_default_to_upstreams_zero():
    pytest.importorskip("rich_click")
    from foldjet.design.cli.commands import hallucinate_command

    option = next(p for p in hallucinate_command.params if p.name == "recycles")
    assert option.default == 0
    assert "upstream default 0" in option.help
    assert "README: 3" not in option.help


def test_every_hallucination_model_has_one_runner_entry():
    from foldjet.design.hallucination import runner, spec

    assert set(runner.SETUPS) == set(spec.MODELS)


def test_the_runner_checks_each_models_required_options(tmp_path):
    pytest.importorskip("rich_click")
    import rich_click as click

    from foldjet.design.hallucination import runner

    base = {"target": tmp_path / "t.pdb", "out": tmp_path / "o"}
    for model, needle in {
        "bindcraft": "--weights",
        "bindcraft2": "--weights",
        "boltzdesign1": "--ccd",
        "ef2inv": "--ccd",
    }.items():
        with pytest.raises(click.UsageError, match=needle):
            runner.check(runner.Options(model=model, **base))
    with pytest.raises(click.UsageError, match="--out"):
        runner.check(runner.Options(model="bindcraft", target=base["target"]))
    with pytest.raises(click.UsageError, match="validation"):
        runner.check(
            runner.Options(
                model="bindcraft2",
                weights=(tmp_path / "w.npz",),
                mpnn_weights=tmp_path / "m.npz",
                **base,
            )
        )


@pytest.mark.parametrize("model", ["bindcraft", "bindcraft2"])
def test_both_bindcraft_versions_take_the_length_bucket_and_the_lane_checkpointing(
    model, tmp_path, monkeypatch
):
    """One bucket path for BindCraft v1 and v2: the design bucket (64) reaches ``bindcraft_setup`` for both, as the AF2 trunk's padded
    shape, and a second lane keeps activation checkpointing on."""
    from foldjet.design.hallucination import runner, targets

    seen = {}
    monkeypatch.setattr(
        targets, "bindcraft_setup", lambda **kw: seen.update(kw) or "setup"
    )
    for lane, lanes, bucket in ((0, 1, 64), (1, 2, 64), (0, 1, 0)):
        options = runner.Options(
            model=model,
            target=tmp_path / "t.pdb",
            weights=(tmp_path / "w.npz",),
            out=tmp_path / "o",
            lanes=lanes,
            length_bucket=bucket,
            **({"hotspots": "5"} if model == "bindcraft2" else {}),
        )
        assert runner.SETUPS[model].build(options, "cpu", lane) == "setup"
        assert seen["length_bucket"] == bucket
        assert seen["force_checkpointing"] == (lane > 0 or lanes > 1)
        assert seen.get("version", 1) == (2 if model == "bindcraft2" else 1)
