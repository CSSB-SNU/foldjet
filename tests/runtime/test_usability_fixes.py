"""Small usability guarantees: version, YAML defaults, batch flags, CCD setup."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import click
import pytest

import foldjet
from foldjet.batch.cli import fold_batch_command
from foldjet.data.inputs.spec import InferenceSpec


def test_version_is_the_installed_one():
    assert isinstance(foldjet.__version__, str)
    assert foldjet.__version__ != ""
    assert "__version__" in foldjet.__all__


def test_save_trajectory_defaults_to_false():
    assert InferenceSpec.model_fields["save_trajectory"].default is False


def test_fold_batch_has_the_msa_server_flag():
    assert "--msa-server" in {o for p in fold_batch_command.params for o in p.opts}


def test_kernel_diagnostics_are_quiet_by_default():
    import os

    assert os.environ.get("TORCH_CPP_LOG_LEVEL") in {
        "ERROR",
        "WARNING",
        "INFO",
        "0",
        "1",
        "2",
    }


def _plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inputs: Any, **options: Any
) -> Any:
    """Plan a prediction with no weights and no database behind it."""
    from foldjet import api
    from foldjet.data import ccd

    database = tmp_path / "ccd"
    database.mkdir(exist_ok=True)
    stand_in = SimpleNamespace(root=database, lookup=set())
    monkeypatch.setattr(ccd, "CCDDatabase", lambda _path: stand_in)
    checkpoint = tmp_path / "weights.bin"
    checkpoint.touch()
    return api.plan_prediction(
        inputs,
        model="boltz2",
        checkpoint=checkpoint,
        ccd_db=database,
        **options,
    )


def test_a_count_free_input_samples_five_structures(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, foldjet.protein("AG"))
    assert plan.request.samples == 5


def test_a_count_the_caller_gives_is_kept(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, foldjet.protein("AG"), samples=2)
    assert plan.request.samples == 2


def test_the_seed_an_input_asks_for_is_folded(tmp_path, monkeypatch):
    payload = dict(foldjet.protein("AG"), modelSeeds=[7])
    plan = _plan(tmp_path, monkeypatch, payload)
    assert (plan.config.trunk_seed, plan.config.diffusion_seed) == (7, 7)


def test_a_seed_the_caller_gives_wins_over_the_input(tmp_path, monkeypatch):
    payload = dict(foldjet.protein("AG"), modelSeeds=[7])
    plan = _plan(tmp_path, monkeypatch, payload, seed_given=True)
    assert plan.config.trunk_seed == 0  # a batch's seed-0 run stays seed 0


def test_a_lone_zero_asks_for_nothing(tmp_path, monkeypatch):
    from foldjet.api import input_seeds

    assert input_seeds({"modelSeeds": [0]}) == []
    payload = dict(foldjet.protein("AG"), modelSeeds=[0])
    plan = _plan(tmp_path, monkeypatch, payload, config={"trunk_seed": 4})
    assert plan.config.trunk_seed == 4


def test_the_seeds_an_input_asks_for_are_read():
    from foldjet.api import input_seeds

    assert input_seeds({"modelSeeds": [7]}) == [7]
    assert input_seeds({"modelSeeds": [3, 4]}) == [3, 4]
    assert input_seeds({}) == []
    assert input_seeds(None) == []


@pytest.mark.parametrize("value", [["abc"], [1.5], "12", 7, [-1], [None]])
def test_malformed_model_seeds_are_refused_not_raised_raw(value):
    from foldjet.api import input_seeds
    from foldjet.errors import InputError

    with pytest.raises(InputError, match="modelSeeds"):
        input_seeds({"modelSeeds": value})


def test_several_seeds_point_at_fold_batch():
    from foldjet.api import many_seeds_error

    message = str(many_seeds_error([1, 2, 3]))
    assert "fold-batch" in message
    assert "--seeds 1,2,3" in message  # the option takes no spaces
    assert "--seeds 1, 2, 3" not in message
    assert "scaling" not in message  # it takes a YAML spec, not this input


@pytest.mark.parametrize(
    ("option", "arguments"),
    [
        ("--seed", {"seed": 0}),
        ("--trunk-seed", {"trunk_seed": 0}),
        ("--diffusion-seed", {"diffusion_seed": 0}),
    ],
)
def test_an_explicit_zero_asks_which_seed_was_meant(option, arguments):
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    fold = FoldArguments(model="af3", query="x.json", **arguments)
    with pytest.raises(click.UsageError, match=f"{option} 7"):
        settle_seed(fold, {"modelSeeds": [7]})


def test_a_seed_option_that_wins_names_itself(capsys):
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    fold = FoldArguments(model="af3", query="x.json", diffusion_seed=3)
    settle_seed(fold, {"modelSeeds": [7]})
    assert "--diffusion-seed says" in capsys.readouterr().err


def test_a_lone_zero_does_not_warn(capsys):
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    fold = FoldArguments(model="af3", query="x.json", seed=1)
    settle_seed(fold, {"modelSeeds": [0]})
    assert capsys.readouterr().err == ""


def test_several_seeds_stop_a_single_fold():
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    fold = FoldArguments(model="af3", query="x.json")
    with pytest.raises(click.ClickException, match="fold-batch"):
        settle_seed(fold, {"modelSeeds": [1, 2]})


def test_a_batch_warns_about_the_seeds_it_does_not_fold(capsys):
    from foldjet.batch.cli import _unfolded_seeds, _warn_unfolded_seeds

    assert _unfolded_seeds({"modelSeeds": [7]}, {1, 2}) == [7]
    assert _unfolded_seeds({"modelSeeds": [0]}, {1, 2}) == []  # a lone zero: nothing
    assert _unfolded_seeds({"modelSeeds": [1]}, {1, 2}) == []
    _warn_unfolded_seeds({"a.json": [7]}, {1, 2})
    error = capsys.readouterr().err
    assert "a.json (7)" in error
    assert "--seeds 1,2" in error


def test_a_batch_takes_the_seeds_of_the_option_else_the_configuration():
    from foldjet.batch.cli import _requested_seeds

    config = SimpleNamespace(trunk_seed=4)
    assert _requested_seeds(None, config) == {4}
    assert _requested_seeds("1,2:9", config) == {1, 2}


def test_a_batch_refuses_an_empty_run_and_two_inputs_of_one_name(tmp_path):
    from foldjet.batch.cli import _check_names

    with pytest.raises(click.ClickException, match="no input files"):
        _check_names([])
    same = [tmp_path / "a" / "x.fasta", tmp_path / "b" / "x.fasta"]
    with pytest.raises(click.ClickException, match="two inputs are named"):
        _check_names(same)
    _check_names([tmp_path / "a" / "x.fasta", tmp_path / "b" / "y.fasta"])


def test_a_server_job_file_is_recognised():
    from foldjet.inputs import is_server_json

    assert is_server_json([{"name": "j", "sequences": [{"proteinChain": {}}]}])
    assert is_server_json({"dialect": "alphafoldserver", "sequences": []})
    assert not is_server_json(
        {"dialect": "alphafold3", "sequences": [{"protein": {"id": "A"}}]}
    )


def test_a_server_job_file_is_refused_with_the_formats_foldjet_reads():
    from foldjet.inputs import InputError, normalize_payload

    job = [{"name": "j", "modelSeeds": [1], "sequences": [{"proteinChain": {}}]}]
    with pytest.raises(InputError, match="alphafoldserver"):
        normalize_payload(job)


def test_a_server_job_file_is_refused_before_the_weights(tmp_path: Path):
    """``validate_chemistry`` runs before any download, and must refuse it there."""
    from foldjet.errors import InputError
    from foldjet.models.inference import validate_chemistry
    from foldjet.query import read_query

    path = tmp_path / "job.json"
    path.write_text(
        '[{"name": "j", "modelSeeds": [1], "dialect": "alphafoldserver", '
        '"sequences": [{"proteinChain": {"sequence": "AG", "count": 1}}]}]'
    )
    with pytest.raises(InputError, match="alphafoldserver"):
        validate_chemistry(read_query(path))


@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 0), (12, 0)])
def test_a_missing_kernel_wheel_names_the_extra_that_installs_it(
    capability, monkeypatch
):
    from foldjet import gpu as gpu_module
    from foldjet.gpu import KERNEL_EXTRA, PREBUILT, PREBUILT_CUDA, Gpu, Report

    monkeypatch.setattr(gpu_module, "_kernel_wheel", lambda _arch: None)
    monkeypatch.setattr(gpu_module, "_engine_serves_sm86", lambda: True)
    card = Gpu(index=0, name="card", capability=capability, free_gb=80.0, total_gb=80.0)
    report = Report(
        torch_cuda=PREBUILT_CUDA,
        driver=None,
        driver_cuda=None,
        gpus=(card,),
        problem=None,
    )
    extra = KERNEL_EXTRA[PREBUILT[capability]]
    assert f"foldjet-engine[{extra}]" in report.kernels(card)


@pytest.mark.parametrize(
    ("value", "off"), [("1", True), ("true", True), ("0", False), ("", False)]
)
def test_the_download_switch_is_read_as_the_engine_reads_it(value, off, monkeypatch):
    from foldjet.gpu import PREBUILT_CUDA, _without_wheel

    monkeypatch.setenv("FOLDJET_ENGINE_NO_DOWNLOAD", value)
    message = _without_wheel("sm90", PREBUILT_CUDA)
    assert ("compiled on first use" in message) is off
    assert ("foldjet-engine[h100]" in message) is True
