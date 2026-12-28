"""Small usability guarantees: version, YAML defaults, batch flags, CCD setup."""

import json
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
    plan = _plan(tmp_path, monkeypatch, payload)
    assert plan.config.trunk_seed == 0


def test_a_configuration_seed_wins_over_the_input(tmp_path, monkeypatch):
    payload = dict(foldjet.protein("AG"), modelSeeds=[7])
    plan = _plan(tmp_path, monkeypatch, payload, config={"trunk_seed": 4})
    assert plan.config.trunk_seed == 4


def test_the_seeds_an_input_asks_for_are_read():
    from foldjet.api import input_seeds

    assert input_seeds({"modelSeeds": [7]}) == [7]
    assert input_seeds({"modelSeeds": [3, 4]}) == [3, 4]
    assert input_seeds({}) == []
    assert input_seeds(None) == []


def test_a_quoted_seed_is_still_read():
    """`validate_inference_seed` accepts it on purpose; this must not regress."""
    from foldjet.api import input_seeds

    assert input_seeds({"modelSeeds": ["7"]}) == [7]


@pytest.mark.parametrize("value", [["abc"], [1.5], "12", 7, [-1], [None], [True]])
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
    with pytest.raises(click.UsageError) as raised:
        settle_seed(fold, {"modelSeeds": [7]})
    message = str(raised.value)
    assert f"{option} 0 was given" in message  # the option that was typed
    assert "--seed 7" in message  # the remedy that folds the seed the input names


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


def test_several_seeds_do_not_stop_a_fold_that_asked_for_one(capsys):
    """The batch worker folds one seed per run; it must not die on a multi-seed file."""
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    fold = FoldArguments(model="af3", query="x.json", seed=5)
    settle_seed(fold, {"modelSeeds": [1, 2, 3]})
    assert "--seeds 1,2,3" in capsys.readouterr().err


def test_a_multi_seed_input_plans_when_the_seed_was_given(tmp_path, monkeypatch):
    payload = dict(foldjet.protein("AG"), modelSeeds=[1, 2, 3])
    plan = _plan(tmp_path, monkeypatch, payload, seed_given=True)
    assert plan.config.trunk_seed == 0


def test_several_seeds_stop_a_single_fold():
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    fold = FoldArguments(model="af3", query="x.json")
    with pytest.raises(click.ClickException, match="fold-batch"):
        settle_seed(fold, {"modelSeeds": [1, 2]})


def test_a_batch_warns_about_the_seeds_it_does_not_fold(capsys, tmp_path: Path):
    from foldjet.batch.cli import _unfolded_seeds, _warn_unfolded_seeds

    assert _unfolded_seeds({"modelSeeds": [7]}, {1, 2}) == [7]
    assert _unfolded_seeds({"modelSeeds": [0]}, {1, 2}) == []  # a lone zero: nothing
    assert _unfolded_seeds({"modelSeeds": [1]}, {1, 2}) == []
    assert _unfolded_seeds({"modelSeeds": [0, 7]}, {0, 1}) == [7]
    dropped = {tmp_path / "a" / "x.json": [7], tmp_path / "b" / "x.json": [4]}
    _warn_unfolded_seeds(dropped, "1,2", from_option=True)
    error = capsys.readouterr().err
    assert "2 inputs ask" in error  # one entry per file, not per file name
    assert "x.json (7)" in error
    assert "x.json (4)" in error
    assert "--seeds 1,2" in error


def test_a_batch_without_the_option_names_the_configuration(capsys, tmp_path: Path):
    from foldjet.batch.cli import _warn_unfolded_seeds

    _warn_unfolded_seeds({tmp_path / "x.json": [7]}, "4:0", from_option=False)
    error = capsys.readouterr().err
    assert "configuration's seed 4:0" in error
    assert "--seeds 4" not in error  # an option the user never typed


def test_the_seeds_option_is_checked_where_it_is_typed():
    from foldjet.batch.cli import _ints

    assert _ints("1,2:9") == [1, (2, 9)]
    assert _ints(None) is None
    for bad, reason in (("abc", "seed"), ("-1", "seed"), ("1,1", "once")):
        with pytest.raises(click.ClickException, match=reason):
            _ints(bad)


def test_a_batch_takes_the_seeds_of_the_option_else_the_configuration():
    from foldjet.batch.cli import _requested_seeds

    config = SimpleNamespace(trunk_seed=4)
    assert _requested_seeds(None, config) == {4}
    assert _requested_seeds("1,2:9", config) == {1, 2}


def test_a_batch_refuses_an_empty_run(tmp_path: Path):
    from foldjet.batch.cli import _check_not_empty

    with pytest.raises(click.ClickException, match="no input files"):
        _check_not_empty([])
    _check_not_empty([tmp_path / "x.fasta"])


def test_two_inputs_of_one_target_name_are_refused_by_that_name(tmp_path: Path):
    """The name is the one `plan_batch` uses: the input's own, not the file's."""
    from foldjet.batch import sanitised_name
    from foldjet.batch.cli import _check_name

    seen: dict[str, Path] = {}
    # two files of one stem but distinct names inside: a batch plan_batch accepts
    _check_name(tmp_path / "a" / "x.json", sanitised_name("alpha", Path("x")), seen)
    _check_name(tmp_path / "b" / "x.json", sanitised_name("beta", Path("x")), seen)
    # two files of distinct stems carrying one name: the collision plan_batch dies on
    with pytest.raises(click.ClickException, match="two inputs are named 'alpha'"):
        _check_name(
            tmp_path / "c" / "p2.json", sanitised_name("alpha", Path("p2")), seen
        )


def test_a_configuration_seed_counts_as_a_seed_asked_for(tmp_path: Path, capsys):
    from foldjet.models.inference import config_sets_seed, settle_seed
    from foldjet.models.io.options import FoldArguments

    config = tmp_path / "cfg.yaml"
    config.write_text("trunk_seed: 0\ndiffusion_seed: 0\n")  # an explicit zero
    fold = FoldArguments(model="af3", query="x.json", config=config)
    assert config_sets_seed(fold) is True
    settle_seed(fold, {"modelSeeds": [7]})
    assert "the seed of --config" in capsys.readouterr().err
    quiet = tmp_path / "quiet.yaml"
    quiet.write_text("trunk:\n  recycles: 3\n")
    assert config_sets_seed(FoldArguments(model="af3", config=quiet)) is False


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


def _report(capability: tuple[int, int], torch_cuda: str) -> Any:
    from foldjet.gpu import Gpu, Report

    card = Gpu(index=0, name="card", capability=capability, free_gb=80.0, total_gb=80.0)
    return card, Report(
        torch_cuda=torch_cuda,
        driver=None,
        driver_cuda=None,
        gpus=(card,),
        problem=None,
    )


@pytest.mark.parametrize(
    ("capability", "arch", "extra"),
    [
        ((8, 0), "sm80", "a100"),
        ((8, 6), "sm80", "a100"),  # A5000 / A6000 run the sm80 cubins
        ((9, 0), "sm90", "h100"),
        ((10, 0), "sm100", "b200"),
        ((12, 0), "sm120", "rtx5090"),
    ],
)
def test_a_missing_kernel_wheel_is_one_line_and_the_footnote_installs_it(
    capability, arch, extra, monkeypatch
):
    """The per-GPU line stays short; the install command is a footnote of its own."""
    from foldjet import gpu as gpu_module
    from foldjet.gpu import KERNEL_EXTRA, PREBUILT_CUDA, kernel_footnote

    monkeypatch.delenv("FOLDJET_ENGINE_NO_DOWNLOAD", raising=False)
    monkeypatch.delenv("FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD", raising=False)
    monkeypatch.setattr(gpu_module, "_kernel_wheel", lambda _arch: None)
    monkeypatch.setattr(gpu_module, "_engine_serves_sm86", lambda: True)
    assert KERNEL_EXTRA[arch] == extra  # the engine's own table, written out
    card, report = _report(capability, PREBUILT_CUDA)
    line = report.kernels(card)
    assert (
        line
        == f"prebuilt {arch} CUDA kernels, fetched into the engine cache on first use"
    )
    footnote = kernel_footnote(report)
    assert footnote is not None
    assert f"foldjet-engine[{extra}]" in footnote


def test_an_installed_kernel_wheel_has_no_footnote(monkeypatch):
    from foldjet import gpu as gpu_module
    from foldjet.gpu import PREBUILT_CUDA, kernel_footnote

    monkeypatch.setattr(gpu_module, "_kernel_wheel", lambda _arch: "1.0.5")
    _, report = _report((9, 0), PREBUILT_CUDA)
    assert kernel_footnote(report) is None


@pytest.mark.parametrize(
    ("value", "off"), [("1", True), ("true", True), ("0", False), ("", False)]
)
def test_the_download_switch_is_read_as_the_engine_reads_it(value, off, monkeypatch):
    from foldjet.gpu import PREBUILT_CUDA, _without_wheel

    monkeypatch.delenv("FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD", raising=False)
    monkeypatch.setenv("FOLDJET_ENGINE_NO_DOWNLOAD", value)
    message = _without_wheel("sm90", PREBUILT_CUDA)
    assert ("compiled on first use" in message) is off


def _batch_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *args: str) -> Any:
    """Run `foldjet fold-batch` with the downloads and the scheduler stood in for."""
    from click.testing import CliRunner

    from foldjet.batch import cli as batch_cli
    from foldjet.models import inference

    calls: list[tuple[str, bool, bool]] = []
    monkeypatch.setattr(
        inference,
        "provision",
        lambda model, *, weights, ccd: calls.append((model, weights, ccd)),
    )
    monkeypatch.setattr(inference, "check_gpu", lambda device: device)
    monkeypatch.setattr(inference, "ccd_lookup", lambda _arguments: None)
    ran: list[dict] = []

    def predict_batch(files: Any, out: Any, **options: Any) -> Any:
        ran.append({"files": list(files), "out": out, **options})
        return SimpleNamespace(done=["x"], failed=[], skipped=[], out=Path(out))

    monkeypatch.setattr("foldjet.batch.predict_batch", predict_batch)
    result = CliRunner().invoke(
        batch_cli.fold_batch_command,
        ["boltz2", *args, "--out", str(tmp_path / "out")],
        catch_exceptions=False,
    )
    return result, calls, ran


def _json_input(path: Path, name: str, seeds: list[int]) -> Path:
    path.write_text(
        json.dumps(
            {
                "name": name,
                "dialect": "alphafold3",
                "version": 2,
                "modelSeeds": seeds,
                "sequences": [{"protein": {"id": "A", "sequence": "AGAGAG"}}],
            }
        )
    )
    return path


def test_fold_batch_checks_the_inputs_before_the_weights(tmp_path, monkeypatch):
    """The whole command: the CCD database, then the inputs, then the weights."""
    inputs = tmp_path / "in"
    inputs.mkdir()
    _json_input(inputs / "a.json", "alpha", [7])
    result, calls, ran = _batch_run(tmp_path, monkeypatch, str(inputs), "--seeds", "1")
    assert result.exit_code == 0, result.output
    assert calls == [("boltz2", False, True), ("boltz2", True, False)]
    assert len(ran) == 1
    assert ran[0]["seeds"] == [1]
    assert "does not fold" in result.output  # the input asks for seed 7


def test_fold_batch_refuses_two_inputs_of_one_target_name_before_the_weights(
    tmp_path, monkeypatch
):
    inputs = tmp_path / "in"
    inputs.mkdir()
    _json_input(inputs / "a.json", "same", [0])
    _json_input(inputs / "b.json", "same", [0])
    result, calls, ran = _batch_run(tmp_path, monkeypatch, str(inputs))
    assert result.exit_code == 1
    assert "two inputs are named 'same'" in result.output
    assert calls == [("boltz2", False, True)]  # the weights were never asked for
    assert ran == []


def test_fold_batch_accepts_one_stem_with_two_names(tmp_path, monkeypatch):
    """`plan_batch` names targets by the input's own name, so this is no collision."""
    inputs = tmp_path / "in"
    (inputs / "a").mkdir(parents=True)
    (inputs / "b").mkdir(parents=True)
    _json_input(inputs / "a" / "x.json", "alpha", [0])
    _json_input(inputs / "b" / "x.json", "beta", [0])
    result, _, ran = _batch_run(
        tmp_path, monkeypatch, str(inputs / "a"), str(inputs / "b")
    )
    assert result.exit_code == 0, result.output
    assert len(ran[0]["files"]) == 2


def test_fold_batch_reports_a_bad_seed_option_as_one_line(tmp_path, monkeypatch):
    inputs = tmp_path / "in"
    inputs.mkdir()
    _json_input(inputs / "a.json", "alpha", [0])
    result, calls, _ = _batch_run(
        tmp_path, monkeypatch, str(inputs), "--seeds", "1,abc"
    )
    assert result.exit_code == 1
    assert "--seeds" in result.output
    assert "Traceback" not in result.output
    assert calls == []  # before the CCD database, let alone the weights


def test_fold_batch_reports_a_bad_configuration_as_one_line(tmp_path, monkeypatch):
    inputs = tmp_path / "in"
    inputs.mkdir()
    _json_input(inputs / "a.json", "alpha", [0])
    config = tmp_path / "cfg.yaml"
    config.write_text("trunk:\n  recycle: 3\n")  # recycles, misspelt
    result, calls, _ = _batch_run(
        tmp_path, monkeypatch, str(inputs), "--config", str(config)
    )
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert calls == []
