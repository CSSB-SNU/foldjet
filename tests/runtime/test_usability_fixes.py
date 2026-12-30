"""Small usability guarantees: version, YAML defaults, batch flags, CCD setup."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import click
import pytest

import foldjet
from foldjet.data.inputs.spec import InferenceSpec
from foldjet.runtime.batch.cli import fold_batch_command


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
    assert (plan.config.trunk_seed, plan.config.diffusion_seed) == (0, 0)
    # the seed a file does name is applied, so the assertion above is not the default
    # standing in for a seed that was never read
    named = dict(foldjet.protein("AG"), modelSeeds=[9])
    applied = _plan(tmp_path, monkeypatch, named)
    assert (applied.config.trunk_seed, applied.config.diffusion_seed) == (9, 9)


def test_a_configuration_seed_wins_over_the_input(tmp_path, monkeypatch):
    payload = dict(foldjet.protein("AG"), modelSeeds=[7])
    plan = _plan(tmp_path, monkeypatch, payload, config={"trunk_seed": 4})
    assert (plan.config.trunk_seed, plan.config.diffusion_seed) == (4, 0)
    one_side = _plan(
        tmp_path, monkeypatch, payload, config={"diffusion_seed": 4}
    )  # half a seed is still a seed the caller chose: the file's is not read
    assert (one_side.config.trunk_seed, one_side.config.diffusion_seed) == (0, 4)


def test_a_configuration_seed_folds_a_multi_seed_input_without_refusing(
    tmp_path, monkeypatch
):
    """The refusal comes after the chosen seed, or a batch dies after the weights."""
    payload = dict(foldjet.protein("AG"), modelSeeds=[1, 2, 3])
    plan = _plan(tmp_path, monkeypatch, payload, config={"trunk_seed": 4})
    assert plan.config.trunk_seed == 4


def test_the_seeds_an_input_asks_for_are_read():
    from foldjet.api import input_seeds

    assert input_seeds({"modelSeeds": [7]}) == [7]
    assert input_seeds({"modelSeeds": [3, 4]}) == [3, 4]
    assert input_seeds({}) == []
    assert input_seeds(None) == []


def test_a_seed_named_twice_is_one_seed():
    """`[0, 0]` asks for nothing, as `[0]` does, and `[7, 7]` is not several seeds."""
    from foldjet.api import input_seeds

    assert input_seeds({"modelSeeds": [0, 0]}) == []
    assert input_seeds({"modelSeeds": [7, 7]}) == [7]
    assert input_seeds({"modelSeeds": [7, 7, 8]}) == [7, 8]


def test_a_repeated_input_seed_does_not_stop_a_fold(capsys):
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    fold = FoldArguments(model="af3", query="x.json")
    settle_seed(fold, {"modelSeeds": [7, 7]})  # one seed: nothing to refuse
    assert capsys.readouterr().err == ""


def test_a_one_sided_seed_option_names_both_seeds(capsys):
    """`--trunk-seed 7` leaves the diffusion seed at 0: the input asked for 7 twice."""
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    fold = FoldArguments(model="af3", query="x.json", trunk_seed=7)
    settle_seed(fold, {"modelSeeds": [7]})
    error = capsys.readouterr().err
    assert "trunk seed 7 and diffusion seed 0" in error
    assert "`--seed 7` in place of --trunk-seed 7" in error


def test_the_zero_question_names_the_option_to_replace():
    """--seed cannot join --trunk-seed/--diffusion-seed, so say which to drop."""
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    fold = FoldArguments(model="af3", query="x.json", trunk_seed=0, diffusion_seed=9)
    with pytest.raises(click.UsageError) as raised:
        settle_seed(fold, {"modelSeeds": [7]})
    message = str(raised.value)
    assert "in place of --trunk-seed 0 --diffusion-seed 9" in message
    assert "cannot be combined" in message


def test_a_config_run_is_told_to_pass_it_to_fold_batch(tmp_path: Path):
    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    config = tmp_path / "fast.yaml"
    config.write_text("precision: bf16\n")  # settings, but no seed of its own
    fold = FoldArguments(model="af3", query="x.json", config=str(config))
    with pytest.raises(click.ClickException) as raised:
        settle_seed(fold, {"modelSeeds": [1, 2]})
    assert f"--config {config}" in str(raised.value)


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
    from foldjet.runtime.batch.cli import _unfolded_seeds, _warn_unfolded_seeds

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


def test_a_batch_without_the_option_names_the_seed_not_a_configuration(
    capsys, tmp_path: Path
):
    from foldjet.runtime.batch.cli import _warn_unfolded_seeds

    _warn_unfolded_seeds({tmp_path / "x.json": [7]}, "4:0", from_option=False)
    error = capsys.readouterr().err
    assert "trunk seed 4 and diffusion seed 0" in error
    assert "--seeds 4" not in error  # an option the user never typed
    assert "configuration" not in error  # there may be no --config at all


def test_a_batch_quotes_the_seeds_option_as_it_was_typed(capsys, tmp_path: Path):
    """`--seeds 3:4,1:2` comes back whole: the trunk seeds alone fold something else."""
    from foldjet.runtime.batch.cli import _warn_unfolded_seeds

    _warn_unfolded_seeds({tmp_path / "x.json": [7]}, "3:4,1:2", from_option=True)
    assert "--seeds 3:4,1:2" in capsys.readouterr().err


def test_the_seeds_option_is_checked_where_it_is_typed():
    from foldjet.runtime.batch.cli import _ints

    assert _ints("1,2:9") == [1, (2, 9)]
    assert _ints(None) is None
    for bad, reason in (("abc", "seed"), ("-1", "seed"), ("1,1", "once")):
        with pytest.raises(click.ClickException, match=reason):
            _ints(bad)


def test_a_batch_takes_the_seeds_of_the_option_else_the_configuration():
    from foldjet.runtime.batch.cli import _requested_seeds

    config = SimpleNamespace(trunk_seed=4)
    assert _requested_seeds(None, config) == {4}
    assert _requested_seeds("1,2:9", config) == {1, 2}


def test_a_batch_refuses_an_empty_run(tmp_path: Path):
    from foldjet.runtime.batch.cli import _check_not_empty

    with pytest.raises(click.ClickException, match="no input files"):
        _check_not_empty([])
    _check_not_empty([tmp_path / "x.fasta"])


def test_two_inputs_of_one_target_name_are_refused_by_that_name(tmp_path: Path):
    """The name is the one `plan_batch` uses: the input's own, not the file's."""
    from foldjet.runtime.batch import sanitised_name
    from foldjet.runtime.batch.cli import _check_name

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
    from foldjet.runtime.inputs import is_server_json

    assert is_server_json([{"name": "j", "sequences": [{"proteinChain": {}}]}])
    assert is_server_json({"dialect": "alphafoldserver", "sequences": []})
    assert not is_server_json(
        {"dialect": "alphafold3", "sequences": [{"protein": {"id": "A"}}]}
    )


def test_a_server_job_file_is_refused_with_the_formats_foldjet_reads():
    from foldjet.runtime.inputs import InputError, normalize_payload, server_json_error

    message = str(server_json_error())
    for format_read in ("alphafold3", "FASTA", "YAML", "bare sequence"):
        assert format_read in message
    assert "(SEP)" in message  # a modified residue does have a FASTA form

    job = [{"name": "j", "modelSeeds": [1], "sequences": [{"proteinChain": {}}]}]
    with pytest.raises(InputError, match="alphafoldserver"):
        normalize_payload(job)


def test_a_server_job_file_is_refused_before_the_weights(tmp_path: Path):
    """``validate_chemistry`` runs before any download, and must refuse it there."""
    from foldjet.errors import InputError
    from foldjet.models.inference import validate_chemistry
    from foldjet.runtime.query import read_query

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
    monkeypatch.setattr(gpu_module, "_kernel_wheel_state", lambda _arch: "missing")
    monkeypatch.setattr(gpu_module, "_engine_serves_sm86", lambda: True)
    assert KERNEL_EXTRA[arch] == extra
    card, report = _report(capability, PREBUILT_CUDA)
    line = report.kernels(card)
    assert line.startswith(
        f"prebuilt {arch} CUDA kernels, fetched into the engine cache on first use"
    )
    # sm86 runs the sm80 cubins only where they fit its smaller shared memory, and
    # that holds whether they were installed, fetched or compiled
    assert ("99 KB" in line) is (capability == (8, 6))
    footnote = kernel_footnote(report)
    assert footnote is not None
    assert f"foldjet-engine[{extra}]" in footnote


def test_the_kernel_extras_are_the_engines_own(monkeypatch):
    """`pip install "foldjet-engine[h100]"` must name an extra the engine defines."""
    from foldjet.gpu import KERNEL_EXTRA

    wheels = pytest.importorskip("foldjet_engine.kernels._kernel_wheels")
    for arch, extra in KERNEL_EXTRA.items():
        assert wheels.BUNDLES[arch].extra == extra


def test_a_card_this_engine_serves_with_triton_gets_no_install_advice(monkeypatch):
    """sm86 on engine 1.0.5: `pip install [a100]` would change nothing on the card."""
    from foldjet import gpu as gpu_module
    from foldjet.gpu import PREBUILT_CUDA, kernel_footnote

    monkeypatch.delenv("FOLDJET_ENGINE_NO_DOWNLOAD", raising=False)
    monkeypatch.delenv("FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD", raising=False)
    monkeypatch.setattr(gpu_module, "_kernel_wheel_state", lambda _arch: "missing")
    monkeypatch.setattr(gpu_module, "_engine_serves_sm86", lambda: False)
    card, report = _report((8, 6), PREBUILT_CUDA)
    assert "Triton kernels" in report.kernels(card)
    assert kernel_footnote(report) is None


def test_an_installed_kernel_wheel_has_no_footnote(monkeypatch):
    from foldjet import gpu as gpu_module
    from foldjet.gpu import PREBUILT_CUDA, kernel_footnote

    monkeypatch.setattr(gpu_module, "_kernel_wheel", lambda _arch: "1.0.5")
    _, report = _report((9, 0), PREBUILT_CUDA)
    assert kernel_footnote(report) is None


def test_a_cuda_mismatch_gets_no_install_advice_even_with_the_download_off(monkeypatch):
    """No wheel of theirs fits another CUDA, so installing them is not the remedy."""
    from foldjet import gpu as gpu_module
    from foldjet.gpu import kernel_footnote

    monkeypatch.setattr(gpu_module, "_kernel_wheel_state", lambda _arch: "missing")
    monkeypatch.setenv("FOLDJET_ENGINE_NO_DOWNLOAD", "1")
    _, report = _report((9, 0), "13.0")
    assert kernel_footnote(report) is None


@pytest.mark.parametrize(
    "variable", ["FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD", "FOLDJET_ENGINE_NO_DOWNLOAD"]
)
@pytest.mark.parametrize(
    ("value", "off"), [("1", True), ("true", True), ("0", False), ("", False)]
)
def test_the_download_switch_is_read_as_the_engine_reads_it(
    value, off, variable, monkeypatch
):
    """The engine reads either variable; both must turn the download off here too."""
    from foldjet.gpu import NO_KERNEL_DOWNLOAD, _without_wheel

    assert variable in NO_KERNEL_DOWNLOAD
    for name in NO_KERNEL_DOWNLOAD:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(variable, value)
    message = _without_wheel("sm90")
    assert ("compiled on first use" in message) is off


def _batch_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *args: str,
    ccd: set[str] | None = None,
) -> Any:
    """Run `foldjet fold-batch` with the downloads and the scheduler stood in for.

    ``ccd`` stands in for the CCD database the batch looks its codes up in; None is
    no database, which is how the checks behave where it was never downloaded.
    """
    from click.testing import CliRunner

    from foldjet.models import inference
    from foldjet.runtime.batch import cli as batch_cli

    calls: list[tuple[str, bool, bool]] = []
    monkeypatch.setattr(
        inference,
        "provision",
        lambda model, *, weights, ccd: calls.append((model, weights, ccd)),
    )
    monkeypatch.setattr(inference, "check_gpu", lambda device: device)
    monkeypatch.setattr(inference, "ccd_lookup", lambda _arguments: ccd)
    ran: list[dict] = []

    def predict_batch(files: Any, out: Any, **options: Any) -> Any:
        ran.append({"files": list(files), "out": out, **options})
        return SimpleNamespace(done=["x"], failed=[], skipped=[], out=Path(out))

    monkeypatch.setattr("foldjet.runtime.batch.predict_batch", predict_batch)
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


def _spec(path: Path, body: str) -> Path:
    """A YAML spec FoldJet can load: one protein chain, written where it is read.

    The FASTA goes in a subdirectory: `collect_inputs` would otherwise fold it as an
    input of its own, and two sequence files are two targets.
    """
    sequences = path.parent / "seqs"
    sequences.mkdir(exist_ok=True)
    fasta = sequences / f"{path.stem}.fasta"
    fasta.write_text(">A\nAGAGAGAGAG\n")
    path.write_text(f"{body}chain_letters:\n  0: A\nfasta:\n  A: seqs/{fasta.name}\n")
    return path


def test_a_yaml_spec_is_named_as_plan_batch_names_it(tmp_path: Path):
    """`target_name` folds `_draft` to `draft`; `plan_batch` does not, so nor may the
    check that refuses two inputs of one name."""
    from foldjet.runtime.batch import _name_of, spec_name

    for name in ("_draft", "a  b", "x" * 70):
        spec = _spec(tmp_path / f"{name.strip()[:8]}.yaml", f'name: "{name}"\n')
        assert spec_name(spec) == _name_of(SimpleNamespace(name=name), spec)
    plain = _spec(tmp_path / "_plain.yaml", "")
    assert spec_name(plain) == "_plain"  # the stem as written, not stripped


def test_two_specs_of_one_name_are_refused_but_distinct_ones_are_not(
    tmp_path, monkeypatch
):
    _spec(tmp_path / "_draft.yaml", "")
    _spec(tmp_path / "draft.yaml", "")
    result, _calls, ran = _batch_run(tmp_path, monkeypatch, str(tmp_path))
    assert result.exit_code == 0, result.output  # `_draft` and `draft` do not collide
    assert len(ran) == 1
    _spec(tmp_path / "same.yaml", 'name: "draft"\n')
    result, _, _ = _batch_run(tmp_path, monkeypatch, str(tmp_path))
    assert result.exit_code == 1
    assert "named 'draft'" in result.output


def _checked_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    ccd: set[str] | None = None,
    msa_server: bool = False,
) -> None:
    """Run the batch's input checks on `tmp_path`, as `fold-batch` runs them.

    The CLI renders a refusal in a box that wraps long paths mid-word, so the text
    of a message is read here and the command's own test checks the exit and the
    order of the downloads.
    """
    from foldjet.models import inference
    from foldjet.models.io.options import FoldArguments
    from foldjet.runtime.batch import collect_inputs
    from foldjet.runtime.batch.cli import _check_inputs

    monkeypatch.setattr(inference, "ccd_lookup", lambda _arguments: ccd)
    _check_inputs(
        "boltz2",
        collect_inputs([tmp_path]),
        FoldArguments(model="boltz2"),
        SimpleNamespace(trunk_seed=0, diffusion_seed=0),
        seeds=None,
        msa_server=msa_server,
    )


def _deboxed(output: str) -> str:
    """Click's rich box, as one line: it wraps a long path in the middle of a word."""
    return " ".join(output.replace("\u2502", " ").split())


def test_a_broken_input_is_named_and_so_are_the_others(tmp_path, monkeypatch):
    """A batch of 500 must not report `modelSeeds must be ...` with no file name."""
    broken_seeds = dict(foldjet.protein("AG"), modelSeeds={"a": 1})
    (tmp_path / "bad1.json").write_text(json.dumps(broken_seeds))
    (tmp_path / "bad2.json").write_text("{not json")
    _json_input(tmp_path / "good.json", "good", [0])
    result, calls, ran = _batch_run(tmp_path, monkeypatch, str(tmp_path))
    assert result.exit_code == 1
    assert "2 of the inputs cannot be folded" in _deboxed(result.output)
    assert not ran
    assert all(not weights for _model, weights, _ccd in calls)  # before the weights
    with pytest.raises(click.ClickException) as raised:
        _checked_inputs(tmp_path, monkeypatch)
    message = str(raised.value)
    assert "bad1.json" in message
    assert "bad2.json" in message  # every broken input in one pass, each named
    assert "modelSeeds" in message


def test_msa_server_with_a_yaml_spec_stops_before_the_weights(tmp_path, monkeypatch):
    _spec(tmp_path / "a.yaml", "")
    result, calls, ran = _batch_run(
        tmp_path, monkeypatch, str(tmp_path), "--msa-server"
    )
    assert result.exit_code == 1
    assert not ran
    assert all(not weights for _model, weights, _ccd in calls)
    with pytest.raises(click.ClickException) as raised:
        _checked_inputs(tmp_path, monkeypatch, msa_server=True)
    message = str(raised.value)
    assert "not YAML specs" in message
    assert "a.yaml" in message


def test_a_gpu_the_machine_does_not_have_stops_before_the_weights(
    tmp_path, monkeypatch
):
    from foldjet.models import inference
    from foldjet.runtime.batch import cli as batch_cli

    report = SimpleNamespace(
        problem=None, gpus=[SimpleNamespace(index=0), SimpleNamespace(index=1)]
    )
    monkeypatch.setattr("foldjet.gpu.detect", lambda **_: report)
    asked: list[str | None] = []
    monkeypatch.setattr(inference, "check_gpu", asked.append)
    with pytest.raises(click.ClickException, match="does not have"):
        batch_cli._check_gpus("0,7")
    assert asked == []  # nothing is reported for a GPU the batch cannot use
    batch_cli._check_gpus("1")
    assert asked == ["cuda:1"]  # the GPU it will fold on, not the emptiest one


def test_scaling_seeds_are_checked_where_they_are_typed():
    from foldjet.runtime.scaling import parse_seed_list

    assert parse_seed_list("3") == [1, 2, 3]
    assert parse_seed_list("42,66,1-3") == [42, 66, 1, 2, 3]
    assert parse_seed_list("0-0") == [0]
    for bad, reason in (
        ("abc", "whole number"),
        ("", "empty"),
        ("-5", "whole number"),
        ("0", "no seeds"),
        ("5-1", "counts down"),
        ("1,1", "twice"),
        ("4294967296", "seed"),
        ("1000000", "memory"),
        ("1-1000000", "memory"),
    ):
        with pytest.raises(ValueError, match=reason):
            parse_seed_list(bad)


def test_scaling_leaves_the_sample_count_to_the_spec_as_fold_does():
    """`scaling` takes YAML specs only, and used to override their own
    `n_diffusion_samples` with a literal 5 while every other entry point kept it."""
    import inspect

    from foldjet.runtime.scaling import _command, run_scaling

    samples = next(p for p in _command().params if "--samples" in p.opts)
    assert samples.default is None
    assert inspect.signature(run_scaling).parameters["samples"].default is None


def test_scaling_names_a_model_as_fold_does(tmp_path):
    """A typo in the model reaches `foldjet models`, not a traceback."""
    from click.testing import CliRunner

    from foldjet.models.io.options import ModelChoice
    from foldjet.runtime.scaling import scaling_command

    model = next(p for p in scaling_command.params if p.name == "model")
    assert isinstance(model.type, ModelChoice)
    spec = _spec(tmp_path / "spec.yaml", "")
    result = CliRunner().invoke(
        scaling_command,
        ["openfold-3", str(spec), "--seeds", "1", "--out", str(tmp_path / "o")],
    )
    assert result.exit_code != 0
    assert "Unknown model 'openfold-3'" in result.output
    assert "foldjet models" in result.output


def test_fold_batch_refuses_an_unknown_ccd_code_before_the_weights(
    tmp_path, monkeypatch
):
    """`ccd_lookup` is opened once for the batch; the codes must be looked up in it."""
    payload = dict(foldjet.protein("AG"), modelSeeds=[0])
    payload["sequences"].append({"ligand": {"id": "B", "ccdCodes": ["ZZZ"]}})
    (tmp_path / "lig.json").write_text(json.dumps(payload))
    result, calls, ran = _batch_run(
        tmp_path, monkeypatch, str(tmp_path / "lig.json"), ccd={"ATP", "HEM"}
    )
    assert result.exit_code == 1
    assert not ran
    assert all(not weights for _model, weights, _ccd in calls)
    with pytest.raises(click.ClickException) as raised:
        _checked_inputs(tmp_path, monkeypatch, ccd={"ATP", "HEM"})
    message = str(raised.value)
    assert "ZZZ" in message
    assert "lig.json" in message  # which of the inputs said it


def test_a_batch_warning_truncates_the_inputs_it_names(capsys, tmp_path: Path):
    from foldjet.runtime.batch.cli import _warn_unfolded_seeds

    dropped = {tmp_path / f"{i}.json": [7] for i in range(5)}
    _warn_unfolded_seeds(dropped, "1", from_option=True)
    error = capsys.readouterr().err
    assert "5 inputs ask" in error
    assert "and 2 more" in error  # three names, then the count
    assert "3.json" not in error


def _fold_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *args: str) -> Any:
    """Run `foldjet fold` as far as the call into `foldjet.predict`, and return it."""
    from click.testing import CliRunner

    from foldjet.cli import app
    from foldjet.models import inference

    seen: list[dict] = []

    def predict(inputs: Any, config: Any = None, **options: Any) -> Any:
        seen.append({"inputs": inputs, "config": config, **options})
        raise SystemExit(0)  # nothing to fold: the call itself is what is checked

    monkeypatch.setattr(inference, "predict", predict)
    monkeypatch.setattr(inference, "provision", lambda *_a, **_k: None)
    monkeypatch.setattr(inference, "check_gpu", lambda device: device)
    monkeypatch.setattr(inference, "validate_ccd_codes", lambda *_a, **_k: None)
    CliRunner().invoke(app, ["fold", "boltz2", *args, "--out", str(tmp_path / "o")])
    return seen


def test_fold_tells_predict_when_a_seed_was_chosen(tmp_path, monkeypatch):
    """Without `seed_given`, a chosen 0 loses to the input's seed with no word said."""
    path = _json_input(tmp_path / "in.json", "in", [7])
    plain = _fold_options(tmp_path, monkeypatch, str(path))
    assert plain  # the call was reached at all
    assert plain[0]["seed_given"] is False  # the file's seed 7 is applied
    chosen = _fold_options(tmp_path, monkeypatch, str(path), "--seed", "3")
    assert chosen[0]["seed_given"] is True
    config = tmp_path / "zero.yaml"
    config.write_text("trunk_seed: 0\ndiffusion_seed: 0\n")
    settled = _fold_options(tmp_path, monkeypatch, str(path), "--config", str(config))
    assert settled[0]["seed_given"] is True  # an explicit 0 is a seed, not a default
    assert settled[0]["config"].trunk_seed == 0


def test_a_spec_is_counted_among_the_inputs_the_msa_warning_names(
    tmp_path, monkeypatch, capsys
):
    """ "1 of 5 inputs has no MSA" counts every input that was checked: a YAML spec
    has no payload to check for chemistry, and used to be left out of the total."""
    _spec(tmp_path / "spec.yaml", "")
    (tmp_path / "bare.json").write_text(json.dumps(foldjet.protein("AGAGAGAGAG")))
    _checked_inputs(tmp_path, monkeypatch)
    warning = capsys.readouterr().err
    assert "of 2 inputs" in warning, warning
    assert "bare.json" in warning


def test_a_list_of_ranges_is_held_in_memory_as_a_whole(tmp_path):
    """Each range of `--seeds` fits, the list does not: the cap is on what the run
    holds, so it is checked after the parts are joined."""
    from foldjet.runtime.scaling import parse_seed_list

    with pytest.raises(ValueError, match="more than the 100000"):
        parse_seed_list("1-99999,100000-199997")
    assert len(parse_seed_list("1-50000,100000-149999")) == 100_000


def test_a_seed_range_folds_in_a_batch_too(tmp_path, monkeypatch):
    """`--seeds 1-4` meant "seed must be an integer" in `fold-batch` while
    `foldjet scaling` read it as a range; both now name the same seeds."""
    from foldjet.runtime.batch.cli import _ints

    assert _ints("1-4") == [1, 2, 3, 4]
    assert _ints("1-2,7,9:10") == [1, 2, 7, (9, 10)]
    with pytest.raises(click.ClickException, match="counts down"):
        _ints("4-1")
    with pytest.raises(click.ClickException, match="more than the 10000"):
        _ints("1-20000")
    with pytest.raises(click.ClickException, match="may appear once"):
        _ints("1-3,2")


def test_a_batch_honours_the_ccd_database_it_was_given(tmp_path, monkeypatch):
    """`--ccd-db` was checked against, then dropped: every worker folded against the
    default database (or died asking for one that was deliberately not fetched)."""
    payload = dict(foldjet.protein("AG"), modelSeeds=[0])
    (tmp_path / "in.json").write_text(json.dumps(payload))
    _result, _calls, ran = _batch_run(
        tmp_path,
        monkeypatch,
        str(tmp_path / "in.json"),
        "--ccd-db",
        str(tmp_path),
        ccd=set(),
    )
    assert ran
    assert ran[0]["ccd_db"] == tmp_path


def test_the_batch_worker_takes_the_ccd_database_as_an_option():
    """The parent passes `--ccd-db`; the worker has to have somewhere to put it."""
    from foldjet.runtime.batch.worker import parser

    options = {
        name
        for action in parser()._actions  # the parser's own options
        for name in action.option_strings
    }
    assert "--ccd-db" in options


def test_a_python_batch_provisions_what_its_workers_load_without(tmp_path, monkeypatch):
    """The workers load with download=False; `predict_batch` never provisioned, so a
    first batch died as "no worker left (respawn limit)" with the reason in a log."""
    from foldjet.models import inference
    from foldjet.runtime import batch as batch_pkg
    from foldjet.runtime.batch import runner

    calls: list[tuple[str, bool, bool]] = []
    monkeypatch.setattr(
        inference,
        "provision",
        lambda model, *, weights, ccd: calls.append((model, weights, ccd)),
    )
    monkeypatch.setattr(runner, "run", lambda *_a, **_k: {})  # the scheduler's summary
    monkeypatch.setattr(runner, "pending", lambda names, _out: list(names))
    (tmp_path / "out").mkdir()
    payload = dict(foldjet.protein("AG"), modelSeeds=[0])
    (tmp_path / "in.json").write_text(json.dumps(payload))
    monkeypatch.setattr(
        batch_pkg, "plan_batch", lambda *_a, **_k: [{"t": "in", "p": "x", "n": 1}]
    )
    batch_pkg.predict_batch(
        tmp_path / "in.json", tmp_path / "out", model="boltz2", seeds=[1]
    )
    assert calls == [("boltz2", True, True)]


def test_a_device_the_machine_does_not_have_stops_before_the_weights(monkeypatch):
    """`--device cuda:9` printed no GPU line, downloaded the weights, then failed
    with "CUDA device index 9 is unavailable", naming no index that does exist."""
    from foldjet import gpu
    from foldjet.models.inference import check_gpu

    cards = [
        SimpleNamespace(index=0, name="H100", arch="sm90", free_gb=80.0),
        SimpleNamespace(index=1, name="H100", arch="sm90", free_gb=80.0),
    ]
    report = SimpleNamespace(
        problem=None,
        gpus=cards,
        best=lambda: cards[0],
        kernels=lambda _gpu: "sm90 CUDA kernels",
    )
    monkeypatch.setattr(gpu, "detect", lambda **_k: report)
    monkeypatch.setattr(gpu, "warn_if_untested", lambda *_a: None)
    with pytest.raises(click.ClickException) as raised:
        check_gpu("cuda:9")
    assert "it has 0, 1" in str(raised.value)
    assert check_gpu("cuda:1") == "cuda:1"


def test_fold_refuses_msa_server_for_a_spec_before_the_weights(tmp_path, monkeypatch):
    """`foldjet fold spec.yaml --msa-server` used to download the weights first and
    refuse inside `add_msas`; `fold-batch` refused the same input straight away."""
    from click.testing import CliRunner

    from foldjet.cli import app
    from foldjet.models import inference

    calls: list[tuple] = []
    monkeypatch.setattr(
        inference,
        "provision",
        lambda model, *, weights, ccd: calls.append((model, weights, ccd)),
    )
    monkeypatch.setattr(inference, "check_gpu", lambda device: device)
    spec = _spec(tmp_path / "spec.yaml", "")
    result = CliRunner().invoke(
        app,
        ["fold", "boltz2", str(spec), "--msa-server", "--out", str(tmp_path / "o")],
    )
    assert result.exit_code != 0
    assert "not YAML specs" in result.output
    assert calls == []  # nothing was fetched


def test_a_name_renames_the_files_of_a_json_input_too(tmp_path):
    """`--name` moved the output directory but left every file named after the
    input, because a JSON input names its files from its own `name` field."""
    from foldjet.models.inference import _named
    from foldjet.runtime.query import read_query

    path = _json_input(tmp_path / "3ptb-smiles.json", "3ptb-smiles", [0])
    named = _named(read_query(path), "trypsin")
    assert named.name == "trypsin"
    assert isinstance(named.source, dict)
    assert named.source["name"] == "trypsin"
    assert named.base_dir == tmp_path  # its own MSA / template paths still resolve
    assert read_query(path).source == path.resolve()  # untouched without --name


def test_a_name_renames_the_files_of_a_spec_too(tmp_path):
    """The same for a YAML spec, whose files follow `spec.name`."""
    from foldjet.models.inference import _named
    from foldjet.runtime.query import read_query

    spec = _spec(tmp_path / "spec.yaml", "")
    named = _named(read_query(spec), "trypsin")
    assert named.name == "trypsin"
    assert named.source.spec.name == "trypsin"


def test_fold_batch_reaches_the_options_that_change_the_model(tmp_path, monkeypatch):
    """--mode / --ref-conformers decide the conventions a release is run under; the
    batch could only get at them by hand-writing a --config."""
    options = {
        name
        for p in fold_batch_command.params
        for name in (*p.opts, *p.secondary_opts)  # --no-download is a secondary opt
    }
    assert {"--mode", "--ref-conformers", "--no-download"} <= options
    payload = dict(foldjet.protein("AG"), modelSeeds=[0])
    (tmp_path / "in.json").write_text(json.dumps(payload))
    _result, _calls, ran = _batch_run(
        tmp_path,
        monkeypatch,
        str(tmp_path / "in.json"),
        "--mode",
        "exact",
        ccd=set(),
    )
    assert ran
    assert ran[0]["config"].mode == "exact"
