"""Small usability guarantees: version, YAML defaults, batch flags, CCD setup."""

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


def test_a_count_free_input_samples_five_structures():
    from foldjet.api import DEFAULT_SAMPLES

    assert DEFAULT_SAMPLES == 5


def test_the_seeds_an_input_asks_for_are_read():
    from foldjet.api import input_seeds

    assert input_seeds({"modelSeeds": [7]}) == [7]
    assert input_seeds({"modelSeeds": ["3", 4]}) == [3, 4]
    assert input_seeds({}) == []
    assert input_seeds(None) == []


def test_several_seeds_point_at_fold_batch():
    from foldjet.api import many_seeds_error

    message = str(many_seeds_error([1, 2, 3]))
    assert "fold-batch" in message
    assert "--seeds 1, 2, 3" in message


def test_a_seed_the_input_names_and_seed_zero_ask_which_was_meant():
    import click
    import pytest

    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    arguments = FoldArguments(model="af3", query="x.json", seed=0)
    with pytest.raises(click.UsageError, match="--seed 7"):
        settle_seed(arguments, {"modelSeeds": [7]})


def test_several_seeds_stop_a_single_fold():
    import click
    import pytest

    from foldjet.models.inference import settle_seed
    from foldjet.models.io.options import FoldArguments

    arguments = FoldArguments(model="af3", query="x.json")
    with pytest.raises(click.ClickException, match="fold-batch"):
        settle_seed(arguments, {"modelSeeds": [1, 2]})


def test_a_server_job_file_is_recognised():
    from foldjet.inputs import is_server_json

    assert is_server_json([{"name": "j", "sequences": [{"proteinChain": {}}]}])
    assert is_server_json({"dialect": "alphafoldserver", "sequences": []})
    assert not is_server_json(
        {"dialect": "alphafold3", "sequences": [{"protein": {"id": "A"}}]}
    )


def test_a_server_job_file_is_refused_with_the_formats_foldjet_reads():
    import pytest

    from foldjet.inputs import InputError, normalize_payload

    job = [{"name": "j", "modelSeeds": [1], "sequences": [{"proteinChain": {}}]}]
    with pytest.raises(InputError, match="alphafoldserver"):
        normalize_payload(job)


def test_a_missing_kernel_wheel_names_the_extra_that_installs_it():
    from foldjet.gpu import KERNEL_EXTRA, PREBUILT_CUDA, _without_wheel

    assert KERNEL_EXTRA["sm90"] == "h100"
    message = _without_wheel("sm90", PREBUILT_CUDA)
    assert "foldjet-engine[h100]" in message
    assert "fetched on first use" in message


def test_a_turned_off_download_says_the_kernels_are_compiled(monkeypatch):
    from foldjet.gpu import PREBUILT_CUDA, _without_wheel

    monkeypatch.setenv("FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD", "1")
    message = _without_wheel("sm90", PREBUILT_CUDA)
    assert "compiled on first use" in message
    assert "nvcc" in message
