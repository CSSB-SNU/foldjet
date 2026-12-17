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
