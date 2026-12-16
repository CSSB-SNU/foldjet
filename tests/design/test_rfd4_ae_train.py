"""RFD4 autoencoder training: the command line."""

import pytest

rfd4_ae_train = pytest.importorskip("foldjet.design.rfd4.ae_train")


def test_arguments_name_the_checkpoint_and_let_overrides_win(tmp_path):
    argv = rfd4_ae_train.arguments(tmp_path / "w", tmp_path / "out", overrides=["opt.lr=0.0"])
    assert argv[0] == "rfd4-train-ae"
    assert any(a.startswith("pretrain_ckpt_path=") and a.endswith("rfd4_proteina_ae-ema.ckpt'") or a.endswith("rfd4_proteina_ae-ema.ckpt") for a in argv)
    assert "+single=true" in argv
    assert argv[-1] == "opt.lr=0.0"


def test_a_named_experiment_replaces_the_tutorial_overrides(tmp_path):
    argv = rfd4_ae_train.arguments(tmp_path / "w", tmp_path / "out", experiment="sota")
    assert "experiment_ae=sota" in argv
    assert not any("test_dataset" in a for a in argv)
