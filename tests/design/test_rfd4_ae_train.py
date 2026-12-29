"""RFD4 autoencoder training: the command line."""

import pytest

rfd4_ae_train = pytest.importorskip("foldjet.design.models.rfd4.ae_train")


def test_arguments_name_the_checkpoint_and_let_overrides_win(tmp_path):
    argv = rfd4_ae_train.arguments(
        tmp_path / "w", tmp_path / "out", overrides=["opt.lr=0.0"]
    )
    assert argv[0] == "rfd4-train-ae"
    assert any(
        (
            a.startswith("pretrain_ckpt_path=")
            and a.endswith("rfd4_proteina_ae-ema.ckpt'")
        )
        or a.endswith("rfd4_proteina_ae-ema.ckpt")
        for a in argv
    )
    assert "+single=true" in argv
    assert argv[-1] == "opt.lr=0.0"


def test_a_named_experiment_replaces_the_tutorial_overrides(tmp_path):
    argv = rfd4_ae_train.arguments(tmp_path / "w", tmp_path / "out", experiment="sota")
    assert "experiment_ae=sota" in argv
    assert not any("test_dataset" in a for a in argv)


class _Logged:
    """A stand-in for the module: the step counter and a recorder of ``log``."""

    def __init__(self, step):
        self.global_step = step
        self.rows = {}

    def log(self, name, value, **kwargs):
        assert kwargs["on_step"] and kwargs["on_epoch"]
        self.rows[name] = value

    def log_tensor_statistics(self, **kwargs):  # the upstream path: must not be taken
        raise AssertionError("upstream path")


def test_the_logged_statistics_are_the_masked_ones_without_a_host_read():
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    v = torch.randn(3, 17, 5, generator=generator) * 3 + 1
    mask = torch.rand(3, 17, generator=generator) > 0.3
    model = _Logged(100)
    rfd4_ae_train._log_statistics(
        model, bs=3, v=v, log_prefix="train_x", mask=mask, histogram_every_n=5000
    )
    picked = v[mask].flatten().double()
    reference = {
        "max": picked.max(),
        "min": picked.min(),
        "mean": picked.mean(),
        "median": v[mask]
        .flatten()
        .median()
        .double(),  # torch's lower median, as upstream
        "std": picked.std(),
    }
    assert set(model.rows) == {f"train_x/{k}" for k in reference}
    for key, want in reference.items():
        got = model.rows[f"train_x/{key}"].double()
        assert abs(got - want) <= 1e-6 * max(1.0, abs(float(want))), key
    # max, min, median are selections: exact
    picked32 = v[mask].flatten()
    assert model.rows["train_x/max"] == picked32.max()
    assert model.rows["train_x/min"] == picked32.min()
    assert model.rows["train_x/median"] == picked32.median()


def test_only_every_50th_step_logs_and_a_histogram_step_is_upstream_s():
    torch = pytest.importorskip("torch")
    v, mask = torch.ones(1, 2, 3), torch.ones(1, 2, dtype=torch.bool)
    model = _Logged(7)
    rfd4_ae_train._log_statistics(model, bs=1, v=v, log_prefix="train_x", mask=mask)
    assert not model.rows
    model.global_step = 5000
    with pytest.raises(AssertionError, match="upstream path"):
        rfd4_ae_train._log_statistics(
            model, bs=1, v=v, log_prefix="train_x", mask=mask, histogram_every_n=5000
        )
