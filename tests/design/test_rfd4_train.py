"""RFD4 training: the command line, and (with data) the loss curve of each trunk mode."""

import csv
import os
import subprocess
import sys

import pytest

rfd4_train = pytest.importorskip("foldjet.design.rfd4_train")

WEIGHTS = os.environ.get("FOLDJET_RFD4_WEIGHTS")
#: a directory that holds upstream's ``test_dataset/``
DATA = os.environ.get("FOLDJET_RFD4_DATA")


def test_arguments_name_the_weights_and_let_overrides_win(tmp_path):
    argv = rfd4_train.arguments(
        tmp_path / "w",
        tmp_path / "out",
        experiment=rfd4_train.TUTORIAL,
        overrides=["opt.lr=0.0"],
    )
    assert argv[0] == "rfd4-train"
    assert f"experiment={rfd4_train.TUTORIAL}" in argv
    assert argv[-1] == "opt.lr=0.0"


def _losses(out, *options, overrides=()):
    command = [
        *(sys.executable, "-m", "foldjet.cli", "design", "train"),
        *("--weights", WEIGHTS, "--data", DATA, "--out", str(out), *options),
    ]
    for override in (
        "++nolog=true",
        "++opt.limit_val_batches=0",
        "++opt.num_sanity_val_steps=0",
        "++log.log_every_n_steps=1",
        "opt.steps_per_epoch=5",
        "opt.max_epochs=1",
        # fixed weights: every mode then sees the same model at every step
        "opt.lr=0.0",
        *overrides,
    ):
        command += ["--set", override]
    subprocess.run(command, check=True, cwd=out.parent)
    with next(out.rglob("metrics.csv")).open(newline="") as handle:
        rows = csv.DictReader(handle)
        return [float(r["train/loss_step"]) for r in rows if r["train/loss_step"]]


@pytest.mark.skipif(not (WEIGHTS and DATA), reason="needs the weights and the data")
def test_engine_training_follows_upstream(tmp_path):
    """Same examples, flow times and noise in all three modes, and the same loss."""
    upstream = _losses(tmp_path / "off", "--engine", "off", "--no-graph")
    eager = _losses(tmp_path / "eager", "--no-graph")
    graph = _losses(tmp_path / "graph")
    assert len(upstream) == 5
    # bf16 rounding, and the engine's own attention kernels
    assert eager == pytest.approx(upstream, rel=5e-3)
    assert graph == pytest.approx(eager, rel=1e-4)


@pytest.mark.skipif(not (WEIGHTS and DATA), reason="needs the weights and the data")
def test_graphs_follow_recycling_noise_candidates_and_checkpointing(tmp_path):
    """What changes a graph from step to step: the recycle depth and its condition."""
    overrides = (
        "++training.exploration_k=4",
        "++training.n_recycle_max=3",
        "dataloaders.batch_size=8",
        "++hf_bundle_overrides.nn.checkpointing=low",
    )
    options = ("--engine", "off", "--no-graph")
    upstream = _losses(tmp_path / "off", *options, overrides=overrides)
    graph = _losses(tmp_path / "graph", overrides=overrides)
    assert graph == pytest.approx(upstream, rel=5e-3)
