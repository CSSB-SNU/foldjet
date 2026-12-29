"""RFD4 training data and logging replacements give upstream's results."""

import contextlib

import numpy as np
import pytest

rfd4_data = pytest.importorskip("foldjet.design.models.rfd4.data")


def _starts(rng, n, segments):
    cuts = np.sort(rng.choice(np.arange(1, n), size=segments - 1, replace=False))
    return np.concatenate(([0], cuts, [n]))


def _cases(rng):
    n = 400
    starts = _starts(rng, n, 120)
    lengths = np.diff(starts)
    ints = np.repeat(rng.integers(0, 5, len(lengths)), lengths)
    ints[rng.choice(n, 10, replace=False)] += 1  # some segments break
    floats = ints.astype(np.float64)
    floats[rng.choice(n, 40, replace=False)] = np.nan  # NaN segments, mixed ones
    floats[starts[3] : starts[4]] = np.nan
    strings = np.array([f"r{v}" for v in ints])
    objects = strings.astype(object)
    bools = ints > 2
    vectors = np.stack([floats, floats * 2], axis=1)
    vectors[starts[5]] = [0.0, -0.0]
    return starts, [ints, floats, strings, objects, bools, vectors, -0.0 * np.ones(n)]


def test_segments_uniform_is_upstreams_check():
    invariants = pytest.importorskip("rfproteina.transforms.invariants")
    rng = np.random.default_rng(0)
    for _ in range(5):
        starts, arrays = _cases(rng)
        for values in arrays:
            expected = np.asarray(
                invariants.apply_segment_wise(
                    starts, values, invariants._segment_has_one_value
                ),
                dtype=bool,
            )
            got = rfd4_data.segments_uniform(starts, values)
            assert got is not None
            np.testing.assert_array_equal(got, expected)
    # one segment per entry, and a start past zero
    values = np.arange(10.0)
    np.testing.assert_array_equal(
        rfd4_data.segments_uniform(np.arange(11), values), np.ones(10, bool)
    )
    assert (
        rfd4_data.segments_uniform(np.array([2, 5, 5, 9]), values) is None
    )  # empty segment: upstream's


def test_one_main_thread_while_training_then_restored():
    from foldjet.config import scoped_config

    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    with rfd4_data.fast_data_pipeline():
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == before
    with (
        scoped_config({"design.rfd4.fast_data": False}),
        rfd4_data.fast_data_pipeline(),
    ):
        assert torch.get_num_threads() == before


def test_patched_segment_wise_falls_back_and_restores():
    invariants = pytest.importorskip("rfproteina.transforms.invariants")
    upstream = invariants.apply_segment_wise
    rng = np.random.default_rng(1)
    starts, arrays = _cases(rng)
    with rfd4_data.fast_data_pipeline():
        patched = invariants.apply_segment_wise
        assert patched is not upstream
        for values in arrays:
            np.testing.assert_array_equal(
                np.asarray(
                    patched(starts, values, invariants._segment_has_one_value),
                    dtype=bool,
                ),
                np.asarray(
                    upstream(starts, values, invariants._segment_has_one_value),
                    dtype=bool,
                ),
            )
        bools = arrays[4]
        np.testing.assert_array_equal(
            np.asarray(patched(starts, bools, np.any), dtype=bool),
            np.asarray(upstream(starts, bools, np.any), dtype=bool),
        )
        np.testing.assert_array_equal(  # any other function: upstream's
            patched(starts, arrays[1], np.nanmax),
            upstream(starts, arrays[1], np.nanmax),
        )
    assert invariants.apply_segment_wise is upstream


def test_parse_cache_switched_on_only_with_a_directory(monkeypatch):
    cif = pytest.importorskip("atomworks.ml.datasets.loaders.cif")
    from atomworks.io.config import ParseConfig

    resolve = cif._resolve_parse_config
    with rfd4_data.fast_data_pipeline():
        on = cif._resolve_parse_config(ParseConfig(cache_dir="/tmp/x"), "1", "a.cif")
        off = cif._resolve_parse_config(ParseConfig(cache_dir=None), "1", "a.cif")
    assert on.save_to_cache and on.load_from_cache
    assert not (off.save_to_cache or off.load_from_cache)
    assert cif._resolve_parse_config is resolve
    from foldjet.config import scoped_config

    with (
        scoped_config({"design.rfd4.parse_cache": False}),
        rfd4_data.fast_data_pipeline(),
    ):
        kept = cif._resolve_parse_config(ParseConfig(cache_dir="/tmp/x"), "1", "a.cif")
    assert not (kept.save_to_cache or kept.load_from_cache)


class _Recorder:
    def __init__(self):
        self.calls = []

    def log_metrics(self, metrics, step):
        self.calls.append((step, dict(metrics)))

    def save(self):
        pass


class _Trainer:
    def __init__(self):
        self.loggers = [_Recorder()]
        self.training = True
        self.current_epoch = 0

        class _Epoch:
            _batches_that_stepped = 0

        class _Fit:
            epoch_loop = _Epoch()

        self.fit_loop = _Fit()


def _connector(trainer):
    from lightning.pytorch.trainer.connectors.logger_connector.logger_connector import (
        _LoggerConnector,
    )

    connector = _LoggerConnector.__new__(_LoggerConnector)
    connector.trainer = trainer
    connector._logged_metrics = {}
    return connector


def test_deferred_logging_writes_every_interval_with_its_step():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning.pytorch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    rfd4_train = pytest.importorskip("foldjet.design.models.rfd4.train")

    def run(deferred):
        trainer = _Trainer()
        connector = _connector(trainer)
        context = (
            rfd4_train._deferred_logging() if deferred else contextlib.nullcontext()
        )
        with context:
            for step in (10, 20, 30):
                trainer.fit_loop.epoch_loop._batches_that_stepped = step
                loss = torch.tensor(step / 7, device="cuda")
                connector.log_metrics({"loss": loss, "lr": 0.5, "n": torch.tensor(3)})
            if deferred:
                assert len(trainer.loggers[0].calls) == 2  # the last interval waits
            trainer.training = False
            connector.log_metrics({"val": torch.tensor(1.5, device="cuda")}, step=31)
        return trainer.loggers[0].calls

    assert run(deferred=True) == run(deferred=False)
