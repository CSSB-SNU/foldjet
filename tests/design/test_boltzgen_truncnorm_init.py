"""BoltzGen training's threaded ``truncnorm`` gives every initial weight value the serial ``scipy.stats.truncnorm.rvs`` gives (same draws of
NumPy's global ``RandomState``, same quantiles), so a model built under it is the model built without it."""

import numpy as np
import pytest
from scipy.stats import truncnorm

from foldjet.models.design.models.boltzgen import train as t


@pytest.mark.parametrize(
    "size", [3 * t.TRUNCNORM_CHUNK + 12345, 2 * t.TRUNCNORM_CHUNK, 1000]
)
@pytest.mark.parametrize("std", [0.02, 0.5])
def test_threaded_rvs_equals_serial_rvs(size, std):
    threaded = t._ThreadedTruncnorm(truncnorm, workers=4)
    np.random.seed(7)
    serial = truncnorm.rvs(a=-2, b=2, loc=0, scale=std, size=size)
    after_serial = np.random.random()
    np.random.seed(7)
    fast = threaded.rvs(a=-2, b=2, loc=0, scale=std, size=size)
    assert np.array_equal(serial, fast)
    assert np.random.random() == after_serial


def test_other_calls_are_the_real_rvs_and_attributes_pass_through():
    threaded = t._ThreadedTruncnorm(truncnorm, workers=4)
    rng = np.random.RandomState(3)
    assert np.array_equal(
        threaded.rvs(a=-2, b=2, size=10, random_state=rng),
        truncnorm.rvs(a=-2, b=2, size=10, random_state=np.random.RandomState(3)),
    )
    assert threaded.std(a=-2, b=2, loc=0, scale=1) == truncnorm.std(
        a=-2, b=2, loc=0, scale=1
    )


def test_upstream_init_is_unchanged_under_the_context():
    initialize = pytest.importorskip("boltzgen.model.layers.initialize")
    import torch

    def build() -> torch.Tensor:
        np.random.seed(1)
        w = torch.empty(2048, 1536)  # 3 M values: threaded
        initialize.lecun_normal_init_(w)
        return w

    serial = build()
    with t._threaded_trunc_normal_init():
        assert isinstance(initialize.truncnorm, t._ThreadedTruncnorm)
        fast = build()
    assert initialize.truncnorm is truncnorm or not isinstance(
        initialize.truncnorm, t._ThreadedTruncnorm
    )
    assert torch.equal(serial, fast)
