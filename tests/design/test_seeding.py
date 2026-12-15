# ruff: noqa: E501, ANN202, S603
"""The seed contract of ``foldjet design`` (docs/guides/DESIGN_SEED.md), as far as it is code.

CPU only, except the one test that proves a captured CUDA graph's random stream
advances on every replay (it skips without a GPU).
"""

import os
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from foldjet.utils import seed as seeding


def test_derive_is_pure_and_in_range():
    a = seeding.derive(7, "sample", 3)
    assert a == seeding.derive(7, "sample", 3)
    assert 0 <= a < seeding.SEED_LIMIT
    assert seeding.derive(7, "sample", 3) != seeding.derive(7, "sample", 4)
    assert seeding.derive(7, "sample", 3) != seeding.derive(8, "sample", 3)
    assert seeding.derive(7) != 7  # the run's own seed is never reused verbatim


def test_derive_keys_are_typed_and_ordered():
    assert seeding.derive(0, 1) != seeding.derive(0, "1")
    assert seeding.derive(0, "a", "b") != seeding.derive(0, "b", "a")
    assert seeding.derive(0, "ab") != seeding.derive(0, "a", "b")
    with pytest.raises(TypeError):
        seeding.derive(0, [1])
    with pytest.raises(TypeError):
        seeding.derive("0")


def test_derive_is_the_same_in_another_process():
    code = "from foldjet.utils import seed as seeding; print(seeding.derive(11, 'sample', 5, 'noise'))"
    values = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": str(salt)},
        ).stdout
        for salt in (0, 1, 12345)
    }
    assert len(values) == 1  # not Python's salted hash()
    assert values == {f"{seeding.derive(11, 'sample', 5, 'noise')}\n"}


def _draws():
    return (
        random.random(),
        float(np.random.random()),
        float(torch.rand(())),
    )


def test_seed_everything_sets_every_family():
    seeding.seed_all(5)
    first = _draws()
    seeding.seed_all(5)
    assert _draws() == first
    seeding.seed_all(6)
    assert _draws() != first


def test_fork_rng_restores_every_family():
    seeding.seed_all(9)
    expected = _draws()
    seeding.seed_all(9)
    with seeding.seed_context(None, isolate=True):
        for _ in range(17):  # a build that throws weights away
            torch.randn(1000)
            np.random.random(100)
            random.random()
    assert _draws() == expected


def test_fork_rng_with_a_seed_is_reproducible_and_leaves_the_outside_alone():
    seeding.seed_all(1)
    expected = _draws()
    seeding.seed_all(1)
    with seeding.seed_context(123):
        inside_a = _draws()
    with seeding.seed_context(123):
        inside_b = _draws()
    assert inside_a == inside_b
    assert _draws() == expected  # neither block moved the outer stream


def test_construction_does_not_consume_the_seeded_stream():
    def build(extra):
        with seeding.seed_context(None, isolate=True):
            return torch.nn.Linear(
                8 + extra, 8
            )  # draws a size-dependent number of weights

    runs = []
    for extra in (0, 64):
        seeding.seed_all(3)
        build(extra)
        runs.append(float(torch.rand(())))
    assert runs[0] == runs[1]


def test_sample_noise_row_does_not_depend_on_the_batch():
    shape = (5, 3)
    one = seeding.sample_noise(0, [0], shape)
    sixteen = seeding.sample_noise(0, range(16), shape)
    assert one.shape == (1, 5, 3)
    assert torch.equal(one[0], sixteen[0])
    assert torch.equal(seeding.sample_noise(0, [7], shape)[0], sixteen[7])
    assert not torch.equal(sixteen[0], sixteen[1])
    assert not torch.equal(sixteen[0], seeding.sample_noise(1, [0], shape)[0])


def test_sample_noise_streams_are_independent():
    a = seeding.sample_noise(0, [0], (4,), stream="noise")
    b = seeding.sample_noise(0, [0], (4,), stream="augment")
    assert not torch.equal(a, b)


def test_sample_generator_matches_sample_seed():
    g = seeding.sample_generator(4, 2)
    h = torch.Generator().manual_seed(seeding.sample_seed(4, 2))
    assert torch.equal(torch.rand(3, generator=g), torch.rand(3, generator=h))


def test_deterministic_restores_the_flags():
    before = torch.are_deterministic_algorithms_enabled()
    with seeding.seed_context(None, deterministic=True):
        assert torch.are_deterministic_algorithms_enabled()
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"]
    assert torch.are_deterministic_algorithms_enabled() == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_captured_graphs_random_stream_advances_per_replay_and_reseeding_restarts_it():
    """The stream of a graph's random op is not frozen at capture.

    Each replay draws fresh numbers (the generator's Philox offset moves by what the
    graph consumed), and ``seed_everything`` after the capture restarts the sequence.
    So: seed once per run and the k-th replay is a function of the seed and k; to make
    a replay a function of the sample alone, seed before it (``sample_seed``).
    """
    x = torch.zeros(4096, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        x.copy_(torch.rand(4096, device="cuda"))  # warm up outside the capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x.copy_(torch.rand(4096, device="cuda"))

    seeding.seed_all(42)
    graph.replay()
    first = x.clone()
    graph.replay()
    second = x.clone()
    graph.replay()
    third = x.clone()
    assert not torch.equal(first, second)  # advances per replay
    assert not torch.equal(second, third)

    seeding.seed_all(42)  # after the capture
    graph.replay()
    assert torch.equal(x, first)  # the sequence restarts
    graph.replay()
    assert torch.equal(x, second)

    seeding.seed_all(43)
    graph.replay()
    assert not torch.equal(x, first)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fork_rng_restores_the_cuda_stream():
    seeding.seed_all(8)
    expected = torch.rand(8, device="cuda")
    seeding.seed_all(8)
    with seeding.seed_context(None, isolate=True):
        torch.rand(10_000, device="cuda")
    assert torch.equal(torch.rand(8, device="cuda"), expected)


def test_sample_gumbel_is_per_sample_and_draws_the_softmax():
    one = seeding.sample_gumbel(0, [0], (6, 4))
    many = seeding.sample_gumbel(0, range(8), (6, 4))
    assert torch.equal(one[0], many[0])
    assert torch.isfinite(many).all()
    logits = torch.tensor([2.0, 0.0, -1.0, 1.0])
    noise = seeding.sample_gumbel(1, range(40_000), (4,))
    drawn = (logits + noise).argmax(dim=-1)
    frequency = torch.bincount(drawn, minlength=4) / drawn.numel()
    assert torch.allclose(frequency, logits.softmax(-1), atol=0.01)


def test_seeded_default_rng_makes_an_entropy_call_reproducible_and_restores():
    original = np.random.default_rng
    runs = []
    for _ in range(2):
        with seeding.seeded_default_rng(5):
            runs.append([float(np.random.default_rng(None).random()) for _ in range(3)])
    assert runs[0] == runs[1]
    assert len(set(runs[0])) == 3  # successive calls are different streams
    assert np.random.default_rng is original
    with seeding.seeded_default_rng(6):
        assert float(np.random.default_rng(None).random()) != runs[0][0]
        # a call that names its own seed is left alone
        assert float(np.random.default_rng(1).random()) == float(original(1).random())
    assert float(np.random.default_rng(None).random()) != float(np.random.default_rng(None).random())


def test_sample_generator_stream_is_the_one_sample_noise_reads():
    g = seeding.sample_generator(4, 2, stream="noise")
    row = seeding.sample_noise(4, [2], (5,), stream="noise")[0]
    assert torch.equal(torch.randn(5, generator=g), row)
    other = seeding.sample_generator(4, 2, stream="order")
    assert not torch.equal(torch.randn(5, generator=other), row)
