"""The shared bases of the generative models (``foldjet.design.generation.sampler_base`` / ``sequence_base``). CPU only."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from foldjet.design.generation import sampler_base, sequence_base
from foldjet.design.generation.native import GeneratedDesign


def test_round_up_is_the_one_bucket_rounding() -> None:
    assert [sampler_base.round_up(n) for n in (1, 63, 64, 65, 128, 129)] == [
        64,
        64,
        64,
        128,
        128,
        192,
    ]
    assert sampler_base.round_up(9, 8) == 16
    assert sequence_base.round_up is sampler_base.round_up
    assert sequence_base.BUCKET == sampler_base.BUCKET == 64


def test_the_plan_is_sorted_by_bucket_and_independent_of_the_other_designs() -> None:
    plan = sampler_base.plan_designs(
        num_designs=8,
        seed=3,
        binder_min_len=40,
        binder_max_len=140,
        target_len=30,
        bucket_size=64,
    )
    assert [p[0] for p in plan] == sorted(p[0] for p in plan)
    assert {p[0] % 64 for p in plan} == {0}
    again = sampler_base.plan_designs(
        num_designs=3,
        seed=3,
        binder_min_len=40,
        binder_max_len=140,
        target_len=30,
        bucket_size=64,
    )
    by_index = {index: binder for _, index, binder in plan}
    assert all(
        by_index[index] == binder for _, index, binder in again
    )  # design i does not depend on how many follow it
    groups = sampler_base.group_by_bucket(plan)
    assert sorted(i for idxs in groups.values() for i in idxs) == list(range(8))


def test_a_sample_stream_is_a_function_of_seed_and_index_only() -> None:
    a = sampler_base.sample_streams(5, [0, 1, 2], "cpu", "noise")
    b = sampler_base.sample_streams(5, [2], "cpu", "noise")
    assert torch.equal(torch.randn(4, generator=a[2]), torch.randn(4, generator=b[0]))
    other = sampler_base.sample_streams(5, [2], "cpu", "other")
    assert not torch.equal(
        torch.randn(4, generator=other[0]),
        torch.randn(
            4, generator=sampler_base.sample_streams(5, [2], "cpu", "noise")[0]
        ),
    )


def test_the_step_loop_runs_the_body_once_per_step_without_a_card() -> None:
    state = torch.zeros(())

    def body() -> None:
        state.add_(1)

    loop = sampler_base.StepGraph(body, device=torch.device("cpu"))
    assert not loop.enabled
    loop.run(7)
    assert float(state) == 7.0
    assert not loop.captured


def test_the_backend_line_is_said_once_and_names_triton(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sampler_base.forget_announcements()
    sampler_base.announce_backends("demo", ["A", "B"], "cuda", detail="engine blocks")
    sampler_base.announce_backends("demo", ["A", "B"], "cuda", detail="engine blocks")
    sampler_base.announce_backends(
        "demo",
        {"A": "triton", "B": "cuda"},
        detail="engine blocks",
        triton_detail="blocks",
    )
    lines = capsys.readouterr().err.splitlines()
    assert lines == [
        "demo: backends: A=cuda, B=cuda (engine blocks; Triton: none)",
        "demo: backends: A=triton, B=cuda (engine blocks; Triton: blocks)",
    ]
    sampler_base.forget_announcements()


def test_a_connector_context_is_announced_after_it_connected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import contextlib

    sampler_base.forget_announcements()

    @contextlib.contextmanager
    def connect():
        yield {"transformer": 4, "conditioning": 0}

    with sampler_base.announced(
        "demo", connect(), lambda: "cuda", detail="engine blocks"
    ) as moved:
        assert moved == {"transformer": 4, "conditioning": 0}
    assert (
        capsys.readouterr().err
        == "demo: backends: transformer=cuda, conditioning=cuda (engine blocks; Triton: none)\n"
    )
    sampler_base.forget_announcements()


def test_timed_says_what_it_timed(capsys: pytest.CaptureFixture[str]) -> None:
    with sampler_base.timed("demo", "designs 0-3"):
        pass
    err = capsys.readouterr().err
    assert err.startswith("demo: designs 0-3 in ") and err.endswith(" s\n")


def test_the_writer_writes_every_design_and_returns_the_paths_in_order(
    tmp_path,
) -> None:
    designs = [
        GeneratedDesign(
            design_id=f"d{i}",
            coords_ca=np.arange(9, dtype=np.float32).reshape(3, 3) + i,
            sequence="AGS",
        )
        for i in range(3)
    ]
    with sampler_base.DesignWriter() as writer:
        for design in designs:
            writer.submit(design, tmp_path / f"{design.design_id}.cif")
        paths = writer.paths()
    assert [p.name for p in paths] == ["d0.cif", "d1.cif", "d2.cif"]
    assert all(p.read_text().startswith(f"data_{p.stem}") for p in paths)


def test_fasta_is_header_then_sequence_and_the_mpnn_layout_is_unchanged() -> None:
    assert (
        sequence_base.fasta_text([("a, T=0.1", "MK"), ("b", "GG")])
        == ">a, T=0.1\nMK\n>b\nGG\n"
    )
    assert sequence_base.fasta_text([]) == ""


def test_a_temperature_must_be_positive() -> None:
    sequence_base.require_positive_temperature(0.1)
    with pytest.raises(ValueError, match="needs a positive one"):
        sequence_base.require_positive_temperature(0.0)
    with pytest.raises(ValueError, match=r"^x: temperature -1"):
        sequence_base.require_positive_temperature(-1, name="x")
