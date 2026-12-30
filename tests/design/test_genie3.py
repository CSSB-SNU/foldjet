"""Genie 3 native sampler: checkpoint reader, geometry, schedule, padding invariance (random weights; no release weights needed)."""

from __future__ import annotations

import os
import pickle

import pytest
import torch

genie3 = pytest.importorskip("foldjet.models.design.models.genie3")
from foldjet.models.design.models.genie3 import checkpoint
from foldjet.models.design.models.genie3 import model as gm
from foldjet.models.design.models.genie3 import sampler as gs


class _Evil:
    def __reduce__(self):  # a checkpoint that would run a command when unpickled
        return (os.system, ("touch genie3_pwned",))


def test_checkpoint_reader_does_not_execute_pickled_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = torch.arange(6.0).reshape(2, 3)
    torch.save(
        {
            "state_dict": {"model._orig_mod.pair_feature_net.linear_zi.weight": w},
            "evil": _Evil(),
        },
        tmp_path / "step=7.ckpt",
        pickle_protocol=pickle.HIGHEST_PROTOCOL,
    )
    ckpt, config = checkpoint.find_checkpoint(tmp_path)
    assert ckpt.name == "step=7.ckpt"
    assert config is None
    state = checkpoint.read_state_dict(ckpt)
    assert not (tmp_path / "genie3_pwned").exists()
    assert list(state) == ["pair_feature_net.linear_zi.weight"]
    torch.testing.assert_close(state["pair_feature_net.linear_zi.weight"], w)
    assert checkpoint.variant_of(state) == "v1"
    assert (
        checkpoint.variant_of({"pair_feature_net.linear_s_p_i.weight": w}) == "legacy"
    )


def test_find_checkpoint_takes_the_highest_step(tmp_path):
    for n in (5, 20, 3):
        (tmp_path / f"step={n}.ckpt").write_bytes(b"")
    assert checkpoint.find_checkpoint(tmp_path)[0].name == "step=20.ckpt"


def _random_rotations(n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    q = torch.nn.functional.normalize(
        torch.randn(n, 4, generator=g, dtype=torch.float64), dim=-1
    )
    return gm.quat_to_rot(q)


def test_rot_to_quat_round_trips_with_nonnegative_w():
    r = _random_rotations(500)
    q = gm.rot_to_quat(r)
    assert bool((q[..., 0] >= 0).all())
    torch.testing.assert_close(gm.quat_to_rot(q), r, atol=1e-10, rtol=0)


@pytest.mark.parametrize("legacy", [False, True])
def test_pair_quaternion_modes_agree_up_to_sign(legacy):
    r = _random_rotations(24)[None]
    canon = gm.pair_quaternion(r, legacy=legacy, sign="canonical")
    ref = gm.pair_quaternion(r, legacy=legacy, sign="eigh")
    assert bool((canon[..., 0] >= 0).all())
    # the same rotation: the quadratic form does not see the overall sign
    torch.testing.assert_close(
        gm.quat_to_rot(canon), gm.quat_to_rot(ref), atol=1e-9, rtol=0
    )
    assert bool(
        ((canon - ref).abs().amax(-1) < 1e-9)
        .logical_or((canon + ref).abs().amax(-1) < 1e-9)
        .all()
    )


def test_distance_bins_is_the_nearest_bin_centre():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 40, 3, generator=g) * 12
    got = gm.distance_bins(x, 0.0, 32.0, 65)
    d = torch.cdist(x, x)
    centres = torch.linspace(0, 32, 65)
    want = (d[..., None] - centres).abs().argmin(-1)
    assert bool((got == want).all())


def test_cosine_schedule_and_ddim_tables():
    b = gs.betas(1000, "cpu")
    assert b.shape == (1001,)
    assert b[0] == 0 and float(b.max()) <= 0.999 and bool((b[1:] > 0).all())
    cfg = gs.DDIMConfig()
    assert (cfg.step_size, cfg.steps) == (10, 100)
    t = gs.make_tables(cfg, "cpu")
    assert (
        t.timestep_index[0] == 991
        and t.timestep_index[-1] == 1
        and t.timestep_index.shape == (100,)
    )
    # the last step returns x0: no direction, no noise, a unit next-alpha
    assert (
        float(t.direction[-1]) == 0
        and float(t.noise[-1]) == 0
        and float(t.next_sqrt_abar[-1]) == 1
    )
    assert bool((t.noise[:-1] > 0).all())
    assert bool((t.direction[:-1] > 0).all())
    # eta = 0 is deterministic DDIM
    t0 = gs.make_tables(gs.DDIMConfig(eta=0.0), "cpu")
    assert float(t0.noise.abs().max()) == 0


def test_unconditional_frame_indices_borrow_the_neighbour_at_the_ends():
    c, left, right = gm.unconditional_indices(6, 8, "cpu")
    assert c.tolist() == [1, 1, 2, 3, 4, 4, 0, 0]
    assert left.tolist() == [0, 0, 1, 2, 3, 3, 0, 0]
    assert right.tolist() == [2, 2, 3, 4, 5, 5, 0, 0]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the engine's fused IPA is a CUDA kernel"
)
@pytest.mark.parametrize("variant", ["v1", "legacy"])
def test_padding_does_not_change_a_design(variant):
    from foldjet.runtime.utils import seed as seeding

    seeding.seed_all(0)
    dev = torch.device("cuda")
    cfg = gm.Genie3Config.named(variant)
    m = gm.Genie3Denoiser(cfg, dev, "fp32", "canonical").to(dev).eval()
    g = torch.Generator(device=dev).manual_seed(5)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, device=dev, generator=g) * 0.05)
        m.prepare()
    length = 50
    x = torch.randn(1, 128, 3, device=dev, generator=g) * 10
    outs = []
    for n in (64, 128):
        st = gm.build_static(m, [length], n, dev)
        xin = x[:, :n].clone()
        xin[:, length:] = 0
        with torch.no_grad():
            outs.append(m(st, xin, torch.tensor(300, device=dev))[0, :length])
    torch.testing.assert_close(outs[0], outs[1], atol=2e-3, rtol=1e-4)


def test_model_is_registered_as_native_with_terms():
    from foldjet.models.design.generation import native
    from foldjet.models.design.shared import terms

    assert "genie3" in native.NATIVE_MODELS
    assert terms.REGISTRY["genie3"].accept_required is False


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _random_denoiser(precision: str, dev: torch.device):
    from foldjet.runtime.utils import seed as seeding

    seeding.seed_all(0)
    m = (
        gm.Genie3Denoiser(gm.Genie3Config.named("v1"), dev, precision, "canonical")
        .to(dev)
        .eval()
    )
    g = torch.Generator(device=dev).manual_seed(5)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, device=dev, generator=g) * 0.05)
        m.prepare()
    return m


def test_precision_is_validated():
    with pytest.raises(ValueError, match="precision"):
        gm._Engine("cpu", "fp8")


@pytest.mark.skipif(
    not _h100(),
    reason="the engine's AlphaFold 2 TriMul / transition kernels are H100 (sm_90a)",
)
def test_bf16_pair_stack_matches_fp32_and_lean_glue_is_identical():
    """bf16 operands + fp32 stream: close to the fp32 reference statements; the fused stream add and the lean glue (no pair-mask multiply, one contiguous
    latent pair) change nothing on the valid tokens; a masked tail (the batched TriMul kernel needs L % 8 == 0: 10 global + 64 = 74 -> 80) neither."""
    dev = torch.device("cuda")
    length, n = 50, 64
    ref = _random_denoiser("fp32", dev)
    fast = _random_denoiser("bf16", dev)
    assert fast.engine.pair_backend == "cuda"
    g = torch.Generator(device=dev).manual_seed(7)
    x = torch.randn(2, n, 3, device=dev, generator=g) * 10
    x[:, length:] = 0
    t = torch.tensor(300, device=dev)
    outs = {}
    with torch.no_grad():
        outs["fp32"] = ref(gm.build_static(ref, [length, length], n, dev), x, t)[
            :, :length
        ]
        for name, fused, reference_glue in (
            ("lean", True, False),
            ("glue", True, True),
            ("unfused", False, True),
        ):
            fast.engine.fused_stream, fast.engine.reference_glue = fused, reference_glue
            outs[name] = fast(gm.build_static(fast, [length, length], n, dev), x, t)[
                :, :length
            ]
    assert torch.equal(outs["lean"], outs["glue"])
    assert torch.equal(outs["lean"], outs["unfused"])
    scale = outs["fp32"].square().mean().sqrt()
    assert (outs["lean"] - outs["fp32"]).square().mean().sqrt() < 0.03 * scale


@pytest.mark.skipif(
    not _h100(),
    reason="the engine's AlphaFold 2 TriMul / transition kernels are H100 (sm_90a)",
)
def test_tight_extent_matches_bucket_extent_and_fp32():
    """The tight extent (``n_global + n`` a multiple of 8, no tail; L = 100 in the 128 bucket runs at 102 tokens, 112 pair rows instead of 144; L = 103 at 110 tokens, 120 rows, not 128) gives the valid
    tokens of the bucket extent to bf16 rounding, and is as close to the fp32 model as the bucket extent is."""
    from foldjet.models.design.models.genie3.backend import tight_extent

    assert tight_extent(100, 128, 10) == 102
    assert tight_extent(103, 128, 10) == 110
    assert tight_extent(119, 128, 10) == 126
    assert tight_extent(103, 128, 10, 16) == 118
    assert tight_extent(128, 128, 10) == 128
    assert tight_extent(64, 64, 10) == 64
    assert tight_extent(50, 64, 10) == 54
    dev = torch.device("cuda")
    length, bucket = 100, 128
    tight = tight_extent(length, bucket, 10)
    ref = _random_denoiser("fp32", dev)
    fast = _random_denoiser("bf16", dev)
    g = torch.Generator(device=dev).manual_seed(11)
    x = torch.randn(2, bucket, 3, device=dev, generator=g) * 10
    x[:, length:] = 0
    t = torch.tensor(300, device=dev)
    with torch.no_grad():
        o_ref = ref(gm.build_static(ref, [length, length], bucket, dev), x, t)[
            :, :length
        ]
        o_bucket = fast(gm.build_static(fast, [length, length], bucket, dev), x, t)[
            :, :length
        ]
        o_tight = fast(
            gm.build_static(fast, [length, length], tight, dev),
            x[:, :tight].contiguous(),
            t,
        )[:, :length]
    scale = o_ref.square().mean().sqrt()
    assert (o_tight - o_bucket).square().mean().sqrt() < 0.01 * scale
    assert (o_tight - o_ref).square().mean().sqrt() < 0.03 * scale
