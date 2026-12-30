"""The native RFD4 sampler's step with the engine's pair-track glue kernels
(``rfd4_step_glue``) against PyTorch's own statements:
the same random weights and seed, a 3-step design; the replay of the trunk graph without
a pair copy (``z=None``) is checked on its own."""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="H100 only",
)


def _backend(seed=0):
    import torch.nn.functional as F  # noqa: F401
    from foldjet_engine.modules import RFD4Trunk, RFD4TrunkConfig

    from foldjet.models.design.generation import rfd4_native as R

    g = torch.Generator(device="cuda").manual_seed(seed)

    def w(*shape, scale=None):
        scale = scale if scale is not None else shape[-1] ** -0.5
        return (scale * torch.randn(*shape, device="cuda", generator=g)).bfloat16()

    def ones(n):
        return (1 + 0.1 * torch.randn(n, device="cuda", generator=g)).bfloat16()

    b = R.NativeRFD4Backend()
    trunk = RFD4Trunk(RFD4TrunkConfig(layers=2), backend="cuda").cuda().eval()
    with torch.no_grad():
        for p in trunk.parameters():
            if p.requires_grad:
                p.copy_(
                    0.5
                    * torch.randn(p.shape, generator=g, device="cuda")
                    / p.shape[-1] ** 0.5
                    if p.ndim >= 2
                    else 1 + 0.1 * torch.randn(p.shape, generator=g, device="cuda")
                )
    b.trunk = trunk
    b.device = torch.device("cuda")
    b._pool = torch.cuda.graph_pool_handle()
    b.init_linear, b.cond_linear = w(768, 64), w(256, 512)
    b.pair_init_linear, b.pair_init_ln = w(384, 32), ones(384)
    b.pair_cond_linear, b.pair_cond_ln = w(256, 512), ones(256)
    b.pair_adaln_nc, b.pair_adaln_g_w, b.pair_adaln_g_b, b.pair_adaln_b_w = (
        ones(256),
        w(384, 256),
        w(384, scale=0.1),
        w(384, 256),
    )
    b.trans_c1, b.trans_c2 = (
        R._SwiGLU(w(512, 256), w(256, 256)),
        R._SwiGLU(w(512, 256), w(256, 256)),
    )
    b.s_cycle, b.z_cycle = (
        R._RMSLinear(ones(768), w(768, 768)),
        R._RMSLinear(ones(384), w(384, 384)),
    )
    b.ca_head, b.ll_head, b.seq_head = (
        R._RMSLinear(ones(768), w(3, 768)),
        R._RMSLinear(ones(768), w(32, 768)),
        R._RMSLinear(ones(768), w(20, 768)),
    )
    return b


def _design(b, steps=3, seed=7):
    from foldjet.models.design.generation.native import DesignTask
    from foldjet.runtime.utils.seed import seed_all

    task = DesignTask(model="rfd4", weights="w", out_dir="o", num_steps=steps)
    seed_all(seed)
    return b.sample_one(
        task, design_idx=0, binder_len=100, bucket_len=128, device=torch.device("cuda")
    )


def test_step_with_glue_kernels_matches_pytorch_statements():
    from foldjet.models.design.generation import rfd4_native as R

    b = _backend()
    with_glue = _design(b)
    real = R.step_glue

    class _Off:
        serves = staticmethod(lambda *a, **k: False)
        serves_step = staticmethod(lambda *a, **k: False)

    R.step_glue = _Off
    try:
        b._trunk_graphs = {}
        b._pool = torch.cuda.graph_pool_handle()
        without = _design(b)
    finally:
        R.step_glue = real
    assert np.isfinite(with_glue.coords_ca).all()
    scale = float(np.abs(without.coords_ca).max())
    assert float(np.abs(with_glue.coords_ca - without.coords_ca).max()) <= 2e-2 * max(
        scale, 1.0
    )


def test_replay_without_pair_copy_uses_the_buffer():
    from foldjet.models.design.generation import rfd4_native as R

    class Doubler(torch.nn.Module):
        def forward(self, s, z, c, mask):
            return s + c, z * 2

    graph = R._TrunkGraph(
        Doubler(),
        128,
        token_dim=8,
        pair_dim=4,
        cond_dim=8,
        device=torch.device("cuda"),
        pool=torch.cuda.graph_pool_handle(),
    )
    s, c = (
        torch.randn(1, 128, 8, device="cuda").bfloat16(),
        torch.randn(1, 128, 8, device="cuda").bfloat16(),
    )
    z = torch.randn(1, 128, 128, 4, device="cuda").bfloat16()
    mask = torch.ones(1, 128, dtype=torch.bool, device="cuda")
    _, z_out = graph.replay(s, z, c, mask)
    assert torch.equal(z_out, z * 2)
    graph.z_in.copy_(z * 3)  # the glue kernels write here
    _, z_out = graph.replay(s, None, c, mask)
    assert torch.equal(z_out, (z * 3) * 2)


def test_tight_extent_runs_a_ragged_trunk_and_matches_the_bucket():
    """A 100-row design in a 128 bucket runs its trunk at 112 rows (a multiple of 16: the engine's ragged inference kernels); with the spec key off at the
    bucket. The same noise (drawn at the bucket) gives the same design up to the kernels' rounding; one graph per bucket, widest extent so far."""
    from foldjet.models.design.generation import rfd4_native as R
    from foldjet.models.design.generation.native import DesignTask
    from foldjet.runtime.utils.seed import seed_all

    b = _backend()
    b._tight_capable = True

    def run(**extra):
        b._trunk_graphs = {}
        b._pool = torch.cuda.graph_pool_handle()
        task = DesignTask(
            model="rfd4", weights="w", out_dir="o", num_steps=3, extra=extra
        )
        seed_all(7)
        out = b.sample_one(
            task,
            design_idx=0,
            binder_len=100,
            bucket_len=128,
            device=torch.device("cuda"),
        )
        return out, b._trunk_graphs[128].extent

    tight, extent = run()
    assert extent == 112 == R.tight_rows(100, quantum=R.TIGHT_QUANTUM)
    full, extent_full = run(tight_extent=False)
    assert extent_full == 128
    assert np.isfinite(tight.coords_ca).all()
    scale = float(np.abs(full.coords_ca).max())
    assert float(np.abs(tight.coords_ca - full.coords_ca).max()) <= 2e-2 * max(
        scale, 1.0
    )
    # a shorter design after a longer one replays the held, wider graph; a longer one replaces it
    assert (
        b._get_trunk_graph(128, 64).extent == 128
    )  # the held (bucket-wide) graph serves it
    b._trunk_graphs = {}
    b._pool = torch.cuda.graph_pool_handle()
    assert b._get_trunk_graph(128, 64).extent == 64
    assert b._get_trunk_graph(128, 48).extent == 64
    b._trunk_graphs[128] = R._TrunkGraph(
        b.trunk,
        64,
        token_dim=768,
        pair_dim=384,
        cond_dim=256,
        device=torch.device("cuda"),
        pool=b._pool,
    )
    assert b._get_trunk_graph(128, 112).extent == 112


def test_step_fuse_config_switches_the_step_kernels():
    """``design.rfd4.step_fuse`` (a config field, not the environment) selects the engine's step_pre / step_post kernels
    (``rfd4_step_glue``) or PyTorch's statements; the two designs agree up to the bf16 rounding of the features."""
    from foldjet.config import get_config, scoped_config
    from foldjet.models.design.generation import rfd4_native as R

    b = _backend()
    calls = {"pre": 0, "post": 0}
    real_pre, real_post = R.step_glue.step_pre, R.step_glue.step_post

    def pre(*a, **k):
        calls["pre"] += 1
        return real_pre(*a, **k)

    def post(*a, **k):
        calls["post"] += 1
        return real_post(*a, **k)

    R.step_glue.step_pre, R.step_glue.step_post = pre, post
    try:
        with scoped_config({"design.rfd4.step_fuse": True}):
            fused = _design(b)
        assert calls == {"pre": 3, "post": 3}  # one of each per step
        calls.update(pre=0, post=0)
        b._trunk_graphs = {}
        b._pool = torch.cuda.graph_pool_handle()
        with scoped_config({"design.rfd4.step_fuse": False}):
            plain = _design(b)
        assert calls == {"pre": 0, "post": 0}
    finally:
        R.step_glue.step_pre, R.step_glue.step_post = real_pre, real_post
    assert get_config().design.rfd4.step_fuse in (True, False)
    assert np.isfinite(fused.coords_ca).all()
    diff = float(np.abs(fused.coords_ca - plain.coords_ca).max())
    print(f"step_fuse on vs off: max |dcoords| = {diff:.3e} A")
    scale = float(np.abs(plain.coords_ca).max())
    assert diff <= 2e-2 * max(scale, 1.0)
