"""The whole micro-batch (forward, loss, backward, accumulation) as one CUDA graph: gradients, randomness, logging and dispatch.

A toy ``training_step`` with the draws of BoltzGen's (dropout mask, noise, random scale from the device generator) stands for the model: what
:class:`foldjet.models.design.models.boltzgen.micrograph.MicroBatchGraph` must keep is checked on it, on the GPU only."""

import time
import types

import pytest
import torch

from foldjet.models.design.models.boltzgen import micrograph
from foldjet.models.design.models.boltzgen import train as t

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graphs need a CUDA GPU"
)


class _Toy(torch.nn.Module):
    log_loss_every_steps = 1
    global_step = 0

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 16)
        ).cuda()
        self.unused = torch.nn.Linear(4, 4).cuda()
        self.timestamp = time.time()
        self.logged: list[tuple[str, torch.Tensor]] = []

    def log(self, name, value, **_kwargs):
        self.logged.append((name, value))

    def training_log(self):
        pass

    def training_step(self, batch, batch_idx):
        x = batch["x"]
        keep = torch.rand_like(x) > 0.25  # a dropout mask
        sigma = torch.randn((x.shape[0], 1), device=x.device).exp()  # a noise level
        h = self.net(
            torch.where(keep, x, torch.zeros_like(x)) + sigma * torch.randn_like(x)
        )
        loss = (h - batch["y"]).square().mean()
        self.log("train/loss", loss)
        return loss


def _batch(rows: int = 8):
    g = torch.Generator(device="cuda")
    g.manual_seed(3)
    return {
        "x": torch.randn(rows, 16, device="cuda", generator=g),
        "y": torch.randn(rows, 16, device="cuda", generator=g),
        "id": "toy",
    }


def _setup(accumulate: int = 1):
    model = _Toy()
    owned = t.OwnedGrads()
    runner = micrograph.MicroBatchGraph(
        model, owned, accumulate=accumulate, draws=lambda _m: (0, 0)
    )
    return model, owned, runner


def _warm(runner, batch):
    for _ in range(
        micrograph.GLOBAL_WARM + 1
    ):  # the eager calls, then the capture (which also replays)
        runner(dict(batch), 0).backward()


def test_replayed_gradients_equal_eager_under_one_seed():
    batch = _batch()
    model, owned, runner = _setup()
    reference = []
    for seed in (11, 12, 13):
        torch.manual_seed(seed)
        model.zero_grad(set_to_none=True)
        loss = model.training_step(dict(batch), 0)
        loss.backward()
        reference.append(
            (float(loss), [p.grad.clone() for p in model.net.parameters()])
        )
    _warm(runner, batch)
    for seed, (want_loss, want) in zip((11, 12, 13), reference, strict=True):
        owned.zero()
        for p, b in owned.buffers.items():
            p.grad = b
        torch.manual_seed(seed)
        loss = runner(dict(batch), 0)
        loss.backward()  # Lightning's backward: reaches only the returned leaf
        torch.cuda.synchronize()
        assert runner.captures == 1
        assert abs(float(loss) - want_loss) <= 1e-5 * max(1.0, abs(want_loss))
        got = [p.grad for p in model.net.parameters()]
        for g, w in zip(got, want, strict=True):
            torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-6)
    assert runner.replays >= 3
    assert (
        model.unused.weight.grad is None
    )  # a parameter the backward never reaches keeps no gradient, as upstream's


def test_replays_are_not_frozen():
    batch = _batch()
    _model, _owned, runner = _setup()
    _warm(runner, batch)
    losses = [float(runner(dict(batch), 0)) for _ in range(4)]
    assert runner.captures == 1
    assert len(set(losses)) == len(losses), (
        losses
    )  # dropout, noise and sigma are redrawn at every replay


def test_same_seed_same_loss_and_gradients_accumulate_over_replays():
    batch = _batch()
    model, owned, runner = _setup(accumulate=4)
    _warm(runner, batch)
    torch.cuda.synchronize()
    owned.zero()
    torch.manual_seed(5)
    first = float(runner(dict(batch), 0))
    one = [p.grad.clone() for p in model.net.parameters()]
    torch.manual_seed(5)
    second = float(runner(dict(batch), 0))
    assert first == pytest.approx(second, rel=1e-6)
    for p, o in zip(model.net.parameters(), one, strict=True):
        torch.testing.assert_close(
            p.grad, 2 * o, rtol=1e-4, atol=1e-6
        )  # two identical micro-batches, summed
    owned.check()


def test_loss_is_divided_by_the_accumulation_count_inside_the_graph():
    batch = _batch()
    ref, _o, runner1 = _setup(accumulate=1)
    model4, owned4, runner4 = _setup(accumulate=4)
    for r in (runner1, runner4):
        _warm(r, batch)
    torch.cuda.synchronize()
    grads = []
    for model, owned, runner in ((ref, _o, runner1), (model4, owned4, runner4)):
        owned.zero()
        torch.manual_seed(9)
        runner(dict(batch), 0)
        grads.append([p.grad.clone() for p in model.net.parameters()])
    for g1, g4 in zip(grads[0], grads[1], strict=True):
        torch.testing.assert_close(g4, g1 / 4, rtol=1e-4, atol=1e-6)


def test_shapes_and_draws_name_the_graph_and_logs_are_graph_tensors():
    model, _owned, runner = _setup()
    small, big = _batch(8), _batch(16)
    for batch in (small, big):
        _warm(runner, batch)
        runner(dict(batch), 0)
    assert runner.captures == 2
    assert len(runner.entries) == 2
    model.logged.clear()
    runner(dict(small), 0)
    names = [n for n, _ in model.logged]
    assert "train/loss" in names
    assert not runner.off


def test_a_step_that_cannot_be_captured_runs_eagerly():
    class Syncing(_Toy):
        def training_step(self, batch, batch_idx):
            loss = super().training_step(batch, batch_idx)
            if float(loss) < 0:  # a host read inside the step: illegal during a capture
                return loss * 0
            return loss

    model = Syncing()
    runner = micrograph.MicroBatchGraph(model, t.OwnedGrads(), draws=lambda _m: (0, 0))
    batch = _batch()
    for _ in range(micrograph.GLOBAL_WARM + 2):
        runner(dict(batch), 0).backward()
    assert runner.off  # said why
    assert runner.captures == 0
    assert float(runner(dict(batch), 0)) >= 0.0  # and the step still works eagerly


class _Atoms(_Toy):
    """A step over an atom axis with a 0/1 mask whose dtype follows the data (int64 or float64, as BoltzGen's ``fake_atom_mask``)."""

    def training_step(self, batch, batch_idx):
        x, pad = batch["x"], batch["atom_pad_mask"]
        keep = torch.rand_like(x) > 0.25
        h = self.net(
            torch.where(keep, x, torch.zeros_like(x)) + 0.1 * torch.randn_like(x)
        )
        weight = (1 - batch["fake_atom_mask"]) + batch[
            "fake_atom_mask"
        ] * 0.5  # float64 for a float64 mask, as upstream's loss
        loss = ((h - batch["y"]).square().mean(-1) * weight * pad).sum() / pad.sum()
        self.log("train/loss", loss)
        return loss


def _atom_batch(atoms: int, dtype: torch.dtype, seed: int):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return {
        "x": torch.randn(1, atoms, 16, device="cuda", generator=g),
        "y": torch.randn(1, atoms, 16, device="cuda", generator=g),
        "atom_pad_mask": torch.ones(1, atoms, device="cuda"),
        "fake_atom_mask": (torch.rand(1, atoms, device="cuda", generator=g) > 0.5).to(
            dtype
        ),
    }


def _atoms_run(prewarm_dtypes):
    import contextlib

    from foldjet.runtime.utils.seed import cuda_rng_offset

    model = _Atoms()
    runner = micrograph.MicroBatchGraph(
        model,
        t.OwnedGrads(),
        draws=lambda _m: (0, 0),
        prewarm_atoms=(32, 64),
        draw_space=lambda _m: [(0, 0)],
        force_draws=lambda _m, _d: contextlib.nullcontext(),
        prewarm_dtypes=prewarm_dtypes,
    )
    torch.manual_seed(5)
    losses = []
    order = [torch.int64] * 4 + [
        torch.float64,
        torch.int64,
        torch.float64,
        torch.float64,
        torch.int64,
    ]
    for i, dtype in enumerate(order):
        loss = runner(_atom_batch(32 if i % 2 else 64, dtype, i), 0)
        loss.backward()
        losses.append(float(loss))
    return losses, cuda_rng_offset(), runner


def test_prewarming_every_dtype_at_once_keeps_the_random_stream():
    """All dtype signatures captured at the first prewarm (another signature's probes undone, made again at its first batch) give the run the
    random stream, and so the losses, of a prewarm per signature at that signature's first batch."""
    at_once, offset_at_once, runner = _atoms_run(
        {"fake_atom_mask": (torch.int64, torch.float64)}
    )
    each, offset_each, _ = _atoms_run(None)
    assert not runner.off
    assert (
        runner.captures == 4
    )  # 2 atom buckets x 2 mask dtypes, all at the first prewarm
    assert (
        not runner.pending_draws
    )  # the float64 signature's draws were made at its first batch
    assert at_once == each
    assert offset_at_once == offset_each


def test_advance_cuda_offset_is_the_state_after_the_draws():
    from foldjet.runtime.utils.seed import advance_cuda_offset, cuda_rng_offset

    torch.cuda.manual_seed(11)
    start = cuda_rng_offset()
    torch.rand(12345, device="cuda")
    after = cuda_rng_offset()
    drawn = torch.rand(77, device="cuda")
    torch.cuda.manual_seed(11)
    advance_cuda_offset(after - start)
    assert torch.equal(torch.rand(77, device="cuda"), drawn)


class _Args(types.SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


class _Msa(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)

    def precompute_msa_features(self, emb, feats):
        return (self.proj(emb) * feats["msa_gate"],)

    def forward(self, z, emb, feats, use_kernels=False, precomputed=None):
        (m,) = (
            precomputed
            if precomputed is not None
            else self.precompute_msa_features(emb, feats)
        )
        return torch.tanh(z + m[:, :, None] + m[:, None, :]) * 0.1


class _Pairformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ls, self.lz = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)

    def forward(self, s, z, mask, pair_mask, use_kernels=False):
        keep = (
            torch.rand_like(z) > 0.2
        )  # a dropout mask: every pass draws from the CUDA generator
        return torch.tanh(self.ls(s)) * mask[..., None], self.lz(
            torch.where(keep, z, torch.zeros_like(z))
        ) * pair_mask[..., None]


class _Recycling(torch.nn.Module):
    """``Boltz.training_step`` in miniature: embedder, recycling loop (gradients only in the last pass), diffusion-like noise, loss."""

    use_token_distances = False
    use_templates = False
    bond_type_feature = False
    use_kernels = False
    log_loss_every_steps = 0
    global_step = 0
    no_random_recycling_training = True

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.training_args = _Args(recycling_steps=2, sampling_steps=1)
        self.input_embedder_net = torch.nn.Linear(4, 8)
        self.s_init, self.z_init_1, self.z_init_2 = (
            torch.nn.Linear(8, 8),
            torch.nn.Linear(8, 8),
            torch.nn.Linear(8, 8),
        )
        self.token_bonds = torch.nn.Linear(1, 8)
        self.s_recycle, self.z_recycle = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)
        self.s_norm, self.z_norm = torch.nn.LayerNorm(8), torch.nn.LayerNorm(8)
        self.msa_module, self.pairformer_module = _Msa(), _Pairformer()
        self.head = torch.nn.Linear(8, 4)
        self.cuda()
        self.timestamp = time.time()

    def masker(self, feats):
        return dict(feats)

    def input_embedder(self, feats, use_kernels=False):
        return self.input_embedder_net(feats["x"])

    def rel_pos(self, feats):
        return torch.zeros(1, 1, 1, 8, device=feats["x"].device)

    def contact_conditioning(self, feats):
        return torch.zeros(1, 1, 1, 8, device=feats["x"].device)

    def log(self, *_a, **_k):
        pass

    def training_log(self):
        pass

    def training_step(self, batch, batch_idx):
        feats = self.masker(batch)
        recycling = int(self.training_args.recycling_steps)
        s_inputs = self.input_embedder(feats)
        s_init = self.s_init(s_inputs)
        z_init = (
            self.z_init_1(s_inputs)[:, :, None]
            + self.z_init_2(s_inputs)[:, None, :]
            + self.rel_pos(feats)
        )
        z_init = (
            z_init
            + self.token_bonds(feats["token_bonds"].float())
            + self.contact_conditioning(feats)
        )
        s, z = torch.zeros_like(s_init), torch.zeros_like(z_init)
        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]
        for i in range(recycling + 1):
            with torch.set_grad_enabled(i == recycling):
                s = s_init + self.s_recycle(self.s_norm(s))
                z = z_init + self.z_recycle(self.z_norm(z))
                z = z + self.msa_module(z, s_inputs, feats)
                s, z = self.pairformer_module(s, z, mask=mask, pair_mask=pair_mask)
        noise = torch.randn_like(s)
        return (self.head(s + noise) - feats["y"]).square().mean() + z.square().mean()


def test_split_recycle_graphs_equal_eager_for_every_recycling_count():
    """Embedder graph + recycle graph x r + micro-batch graph: the loss and the gradients of eager, under one seed, for r = 0..3, from 3 graphs."""
    torch.manual_seed(2)
    n = 6
    batch = {
        "x": torch.randn(1, n, 4, device="cuda"),
        "y": torch.randn(1, n, 4, device="cuda"),
        "token_bonds": torch.randn(1, n, n, 1, device="cuda"),
        "token_pad_mask": torch.ones(1, n, device="cuda"),
        "msa_gate": torch.rand(1, n, 8, device="cuda"),
    }
    model = _Recycling()
    owned = t.OwnedGrads()
    runner = micrograph.SplitMicroBatchGraph(
        model,
        owned,
        split=True,
        draw_space=micrograph.split_draw_space,
        force_draws=micrograph.forced_boltz_draws,
    )
    want = {}
    for r in range(4):
        model.training_args.recycling_steps = r
        torch.manual_seed(20 + r)
        model.zero_grad(set_to_none=True)
        loss = model.training_step(dict(batch), 0)
        loss.backward()
        want[r] = (
            float(loss),
            {k: p.grad.clone() for k, p in model.named_parameters()},
            torch.cuda.default_generators[0].get_offset(),
        )
    model.training_args.recycling_steps = 0
    for _ in range(
        micrograph.GLOBAL_WARM + 1
    ):  # the first calls are eager; the capture follows (the recycling count is not part of the graph's name)
        runner(dict(batch), 0).backward()
    owned.zero()
    for p, b in owned.buffers.items():
        p.grad = b
    for r in range(4):
        model.training_args.recycling_steps = r
        owned.zero()
        torch.manual_seed(20 + r)
        loss = runner(dict(batch), 0)
        loss.backward()
        torch.cuda.synchronize()
        assert abs(float(loss) - want[r][0]) <= 1e-5 * abs(want[r][0]), r
        assert torch.cuda.default_generators[0].get_offset() == want[r][2], (
            r
        )  # the stream position after the step is the eager one
        for k, p in model.named_parameters():
            if k in want[r][1]:
                torch.testing.assert_close(
                    p.grad, want[r][1][k], rtol=1e-4, atol=1e-6, msg=f"r={r} {k}"
                )
    stats = runner.stats()
    assert not runner.off, runner.off
    assert (stats["graphs"], stats["embedder_graphs"], stats["recycle_graphs"]) == (
        1,
        1,
        1,
    )
    assert stats["recycle_replays"] >= 6
