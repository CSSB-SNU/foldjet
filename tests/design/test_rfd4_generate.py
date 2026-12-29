"""The RFD4 command line (no upstream package or GPU needed)."""

from pathlib import Path

import pytest

rfd4 = pytest.importorskip("foldjet.design.rfd4")


def test_arguments_pad_to_the_engine_lengths_and_let_overrides_win(tmp_path):
    spec = tmp_path / "a spec.yaml"
    argv = rfd4.arguments(
        spec,
        tmp_path,
        tmp_path / "out",
        num=3,
        seed=7,
        lengths=rfd4.LENGTHS,
        overrides=["batch_size=2"],
    )
    # the program's own name is not here: it is GenerationSpec.prog, which the one
    # generation driver puts in front of these when it sets sys.argv
    assert argv[0] == f"inputs='{spec.resolve()}'"
    assert f"inputs='{spec.resolve()}'" in argv
    assert {"num_replicates=3", "seed=7", "~metrics"} <= set(argv)
    lengths = "compile_lengths=[128,192,256,320,384,448,512]"
    assert argv[-2:] == [lengths, "batch_size=2"]


def test_plain_upstream_keeps_its_own_lengths():
    argv = rfd4.arguments(
        Path("s.yaml"), Path("w"), Path("o"), num=1, seed=0, lengths=None
    )
    assert not any(a.startswith("compile_lengths") for a in argv)


@pytest.mark.parametrize("compile_blocks", [False, True])
def test_graph_runner_matches_eager_calls_for_every_padding_mask(compile_blocks):
    """As in the sampler: inference mode, bf16 autocast, one shape, many lengths."""
    torch = pytest.importorskip("torch")
    modules = pytest.importorskip("foldjet_engine.modules")
    if not hasattr(modules, "RFD4Trunk") or not torch.cuda.is_available():
        pytest.skip("needs a GPU and an engine with RFD4Trunk")
    if torch.cuda.get_device_capability() not in rfd4._BACKENDS:
        pytest.skip("no engine trunk for this card")
    backend, trimul_backend = rfd4.backends_for_this_gpu()
    torch.manual_seed(0)
    module = modules.RFD4Trunk(backend=backend, trimul_backend=trimul_backend)
    with torch.no_grad():
        for parameter in module.parameters():
            if parameter.requires_grad and not parameter.any():
                parameter.normal_(std=0.02)
    module = module.cuda().eval()
    if compile_blocks:
        rfd4.compile_blocks(module)
    runner = rfd4.TrunkRunner(module, graph=True)
    config = modules.RFD4TrunkConfig()
    length = 256

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        kept = []
        for real in (256, 150, 67, 200):
            s = torch.randn(1, length, config.token_dim, device="cuda").bfloat16()
            z = torch.randn(1, length, length, config.pair_dim, device="cuda")
            z = z.bfloat16()
            cond = torch.randn(1, length, config.cond_dim, device="cuda").bfloat16()
            mask = torch.arange(length, device="cuda")[None] < real
            eager = module(s, z, cond, mask)
            replayed = runner(s, z, cond, mask)
            pair = (mask[:, :, None] & mask[:, None, :])[..., None]
            assert torch.equal(
                replayed[0] * mask[..., None], eager[0] * mask[..., None]
            )
            assert torch.equal(replayed[1] * pair, eager[1] * pair)
            kept.append((replayed[0], replayed[0].clone()))
        # a later call must not overwrite what an earlier one returned
        assert all(torch.equal(returned, copy) for returned, copy in kept)
    assert len(runner.graphs) == 1


def test_network_graph_layout_follows_shapes_and_scalars_not_values():
    import torch
    from torch.utils._pytree import tree_flatten

    from foldjet.design.rfd4 import NetworkRunner

    def key(batch: dict) -> tuple:
        leaves, spec = tree_flatten(batch)
        return NetworkRunner._layout(leaves, spec)

    base = {"x": torch.zeros(1, 64), "n_recycle": 2}
    assert key(base) == key({"x": torch.ones(1, 64), "n_recycle": 2})
    assert key(base) != key({"x": torch.zeros(1, 128), "n_recycle": 2})
    assert key(base) != key({"x": torch.zeros(1, 64), "n_recycle": 4})


def test_tie_parameters_shares_the_source_parameters_under_saved_names():
    import torch

    class Source(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = torch.nn.Linear(2, 3, bias=False)

    class Inner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ours = torch.nn.Parameter(torch.zeros(3, 2))
            self.frozen = torch.nn.Parameter(torch.zeros(3), requires_grad=False)

    class Target(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.engine = Inner()
            # saved under the source's name; the frozen one is left out
            self._register_state_dict_hook(Target._rename)

        @staticmethod
        def _rename(module, state_dict, prefix, local_metadata):  # noqa: ANN205, ARG004
            state_dict[prefix + "up.weight"] = state_dict.pop(prefix + "engine.ours")
            state_dict.pop(prefix + "engine.frozen")
            return state_dict

    source, target = Source(), Target()
    assert rfd4.tie_parameters(target, source) == 1
    assert target.engine.ours is source.up.weight
    assert not target.engine.frozen.requires_grad
    (target.engine.ours.sum()).backward()
    assert source.up.weight.grad is not None
    with torch.no_grad():
        source.up.weight.add_(1.0)
    assert torch.equal(target.engine.ours, source.up.weight)


def test_a_draw_a_strict_assigning_load_replaces_is_skipped():
    """``Proteina.from_pretrained`` ends in
    ``load_state_dict(state, strict=True, assign=True)``: strict makes every parameter
    and persistent buffer a key of the checkpoint, assign replaces each one. So a module
    built without the draws, loaded that way, is the module built with them -- and a
    deterministic fill (a gate's bias) still runs."""
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(8, 8)  # kaiming_uniform_, then uniform_
            self.embedding = torch.nn.Embedding(4, 8)  # normal_
            self.gate = torch.nn.Linear(4, 4)
            self.register_buffer("w", torch.zeros(8))  # persistent: a state-dict key
            torch.nn.init.normal_(self.w)
            torch.nn.init.ones_(self.gate.bias)  # deterministic: not one of DRAWS

    torch.manual_seed(0)
    drawn = Model()
    state = {name: tensor.clone() for name, tensor in drawn.state_dict().items()}

    with rfd4._no_draws():
        undrawn = Model()
        assert torch.equal(undrawn.gate.bias, torch.ones(4))
    assert torch.nn.init.kaiming_uniform_ is not rfd4._undrawn  # restored

    # strict: nothing the draws wrote is missing from the checkpoint
    undrawn.load_state_dict(state, strict=True, assign=True)
    for name, tensor in drawn.state_dict().items():
        assert torch.equal(undrawn.state_dict()[name], tensor)


def test_the_generation_loader_is_built_without_pinned_batches():
    """A pinned allocation is forbidden while a graph captures, and upstream's loader
    pins in a thread of its own; inside the context it does not."""
    upstream = pytest.importorskip("rfproteina.generate")
    saved = upstream.DataLoader
    asked = {}

    class Loader:
        def __init__(self, dataset=None, **options) -> None:  # noqa: ANN003
            asked.update(options)

    upstream.DataLoader = Loader
    try:
        with rfd4.unpinned_batches():
            upstream.DataLoader([], num_workers=4, pin_memory=True)
            assert asked["pin_memory"] is False  # the thread never starts
            assert asked["num_workers"] == 4  # and the worker count is upstream's
        upstream.DataLoader([], num_workers=4, pin_memory=True)
        assert asked["pin_memory"] is True  # the release's own again
    finally:
        upstream.DataLoader = saved


def test_the_lora_module_is_a_stub_that_loads_the_real_one_when_it_is_called():
    """PEFT (and the Transformer Engine import behind it) is deferred, not skipped."""
    import sys
    import types

    held = {
        name: module
        for name, module in sys.modules.items()
        if name == rfd4.LORA or name.startswith("peft")
    }
    for name in held:
        del sys.modules[name]
    asked = []
    real = types.ModuleType(rfd4.LORA)
    real.add_lora_adapter = lambda *a, **k: asked.append((a, k)) or "adapted"
    real.only_in_the_real_one = "yes"
    try:
        with rfd4.deferred_lora():
            stub = sys.modules[rfd4.LORA]
            assert stub is not real
            # importing upstream's module is what a stub costs: nothing
            assert not [one for one in sys.modules if one.startswith("peft")]
            sys.modules[rfd4.LORA] = real  # what import_module would give back
            assert stub.add_lora_adapter(1, config=2) == "adapted"
            assert asked == [((1,), {"config": 2})]
            # a name the stub does not carry comes from the real module too
            assert stub.only_in_the_real_one == "yes"
        assert sys.modules.get(rfd4.LORA) is real  # a loaded module is left alone
    finally:
        sys.modules.pop(rfd4.LORA, None)
        sys.modules.update(held)


def test_a_release_already_imported_keeps_the_module_it_has():
    """The stub goes in only while there is something left to defer."""
    import sys
    import types

    held = sys.modules.get(rfd4.LORA)
    mine = types.ModuleType(rfd4.LORA)
    sys.modules[rfd4.LORA] = mine
    try:
        with rfd4.deferred_lora():
            assert sys.modules[rfd4.LORA] is mine
    finally:
        sys.modules.pop(rfd4.LORA, None)
        if held is not None:
            sys.modules[rfd4.LORA] = held


def test_the_load_that_skips_the_draw_is_the_releases_own_again_after():
    """``undrawn_weights`` patches one classmethod and puts it back."""
    proteina = pytest.importorskip("rfproteina.proteina")
    if rfd4.PSK:
        pytest.skip("the psk TriMul keeps the initial weights no checkpoint holds")
    saved = proteina.Proteina.__dict__["from_pretrained"]
    with rfd4.undrawn_weights():
        assert proteina.Proteina.__dict__["from_pretrained"] is not saved
    assert proteina.Proteina.__dict__["from_pretrained"] is saved


def test_signed_volume_loss_without_the_host_check_equals_upstreams():
    import torch

    upstream = pytest.importorskip("rfproteina.flow_matching.signed_volume_loss")
    generator = torch.Generator().manual_seed(0)
    predicted = torch.randn(2, 12, 3, generator=generator)
    reference = torch.randn(2, 12, 3, generator=generator)
    indices = torch.randint(-1, 12, (2, 12, 4), generator=generator)
    supervised = torch.rand(2, 12, generator=generator) > 0.2
    expected = upstream.signed_volume_loss(predicted, reference, indices, supervised)
    got = rfd4._signed_volume_loss(predicted, reference, indices, supervised)
    assert torch.allclose(got, expected)
