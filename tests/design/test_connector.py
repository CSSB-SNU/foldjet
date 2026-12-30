"""The contract the design connectors share (:mod:`foldjet.models.design.shared.connector`).

Toy blocks, so that what is tested is the contract itself and not any one upstream:
an "upstream" block with a LayerNorm and one fused ``Linear(c, 2c)``, and an "engine"
block with the same norm under another name and the two halves as separate matrices.
"""

import contextlib
from collections.abc import Iterator

import pytest
import torch

from foldjet.models.design.shared import connector

WIDTH, BLOCKS = 4, 2


class EngineBlock(torch.nn.Module):
    def __init__(self, width: int = WIDTH) -> None:
        super().__init__()
        self.ln = torch.nn.LayerNorm(width)
        self.to_left = torch.nn.Linear(width, width, bias=False)
        self.to_right = torch.nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.ln(x)
        return self.to_left(normed) + self.to_right(normed)


class EngineStack(torch.nn.Module):
    def __init__(self, blocks: int = BLOCKS, width: int = WIDTH) -> None:
        super().__init__()
        self.pairformer_blocks = torch.nn.ModuleList(
            EngineBlock(width) for _ in range(blocks)
        )
        self.backend = "pytorch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.pairformer_blocks:
            x = block(x)
        return x


class UpstreamBlock(torch.nn.Module):
    def __init__(self, width: int = WIDTH) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(width)
        self.fused = torch.nn.Linear(width, 2 * width, bias=False)


class UpstreamStack(torch.nn.Module):
    def __init__(self, blocks: int = BLOCKS, width: int = WIDTH) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(UpstreamBlock(width) for _ in range(blocks))

    def forward(self, value: object) -> str:
        return f"upstream:{value}"


#: The map: two whole tensors, and one fused matrix read as ``[left | right]``.
LEAVES = connector.Leaves(
    whole={"norm.weight": "ln.weight", "norm.bias": "ln.bias"},
    packed={"fused.weight": ("to_left.weight", "to_right.weight")},
)

#: The same, with the halves hung as plain attributes (a stack that is descended).
VIEWS = connector.Leaves(whole=LEAVES.whole, packed=LEAVES.packed, as_parameter=False)


def _tied(leaves: connector.Leaves = LEAVES) -> tuple[torch.nn.Module, ...]:
    """An upstream stack and an engine stack tied to it, built on meta."""
    upstream = UpstreamStack()
    stack = connector.on_meta(EngineStack)
    connector.tie(
        stack.pairformer_blocks,
        upstream.blocks,
        leaves,
        upstream_is="a toy block",
        engine_is="toy",
    )
    return upstream, stack


# --------------------------------------------------------------- the tying


def test_a_whole_leaf_is_upstreams_own_parameter():
    """Nothing is copied: the engine leaf IS upstream's ``Parameter`` object."""
    upstream, stack = _tied()
    for ours, theirs in zip(stack.pairformer_blocks, upstream.blocks, strict=True):
        assert ours.ln.weight is theirs.norm.weight
        assert ours.ln.bias is theirs.norm.bias


def test_a_packed_leaf_is_a_contiguous_view_in_row_order():
    """The fused ``Linear(c, 2c)`` is read as ``[left | right]``, as views."""
    upstream, stack = _tied()
    fused = upstream.blocks[0].fused.weight
    block = stack.pairformer_blocks[0]
    assert block.to_left.weight.data_ptr() == fused.data_ptr()
    assert torch.equal(block.to_left.weight, fused[:WIDTH])
    assert torch.equal(block.to_right.weight, fused[WIDTH:])
    assert block.to_left.weight.is_contiguous()
    assert block.to_right.weight.is_contiguous()


def test_a_written_checkpoint_is_what_the_tied_stack_runs():
    """A swap that writes into upstream's own tensors needs no re-connecting."""
    upstream, stack = _tied()
    x = torch.randn(1, WIDTH)
    before = stack(x)
    with torch.no_grad():
        for block in upstream.blocks:
            block.fused.weight.normal_()
            block.norm.weight.fill_(2.0)
    assert not torch.equal(stack(x), before)


def test_views_hung_as_attributes_are_not_parameters_and_carry_their_gradient():
    """``as_parameter`` off: a view is not a leaf, and autograd writes through it."""
    upstream, stack = _tied(VIEWS)
    block = stack.pairformer_blocks[0]
    named = dict(block.named_parameters())
    assert "to_left.weight" not in named
    assert "to_right.weight" not in named
    assert not isinstance(block.to_left.weight, torch.nn.Parameter)
    # the whole leaves are still parameters of the stack
    assert set(dict(stack.named_parameters())) == {
        f"pairformer_blocks.{index}.ln.{leaf}"
        for index in range(BLOCKS)
        for leaf in ("weight", "bias")
    }
    stack(torch.randn(3, WIDTH)).square().mean().backward()
    fused = upstream.blocks[0].fused.weight
    assert fused.grad is not None
    assert fused.grad[:WIDTH].abs().sum() > 0  # the left half
    assert fused.grad[WIDTH:].abs().sum() > 0  # the right half


def test_an_upstream_leaf_the_map_does_not_name_is_refused_by_name():
    upstream = UpstreamStack()
    upstream.blocks[0].extra = torch.nn.Parameter(torch.zeros(WIDTH))
    stack = connector.on_meta(EngineStack)
    with pytest.raises(KeyError, match=r"block 0 is not a toy block.*unmapped.*extra"):
        connector.tie(
            stack.pairformer_blocks,
            upstream.blocks,
            LEAVES,
            upstream_is="a toy block",
            engine_is="toy",
        )


def test_an_upstream_leaf_the_map_names_and_the_block_has_not_is_refused():
    upstream = UpstreamStack()
    del upstream.blocks[0].norm.bias
    stack = connector.on_meta(EngineStack)
    with pytest.raises(KeyError, match=r"absent \['norm.bias'\]"):
        connector.tie(
            stack.pairformer_blocks,
            upstream.blocks,
            LEAVES,
            upstream_is="a toy block",
            engine_is="toy",
        )


def test_an_engine_leaf_the_map_leaves_unfilled_is_refused():
    """Half a tied block is worse than none: the engine side is checked too."""
    upstream, stack = UpstreamStack(), connector.on_meta(EngineStack)
    # the fused matrix mapped onto one engine leaf: the two halves stay unfilled
    leaves = connector.Leaves(whole={**LEAVES.whole, "fused.weight": "ln.weight"})
    with pytest.raises(KeyError, match="leaves the map does not name"):
        connector.tie(
            stack.pairformer_blocks,
            upstream.blocks,
            leaves,
            upstream_is="a toy block",
            engine_is="toy",
        )


def test_an_absorbed_leaf_is_taken_and_nothing_else_is():
    """A leaf with no engine slot passes only where the model declares it."""
    upstream = UpstreamStack()
    for block in upstream.blocks:
        block.cancels = torch.nn.Parameter(torch.zeros(WIDTH))
    leaves = connector.Leaves(
        whole=LEAVES.whole, packed=LEAVES.packed, absorbed=("cancels",)
    )
    stack = connector.on_meta(EngineStack)
    connector.tie(
        stack.pairformer_blocks,
        upstream.blocks,
        leaves,
        upstream_is="a toy block",
        engine_is="toy",
    )
    assert connector.left_on_meta(stack) == []
    assert "cancels" not in dict(stack.pairformer_blocks[0].named_parameters())


def test_a_leaf_of_the_wrong_shape_is_refused_with_both_shapes():
    upstream = UpstreamStack(width=WIDTH)
    stack = connector.on_meta(lambda: EngineStack(width=WIDTH + 1))
    with pytest.raises(ValueError, match=r"block 0 norm.weight -> ln.weight"):
        connector.tie(
            stack.pairformer_blocks,
            upstream.blocks,
            LEAVES,
            upstream_is="a toy block",
            engine_is="toy",
        )


def test_a_packed_leaf_that_does_not_divide_is_refused():
    upstream = UpstreamStack()
    stack = connector.on_meta(EngineStack)
    leaves = connector.Leaves(
        whole=LEAVES.whole,
        packed={"fused.weight": ("to_left.weight", "to_right.weight", "ln.weight")},
    )
    with pytest.raises(ValueError, match="is not 3 equal blocks of rows"):
        connector.tie(
            stack.pairformer_blocks,
            upstream.blocks,
            leaves,
            upstream_is="a toy block",
            engine_is="toy",
        )


def test_nothing_may_be_left_on_meta():
    """``real`` is the check that the map reached every tensor of the stack."""
    _, stack = _tied()
    assert connector.left_on_meta(stack) == []
    assert connector.real(stack, "toy") is stack
    bare = connector.on_meta(EngineStack)
    assert connector.left_on_meta(bare)
    with pytest.raises(ValueError, match="the engine toy stack kept nothing for"):
        connector.real(bare, "toy")


def test_an_attribute_held_view_still_on_meta_is_caught():
    """``named_parameters`` does not reach a view, so ``leaves`` is passed in."""
    bare = connector.on_meta(EngineStack)
    left = connector.left_on_meta(
        bare, blocks=bare.pairformer_blocks, leaves=VIEWS, prefix="blocks."
    )
    assert "blocks.0.to_left.weight" in left
    _, stack = _tied(VIEWS)
    assert (
        connector.left_on_meta(
            stack, blocks=stack.pairformer_blocks, leaves=VIEWS, prefix="blocks."
        )
        == []
    )


def test_the_blocks_of_a_stack_are_found_either_way():
    assert len(connector.blocks_of(EngineStack())) == BLOCKS
    assert len(connector.blocks_of(UpstreamStack())) == BLOCKS


def test_under_prefixes_both_sides():
    assert connector.under("tri", {"a.weight": "b.weight"}, "ours") == {
        "tri.a.weight": "ours.b.weight"
    }


# ------------------------------------------------------------ the backend


def test_the_backend_table_is_the_models_own(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    assert (
        connector.backend_for_gpu({(9, 0): "cuda"}, blocks="blocks", kind="block")
        == "cuda"
    )
    # a card the model's own table does not name never falls back
    unmeasured = r"no engine block for CUDA capability \(9, 0\)"
    with pytest.raises(ValueError, match=unmeasured):
        connector.backend_for_gpu({(12, 0): "triton"}, blocks="blocks", kind="block")


def test_the_refusal_names_the_cards_the_table_allows(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    table = {(9, 0): "cuda", (12, 0): "triton"}
    with pytest.raises(ValueError, match=r"supported: H100, RTX 5090"):
        connector.backend_for_gpu(table, blocks="blocks", kind="block")


def test_no_cuda_at_all_is_refused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="the engine toy blocks need a CUDA GPU"):
        connector.backend_for_gpu({(9, 0): "cuda"}, blocks="toy blocks", kind="toy")


def test_only_a_kernel_backend_computes_in_bfloat16():
    assert connector.activation_dtype("cuda") is torch.bfloat16
    assert connector.activation_dtype("triton") is torch.bfloat16
    assert connector.activation_dtype("pytorch") is None


# ------------------------------------------------------ bucket and padding


def test_the_bucket_is_64_and_a_grad_call_takes_the_128_granule():
    assert (connector.BUCKET, connector.GRANULE) == (64, 128)
    assert connector.bucket() == 64
    assert connector.bucket(grad=False) == 64
    assert connector.bucket(grad=True) == 128
    assert connector.pad_to(100, 64) == 28
    assert connector.pad_to(100, 128) == 28
    assert connector.pad_to(128, 128) == 0
    assert connector.pad_to(37, 1) == 0


def test_a_call_is_cast_and_padded_to_a_whole_bucket():
    pair = torch.randn(1, 100, 100, 3)
    mask = torch.ones(1, 100, dtype=torch.bool)
    single = torch.randn(1, 100, 5)
    ready = connector.cast_and_pad(
        pair, mask, single, dtype=torch.bfloat16, multiple=64
    )
    assert ready.pad == 28
    assert ready.pair.shape == (1, 128, 128, 3)
    assert ready.single.shape == (1, 128, 5)
    assert ready.mask.shape == (1, 128)
    assert not ready.mask[:, 100:].any()  # the padding is masked out of the keys
    assert ready.mask[:, :100].all()
    assert (ready.pair.dtype, ready.single.dtype) == (torch.bfloat16, torch.bfloat16)
    assert torch.equal(ready.pair[:, :100, :100].float(), pair.bfloat16().float())


def test_a_backend_that_takes_the_call_as_it_comes_is_not_padded():
    pair = torch.randn(1, 37, 37, 3)
    ready = connector.cast_and_pad(pair, multiple=1)
    assert (ready.pad, ready.mask, ready.single) == (0, None, None)
    assert ready.pair.dtype == pair.dtype
    assert torch.equal(ready.pair, pair)


def test_a_padded_call_without_a_mask_is_given_one():
    ready = connector.cast_and_pad(torch.randn(2, 10, 10, 3), multiple=64)
    assert ready.mask.shape == (2, 64)
    assert ready.mask[:, :10].all()
    assert not ready.mask[:, 10:].any()


def test_a_pair_mask_that_is_not_an_outer_product_is_refused():
    mask = torch.ones(1, 6)
    mask[:, -2:] = 0
    pair_mask = mask[:, :, None] * mask[:, None, :]
    assert torch.equal(connector.residue_mask(pair_mask), mask.bool())
    other = pair_mask.clone()
    other[0, 0, 1] = 0
    with pytest.raises(ValueError, match="not the outer product of one"):
        connector.residue_mask(other)


# -------------------------------------------------------------- the parts


class Model(torch.nn.Module):
    def __init__(self, *, confidence: bool = True) -> None:
        super().__init__()
        self.trunk = UpstreamStack()
        if confidence:
            self.head = torch.nn.Module()
            self.head.trunk = UpstreamStack(blocks=1)


def _build(module: torch.nn.Module, *, backend: str) -> torch.nn.Module:
    stack = connector.on_meta(lambda: EngineStack(len(module.blocks)))
    connector.tie(
        stack.pairformer_blocks,
        module.blocks,
        LEAVES,
        upstream_is="a toy block",
        engine_is="toy",
    )
    stack.backend = backend
    return connector.real(stack, "toy")


def _wrap(stack: torch.nn.Module, module: torch.nn.Module, *, tag: str = "engine"):
    del module

    def forward(value: object) -> str:
        return f"{tag}:{len(stack.pairformer_blocks)}:{value}"

    return forward


def _only(module: torch.nn.Module, *, tag: str = "engine"):
    """A part with no stack of its own: it only wraps upstream's forward."""
    inner = module.forward

    def forward(value: object) -> str:
        return f"{tag}+{inner(value)}"

    return forward


TABLE = (
    connector.Part("trunk", ("trunk",), _build, _wrap),
    connector.Part("confidence", ("head", "trunk"), _build, _wrap),
)


def test_the_parts_are_moved_and_given_back():
    model = Model()
    original = model.trunk.forward
    with connector.connected(model, TABLE, upstream="Toy") as moved:
        assert moved == {"trunk": BLOCKS, "confidence": 1}
        assert model.trunk.forward("a") == f"engine:{BLOCKS}:a"
        assert model.head.trunk.forward("a") == "engine:1:a"
        assert model.trunk is not None  # the module object stays upstream's
    assert model.trunk.forward == original
    assert model.trunk.forward("a") == "upstream:a"


def test_only_the_parts_asked_for_are_moved():
    model = Model()
    with connector.connected(model, TABLE, upstream="Toy", parts=["trunk"]) as moved:
        assert moved == {"trunk": BLOCKS}
        assert model.head.trunk.forward("a") == "upstream:a"


def test_an_unknown_part_raises_before_anything_is_moved():
    model = Model()
    with (
        pytest.raises(ValueError, match=r"Toy has no part \['msa'\]"),
        connector.connected(model, TABLE, upstream="Toy", parts=["msa"]),
    ):
        pass
    assert model.trunk.forward("a") == "upstream:a"


def test_the_noun_is_the_models_own():
    with (
        pytest.raises(ValueError, match=r"Toy has no trunk \['msa'\]"),
        connector.connected(
            Model(), TABLE, upstream="Toy", noun="trunk", parts=["msa"]
        ),
    ):
        pass


def test_a_part_that_needs_another_raises_without_it():
    table = (*TABLE, connector.Part("extra", ("trunk",), None, _only, ("trunk",)))
    with (
        pytest.raises(ValueError, match="the extra part needs"),
        connector.connected(Model(), table, upstream="Toy", parts=["extra"]),
    ):
        pass


def test_a_part_with_no_stack_moves_no_blocks():
    table = (connector.Part("extra", ("trunk",), None, _only),)
    model = Model()
    with connector.connected(model, table, upstream="Toy") as moved:
        assert moved == {"extra": 0}
        assert model.trunk.forward("a") == "engine+upstream:a"


def test_a_part_the_release_has_not_got_is_skipped():
    model = Model(confidence=False)
    with connector.connected(model, TABLE, upstream="Toy") as moved:
        assert moved == {"trunk": BLOCKS}


def test_a_part_the_release_has_not_got_raises_where_it_must_be_there():
    model = Model(confidence=False)
    with (
        pytest.raises(AttributeError),
        connector.connected(model, TABLE, upstream="Toy", optional=False),
    ):
        pass


def test_a_module_that_is_not_the_stack_is_skipped():
    model = Model()
    model.head.trunk = torch.nn.Module()  # has the path, not the stack
    with connector.connected(
        model, TABLE, upstream="Toy", holds=lambda m: hasattr(m, "blocks")
    ) as moved:
        assert moved == {"trunk": BLOCKS}


def test_a_model_carrying_none_of_them_is_refused():
    model = torch.nn.Module()
    with (
        pytest.raises(ValueError, match=r"carries none of the trunks \['trunk'\]"),
        connector.connected(
            model, TABLE, upstream="Toy", parts=["trunk"], require_one="trunks"
        ),
    ):
        pass


def test_the_paths_start_at_the_root():
    class Nested(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = torch.nn.Module()
            self.inner.trunk = UpstreamStack()

    model = Nested()
    table = (connector.Part("trunk", ("trunk",), _build, _wrap),)
    with connector.connected(model, table, upstream="Toy", root=("inner",)) as moved:
        assert moved == {"trunk": BLOCKS}


def test_the_options_reach_the_wrap():
    model = Model()
    with connector.connected(model, TABLE, upstream="Toy", tag="other"):
        assert model.trunk.forward("a") == f"other:{BLOCKS}:a"


def test_a_compiled_module_is_unwrapped_before_its_forward_is_replaced():
    class Compiled(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner
            self.blocks = inner.blocks

        def forward(self, value: object) -> str:
            return self._orig_mod.forward(value)

    model = torch.nn.Module()
    inner = UpstreamStack()
    model.trunk = Compiled(inner)
    table = (connector.Part("trunk", ("trunk",), _build, _wrap),)
    with connector.connected(model, table, upstream="Toy") as moved:
        assert moved == {"trunk": BLOCKS}
        assert model.trunk.forward("a") == f"engine:{BLOCKS}:a"  # through the wrapper
        assert inner.forward("a") == f"engine:{BLOCKS}:a"
    assert inner.forward("a") == "upstream:a"


def test_the_forwards_go_back_when_the_body_raises():
    model = Model()
    original = model.trunk.forward
    with (
        contextlib.suppress(RuntimeError),
        connector.connected(model, TABLE, upstream="Toy"),
    ):
        msg = "the design loop failed"
        raise RuntimeError(msg)
    assert model.trunk.forward == original
    assert model.trunk.forward("a") == "upstream:a"


def test_every_model_a_run_builds_is_connected_at_its_first_call():
    class Runner(torch.nn.Module):
        def forward(self, value: object) -> str:
            return f"ran:{value}"

    entered = []

    @contextlib.contextmanager
    def enter(model: torch.nn.Module) -> Iterator[dict[str, int]]:
        entered.append(model)
        yield {"trunk": BLOCKS}

    inner = Runner.forward
    one, two = Runner(), Runner()
    with connector.on_first_use(Runner, enter) as moves:
        assert one("a") == "ran:a"
        assert one("b") == "ran:b"  # entered once per model, not per call
        assert two("c") == "ran:c"
        assert moves == [{"trunk": BLOCKS}, {"trunk": BLOCKS}]
        assert entered == [one, two]
    assert Runner.forward is inner


def test_a_checkpoint_switch_connects_the_model_again_over_the_new_weights():
    class Runner(torch.nn.Module):
        def forward(self, value: object) -> str:
            return f"ran:{value}"

        def load_checkpoint_weights(self, path: str) -> str:
            return f"loaded:{path}"

    log: list[str] = []

    @contextlib.contextmanager
    def enter(model: torch.nn.Module) -> Iterator[dict[str, int]]:
        log.append("on")
        try:
            yield {"trunk": BLOCKS}
        finally:
            log.append("off")

    forward, load = Runner.forward, Runner.load_checkpoint_weights
    one, two = Runner(), Runner()
    with connector.on_first_use(Runner, enter) as moves:
        # a model switched before its first call is connected by that call, once
        assert two.load_checkpoint_weights("b") == "loaded:b"
        assert log == []
        assert two("x") == "ran:x"
        assert log == ["on"]
        assert one("a") == "ran:a"
        assert one.load_checkpoint_weights("b") == "loaded:b"
        assert log == [
            "on",
            "on",
            "off",
            "on",
        ]  # the old connection off before the new one goes on
        assert one("c") == "ran:c"
        assert len(moves) == 2  # still one entry per model
    assert log[-2:] == ["off", "off"]
    assert Runner.forward is forward
    assert Runner.load_checkpoint_weights is load


def test_a_model_built_ahead_is_connected_by_ensure():
    class Runner(torch.nn.Module):
        def forward(self, value: object) -> str:
            return f"ran:{value}"

    entered: list[torch.nn.Module] = []

    @contextlib.contextmanager
    def enter(model: torch.nn.Module) -> Iterator[dict[str, int]]:
        entered.append(model)
        yield {"trunk": BLOCKS}

    model = Runner()
    with connector.on_first_use(Runner, enter):
        for ensure in connector.ENSURE:
            ensure(model)
        assert model("a") == "ran:a"
        assert entered == [model]  # the first call finds it connected
    assert not connector.ENSURE


def test_fine_bucket_follows_the_engine_switch_and_the_tight_extent_config():
    from foldjet_engine import _switches

    from foldjet.config import scoped_config

    assert connector.fine_bucket() == connector.BUCKET
    with _switches.override(**{connector.FINE_ENV: "1"}):
        assert connector.fine_bucket() == connector.FINE_BUCKET
        assert (
            connector.fine_bucket(128) == 128
        )  # only the default design bucket is refined
        with scoped_config({"design.tight_extent": False}):
            assert connector.fine_bucket() == connector.BUCKET


def test_af2_extent_is_16_rows_on_an_h100_only_and_follows_the_tight_extent_config(
    monkeypatch,
):
    from foldjet.config import scoped_config

    monkeypatch.setattr(connector, "_hopper", lambda: False)
    assert (
        connector.af2_extent() == connector.BUCKET
    )  # any other card keeps the 64 bucket
    monkeypatch.setattr(connector, "_hopper", lambda: True)
    assert connector.af2_extent() == connector.FINE_BUCKET
    assert (
        connector.af2_extent(128) == 128 and connector.af2_extent(0) == 0
    )  # only the default design bucket is refined
    with scoped_config({"design.tight_extent": False}):
        assert connector.af2_extent() == connector.BUCKET


def test_af2_fine_kernels_scope_turns_the_engine_granule_16_attention_on_and_back_off(
    monkeypatch,
):
    pytest.importorskip("foldjet_engine")
    from foldjet_engine import _switches
    from foldjet_engine.kernels.triangle_attention.cuda import h100_up64

    from foldjet.config import scoped_config

    monkeypatch.setattr(connector, "_hopper", lambda: True)
    before = h100_up64.FINE
    with connector.af2_fine_kernels(connector.BUCKET):
        assert h100_up64.FINE == 1 and _switches.ENV.get(connector.FINE_ENV, "0") == "1"
        assert h100_up64.fine(160) and not h100_up64.fine(192)
    assert before == h100_up64.FINE
    with connector.af2_fine_kernels(128):  # another bucket: nothing changes
        assert before == h100_up64.FINE
    with (
        scoped_config({"design.tight_extent": False}),
        connector.af2_fine_kernels(connector.BUCKET),
    ):
        assert before == h100_up64.FINE


def test_boltz_extent_is_16_rows_on_an_h100_only_and_follows_the_tight_extent_config(
    monkeypatch,
):
    from foldjet.config import scoped_config

    monkeypatch.setattr(connector, "_hopper", lambda: False)
    assert (
        connector.boltz_extent() == connector.BUCKET
    )  # any other card keeps the 64 bucket
    monkeypatch.setattr(connector, "_hopper", lambda: True)
    assert connector.boltz_extent() == connector.FINE_BUCKET
    assert (
        connector.boltz_extent(128) == 128 and connector.boltz_extent(0) == 0
    )  # only the default design bucket is refined
    with scoped_config({"design.tight_extent": False}):
        assert connector.boltz_extent() == connector.BUCKET


def test_boltz_fine_kernels_scope_turns_the_granule_16_attention_and_the_d128_rowpad_trimul_on_and_back_off(
    monkeypatch,
):
    pytest.importorskip("foldjet_engine")
    from foldjet_engine.kernels.integrations import trimul_h100
    from foldjet_engine.kernels.triangle_attention.cuda import h100_up64

    from foldjet.config import scoped_config

    monkeypatch.setattr(connector, "_hopper", lambda: True)
    before = (h100_up64.FINE, trimul_h100.ROWPAD_D128)
    with connector.boltz_fine_kernels(connector.BUCKET):
        assert (
            h100_up64.FINE == 1
            and trimul_h100.ROWPAD_D128 is True
            and h100_up64.nofill()
        )  # + the pre-filled LSE / delta padding rows
        assert (
            h100_up64.kvsplit() == 1
        )  # + the split-tail key-side backward (bit-identical; the engine default stays 0)
    assert (
        before == (h100_up64.FINE, trimul_h100.ROWPAD_D128)
        and not h100_up64.nofill()
        and h100_up64.kvsplit() == 0
    )
    with connector.boltz_fine_kernels(128):  # another bucket: nothing changes
        assert before == (h100_up64.FINE, trimul_h100.ROWPAD_D128)
    with (
        scoped_config({"design.tight_extent": False}),
        connector.boltz_fine_kernels(connector.BUCKET),
    ):
        assert before == (h100_up64.FINE, trimul_h100.ROWPAD_D128)
