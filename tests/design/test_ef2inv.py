"""ef2inv's ESMFold2 folding trunk on the engine's pair-only pairformer blocks."""

import pytest
import torch

from foldjet.models.design import ef2inv
from foldjet.models.design.shared import connector

upstream = pytest.importorskip(
    "transformers.models.esmfold2.modeling_esmfold2_common",
    reason="ESMFold2's trunk is the Biohub transformers fork's (docs/guides/DESIGN.md)",
)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the engine blocks need a CUDA GPU"
)

#: Two blocks at a narrow pair width (the reference path is width-agnostic, which
#: keeps the test cheap), and a token count that is not a whole bucket.
BLOCKS, D_PAIR, TOKENS = 2, 64, 37

#: ESMFold2's released pair width, where the H100 kernels' contract is what matters.
D_RELEASE = 256


def _trunk(d_pair: int = D_PAIR, blocks: int = BLOCKS) -> torch.nn.Module:
    module = upstream.FoldingTrunk(n_layers=blocks, d_pair=d_pair, expansion_ratio=4)
    module.set_chunk_size(None)
    return module.cuda().eval()


def _inputs(
    generator: torch.Generator, d_pair: int = D_PAIR, tokens: int = TOKENS
) -> tuple[torch.Tensor, torch.Tensor]:
    pair = torch.randn(1, tokens, tokens, d_pair, device="cuda", generator=generator)
    mask = torch.ones(1, tokens, device="cuda")
    mask[:, -3:] = 0  # the run's pad tokens: a mask the blocks must honour
    return pair, mask[:, :, None] * mask[:, None, :]


def _relative(ours: torch.Tensor, theirs: torch.Tensor) -> float:
    ours, theirs = ours.float(), theirs.float()
    return float(((ours - theirs) ** 2).mean().sqrt() / (theirs**2).mean().sqrt())


def _on_meta(stack: torch.nn.Module) -> list[str]:
    """What the stack is still missing: it is built on the meta device and then tied."""
    return [
        name
        for name, tensor in (*stack.named_parameters(), *stack.named_buffers())
        if tensor.device.type == "meta"
    ]


def _call(
    module: torch.nn.Module, backend: str = "pytorch", *, recompute: bool = True
) -> tuple[object, torch.nn.Module]:
    stack = ef2inv.engine_trunk(module, backend=backend)
    return ef2inv._engine_forward(stack, module, recompute=recompute), stack


def _grads(
    module: torch.nn.Module,
    call: object,
    pair: torch.Tensor,
    pair_mask: torch.Tensor,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """``call``'s gradient into the pair and into ``module``'s own parameters."""
    for p in module.parameters():
        p.grad = None
    x = pair.clone().requires_grad_()
    call(x, pair_attention_mask=pair_mask).backward(dy)
    return x.grad.clone(), [p.grad.clone() for p in module.parameters()]


def test_the_blocks_are_upstreams():
    """The engine stack on upstream's own weights computes upstream's trunk."""
    module = _trunk()
    pair, pair_mask = _inputs(torch.Generator("cuda").manual_seed(7))
    with torch.no_grad():
        theirs = module(pair, pair_attention_mask=pair_mask)
        ours, _ = _call(module)
        mine = ours(pair, pair_attention_mask=pair_mask)
    assert mine.shape == theirs.shape
    assert _relative(mine, theirs) < 1e-6


def test_the_parameters_are_upstreams_own():
    """Nothing is copied: every engine leaf lives in upstream's own storage."""
    module = _trunk()
    stack = ef2inv.engine_trunk(module, backend="pytorch")
    theirs = {p.untyped_storage().data_ptr() for p in module.parameters()}
    ours = [p.untyped_storage().data_ptr() for p in stack.parameters()]
    assert _on_meta(stack) == []  # built on meta, every tensor tied to upstream's
    assert set(ours) <= theirs
    leaves = len(ef2inv.BLOCK) + sum(len(v) for v in ef2inv.BLOCK_PACKED.values())
    assert len(ours) == leaves * BLOCKS, (leaves, BLOCKS)


def test_the_packed_projections_are_views_in_upstreams_order():
    """``proj_bundle`` is ``[left | right | left_gate | right_gate]`` and ``w12`` is
    ``[silu half | gate half]``, as contiguous views, not copies."""
    module = _trunk()
    stack = ef2inv.engine_trunk(module, backend="pytorch")
    block, ours = module.blocks[0], stack.pairformer_blocks[0]
    bundle = block.tri_mul_out._engine.proj_bundle.weight
    c = bundle.shape[0] // 4
    tri = ours.tri_multi_outgoing
    for index, name in enumerate(
        ("to_left", "to_right", "to_left_gate", "to_right_gate")
    ):
        weight = getattr(tri, name).weight
        assert weight.data_ptr() == bundle[index * c].data_ptr()
        assert torch.equal(weight, bundle[index * c : (index + 1) * c])
        assert weight.is_contiguous()
    w12 = block.pair_transition.ffn.w12.weight
    half = w12.shape[0] // 2
    assert torch.equal(ours.transition_pair.expand_a.weight, w12[:half])
    assert torch.equal(ours.transition_pair.expand_b.weight, w12[half:])


def test_the_engine_block_has_no_triangle_attention_and_no_single_track():
    """ESMFold2's trunk block is the pair-only one: triangle multiplications and a
    transition, nothing else."""
    stack = ef2inv.engine_trunk(_trunk(), backend="pytorch")
    block = stack.pairformer_blocks[0]
    assert stack.config.use_triangle_attention is False
    assert stack.config.d_single == 0
    assert block.tri_atten_starting is None
    assert block.tri_atten_ending is None
    assert not hasattr(block, "single_attention")
    # the released width: the hidden channels of the triangle update ARE the pair width
    wide = ef2inv.engine_trunk(_trunk(D_RELEASE, 1), backend="pytorch")
    assert wide.config.d_pair == D_RELEASE
    assert wide.config.d_hidden_tri_multi == D_RELEASE
    assert wide.config.pair_transition_n == 4


def test_a_block_it_does_not_know_is_refused():
    """A module that is not ESMFold2's block raises rather than tying part of it."""
    module = _trunk()
    del module.blocks[0].tri_mul_out._engine.proj_gate
    with pytest.raises(KeyError, match="not an ESMFold2"):
        ef2inv.engine_trunk(module, backend="pytorch")


def test_a_pair_mask_that_is_not_an_outer_product_is_refused():
    """The engine's blocks take a ``[B, L]`` residue mask; another pair mask raises."""
    module = _trunk()
    pair, pair_mask = _inputs(torch.Generator("cuda").manual_seed(29))
    pair_mask = pair_mask.clone()
    pair_mask[0, 0, 1] = 0
    call, _ = _call(module)
    with pytest.raises(ValueError, match="not the outer product"):
        call(pair, pair_attention_mask=pair_mask)


def test_the_mask_is_honoured():
    """A trunk run over padded tokens gives the live tokens what the short run does."""
    module = _trunk()
    generator = torch.Generator("cuda").manual_seed(31)
    pair, _ = _inputs(generator)
    mask = torch.ones(1, TOKENS, device="cuda")
    mask[:, -5:] = 0
    call, _ = _call(module)
    with torch.no_grad():
        padded = call(pair, pair_attention_mask=mask[:, :, None] * mask[:, None, :])
        short = call(pair[:, :-5, :-5].contiguous())
    assert _relative(padded[:, :-5, :-5], short) < 1e-6


def test_the_gradients_are_upstreams():
    """The design loop back-propagates through the trunk: the engine stack's input and
    parameter gradients are upstream's."""
    module = _trunk()
    pair, pair_mask = _inputs(torch.Generator("cuda").manual_seed(11))
    dy = torch.randn_like(pair)
    their_pair, their_params = _grads(module, module, pair, pair_mask, dy)
    call, _ = _call(module)
    our_pair, our_params = _grads(module, call, pair, pair_mask, dy)
    assert _relative(our_pair, their_pair) < 1e-5
    for theirs, ours in zip(their_params, our_params, strict=True):
        assert _relative(ours, theirs) < 1e-5


def test_keeping_the_activations_gives_the_same_gradients():
    """``recompute=False`` drops upstream's per-block checkpointing: the same gradients,
    the backward's second forward saved, more memory held."""
    module = _trunk()
    pair, pair_mask = _inputs(torch.Generator("cuda").manual_seed(19))
    dy = torch.randn_like(pair)
    on, _ = _call(module, recompute=True)
    off, _ = _call(module, recompute=False)
    checkpointed, params = _grads(module, on, pair, pair_mask, dy)
    kept, kept_params = _grads(module, off, pair, pair_mask, dy)
    assert _relative(kept, checkpointed) < 1e-6
    for theirs, ours in zip(params, kept_params, strict=True):
        assert _relative(ours, theirs) < 1e-6


def test_the_connected_model_runs_the_engine_and_gives_the_module_back():
    """``connect`` replaces only the forwards, and puts upstream's back afterwards."""

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.folding_trunk = _trunk()
            self.confidence_head = torch.nn.Module()
            self.confidence_head.folding_trunk = _trunk(D_PAIR, 1)

    model = Model()
    pair, pair_mask = _inputs(torch.Generator("cuda").manual_seed(13))
    with torch.no_grad():
        theirs = model.folding_trunk(pair, pair_attention_mask=pair_mask)
        their_head = model.confidence_head.folding_trunk(
            pair, pair_attention_mask=pair_mask
        )
        with ef2inv.connect(model, backend="pytorch") as moved:
            assert moved == {"trunk": BLOCKS, "confidence": 1}
            ours = model.folding_trunk(pair, pair_attention_mask=pair_mask)
            our_head = model.confidence_head.folding_trunk(
                pair, pair_attention_mask=pair_mask
            )
        assert _relative(ours, theirs) < 1e-6
        assert _relative(our_head, their_head) < 1e-6
        back = model.folding_trunk(pair, pair_attention_mask=pair_mask)
    assert _relative(back, theirs) == 0.0


def test_only_the_parts_asked_for_are_moved():
    """``parts`` moves a subset; an unknown name raises before anything is moved."""

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.folding_trunk = _trunk()

    model = Model()
    with ef2inv.connect(model, backend="pytorch", parts=["trunk"]) as moved:
        assert moved == {"trunk": BLOCKS}
    with (
        pytest.raises(ValueError, match="no trunk"),
        ef2inv.connect(model, backend="pytorch", parts=["diffusion"]),
    ):
        pass
    with (
        pytest.raises(ValueError, match="none of the trunks"),
        ef2inv.connect(model, backend="pytorch", parts=["coda"]),
    ):
        pass


def test_the_stack_takes_upstreams_train_eval_mode():
    """nn.Module's default is train; upstream's trunk is in eval, and so is ours."""
    module = _trunk()
    assert not module.training
    assert not ef2inv.engine_trunk(module, backend="pytorch").training
    module.train()
    assert ef2inv.engine_trunk(module, backend="pytorch").training


def test_the_backend_table_is_the_measured_cards():
    """``auto`` never silently falls back: an unmeasured card raises."""
    assert ef2inv._BACKENDS == {(9, 0): "cuda", (12, 0): "triton"}
    assert (
        ef2inv.backend_for_this_gpu()
        == ef2inv._BACKENDS[torch.cuda.get_device_capability()]
    )


def test_the_design_bucket_is_64_for_a_grad_call_too():
    """The design bucket is 64 tokens, grad-enabled calls included: the engine pads a training call to the H100 TriMul
    granule (128) itself, on the key axis only (``trimul_h100.update_rowpadded``)."""
    assert (ef2inv.BUCKET, ef2inv.GRANULE) == (64, 128)
    assert ef2inv._bucket(grad=False) == 64
    assert ef2inv._bucket(grad=True) == 64


@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0),
    reason="the granule is the H100 TriMul training contract",
)
def test_grad_route_takes_any_length_by_padding_to_the_granule():
    """Measured, not read: at d_pair 256 the engine's cuda triangle multiplication now
    takes a grad-enabled call at every token count, 64 and 192 included.

    It refused those two until the engine grew a ``train_padded`` route, which pads the
    pair to the next multiple of 128 inside the kernel instead of turning the call away:
    the granule is still 128 (no training kernel can tile across a pair row), it is just
    no longer the caller's problem. The connector buckets grad
    calls at 64 like every other call and leaves the granule to the engine (at 210 and 215 both roads
    land on 256)."""
    stack = ef2inv.engine_trunk(_trunk(D_RELEASE, 1), backend="cuda")
    block = stack.pairformer_blocks[0]
    served = {}
    for tokens in (64, 128, 192, 256):
        pair = torch.zeros(
            1, tokens, tokens, D_RELEASE, device="cuda", dtype=torch.bfloat16
        )
        mask = torch.ones(1, tokens, dtype=torch.bool, device="cuda")
        for grad in (False, True):
            with torch.set_grad_enabled(grad):
                served[tokens, grad] = block.unsupported(pair, mask) is None
        del pair, mask
    assert all(served[tokens, False] for tokens in (64, 128, 192, 256))
    assert all(served[tokens, True] for tokens in (64, 128, 192, 256))
    assert ef2inv._bucket(grad=True) == 64
    assert ef2inv.GRANULE == 128
    assert 210 + connector.pad_to(210, 128) == 210 + connector.pad_to(210, 64) == 256


@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0),
    reason="the kernels this padding exists for are the H100's",
)
def test_the_connected_trunk_pads_a_grad_call_onto_the_kernel():
    """A design-shaped grad call at a token count the kernel would refuse runs anyway:
    the connector pads it to its bucket (the engine to its granule) and masks the padding out."""
    module = _trunk(D_RELEASE, 1)
    call, stack = _call(module, backend="cuda")
    assert stack.backend == "cuda"
    tokens = 100  # neither a multiple of 64 nor of 128
    pair = torch.randn(1, tokens, tokens, D_RELEASE, device="cuda") * 0.3
    mask = torch.ones(1, tokens, device="cuda")
    pair_mask = mask[:, :, None] * mask[:, None, :]
    x = pair.clone().requires_grad_()
    out = call(x, pair_attention_mask=pair_mask)
    out.float().square().mean().backward()
    assert out.shape == pair.shape
    assert out.dtype == pair.dtype  # handed back in the dtype upstream passed in
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_too_many_tokens_under_grad_is_refused_by_name():
    """Past the H100 TriMul training contract's length the connector says so rather than
    letting the block raise mid-trunk."""
    module = _trunk(D_RELEASE, 1)
    call, _ = _call(module, backend="cuda")
    pair = torch.zeros(1, ef2inv.MAX_GRAD_TOKENS + 1, 1, 1, device="cuda")
    with torch.enable_grad(), pytest.raises(ValueError, match="MAX_GRAD_TOKENS"):
        call(pair)
