"""BoltzDesign1's Boltz-1 Pairformer stacks on the engine's blocks."""

import types

import pytest
import torch

from foldjet.design import boltzdesign

upstream = pytest.importorskip(
    "boltz.model.modules.trunk",
    reason="BoltzDesign1's trunk is Boltz-1's (docs/guides/DESIGN.md)",
)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the engine blocks need a CUDA GPU"
)

#: Two blocks at the release's widths, and a token count that is not a whole bucket.
BLOCKS, D_SINGLE, D_PAIR, TOKENS = 2, 384, 128, 96

#: How many tokens of the batch are padding, so the mask has a ragged tail.
MASKED = 7

#: What the engine's fp32 composition costs against upstream's own, relative rms. The
#: two chains are the same statements in a different order, so what is left is fp32
#: rounding: measured 2.4e-07 (pair) and 3.2e-06 (single) over two released blocks.
FP32 = 5e-6

#: The same, through the backward. An fp32 rounding in the forward is amplified by the
#: stack's backward (measured 1.0e-04 / 1.3e-04 over two released blocks, 2.1e-03 over
#: the whole released 48-block trunk): this is the trunk's own conditioning, not the
#: connection's, and the number to watch is how it grows with the stack.
FP32_GRADIENT = 1e-3

#: How much further than upstream's own bf16 the engine's bf16 kernels may be.
#: Boltz-1 runs this trunk at fp32 on purpose (``precision=32``, and the triangle
#: multiplication and both attentions cast to fp32 inside an autocast region), so bf16
#: anywhere in it is a large change -- the question a kernel can be held to is whether
#: it is a larger change than upstream's own cast, not whether it is small.
BF16_MARGIN = 1.5


def _module(**kwargs: object) -> torch.nn.Module:
    """Upstream's stack with every weight drawn.

    Boltz's own initialisation zeroes each update's output projection
    (``initialize.final_init_``), so a freshly built stack is the identity and would
    agree with anything. Every matrix is redrawn here at its own fan-in, which leaves
    a stack that actually updates; the LayerNorm affines keep Boltz's 1 / 0, because a
    drawn LayerNorm scale makes the stack ill-conditioned rather than merely random.
    """
    module = upstream.PairformerModule(
        token_s=D_SINGLE, token_z=D_PAIR, num_blocks=BLOCKS, **kwargs
    )
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in module.parameters():
            if parameter.ndim != 2:  # a LayerNorm affine or a projection bias
                continue
            scale = parameter.shape[1] ** -0.5
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)
    return module.cuda().eval().float()


def _inputs() -> tuple[torch.Tensor, ...]:
    generator = torch.Generator("cuda").manual_seed(11)
    kw = {"device": "cuda", "generator": generator}
    single = torch.randn(1, TOKENS, D_SINGLE, **kw)
    pair = torch.randn(1, TOKENS, TOKENS, D_PAIR, **kw) * 0.5
    mask = torch.ones(1, TOKENS, device="cuda")
    mask[:, -MASKED:] = 0  # a ragged tail, as a padded design batch has
    return single, pair, mask, mask[:, :, None] * mask[:, None, :]


def _relative(ours: torch.Tensor, theirs: torch.Tensor) -> float:
    return float(((ours - theirs) ** 2).mean().sqrt() / (theirs**2).mean().sqrt())


def _real(tensor: torch.Tensor) -> torch.Tensor:
    """What the mask keeps.

    Upstream masks a triangle attention's keys with the pair mask, so a masked query
    row sees every key masked and softmaxes to uniform; the engine's blocks mask the
    keys with the token mask and a masked row still attends over the real ones. A
    masked row reaches no real row and every loss drops it, so the comparison is over
    the rows the mask keeps.
    """
    kept = TOKENS - MASKED
    return tensor[:, :kept, :kept] if tensor.dim() == _PAIR_DIMS else tensor[:, :kept]


#: What a pair holds: ``(B, L, L, d)``.
_PAIR_DIMS = 4


def _step(forward, single, pair, mask, pair_mask):  # noqa: ANN202
    """One hallucination step's shape: the stack, a scalar loss, and its backward.

    The loss is masked, as every loss BoltzDesign1 descends is: a masked row is the
    one place the two stacks disagree (see :func:`_real`), and a loss that read it
    would carry that disagreement into the gradient of the real rows.
    """
    single = single.clone().requires_grad_(requires_grad=True)
    pair = pair.clone().requires_grad_(requires_grad=True)
    out_single, out_pair = forward(single, pair, mask, pair_mask)
    loss = (out_single.float() ** 2 * mask[..., None]).mean()
    loss = loss + (out_pair.float() ** 2 * pair_mask[..., None]).mean()
    loss.backward()
    return out_single.detach(), out_pair.detach(), single.grad, pair.grad


def _engine(module: torch.nn.Module, backend: str):  # noqa: ANN202
    stack = boltzdesign.engine_pairformer(module, backend=backend)
    chosen = boltzdesign.backend_for_this_gpu() if backend == "auto" else backend
    return stack, boltzdesign._engine_forward(
        stack,
        boltzdesign._DTYPES.get(chosen),
        # these layers update the single track, so they take the kernel's whole tile
        boltzdesign.SINGLE_TRACK_BUCKET,
    )


def _on_meta(stack: torch.nn.Module) -> list[str]:
    """What the stack is still missing: it is built on meta and then tied."""
    return boltzdesign._left_on_meta(stack)


def test_the_engine_blocks_are_upstreams():
    """The engine stack on upstream's own parameters computes upstream's layer."""
    module = _module()
    got = _inputs()
    theirs = _step(module.forward, *got)
    _, forward = _engine(module, "pytorch")
    ours = _step(forward, *got)
    for name, a, b in zip(("single", "pair"), ours, theirs, strict=False):
        assert a.shape == b.shape, name  # the padding to a bucket is sliced away
        assert _relative(_real(a), _real(b)) < FP32, name


def test_the_gradient_through_the_stack_is_upstreams():
    """Hallucination descends through the stack: its backward must be upstream's."""
    module = _module()
    got = _inputs()
    theirs = _step(module.forward, *got)
    _, forward = _engine(module, "pytorch")
    ours = _step(forward, *got)
    for name, a, b in zip(("d_single", "d_pair"), ours[2:], theirs[2:], strict=False):
        assert _relative(_real(a), _real(b)) < FP32_GRADIENT, name


def test_only_the_masked_rows_differ():
    """The difference is the masked rows, and it is there (not a mask nobody set)."""
    module = _module()
    got = _inputs()
    theirs = _step(module.forward, *got)
    _, forward = _engine(module, "pytorch")
    ours = _step(forward, *got)
    whole = _relative(ours[1], theirs[1])
    real = _relative(_real(ours[1]), _real(theirs[1]))
    assert real < FP32, real
    assert whole > 1e-3, whole  # upstream's uniform softmax on a fully masked row


def test_the_cuda_blocks_cost_no_more_than_upstreams_own_bf16():
    """The H100 kernels are bf16, and bf16 is what this trunk is not.

    The yardstick is upstream itself under a bf16 autocast: whatever the engine's
    kernels do to the stack must be no worse than that, forward and backward.
    """
    if torch.cuda.get_device_capability() not in boltzdesign._BACKENDS:
        pytest.skip("no engine Pairformer backend for this card")
    module = _module()
    got = _inputs()
    theirs = _step(module.forward, *got)

    def cast(*args):  # noqa: ANN002, ANN202
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return module.forward(*args)

    upstream_bf16 = _step(cast, *got)
    _, forward = _engine(module, "auto")
    ours = _step(forward, *got)
    names = ("single", "pair", "d_single", "d_pair")
    for name, a, b, reference in zip(names, ours, theirs, upstream_bf16, strict=True):
        theirs_cost = _relative(_real(reference), _real(b))
        ours_cost = _relative(_real(a), _real(b))
        assert ours_cost < max(theirs_cost * BF16_MARGIN, 1e-2), (
            name,
            ours_cost,
            theirs_cost,
        )


def test_the_parameters_are_upstreams_own():
    """Nothing is copied: the stack runs upstream's parameters and their views."""
    module = _module()
    stack, _ = _engine(module, "pytorch")
    theirs = {p.data_ptr() for p in module.parameters()}
    storages = {p.untyped_storage().data_ptr() for p in module.parameters()}
    assert _on_meta(stack) == []  # built on meta, every tensor tied to upstream's
    ours = [p.data_ptr() for p in stack.parameters()]
    assert len(ours) == len(boltzdesign.PAIRFORMER_BLOCK) * BLOCKS
    assert set(ours) <= theirs
    for block in stack.pairformer_blocks:
        for name in boltzdesign.PAIRFORMER_SPLIT:
            owner, _, leaf = name.rpartition(".")
            half = getattr(block.get_submodule(owner), leaf)
            # a view of upstream's fused Linear(c, 2c): the same storage, no copy
            assert half.untyped_storage().data_ptr() in storages, name
            assert not isinstance(half, torch.nn.Parameter), name


def test_the_fused_halves_carry_their_gradient_home():
    """A half's gradient lands on upstream's fused parameter through the slice."""
    module = _module()
    _, forward = _engine(module, "pytorch")
    _step(forward, *_inputs())
    fused = module.layers[0].tri_mul_out.p_in.weight
    assert fused.grad is not None
    rows = fused.shape[0] // 2
    assert fused.grad[:rows].abs().sum() > 0  # the left factor
    assert fused.grad[rows:].abs().sum() > 0  # the right factor


def test_only_the_cancelling_bias_has_no_gradient():
    """``proj_z.0.bias`` shifts every logit of a head alike: the softmax drops it."""
    module = _module()
    _, forward = _engine(module, "pytorch")
    _step(forward, *_inputs())
    without = sorted(n for n, p in module.named_parameters() if p.grad is None)
    assert without == [
        f"layers.{index}.{name}"
        for index in range(BLOCKS)
        for name in boltzdesign.DROPPED
    ]


def test_a_pair_only_stack_is_taken_too():
    """A confidence stack's layers may hold no single track (``no_update_s``)."""
    module = _module(no_update_s=True)
    got = _inputs()
    theirs = module.forward(*got)
    _, forward = _engine(module, "pytorch")
    ours = forward(*got)
    assert _on_meta(_engine(module, "pytorch")[0]) == []
    for name, a, b in zip(("single", "pair"), ours, theirs, strict=False):
        assert _relative(_real(a), _real(b)) < FP32, name


def test_connect_puts_the_forward_back():
    """The module objects stay upstream's: only ``forward`` is the engine's."""
    module = _module()
    model = types.SimpleNamespace(pairformer_module=module)
    original = module.forward
    with boltzdesign.connect(model, backend="pytorch", parts=["trunk"]) as moved:
        assert moved == {"trunk": BLOCKS}
        assert module.forward is not original
        assert model.pairformer_module is module
    assert module.forward == original


def test_connect_skips_a_stack_the_release_has_not():
    """``confidence_prediction`` off: there is no confidence stack to move."""
    module = _module()
    model = types.SimpleNamespace(pairformer_module=module)
    with boltzdesign.connect(model, backend="pytorch") as moved:
        assert moved == {"trunk": BLOCKS}


def test_an_unknown_part_raises():
    model = types.SimpleNamespace()
    with (
        pytest.raises(ValueError, match="has no part"),
        boltzdesign.connect(model, parts=["msa"]),
    ):
        pass


def test_the_release_draws_every_weight_twice_and_can_be_told_not_to():
    """``without_random_init`` silences the scipy draw a checkpoint load overwrites.

    ``Boltz1.load_from_checkpoint`` constructs the model, which runs
    ``boltz.model.layers.initialize`` over every matrix (``truncnorm.rvs`` on the
    host), and then loads the state dict over all of it. Inside the context the
    initialisers return without drawing; outside it they draw again, so nothing is
    left patched."""
    initialize = pytest.importorskip("boltz.model.layers.initialize")
    weights = torch.zeros(64, 64)
    with boltzdesign.without_random_init() as silenced:
        assert "trunc_normal_init_" in silenced
        assert "gating_init_" in silenced
        for name in silenced:
            getattr(initialize, name)(weights)
        assert torch.count_nonzero(weights) == 0
    initialize.trunc_normal_init_(weights)
    assert torch.count_nonzero(weights) > 0
