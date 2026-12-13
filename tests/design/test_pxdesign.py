"""PXDesign's token diffusion transformer on the engine's blocks."""

import pytest
import torch

from foldjet.design import pxdesign

upstream = pytest.importorskip(
    "protenix.model.modules.transformer",
    reason="PXDesign's token transformer is upstream's (docs/guides/DESIGN.md)",
)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the engine blocks need a CUDA GPU"
)

#: Two blocks at the release's widths, and a token count that is not a whole tile.
BLOCKS, D_SINGLE, D_COND, D_PAIR, HEADS, TOKENS, SAMPLES = 2, 768, 384, 128, 16, 196, 3


def _module() -> torch.nn.Module:
    module = upstream.DiffusionTransformer(
        c_a=D_SINGLE, c_s=D_COND, c_z=D_PAIR, n_blocks=BLOCKS, n_heads=HEADS
    )
    return module.cuda().eval()


def _inputs(generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    kw = {"device": "cuda", "generator": generator}
    a = torch.randn(SAMPLES, TOKENS, D_SINGLE, **kw)
    s = torch.randn(SAMPLES, TOKENS, D_COND, **kw)
    pair = torch.randn(TOKENS, TOKENS, D_PAIR, **kw)
    return a, s, pair.expand(SAMPLES, TOKENS, TOKENS, D_PAIR)


def _relative(ours: torch.Tensor, theirs: torch.Tensor) -> float:
    return float(((ours - theirs) ** 2).mean().sqrt() / (theirs**2).mean().sqrt())


def test_the_engine_blocks_are_upstreams():
    """The engine stack on upstream's own parameters computes upstream's block."""
    module = _module()
    a, s, z = _inputs(torch.Generator("cuda").manual_seed(7))
    with torch.no_grad():
        theirs = module(a, s, z)
        stack = pxdesign.engine_token_transformer(module, backend="pytorch")
        ours = pxdesign._engine_forward(stack, module)(a, s, z)
    assert ours.shape == theirs.shape  # the padding to a whole tile is sliced away
    assert _relative(ours, theirs) < 1e-5


def test_the_parameters_are_upstreams_own():
    """Nothing is copied: the stack trains and runs on upstream's parameter objects."""
    module = _module()
    stack = pxdesign.engine_token_transformer(module, backend="pytorch")
    theirs = {p.data_ptr() for p in module.parameters()}
    ours = [p.data_ptr() for p in stack.parameters()]
    leaves = len(pxdesign.TOKEN_BLOCK)
    assert len(ours) == leaves * BLOCKS, (leaves, BLOCKS)
    assert set(ours) <= theirs


def test_a_block_it_does_not_know_is_refused():
    """A module that is not PXDesign's block raises rather than tying part of it."""
    module = _module()
    del module.blocks[0].attention_pair_bias.attention.linear_g
    with pytest.raises(KeyError, match="not PXDesign's diffusion block"):
        pxdesign.engine_token_transformer(module, backend="pytorch")


def test_a_pair_that_differs_per_sample_is_refused():
    """The blocks take one pair for all samples; a per-sample pair is not cut."""
    module = _module()
    a, s, z = _inputs(torch.Generator("cuda").manual_seed(11))
    stack = pxdesign.engine_token_transformer(module, backend="pytorch")
    call = pxdesign._engine_forward(stack, module)
    with pytest.raises(ValueError, match="not a broadcast of one"):
        call(a, s, z.contiguous())


def test_the_connected_model_runs_the_engine_and_gives_the_module_back():
    """``connect`` replaces only the forward, and puts upstream's back afterwards."""

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.diffusion_module = torch.nn.Module()
            self.diffusion_module.diffusion_transformer = _module()

    model = Model()
    module = model.diffusion_module.diffusion_transformer
    a, s, z = _inputs(torch.Generator("cuda").manual_seed(13))
    with torch.no_grad():
        theirs = module(a, s, z)
        with pxdesign.connect(model, backend="pytorch") as blocks:
            assert blocks == BLOCKS
            assert _relative(module(a, s, z), theirs) < 1e-5
        assert _relative(module(a, s, z), theirs) == 0.0
