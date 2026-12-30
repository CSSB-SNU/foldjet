"""Released-layout modules against frozen reference values.

``references/forward_fixtures.pt`` holds the outputs of the original AF-family
port (the pre-unification forward bodies, run once on the weights and inputs
built below and then retired) for three compositions: the diffusion token
transformer, the MSA block and the template embedding. Weights and inputs are
rebuilt here from the same seeds on the CPU, so only the outputs are stored.
"""

import copy

import pytest
import torch
from support import REFERENCE_ROOT, production_module

from foldjet.data.features.dense import Templates
from foldjet.models.checkpoints.legacy import _DenseBlocks
from foldjet.models.checkpoints.legacy.reference.composition import msa_row_update
from foldjet.models.modules.engine import graph as engine_graph
from foldjet.models.modules.engine.configure import activation_autocast, configure_model

GPU_PARITY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="AF-family GPU parity"
)

FIXTURES = torch.load(REFERENCE_ROOT / "forward_fixtures.pt")


def fill(model, seed):
    """Deterministic parameters, drawn from one CPU generator in sorted-name order."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            noise = torch.randn(p.shape, generator=g, dtype=torch.float32)
            if p.ndim > 1:
                p.copy_(0.035 * noise)
            elif name.endswith(("weight", "scale")):
                p.copy_(1.0 + 0.05 * noise)
            else:
                p.copy_(0.05 * noise)
    return model


def inputs(seed: int, *specs: tuple[str, tuple[int, ...]]) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    draw = {
        "randn": lambda shape: torch.randn(shape, generator=g),
        "rand": lambda shape: torch.rand(shape, generator=g),
        "randint20": lambda shape: torch.randint(0, 20, shape, generator=g),
    }
    return [draw[kind](shape) for kind, shape in specs]


@GPU_PARITY
def test_diffusion_composition_against_original():
    new = production_module("af3", "nn/diffusion_transformer.py").DiffusionTransformer(
        c_act=128, c_single_cond=128, c_pair_cond=16, num_head=16, num_blocks=4
    )
    new = configure_model(fill(new, 17), "pytorch", torch.bfloat16, "cuda")
    a, s, z, m = inputs(
        117,
        ("randn", (24, 128)),
        ("randn", (24, 128)),
        ("randn", (24, 24, 16)),
        ("rand", (24,)),
    )
    with torch.inference_mode(), activation_autocast(new):
        actual = new(
            a.cuda().bfloat16(),
            m.cuda() > 0.2,
            s.cuda().bfloat16(),
            z.cuda().bfloat16(),
        )
    torch.testing.assert_close(
        actual.cpu(), FIXTURES["diffusion"], rtol=0.02, atol=0.02
    )


@GPU_PARITY
def test_msa_order_against_original():
    new = production_module("af3", "nn/pairformer.py").EvoformerBlock()
    new = configure_model(fill(new, 19), "pytorch", torch.bfloat16, "cuda")
    msa, pair, pm, mm = inputs(
        119,
        ("randn", (7, 24, 64)),
        ("randn", (24, 24, 128)),
        ("rand", (24, 24)),
        ("rand", (7, 24)),
    )
    with torch.inference_mode(), activation_autocast(new):
        actual = new(
            msa.cuda().bfloat16(),
            pair.cuda().bfloat16(),
            (mm.cuda() > 0.2).float(),
            (pm.cuda() > 0.1).float(),
        )
    for a, b in zip(actual, FIXTURES["msa"], strict=True):
        if a is None:
            assert b is None
        else:
            # The released-layout block computes in its parameters' dtype (fp32
            # masters here), the reference in bf16: compare values.
            torch.testing.assert_close(a.float().cpu(), b.float(), rtol=0.01, atol=0.02)


def test_msa_chunking_preserves_batch_axes_and_gradients():
    x = torch.randn(2, 7, 4, 3, requires_grad=True)
    z = torch.randn(2, 4, 4, 5)
    fn = lambda m, p: 0.2 * m.square() + p.mean()
    transition = lambda m: m + m.sigmoid()
    actual = msa_row_update(
        x,
        z,
        attention_residual=lambda m, p: m + fn(m, p),
        transition_residual=transition,
        chunk_size=3,
    )
    expected = transition(x + fn(x, z))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x, retain_graph=True)[0],
        torch.autograd.grad(expected.sum(), x)[0],
    )


@pytest.mark.parametrize("count", [0, 1, 2])
@GPU_PARITY
def test_template_aggregation_and_masked_pair_stack(count):
    # The released-layout template stack (the runtime one is engine blocks).
    with engine_graph.use_dense_blocks(_DenseBlocks()):
        new = production_module("af3", "nn/template.py").TemplateEmbedding()
    new = configure_model(fill(new, 57), "pytorch", torch.bfloat16, "cuda")
    n = 16
    z, mask, aatype, pos, amask = inputs(
        157 + count,
        ("randn", (n, n, 128)),
        ("rand", (n, n)),
        ("randint20", (count, n)),
        ("randn", (count, n, 24, 3)),
        ("rand", (count, n, 24)),
    )
    chains = torch.arange(n) // 8
    same = (chains[:, None] == chains[None, :]).float().cuda()
    feature = Templates(
        aatype=aatype.cuda(), atom_positions=pos.cuda(), atom_mask=amask.cuda() > 0.1
    )
    with torch.inference_mode(), activation_autocast(new):
        actual = new(
            z.cuda().bfloat16(),
            copy.deepcopy(feature),
            (mask.cuda() > 0.15).float(),
            same,
        )
    expected = FIXTURES[f"template{count}"]
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.02)
    assert actual.shape == (n, n, 128)
