"""The masked-LM gradient's ESM-C stack on the engine's block glue (``design_glue``: residual add + LayerNorm, QK norm + rotary, SwiGLU) against the torch
statements it replaces, each measured against an fp64 evaluation of the same (bf16-rounded) weights: output and input gradient."""

from __future__ import annotations

import copy

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA card"
)


def _stack():
    from foldjet.models.modules.esmc.modeling import TransformerStack

    torch.manual_seed(0)
    stack = TransformerStack(256, 4, 3, expansion_ratio=8 / 3)
    for p in stack.parameters():
        with torch.no_grad():
            p.copy_(
                torch.randn_like(p) * (0.05 if p.dim() > 1 else 0.2)
                + (1.0 if p.dim() == 1 else 0.0)
            )
    return stack.cuda().bfloat16().requires_grad_(False)


def _err(a, ref):
    d = a.double() - ref.double()
    return d.pow(2).mean().sqrt().item() / ref.double().pow(
        2
    ).mean().sqrt().item(), d.abs().max().item() / ref.double().abs().max().item()


@pytest.mark.parametrize("shape", [(4, 62), (1, 37)])
def test_block_glue_is_as_accurate_as_the_torch_statements(shape, monkeypatch):
    from foldjet.models.modules.esmc import modeling

    stack = _stack()
    assert stack._fused_serves(
        torch.zeros(1, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    )
    reference = copy.deepcopy(stack).double()
    x = (torch.randn(*shape, 256, device="cuda") * 2).bfloat16()
    gradient = torch.randn(*shape, 256, device="cuda").bfloat16()

    def run(model, dtype, fused):
        monkeypatch.setattr(modeling, "FUSED_BLOCK", fused)
        xi = x.to(dtype).clone().requires_grad_()
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
        ):
            out = model(xi)[1]
        (dx,) = torch.autograd.grad(out, xi, gradient.to(out.dtype))
        return out.detach(), dx

    ref_out, ref_dx = run(reference, torch.float64, False)
    results = {}
    for name, fused in (("glue", True), ("torch", False)):
        out, dx = run(stack, torch.bfloat16, fused)
        results[name] = (_err(out, ref_out), _err(dx, ref_dx))
        print(name, results[name])
    for (gr, gm), (tr, tm) in zip(results["glue"], results["torch"], strict=True):
        assert gr <= 1.1 * tr + 1e-6
        assert gm <= 1.25 * tm + 1e-6


def test_block_glue_is_not_taken_when_a_weight_needs_a_gradient_or_the_stream_does_not():
    stack = _stack()
    x = torch.zeros(1, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    assert stack._fused_serves(x)
    assert not stack._fused_serves(x.detach())  # no input gradient asked for
    assert not stack._fused_serves(
        x.float().detach().requires_grad_()
    )  # not a bf16 stream
    stack.blocks[1].ffn.fc2_weight.requires_grad_(
        True
    )  # a parameter gradient the glue does not compute
    assert not stack._fused_serves(x)


def test_tower_forward_glue_is_as_accurate_as_the_torch_statements(monkeypatch):
    """The folding tower's forward (no gradient, fp32 LayerNorm values as the tower keeps them, two chains under a chain mask, hidden states collected) on the
    block glue, against the module's torch statements, each measured against an fp64 evaluation of the same weights."""
    from foldjet.models.modules import language_model
    from foldjet.models.modules.esmc import modeling

    stack = _stack()
    reference = copy.deepcopy(stack).double()
    language_model._prepare_esmc_norms(stack)
    language_model.inference_precision(stack, torch.device("cuda"), torch.bfloat16)
    x = (torch.randn(1, 44, 256, device="cuda") * 2).bfloat16()
    chain = torch.cat([torch.zeros(1, 30), torch.ones(1, 14)], dim=1).long().cuda()
    collect = [0, 1, 3]

    def run(model, tensor, fused):
        monkeypatch.setattr(modeling, "FUSED_FOLD_TOWER", fused)
        with torch.no_grad():
            norm, stream, collected, _ = model(
                tensor, sequence_id=chain, layers_to_collect=collect
            )
        return [norm, stream, *collected]

    assert stack._fused_serves(x, forward_only=True)
    assert not stack._fused_serves(
        x.requires_grad_(), forward_only=True
    )  # a stream the caller differentiates takes the gradient glue
    x = x.detach()
    ref = run(reference, x.double(), False)
    glue, plain = run(stack, x, True), run(stack, x, False)
    assert len(glue) == len(plain) == len(ref) == 2 + len(collect)
    for g, p, r in zip(glue, plain, ref, strict=True):
        eg, ep = _err(g, r), _err(p, r)
        print(eg, ep)
        assert eg[0] <= 1.1 * ep[0] + 1e-6
        assert eg[1] <= 1.25 * ep[1] + 1e-6


def test_prefix_gradient_batch_and_collection_in_the_gradient_glue():
    """A batch that carries a forward-only sequence beside the differentiated ones (the ef2inv joint pass): ``grad_batch`` runs the backward GEMMs on the
    first rows only, with their input gradient equal to the plain batch's, zero for the rest; the hidden states collected equal the plain call's."""
    stack = _stack()
    x = (torch.randn(3, 40, 256, device="cuda") * 2).bfloat16()
    gradient = torch.randn(3, 40, 256, device="cuda").bfloat16()
    gradient[2] = 0  # nothing downstream reads the forward-only row
    collect = list(range(len(stack.blocks) + 1))

    def run(grad_batch):
        xi = x.clone().requires_grad_()
        norm, _, collected, _ = stack(
            xi, layers_to_collect=collect, grad_batch=grad_batch
        )
        (dx,) = torch.autograd.grad(norm, xi, gradient)
        return dx, collected

    dx_plain, hidden_plain = run(None)
    dx_prefix, hidden_prefix = run(2)
    assert len(hidden_plain) == len(hidden_prefix) == len(collect)
    assert all(
        torch.equal(a, b) for a, b in zip(hidden_plain, hidden_prefix, strict=True)
    )
    assert torch.equal(dx_prefix[2:], torch.zeros_like(dx_prefix[2:]))
    # the rows are independent: the same gradient for the differentiated ones (the GEMM tile may change, so equal to bf16 rounding)
    err, worst = _err(dx_prefix[:2], dx_plain[:2])
    assert err < 2e-2 and worst < 1e-1, (err, worst)
