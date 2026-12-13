"""PXDesign (ByteDance, Apache-2.0) with its token diffusion transformer on the engine.

PXDesign designs a binder by diffusion alone: its release holds no trunk, only the
condition embedder (1.2 M parameters, once a design) and a Protenix diffusion module
(137.8 M), which the sampler runs ``N_step`` times for every batch of samples.
Measured
on an H100 at the quick-start target (196 tokens, 1,250 atoms, 16 samples), one call of
that module takes 57.8 ms, of which the token transformer is 27.9 ms (48 %), the atom
attention encoder and decoder 14.9 and 12.8 ms, and the conditioning 1.9 ms.

:func:`engine_token_transformer` puts the token transformer's 16 blocks on the engine's
``TokenDiTStack("protenix", ...)``: the same blocks the engine runs for Protenix
folding,
with its kernels and its hoisted pair bias. The blocks share upstream's parameters (no
copy), so the release's weights are what they run, and :func:`connect` only replaces the
module's ``forward``: upstream's data pipeline, conditioning, atom attention,
sampler and
output files are untouched.

The atom attention encoder and decoder (the other 48 %) are still upstream's.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

#: One block's parameters: PXDesign's own leaf names (Protenix's
#: ``DiffusionTransformerBlock``) and the engine block's (``TokenDiTProtenix``). The
#: adaptive LayerNorms keep their three parts (the cond LayerNorm, the scale with its
#: bias, the shift); ``linear_a_last`` and the transition's ``linear_s`` are the
#: sigmoid output gates.
_ATTENTION = {
    # the adaptive LayerNorm on the single input
    "layernorm_a.layernorm_s.weight": "ada_ln_in.ln_cond.weight",
    "layernorm_a.linear_s.weight": "ada_ln_in.to_scale.weight",
    "layernorm_a.linear_s.bias": "ada_ln_in.to_scale.bias",
    "layernorm_a.linear_nobias_s.weight": "ada_ln_in.to_bias.weight",
    # the projections
    "attention.linear_q.weight": "to_query.weight",
    "attention.linear_q.bias": "to_query.bias",
    "attention.linear_k.weight": "to_key.weight",
    "attention.linear_v.weight": "to_value.weight",
    "attention.linear_g.weight": "to_gate.weight",
    "attention.linear_o.weight": "to_out.weight",
    # this block's own pair bias, and the output gate from the conditioning
    "layernorm_z.weight": "ln_pair.weight",
    "linear_nobias_z.weight": "to_bias.weight",
    "linear_a_last.weight": "to_scale.weight",
    "linear_a_last.bias": "to_scale.bias",
}

_TRANSITION = {
    "adaln.layernorm_s.weight": "ada_ln_in.ln_cond.weight",
    "adaln.linear_s.weight": "ada_ln_in.to_scale.weight",
    "adaln.linear_s.bias": "ada_ln_in.to_scale.bias",
    "adaln.linear_nobias_s.weight": "ada_ln_in.to_bias.weight",
    "linear_nobias_a1.weight": "expand_a.weight",
    "linear_nobias_a2.weight": "expand_b.weight",
    "linear_nobias_b.weight": "squeeze.weight",
    "linear_s.weight": "to_scale.weight",
    "linear_s.bias": "to_scale.bias",
}

TOKEN_BLOCK = {
    **{
        f"attention_pair_bias.{theirs}": f"attention.{ours}"
        for theirs, ours in _ATTENTION.items()
    },
    **{
        f"conditioned_transition_block.{theirs}": f"transition.{ours}"
        for theirs, ours in _TRANSITION.items()
    },
}


#: Tokens are padded up to a multiple of this before the blocks: the H100 inference
#: kernels run whole tiles of 128 queries.
BUCKET = 128

#: What a pair holds without a leading sample axis: ``(L, L, d_pair)``.
_PAIR_DIMS = 3


def _shape(module: torch.nn.Module) -> tuple[int, int, int, int, int]:
    """``(n_blocks, d_single, d_cond, d_pair, n_head)`` read off upstream's blocks."""
    blocks = list(module.blocks)
    first = blocks[0]
    bias = first.attention_pair_bias.linear_nobias_z.weight  # [n_head, d_pair]
    query = first.attention_pair_bias.attention.linear_q.weight  # [d_single, d_single]
    cond = first.attention_pair_bias.layernorm_a.linear_s.weight  # [d_single, d_cond]
    return len(blocks), query.shape[0], cond.shape[1], bias.shape[1], bias.shape[0]


#: CUDA capability -> the engine backend of the token blocks. The same table the RFD4
#: trunk keeps (:data:`foldjet.design.rfd4._BACKENDS`): the cards these blocks were
#: measured on.
_BACKENDS = {(9, 0): "cuda", (12, 0): "triton"}


def backend_for_this_gpu() -> str:
    """The engine backend measured for the visible card (H100, RTX 5090)."""
    if not torch.cuda.is_available():
        msg = "the engine token transformer needs a CUDA GPU"
        raise ValueError(msg)
    capability = torch.cuda.get_device_capability()
    if capability not in _BACKENDS:
        msg = (
            f"no engine token transformer for CUDA capability {capability} "
            "(supported: H100, RTX 5090)"
        )
        raise ValueError(msg)
    return _BACKENDS[capability]


def engine_token_transformer(
    module: torch.nn.Module, *, backend: str = "auto"
) -> torch.nn.Module:
    """The engine stack for upstream's ``DiffusionTransformer``, sharing its parameters.

    ``module``: PXDesign's ``diffusion_module.diffusion_transformer``. Every
    parameter of
    the returned stack IS upstream's parameter object, so the release's weights are what
    runs and nothing is copied; a leaf either module has and the other does not
    raises.
    ``backend``: ``"auto"`` is :func:`backend_for_this_gpu`, else an engine backend.
    """
    from foldjet_engine.modules.dit_stack import TokenDiTStack

    n_blocks, d_single, d_cond, d_pair, n_head = _shape(module)
    stack = TokenDiTStack(
        "protenix",
        n_blocks,
        d_single=d_single,
        d_cond=d_cond,
        d_pair=d_pair,
        n_head=n_head,
        backend=backend_for_this_gpu() if backend == "auto" else backend,
    )
    for index, block in enumerate(module.blocks):
        theirs = dict(block.named_parameters())
        ours = stack.blocks[index]
        named = dict(ours.named_parameters())
        if set(theirs) != set(TOKEN_BLOCK):
            unknown = sorted(set(theirs) - set(TOKEN_BLOCK))
            missing = sorted(set(TOKEN_BLOCK) - set(theirs))
            msg = (
                f"block {index} is not PXDesign's diffusion block: "
                f"unmapped {unknown}, absent {missing}"
            )
            raise KeyError(msg)
        for their_name, our_name in TOKEN_BLOCK.items():
            source, target = theirs[their_name], named[our_name]
            if source.shape != target.shape:
                msg = (
                    f"block {index} {their_name} -> {our_name}: "
                    f"{tuple(source.shape)} against {tuple(target.shape)}"
                )
                raise ValueError(msg)
            owner, _, leaf = our_name.rpartition(".")
            ours.get_submodule(owner)._parameters[leaf] = source  # noqa: SLF001
    return stack


def _engine_forward(stack: torch.nn.Module, upstream: torch.nn.Module):
    """Upstream's ``forward(a, s, z, ...)`` on the engine's ``(single, cond, pair)``."""

    def forward(a, s, z, *args, **kwargs):  # noqa: ANN001, ANN202
        del args, kwargs  # chunking and in-place flags are the torch path's own
        # the sampler hands every sample the same pair, as a broadcast view (stride 0
        # over the sample axes): the engine's blocks take that one pair and hoist its
        # bias over the samples, which is what makes them worth the swap
        while z.dim() > _PAIR_DIMS:
            if z.stride(0) != 0:
                msg = (
                    "the engine stack takes one pair for all samples; this call's pair "
                    f"{tuple(z.shape)} is not a broadcast of one ({z.stride()})"
                )
                raise ValueError(msg)
            z = z[0]
        if a.shape[-2] != z.shape[0] or z.shape[0] != z.shape[1]:
            msg = f"pair {tuple(z.shape)} does not match the single {tuple(a.shape)}"
            raise ValueError(msg)
        lead, length, width = a.shape[:-2], a.shape[-2], a.shape[-1]
        single = a.reshape(-1, 1, length, width)  # [A, B=1, L, d]
        cond = s.expand(*a.shape[:-1], s.shape[-1]).reshape(-1, 1, length, s.shape[-1])
        pair = z.unsqueeze(0)
        padded = -length % BUCKET
        mask = None
        if padded:
            # the fused blocks run whole tiles: the tokens are padded up to a tile and
            # the padding masked out of the keys, as the folding path pads its buckets
            single = torch.nn.functional.pad(single, (0, 0, 0, padded))
            cond = torch.nn.functional.pad(cond, (0, 0, 0, padded))
            pair = torch.nn.functional.pad(pair, (0, 0, 0, padded, 0, padded))
            mask = torch.zeros(
                1, length + padded, dtype=torch.bool, device=single.device
            )
            mask[:, :length] = True
        out = stack(single, cond, pair, mask)
        return out[:, 0, :length].reshape(*lead, length, width)

    del upstream
    return forward


@contextlib.contextmanager
def connect(model: torch.nn.Module, *, backend: str = "auto") -> Iterator[int]:
    """Run ``model``'s token diffusion transformer on the engine for the duration.

    ``model``: PXDesign's ``ProtenixDesign``. Yields the number of blocks moved. The
    module object stays upstream's (its parameters, its place in the model): only the
    ``forward`` that the sampler calls is the engine's, so upstream's conditioning, atom
    attention, sampler and dumper are untouched.
    """
    module = model.diffusion_module.diffusion_transformer
    stack = engine_token_transformer(module, backend=backend)
    original = module.forward
    module.forward = _engine_forward(stack, module)
    try:
        yield len(stack.blocks)
    finally:
        module.forward = original
