"""``run_block_consuming``: a block may give its input pair back early.

A sequential block gives its input pair back once its first triangle
multiplication has returned (OpenDDE-v2's structural refiner at 3968 tokens x 512
channels holds 15 GiB per pair tensor), and returns what ``run_block`` returns, bit
for bit. Anything that could still need the input (autograd, a parallel block, a
tensor the first update does not read) keeps it.
"""

import pytest
import torch
from foldjet_engine.modules import PairformerBlock
from foldjet_engine.modules.pairformer import PairformerConfig

from foldjet.models.modules.engine import graph as engine_graph

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

LENGTH, D_PAIR, D_SINGLE = 48, 64, 96


def _block(*, parallel: bool = False) -> PairformerBlock:
    config = PairformerConfig(
        d_pair=D_PAIR,
        d_hidden_tri_multi=D_PAIR,
        d_hidden_tri_attention=16,
        n_head_tri_attention=2,
        d_single=D_SINGLE,
        n_head_single=4,
        p_drop=0.0,
        parallel=parallel,
    )
    torch.manual_seed(0)
    return PairformerBlock(config).cuda().eval()


def _inputs() -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cuda").manual_seed(1)
    pair = torch.randn(
        LENGTH, LENGTH, D_PAIR, device="cuda", generator=generator
    ).bfloat16()
    single = torch.randn(
        LENGTH, D_SINGLE, device="cuda", generator=generator
    ).bfloat16()
    seq_mask = torch.ones(LENGTH, device="cuda")
    seq_mask[-5:] = 0
    return pair, single, seq_mask, (seq_mask[:, None] * seq_mask[None, :]).bfloat16()


def _storage_bytes(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage().nbytes()


def test_gives_the_input_back_and_matches_run_block():
    block = _block()
    pair, single, seq_mask, pair_mask = _inputs()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        want_pair, want_single = engine_graph.run_block(
            block, pair.clone(), pair_mask, single.clone(), seq_mask
        )
        consumed = pair.clone()
        got_pair, got_single = engine_graph.run_block_consuming(
            block, consumed, pair_mask, single.clone(), seq_mask
        )
    assert _storage_bytes(consumed) == 0
    assert torch.equal(got_pair, want_pair)
    assert torch.equal(got_single, want_single)
    # the hook does not outlive the call
    assert not block.tri_multi_outgoing._forward_hooks


def test_keeps_the_input_under_autograd():
    block = _block()
    pair, single, seq_mask, pair_mask = _inputs()
    kept = pair.clone()
    with torch.autocast("cuda", dtype=torch.bfloat16):  # grad mode on
        engine_graph.run_block_consuming(block, kept, pair_mask, single, seq_mask)
    assert _storage_bytes(kept) == pair.numel() * 2


def test_keeps_the_input_of_a_parallel_block():
    block = _block(parallel=True)
    pair, single, seq_mask, pair_mask = _inputs()
    kept = pair.clone()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        engine_graph.run_block_consuming(block, kept, pair_mask, single, seq_mask)
    assert _storage_bytes(kept) == pair.numel() * 2
