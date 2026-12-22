# ruff: noqa: E501, ANN202, FBT003
"""CUDA-graph decoding with several buckets in one run: a graph must not read a weight cast that autocast's cache handed it and then freed.

On the H100 (pytorch backend, where fp32 weights are cast to bf16 per call) ``design sample --num 8`` died with an illegal memory access
once a second bucket had been captured: the cast of the first capture lived in the first graph's pool, a later capture reused it from
autocast's cache, and the cache dropped it when the outer autocast ended (compute-sanitizer: invalid read in ``nvjet_tst_64x8_..._bias``
inside ``cuGraphLaunch``). Captures now run under :func:`foldjet.design.mpnn.generate.uncached_autocast`.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")


def test_a_capture_does_not_use_autocasts_weight_cache():
    from foldjet.design.mpnn.generate import uncached_autocast

    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.is_autocast_cache_enabled()
        with uncached_autocast():
            assert torch.is_autocast_enabled("cuda")
            assert torch.get_autocast_dtype("cuda") == torch.bfloat16
            assert not torch.is_autocast_cache_enabled()
        assert torch.is_autocast_cache_enabled()
    with uncached_autocast():  # no autocast around: nothing is switched on
        assert not torch.is_autocast_enabled("cuda")


def _designs(lengths):
    from foldjet import design as _  # noqa: F401
    from foldjet.design.fused import structure_from_backbone

    out = []
    for index, length in enumerate(lengths):
        rng = np.random.default_rng(index)
        line = np.stack([3.8 * np.arange(length), np.zeros(length), np.zeros(length)], -1)[:, None, :]
        backbone = (line + rng.normal(0, 0.8, (length, 4, 3))).astype(np.float32)
        structure = structure_from_backbone(
            backbone, chain_id=["A"] * length, residue_number=np.arange(1, length + 1), sequence="A" * length
        )
        out.append((index, f"d{index}", structure))
    return out


@pytest.mark.parametrize("items", [0, 8])
def test_two_buckets_in_one_graphed_run_equal_the_eager_run(items):
    from foldjet.design.mpnn import batch, core

    torch.manual_seed(0)
    model = core.ProteinMPNN(core.ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30), backend="pytorch").cuda().eval()
    designs = _designs([129 + (i * 7) % 32 for i in range(32)] + [112 + i for i in range(8)])  # buckets 192 (a full group) and 128 (a short one)

    def run(graph):
        got = {}
        batch.sample_many(
            model, list(designs), lambda r: got.__setitem__(r.name, [d.sequence for d in r.designs]),
            seed=1, sequences=8, temperature=0.2, items=items, graph=graph,
        )  # fmt: skip
        torch.cuda.synchronize()
        return got

    graphed = run(True)
    assert graphed == run(False)
    assert len(graphed) == len(designs)
