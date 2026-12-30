"""CUDA-graph decoding with several buckets in one run: a graph must not read a weight cast that autocast's cache handed it and then freed.

On the H100 (pytorch backend, where fp32 weights are cast to bf16 per call) ``design sample --num 8`` died with an illegal memory access
once a second bucket had been captured: the cast of the first capture lived in the first graph's pool, a later capture reused it from
autocast's cache, and the cache dropped it when the outer autocast ended (compute-sanitizer: invalid read in ``nvjet_tst_64x8_..._bias``
inside ``cuGraphLaunch``). Captures now run under :func:`foldjet.models.design.models.mpnn.generate.uncached_autocast`.
"""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")


def test_a_capture_does_not_use_autocasts_weight_cache():
    from foldjet.models.design.models.mpnn.generate import uncached_autocast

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
    from foldjet.models import design as _  # noqa: F401
    from foldjet.models.design.shared.fused import structure_from_backbone

    out = []
    for index, length in enumerate(lengths):
        rng = np.random.default_rng(index)
        line = np.stack(
            [3.8 * np.arange(length), np.zeros(length), np.zeros(length)], -1
        )[:, None, :]
        backbone = (line + rng.normal(0, 0.8, (length, 4, 3))).astype(np.float32)
        structure = structure_from_backbone(
            backbone,
            chain_id=["A"] * length,
            residue_number=np.arange(1, length + 1),
            sequence="A" * length,
        )
        out.append((index, f"d{index}", structure))
    return out


@pytest.mark.parametrize("items", [0, 8])
def test_two_buckets_in_one_graphed_run_equal_the_eager_run(items):
    from foldjet.models.design.models.mpnn import batch, core

    torch.manual_seed(0)
    model = (
        core.ProteinMPNN(
            core.ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30), backend="pytorch"
        )
        .cuda()
        .eval()
    )
    designs = _designs(
        [129 + (i * 7) % 32 for i in range(32)] + [112 + i for i in range(8)]
    )  # buckets 192 (a full group) and 128 (a short one)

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


# ---- the crash itself, on synthetic weights ------------------------------------------------------------------------------------------------

#: Two graphs captured under ONE outer autocast, both through the same fp32 ``Parameter`` (the autocast cache holds a cast of leaf parameters
#: that require grad); the first graph's capture makes the cast (it lives in that graph's pool), the second capture is handed it from the cache
#: and only READS it. The outer autocast then ends (its cache is cleared, the cast freed) and the SECOND graph is replayed -- optionally after
#: the first graph is dropped and the allocator trimmed and churned. Unprotected, the replay reads a cast that is gone: wrong numbers (first
#: variant) or "an illegal memory access" (graph dropped). Run in a child process, because the illegal access poisons the CUDA context.
_CHILD = """
import contextlib, sys
import torch
import torch.nn.functional as F

protected, drop_first = sys.argv[1] == "protected", sys.argv[2] == "drop"
if protected:
    from foldjet.models.design.models.mpnn.generate import uncached_autocast as around_capture
else:
    around_capture = contextlib.nullcontext
torch.manual_seed(0)
weight = torch.nn.Parameter(torch.randn(2048, 2048, device="cuda"))
x1, x2 = torch.randn(8, 2048, device="cuda"), torch.randn(16, 2048, device="cuda")
reference = F.linear(x2.bfloat16(), weight.detach().bfloat16()).float()
for _ in range(3):  # cuBLAS warm-up outside autocast
    F.linear(x1.bfloat16(), weight.detach().bfloat16()), F.linear(x2.bfloat16(), weight.detach().bfloat16())
torch.cuda.synchronize()

def capture(x):
    graph = torch.cuda.CUDAGraph()
    with around_capture(), torch.cuda.graph(graph):
        out = F.linear(x, weight)
    return graph, out

with torch.autocast("cuda", dtype=torch.bfloat16):
    first, first_out = capture(x1)
    second, second_out = capture(x2)
    if drop_first:
        del first, first_out
torch.cuda.synchronize()
torch.cuda.empty_cache()
churn = [torch.full((16 * 1024 * 1024,), float("nan"), device="cuda") for _ in range(40)]
torch.cuda.synchronize()
second.replay()
torch.cuda.synchronize()
print("EXACT" if torch.equal(second_out.float(), reference) else "WRONG")
"""


def _child(protected, drop_first):
    import subprocess
    import sys

    run = subprocess.run(
        [sys.executable, "-c", _CHILD, "protected" if protected else "plain", "drop" if drop_first else "keep"],
        capture_output=True, text=True, check=False, timeout=300,
    )  # fmt: skip
    return run.returncode == 0 and run.stdout.strip().endswith("EXACT"), run.stderr[
        -600:
    ]


@pytest.mark.parametrize("drop_first", [False, True])
def test_a_graph_replayed_after_the_outer_autocast_ended_reads_its_own_casts(
    drop_first,
):
    """The regression test of the H100 crash: with ``uncached_autocast`` around each capture the replay is exact, in both variants."""
    ok, err = _child(True, drop_first)
    assert ok, err


@pytest.mark.parametrize("drop_first", [False, True])
def test_the_unprotected_capture_does_break(drop_first):
    """The control: without the helper the same sequence is corrupted (so the test above is not vacuous on this torch / driver)."""
    ok, _ = _child(False, drop_first)
    if ok:
        pytest.skip(
            "this torch no longer shares autocast casts between captures: the control does not reproduce the crash"
        )


@pytest.mark.parametrize("site", ["decode", "score_step", "orders"])
def test_every_graph_capture_of_the_family_runs_under_uncached_autocast(
    monkeypatch, site
):
    """Each of the three capture sites (decode step, batched score step, ``core.score`` orders) enters the helper while it captures."""
    from foldjet.models.design.models.mpnn import batch, core, generate

    entered = []
    real = generate.uncached_autocast

    def spy():
        entered.append(torch.is_autocast_enabled("cuda"))
        return real()

    monkeypatch.setattr(generate, "uncached_autocast", spy)
    torch.manual_seed(0)
    model = (
        core.ProteinMPNN(
            core.ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30), backend="pytorch"
        )
        .cuda()
        .eval()
    )
    designs = _designs([129 + i for i in range(4)])
    if site == "decode":
        batch.sample_many(
            model,
            list(designs),
            lambda r: None,
            seed=1,
            sequences=2,
            temperature=0.2,
            graph=True,
        )
    elif site == "score_step":
        batch.score_many(
            model, list(designs), lambda r: None, seed=1, orders=2, graph=True
        )
    else:
        core.score(model, designs[0][2], orders=core.GRAPH_FROM_ORDERS, seed=1)
    torch.cuda.synchronize()
    assert entered, f"{site}: no capture entered uncached_autocast"
    if (
        site == "decode"
    ):  # the decode capture happens inside the sampler's own autocast: the helper must have had one to switch
        assert all(entered)
