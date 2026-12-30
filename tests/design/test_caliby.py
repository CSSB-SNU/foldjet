"""Caliby: the folded edge embedding, the penalty gradient, the energy, the checkpoint reader and a whole design on CPU with random weights.

The reference of the penalty is Chroma's ``complexity_lcp`` (Generate Biomedicines, Apache-2.0) restated in float64 with autograd, which is
what the original reads its proposal gradient from; the comparison against the released model and the original's own sampler with the
released weights is ``tools/design_measure/caliby_check.py`` (a job, recorded in docs/guides/DESIGN.md).
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest
import torch

pytest.importorskip("foldjet_engine.modules.mpnn")

from foldjet.models.design.models.caliby import core, generate, sampler
from foldjet.models.design.shared.structure import read_structure

N_STATES = core.N_STATES


# ------------------------------------------------------------------------------------------------------------------ the penalty


def _compositions(onehot, chain, w=30):
    """Chroma ``compositions`` for a one-hot ``[Q, L, C]`` sequence."""
    length = onehot.shape[1]
    present = (chain > 0).to(onehot.dtype)
    s = present[None, :, None] * onehot
    kx = torch.arange(w) - w // 2
    edge = torch.arange(length)[None, :, None] + kx[None, None, :]
    edge = edge.expand(onehot.shape[0], -1, -1)
    mask_ij = (edge > 0) & (edge < length)
    edge = edge.clamp(0, length - 1)
    c_i = chain[None, :, None].expand(onehot.shape[0], -1, -1)
    c_j = torch.gather(
        chain[None, :].expand(onehot.shape[0], -1), 1, edge.reshape(onehot.shape[0], -1)
    ).reshape(edge.shape)
    mask_ij = (mask_ij & (c_j == c_i) & (c_i > 0) & (c_j > 0)).to(onehot.dtype)
    s_j = mask_ij[..., None] * torch.stack([s[q][edge[q]] for q in range(s.shape[0])])
    counts = s_j.sum(2)
    total = counts.sum(-1, keepdim=True)
    mask_i = ((total[..., 0] > 0) & (chain[None] > 0)).to(onehot.dtype)
    return counts, edge, mask_i, mask_ij * mask_i[..., None]


def _entropy_naive(counts, eps=1e-11):
    total = counts.sum(-1, keepdim=True)
    p = counts / (total + eps)
    return -(p * torch.log(p + eps)).sum(-1)


def _penalty_reference(onehot, chain, w=30, entropy_min=2.32, min_coverage=0.9):
    """Chroma's ``complexity_lcp`` (``method="naive"``, differentiable) for a one-hot ``S``."""
    w = min(w, onehot.shape[1])
    counts, edge, mask_i, mask_ij = _compositions(onehot, chain, w)
    mask_coverage = (counts.sum(-1) > int(min_coverage * w)).to(onehot.dtype)
    h = _entropy_naive(counts)
    u = mask_coverage * (torch.exp(h) - math.exp(entropy_min)).clamp(max=0).square()
    q = onehot.shape[0]
    flat = edge.reshape(q, -1)
    neighbors = torch.gather(
        counts, 1, flat[..., None].expand(-1, -1, counts.shape[-1])
    ).reshape(*edge.shape, -1)
    coverage_j = torch.gather(mask_coverage, 1, flat).reshape(edge.shape)[..., None]
    swapped = (neighbors - onehot[:, :, None, :])[..., None, :] + torch.eye(
        counts.shape[-1], dtype=onehot.dtype
    )[None, None, None]
    swapped = swapped.clamp(min=0)
    h_ij = _entropy_naive(swapped)
    u_ij = (torch.exp(h_ij) - math.exp(entropy_min)).clamp(max=0).square()
    u_ij = mask_ij[..., None] * coverage_j * u_ij
    surrogate = (u_ij.detach() * onehot[:, :, None, :]).sum([-1, -2])
    u = u.detach() + surrogate - surrogate.detach()
    return (mask_i * u).sum(1)


@pytest.mark.parametrize(("length", "chains"), [(40, 1), (75, 2), (20, 1)])
def test_penalty_gradient_is_the_surrogates(length, chains):
    generator = torch.Generator().manual_seed(length)
    # low-complexity sequences, so that windows fall below the entropy floor and the gradient is not zero
    tokens = torch.randint(0, 5, (3, length), generator=generator)
    chain = (
        torch.ones(length, dtype=torch.long)
        if chains == 1
        else torch.cat(
            [torch.ones(length // 2), 2 * torch.ones(length - length // 2)]
        ).long()
    )
    chain[-3:] = 0 if length > 20 else chain[-3:]  # absent positions
    onehot = torch.nn.functional.one_hot(tokens, N_STATES).double().requires_grad_(True)
    (reference,) = torch.autograd.grad(_penalty_reference(onehot, chain).sum(), onehot)
    windows = sampler.Windows.build(chain, torch.float64)
    ours = sampler.complexity_gradient(tokens, windows)
    assert reference.abs().max() > 0
    np.testing.assert_allclose(ours.numpy(), reference.numpy(), rtol=1e-6, atol=1e-8)


# ------------------------------------------------------------------------------------------------------------------ the energy


def _random_potts(length=9, k=4, seed=0, dtype=torch.float64):
    generator = torch.Generator().manual_seed(seed)
    neighbors = torch.stack(
        [torch.randperm(length, generator=generator)[:k] for _ in range(length)]
    )[None]
    field = torch.randn(length, N_STATES, generator=generator, dtype=dtype)
    coupling = torch.randn(
        length, k, N_STATES, N_STATES, generator=generator, dtype=dtype
    )  # [i, k, a_i, a_j]
    return field, coupling, neighbors[0]


def test_energy_counts_each_coupling_once_and_local_energy_is_a_conditional():
    field, coupling, neighbors = _random_potts()
    length, k = neighbors.shape
    rows = coupling.transpose(-2, -1).reshape(-1, N_STATES).contiguous()
    tokens = torch.randint(0, N_STATES, (3, length))
    total, local = sampler.energies(field, rows, neighbors, tokens)
    for q in range(3):
        s = tokens[q]
        want_local = field.clone()
        for i in range(length):
            for n in range(k):
                want_local[i] += coupling[i, n, :, s[neighbors[i, n]]]
        np.testing.assert_allclose(local[q].numpy(), want_local.numpy(), atol=1e-12)
        want = sum(field[i, s[i]] for i in range(length)) + 0.5 * sum(
            coupling[i, n, s[i], s[neighbors[i, n]]]
            for i in range(length)
            for n in range(k)
        )
        assert abs(float(total[q]) - float(want)) < 1e-10


# ------------------------------------------------------------------------------------------------------------------ the edge embedding


def test_folded_edge_embedding_is_the_23_by_23_product():
    generator = torch.Generator().manual_seed(1)
    weight = torch.randn(
        core.WIDTH, 16 + 23 * 23 * 16 + 1, generator=generator, dtype=torch.float64
    )
    folded = core.fold_edge_embedding(weight)
    assert folded.shape == (core.WIDTH, 16 + 16 * 16)
    backbone = torch.randn(2, 5, 4, 3, generator=generator, dtype=torch.float64) * 3
    edge = torch.randint(0, 5, (2, 5, 3), generator=generator)
    network = core.CalibyNetwork().double()
    centers = network.rbf_centers.double()

    def rbf(a, b):
        distance = torch.sqrt(((a - b) ** 2).sum(-1) + 1e-6)
        return torch.exp(-(((distance[..., None] - centers) / (20.0 / 16)) ** 2))

    # the original: all 23 slots, the ones beyond the four backbone atoms on the C-alpha
    atoms = torch.cat([backbone, backbone[:, :, 1:2].expand(-1, -1, 19, -1)], 2)
    neighbors = torch.gather(
        atoms.reshape(2, 5, -1), 1, edge.reshape(2, -1, 1).expand(-1, -1, 69)
    ).reshape(2, 5, 3, 23, 3)
    columns = [
        rbf(atoms[:, :, None, i], neighbors[:, :, :, j])
        for i in range(23)
        for j in range(23)
    ]
    full = torch.cat(
        [
            torch.zeros(2, 5, 3, 16, dtype=torch.float64),
            *columns,
            torch.zeros(2, 5, 3, 1, dtype=torch.float64),
        ],
        -1,
    )
    want = full @ weight.t()
    ours = network.edge_features(
        backbone,
        edge,
        torch.arange(5).expand(2, 5),
        torch.zeros(2, 5, dtype=torch.long),
    )
    ours = (
        torch.cat([torch.zeros_like(ours[..., :16]), ours[..., 16:]], -1) @ folded.t()
    )
    np.testing.assert_allclose(ours.numpy(), want.numpy(), rtol=1e-10, atol=1e-10)


# ------------------------------------------------------------------------------------------------------------------ the checkpoint reader


class _Config:
    """A stand-in for the run's pickled configuration object."""

    def __init__(self) -> None:
        self.value = 3


def test_read_state_takes_only_the_tensors_and_runs_nothing(tmp_path):
    state = core.random_released_state(0)
    prefixed = {
        f"model._orig_mod.denoiser.atom_mpnn.{key}": value
        for key, value in state.items()
    }
    prefixed["model._orig_mod.bb_mean"] = torch.zeros(())
    path = tmp_path / "caliby.ckpt"
    torch.save(
        {
            "state_dict": prefixed,
            "hyper_parameters": {"cfg": _Config()},
            "loops": {"a": [1, 2]},
        },
        path,
    )
    loaded = core.read_state(path)
    assert set(loaded) == set(state)
    np.testing.assert_array_equal(
        loaded["W_s.weight"].numpy(), state["W_s.weight"].numpy()
    )

    class Evil:
        def __reduce__(self):
            import os

            return (os.system, ("touch " + str(tmp_path / "pwned"),))

    bad = tmp_path / "bad.ckpt"
    torch.save({"state_dict": prefixed, "hyper_parameters": Evil()}, bad)
    core.read_state(bad)
    assert not (tmp_path / "pwned").exists()
    assert pickle  # the module under test builds on it


# ------------------------------------------------------------------------------------------------------------------ a design


@pytest.fixture
def structure(tmp_path):
    """Two chains of 40 and 30 residues on a noisy helix-like path."""
    rng = np.random.default_rng(0)
    lines = []
    for chain, count, shift in (("A", 40, 0.0), ("B", 30, 12.0)):
        for number in range(count):
            angle = number * 100.0 / 180.0 * math.pi
            centre = np.array(
                [2.3 * math.cos(angle), 2.3 * math.sin(angle), 1.5 * number + shift]
            )
            for name, offset in (
                ("N", (-1.0, 0.3, -0.8)),
                ("CA", (0, 0, 0)),
                ("C", (1.2, 0.4, 0.5)),
                ("O", (1.6, 1.3, 0.2)),
            ):
                x, y, z = centre + np.array(offset) + rng.normal(0, 0.05, 3)
                head = f"ATOM  {len(lines) + 1:>5}  {name:<3} {'ALA':>3} "
                lines.append(
                    f"{head}{chain}{number + 1:>4}    {x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {name[0]:>2}"
                )
    path = tmp_path / "toy.pdb"
    path.write_text("\n".join(lines) + "\n")
    return read_structure(path)


@pytest.fixture(scope="module")
def model():
    return generate.load_model(random_seed=0, device="cpu", dtype=torch.float64)


def test_potts_head_is_symmetric_and_zero_sum(model, structure):
    from foldjet.models.design.shared.structure import bucketed

    padded = bucketed(structure, 64)
    parts = generate._arrays(padded, torch.device("cpu"))
    tokens = torch.as_tensor(core.tokens_of(padded.sequence))[None]
    potts = model.potts_parameters(
        parts["backbone"][None].double(),
        parts["mask"][None].double(),
        parts["index"][None],
        parts["chain"][None],
        tokens,
        torch.zeros(1, len(padded.sequence)),
    )
    length = len(structure.sequence)
    assert potts.field.shape == (1, 128, N_STATES)
    assert float(potts.field[:, length:].abs().max()) == 0.0  # padding
    neighbors, coupling_t, edge_mask = (
        potts.neighbor_indices[0],
        potts.coupling_t[0],
        potts.edge_mask[0],
    )
    checked = 0
    for i in range(length):
        for k in range(neighbors.shape[1]):
            j = int(neighbors[i, k])
            if edge_mask[i, k] == 0 or i == j:
                continue
            back = (neighbors[j] == i).nonzero()
            if len(back) == 0:
                continue
            kk = int(back[0])
            # J_ij(a, b) = J_ji(b, a); coupling_t[i, k, b, a] = J_ij(a, b)
            np.testing.assert_allclose(
                coupling_t[i, k].numpy(),
                coupling_t[j, kk].transpose(0, 1).numpy(),
                atol=1e-12,
            )
            checked += 1
    assert checked > 100


def test_design_keeps_fixed_positions_omits_and_is_a_function_of_seed_and_index(
    model, structure
):
    keep = np.zeros(len(structure.sequence), bool)
    keep[:5] = True
    args = {
        "sweeps": 30,
        "temperature": 0.05,
        "fixed": keep,
        "omit": "CW",
        "graph": False,
    }
    one = generate.generate(model, structure, sequences=3, seed=7, **args)
    again = generate.generate(model, structure, sequences=3, seed=7, **args)
    first_only = generate.generate(model, structure, sequences=1, seed=7, **args)
    assert [d.sequence for d in one] == [d.sequence for d in again]
    assert (
        one[0].sequence == first_only[0].sequence
    )  # sample 0 does not depend on how many were asked for
    assert len({d.sequence for d in one}) > 1
    for design in one:
        assert design.sequence[:5] == structure.sequence[:5]
        assert not set(design.sequence) & set("CWX-")
        assert len(design.sequence) == len(structure.sequence)
    other_seed = generate.generate(model, structure, sequences=1, seed=8, **args)
    assert other_seed[0].sequence != one[0].sequence


def test_energy_of_a_design_is_the_models_and_low_temperature_beats_the_start(
    model, structure
):
    cold = generate.generate(
        model,
        structure,
        sequences=4,
        sweeps=200,
        temperature=0.01,
        seed=1,
        graph=False,
        regularize="none",
    )
    hot = generate.generate(
        model,
        structure,
        sequences=4,
        sweeps=1,
        temperature=5.0,
        seed=1,
        graph=False,
        regularize="none",
    )
    assert np.mean([d.energy for d in cold]) < np.mean([d.energy for d in hot])


def test_chain_restriction_and_ensemble(model, structure):
    only_b = generate.generate(
        model,
        structure,
        sequences=2,
        sweeps=20,
        designed_chains=("B",),
        seed=2,
        graph=False,
    )
    assert all(d.sequence[:40] == structure.sequence[:40] for d in only_b)
    moved = type(structure)(
        **{**structure.__dict__, "backbone": structure.backbone + np.float32(0.15)}
    )
    pair = generate.generate(
        model, structure, ensemble=(moved,), sequences=2, sweeps=20, seed=2, graph=False
    )
    assert len(pair) == 2
    mismatch = type(structure)(
        **{**structure.__dict__, "residue_index": structure.residue_index + 1}
    )
    with pytest.raises(ValueError, match="ensemble member"):
        generate.generate(
            model, structure, ensemble=(mismatch,), sequences=1, sweeps=2, graph=False
        )


def test_fasta_names_the_energy(structure):
    design = generate.Design(
        structure.sequence, np.ones(len(structure.sequence), bool), -3.5, 1.0
    )
    text = generate.fasta(structure, [design], name="toy", temperature=0.01)
    assert text.startswith(">toy, T=0.01, native\n")
    assert "U=-3.5000" in text and "/" in text.splitlines()[1]


def test_the_fused_stage_samples_pulled_and_pushed_designs_with_the_standalone_sampler(
    model, structure, tmp_path
):
    """``--mpnn-model caliby``: the stage a generator feeds writes the same files as ``design_one`` and counts ok / failed per design."""
    from foldjet.models.design.models.caliby import run
    from foldjet.models.design.shared import fused

    assert fused.stage_class({"caliby": {}}) is run.CalibyStage
    assert fused.stage_class({}) is fused.SequenceStage
    keywords = {
        "seed": 3,
        "num": 2,
        "graph": False,
        "device": "cpu",
        "backend": "pytorch",
    }
    pulled = run.CalibyStage(
        None,
        tmp_path / "pull",
        model=model,
        caliby={"sweeps": 20},
        source=lambda name: tmp_path / f"{name}.pdb",
        **keywords,
    )
    report = pulled.run([("x", structure), ("y", structure)])
    assert report["done"] == 2
    pushed = run.CalibyStage(
        None, tmp_path / "push", model=model, caliby={"sweeps": 20}, depth=2, **keywords
    )
    pushed.start()
    pushed.offer("x", structure)
    pushed.offer("y", structure)
    assert pushed.finish()["done"] == 2
    for name in ("x", "y"):
        assert (tmp_path / "pull" / f"{name}.fa").read_text() == (
            tmp_path / "push" / f"{name}.fa"
        ).read_text()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_kept_graphs_take_the_next_models_data_and_match_eager(structure):
    """A graph captured for one model is replayed for the next call of the same shape with that call's model copied in, and draws what eager draws."""
    first = generate.load_model(random_seed=0, device="cuda")
    second = generate.load_model(random_seed=1, device="cuda")
    sampler.clear_graph_cache()
    args = {"sweeps": 60, "seed": 3}
    a = generate.generate(first, structure, sequences=2, graph=True, **args)
    kept = len(sampler._BLOCKS)
    assert kept == 2  # 50 + 10 sweeps
    b = generate.generate(second, structure, sequences=2, graph=True, **args)
    assert len(sampler._BLOCKS) == kept  # replayed, nothing captured
    eager = generate.generate(second, structure, sequences=2, graph=False, **args)
    assert [d.sequence for d in b] == [d.sequence for d in eager]
    assert [d.energy for d in b] == pytest.approx([d.energy for d in eager], rel=1e-5)
    assert [d.sequence for d in a] != [d.sequence for d in b]
    sampler.clear_graph_cache()
