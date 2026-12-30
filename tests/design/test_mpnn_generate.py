"""MPNN sequence generation on CPU, with random weights.

The comparison against the original's ``sample`` with the released weights is not part
of the suite (docs/guides/DESIGN.md records it).
"""

from typing import Any

import numpy as np
import pytest
import torch

from foldjet.models.design.shared.structure import ALPHABET, read_structure


@pytest.fixture
def pdb(tmp_path):
    """Two chains of six residues each and one zinc, on a line."""
    rng = np.random.default_rng(0)
    lines = []
    residues = [("ALA", "A", i + 1) for i in range(6)] + [
        ("GLY", "B", i + 1) for i in range(6)
    ]
    for index, (residue, chain, number) in enumerate(residues):
        for name in ("N", "CA", "C", "O"):
            x, y, z = np.array([3.8 * index, 0.0, 0.0]) + rng.normal(0, 0.8, 3)
            head = f"ATOM  {len(lines) + 1:>5}  {name:<3} {residue:>3} "
            lines.append(
                f"{head}{chain}{number:>4}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {name[0]:>2}"
            )
    lines.append(
        f"HETATM{len(lines) + 1:>5}  ZN   ZN C   1    "
        f"{0.0:8.3f}{5.0:8.3f}{0.0:8.3f}{1.0:6.2f}{0.0:6.2f}          ZN"
    )
    path = tmp_path / "toy.pdb"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def structure(pdb):
    return read_structure(pdb)


def _model(*, ligand: bool) -> Any:
    pytest.importorskip("foldjet_engine.modules.mpnn")
    from foldjet.models.design.models import mpnn

    torch.manual_seed(0)
    if ligand:
        return mpnn.LigandMPNN().eval()
    return mpnn.ProteinMPNN(
        mpnn.ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30)
    ).eval()


def _unbucketed(monkeypatch) -> None:
    """Take the bucket out of both sequence paths, to compare against."""
    from foldjet.models.design import mpnn_generate
    from foldjet.models.design.models import mpnn

    for module in (mpnn, mpnn_generate):
        monkeypatch.setattr(module, "bucketed", lambda s, multiple=64: s)


def test_bucketed_pads_to_a_whole_bucket(structure):
    from foldjet.models.design.shared.structure import BUCKET, bucketed

    assert BUCKET == 64
    length = len(structure.sequence)
    padded = bucketed(structure)
    assert len(padded.sequence) == BUCKET
    assert padded.sequence[:length] == structure.sequence
    assert set(padded.sequence[length:]) == {"X"}
    assert padded.residue_mask[:length].tolist() == structure.residue_mask.tolist()
    assert not padded.residue_mask[length:].any()
    # a chain of its own, so no real residue is a chain neighbour of the padding
    assert set(padded.chain_index[length:].tolist()) == {
        int(structure.chain_index.max()) + 1
    }
    assert padded.backbone.shape == (BUCKET, 4, 3)
    assert (padded.backbone[length:] == 0).all()
    # the ligand is not a residue, so the bucket leaves it alone
    np.testing.assert_array_equal(
        padded.ligand_coordinates, structure.ligand_coordinates
    )


def test_bucketed_leaves_a_whole_bucket_alone(structure):
    from foldjet.models.design.shared.structure import bucketed

    assert bucketed(structure, len(structure.sequence)) is structure
    assert bucketed(structure, 1) is structure


@pytest.mark.parametrize("ligand", [False, True])
def test_the_bucket_changes_no_design(structure, ligand, monkeypatch):
    """A bucketed run and an unpadded one give the same sequences and the same numbers.

    The padding is masked off, so it leaves every real position's neighbours alone; it
    goes last in the decoding order, so it leaves the RNG stream alone too. Both are
    claims about the model, not about the shapes, so the test samples as well as
    taking the argmax.
    """
    from foldjet.models.design import mpnn_generate

    def run() -> list:
        model = _model(ligand=ligand)
        return [
            mpnn_generate.generate(
                model, structure, sequences=3, temperature=0.2, seed=7, graph=False
            ),
            mpnn_generate.generate(
                model, structure, sequences=2, argmax=True, graph=False
            ),
        ]

    padded = run()
    _unbucketed(monkeypatch)
    plain = run()
    for one, other in zip(padded, plain, strict=True):
        assert [d.sequence for d in one] == [d.sequence for d in other]
        for a, b in zip(one, other, strict=True):
            assert a.decoding_order.tolist() == b.decoding_order.tolist()
            np.testing.assert_array_equal(a.probabilities, b.probabilities)
            np.testing.assert_array_equal(a.log_probabilities, b.log_probabilities)
            assert a.negative_log_likelihood == b.negative_log_likelihood
            assert a.recovery == b.recovery


def test_the_bucket_changes_no_score(structure, monkeypatch):
    """The scoring path pads the same way, to the same numbers."""
    from foldjet.models.design.models import mpnn

    def run() -> list:
        model = _model(ligand=False)
        return mpnn.score(model, structure, orders=3, seed=5)

    padded = run()
    _unbucketed(monkeypatch)
    plain = run()
    for a, b in zip(padded, plain, strict=True):
        assert a.sequence == b.sequence
        assert len(a.scored) == len(structure.sequence)
        np.testing.assert_array_equal(a.log_probabilities, b.log_probabilities)
        np.testing.assert_array_equal(a.scored, b.scored)
        assert a.negative_log_likelihood == b.negative_log_likelihood


def test_fixed_positions(structure):
    from foldjet.models.design import mpnn_generate

    fixed = mpnn_generate.fixed_positions(structure, ("A:1,3-5",))
    assert fixed.tolist() == [True, False, True, True, True, False] + [False] * 6
    assert mpnn_generate.fixed_positions(structure, ("B:2",)).sum() == 1
    for bad, message in (
        ("A", "CHAIN:1,5-9"),
        ("Z:1", "no such chain"),
        ("A:9", "no residue"),
    ):
        with pytest.raises(ValueError, match=message):
            mpnn_generate.fixed_positions(structure, (bad,))
    with pytest.raises(ValueError, match="first-last"):
        mpnn_generate.fixed_positions(structure, ("A:x",))


def test_logit_bias_and_omission():
    from foldjet.models.design import mpnn_generate

    bias = mpnn_generate.logit_bias(4, amino_acids={"W": 2.0})
    assert bias.shape == (4, 21)
    assert bias[:, ALPHABET.index("W")].tolist() == [2.0] * 4
    assert bias.sum() == 8.0
    assert mpnn_generate.omission("XW").sum() == 2
    with pytest.raises(ValueError, match="no such amino acid"):
        mpnn_generate.omission("B")
    with pytest.raises(ValueError, match="no such amino acid"):
        mpnn_generate.logit_bias(4, amino_acids={"B": 1.0})
    with pytest.raises(ValueError, match="per-position bias"):
        mpnn_generate.logit_bias(4, per_position=np.zeros((3, 21), np.float32))


@pytest.mark.parametrize("ligand", [False, True])
def test_generate_cpu(structure, ligand):
    from foldjet.models.design import mpnn_generate

    model = _model(ligand=ligand)
    designs = mpnn_generate.generate(
        model, structure, sequences=3, temperature=0.2, graph=False
    )
    assert len(designs) == 3
    for design in designs:
        assert len(design.sequence) == len(structure.sequence)
        assert set(design.sequence) <= set(ALPHABET[:20])  # "X" is omitted by default
        assert design.probabilities.shape == (len(structure.sequence), 21)
        np.testing.assert_allclose(design.probabilities.sum(-1), 1.0, atol=1e-5)
        np.testing.assert_allclose(
            np.exp(design.log_probabilities).sum(-1), 1.0, atol=1e-5
        )
        assert sorted(design.decoding_order.tolist()) == list(
            range(len(structure.sequence))
        )
        assert np.isfinite(design.negative_log_likelihood)
        assert 0.0 <= design.recovery <= 1.0
    assert len({d.sequence for d in designs}) > 1  # three draws, not one repeated


@pytest.mark.parametrize("ligand", [False, True])
def test_generate_is_the_scoring_path(structure, ligand):
    """The step's conditional log-probabilities are the teacher-forced ones."""
    from foldjet.models.design import mpnn_generate
    from foldjet.models.design.models import mpnn
    from foldjet.models.design.sequence import (
        core,  # the ligand inputs both paths build
    )

    model = _model(ligand=ligand)
    design = mpnn_generate.generate(model, structure, sequences=1, graph=False)[0]
    length = len(structure.sequence)
    order = torch.as_tensor(design.decoding_order)[None]
    tokens = mpnn.encode_sequence(design.sequence, length)[None]
    with torch.no_grad():
        encoded = model.encode_backbone(
            torch.as_tensor(structure.backbone)[None],
            torch.as_tensor(structure.residue_mask, dtype=torch.float32)[None],
            torch.as_tensor(structure.residue_index)[None],
            torch.as_tensor(structure.chain_index)[None],
            **core.ligand_inputs(model, structure, torch.device("cpu")),
        )
        forced = model.score_sequence(
            encoded, tokens, order, torch.arange(length)[None], return_log_prob=True
        )
    designed = design.designed
    error = (design.log_probabilities - forced[0].numpy())[designed]
    assert np.abs(error).max() < 1e-3
    assert np.sqrt((error**2).mean()) < 1e-4


def test_generate_respects_fixed_omitted_and_biased(structure):
    from foldjet.models.design import mpnn_generate

    model = _model(ligand=False)
    fixed = mpnn_generate.fixed_positions(structure, ("A:1-6",))
    bias = mpnn_generate.logit_bias(len(structure.sequence), amino_acids={"W": 500.0})
    design = mpnn_generate.generate(
        model, structure, sequences=1, fixed=fixed, omit="XC", bias=bias, graph=False
    )[0]
    assert design.designed.tolist() == [False] * 6 + [True] * 6
    assert design.sequence[:6] == structure.sequence[:6]
    assert design.sequence[6:] == "W" * 6
    assert "C" not in design.sequence[6:]
    # the fixed positions are decoded first, as in the original
    assert set(design.decoding_order[:6].tolist()) == set(range(6))

    chained = mpnn_generate.generate(
        model, structure, sequences=1, designed_chains=("B",), graph=False
    )[0]
    assert chained.designed.tolist() == [False] * 6 + [True] * 6


def test_generate_argmax_is_deterministic(structure):
    from foldjet.models.design import mpnn_generate

    model = _model(ligand=False)
    orders = np.stack([np.arange(len(structure.sequence))[::-1]] * 2)
    first, second = (
        mpnn_generate.generate(
            model, structure, sequences=2, orders=orders, argmax=True, graph=False
        )
        for _ in range(2)
    )
    assert first[0].sequence == first[1].sequence == second[0].sequence
    assert first[0].decoding_order.tolist() == list(
        reversed(range(len(structure.sequence)))
    )


def test_generate_batches_agree_with_one_call(structure):
    from foldjet.models.design import mpnn_generate

    model = _model(ligand=False)
    orders = np.stack(
        [
            np.random.default_rng(seed).permutation(len(structure.sequence))
            for seed in range(4)
        ]
    )
    whole = mpnn_generate.generate(
        model, structure, orders=orders, sequences=4, argmax=True, graph=False
    )
    split = mpnn_generate.generate(
        model, structure, orders=orders, sequences=4, batch=2, argmax=True, graph=False
    )
    assert [d.sequence for d in whole] == [d.sequence for d in split]


def test_capture_is_thread_local(structure):
    """Another thread's CUDA work must survive the decode's graph capture.

    The capture takes ``capture_error_mode="thread_local"``; torch's default
    ("global") fails every non-capture-safe CUDA call made by any other thread while
    the capture runs, which is how a pinned-memory loader beside a decode dies.
    """
    if not torch.cuda.is_available():
        pytest.skip("the capture needs a CUDA GPU")
    import threading

    from foldjet.models.design import mpnn_generate

    model = _model(ligand=False).cuda()
    stop, failures = threading.Event(), []

    def beside() -> None:
        try:
            while not stop.is_set():
                # a device-to-host read: not capture-safe, so "global" would raise here
                torch.zeros(4, device="cuda").sum().item()
        except RuntimeError as error:  # pragma: no cover - the defect this guards
            failures.append(error)

    thread = threading.Thread(target=beside, daemon=True)
    thread.start()
    try:
        designs = mpnn_generate.generate(
            model, structure, sequences=2, graph=True, precision="fp32"
        )
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not failures, f"a CUDA call beside the capture failed: {failures[0]}"
    assert len(designs) == 2


def test_generate_rejects_bad_arguments(structure):
    from foldjet.models.design import mpnn_generate

    model = _model(ligand=False)
    with pytest.raises(ValueError, match="no such chain"):
        mpnn_generate.generate(model, structure, designed_chains=("Z",))
    with pytest.raises(ValueError, match="temperature"):
        mpnn_generate.generate(model, structure, temperature=0.0)
    with pytest.raises(ValueError, match="precision"):
        mpnn_generate.generate(model, structure, precision="fp16")
    with pytest.raises(ValueError, match="no position is designed"):
        mpnn_generate.generate(
            model, structure, fixed=np.ones(len(structure.sequence), bool)
        )
    with pytest.raises(ValueError, match="decoding orders"):
        mpnn_generate.generate(model, structure, orders=np.zeros((2, 3), np.int64))
    with pytest.raises(ValueError, match="fixed-position mask"):
        mpnn_generate.generate(model, structure, fixed=np.zeros(3, bool))


def test_fasta(structure):
    from foldjet.models.design import mpnn_generate

    model = _model(ligand=False)
    designs = mpnn_generate.generate(model, structure, sequences=2, graph=False)
    text = mpnn_generate.fasta(structure, designs, name="toy", temperature=0.1)
    lines = text.splitlines()
    assert len(lines) == 6
    assert lines[0].startswith(">toy, T=0.1, native")
    assert lines[1] == structure.sequence[:6] + "/" + structure.sequence[6:]
    assert "sample=2" in lines[4]
    assert lines[5].count("/") == 1
