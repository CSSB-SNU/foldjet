"""Structure reading and the scoring path on CPU, with random weights.

The released-weight comparison against the original is not part of the suite.
"""

import numpy as np
import pytest

from foldjet.design.shared.structure import nearest_ligand_atoms, read_structure


def _line(atom: tuple, xyz: np.ndarray, icode: str = " ") -> str:
    """Format ``(record, serial, name, residue, chain, number, element)`` as PDB."""
    record, serial, name, residue, chain, number, element = atom
    name = name if len(name) == 4 else f" {name:<3}"
    x, y, z = xyz
    return (
        f"{record:<6}{serial:>5} {name} {residue:>3} {chain}{number:>4}{icode}   "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {element:>2}"
    )


@pytest.fixture
def pdb(tmp_path):
    rng = np.random.default_rng(0)
    lines = []

    def add(
        atom: tuple[str, str, str, str, int, str], x: float, y: float, icode: str = " "
    ) -> None:
        record, name, residue, chain, number, element = atom
        row = (record, len(lines) + 1, name, residue, chain, number, element)
        centre = np.array([x, y, 0.0]) + rng.normal(0, 0.8, 3)
        lines.append(_line(row, centre, icode))

    residues = [
        ("ALA", "A", 1, " "),
        ("GLY", "A", 2, " "),
        ("SER", "A", 2, "A"),
        ("MSE", "A", 3, " "),
        ("TRP", "B", 1, " "),
    ]
    for i, (residue, chain, number, icode) in enumerate(residues):
        for name in ("N", "CA", "C", "O"):
            if i == 4 and name == "O":
                continue  # a residue without its O is masked
            atom = ("ATOM", name, residue, chain, number, name[0])
            add(atom, 3.8 * i, 0.0, icode)
    add(("HETATM", "ZN", "ZN", "C", 1, "ZN"), 0.0, 5.0)
    add(("HETATM", "H1", "LIG", "C", 2, "H"), 0.0, 5.0)
    add(("HETATM", "C1", "LIG", "C", 2, "C"), 20.0, 5.0)
    add(("HETATM", "O", "HOH", "C", 3, "O"), 0.0, 9.0)
    path = tmp_path / "toy.pdb"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_read_structure(pdb):
    s = read_structure(pdb)
    assert s.sequence == "AGSXW"
    # the repeated number shifts every later one, as in the original
    assert s.residue_index.tolist() == [1, 2, 3, 4, 2]
    assert s.chain_index.tolist() == [0, 0, 0, 0, 1]
    assert s.residue_mask.tolist() == [True, True, True, True, False]
    assert s.ligand_types.tolist() == [30, 6]  # zinc and carbon; no hydrogen, no water
    coordinates, types, mask = nearest_ligand_atoms(s, 4)
    assert coordinates.shape == (5, 4, 3)
    assert types[0].tolist() == [30, 6, 0, 0]
    assert mask.sum(1).tolist() == [2, 2, 2, 2, 0]


@pytest.mark.parametrize("ligand", [False, True])
def test_score_cpu(pdb, ligand):
    torch = pytest.importorskip("torch")
    pytest.importorskip("foldjet_engine.modules.mpnn")
    from foldjet.design.models import mpnn

    torch.manual_seed(0)
    if ligand:
        model = mpnn.LigandMPNN().eval()
    else:
        model = mpnn.ProteinMPNN(
            mpnn.ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30)
        ).eval()
    s = read_structure(pdb)
    own, other = mpnn.score(
        model, s, [s.sequence, "AAAAA"], scored_chains=("A",), orders=2, seed=1
    )
    assert own.log_probabilities.shape == (5, 21)
    assert own.scored.tolist() == [True, True, True, True, False]
    np.testing.assert_allclose(np.exp(own.log_probabilities).sum(-1), 1.0, atol=1e-5)
    assert np.isfinite(own.negative_log_likelihood)
    assert np.isfinite(other.negative_log_likelihood)
    with pytest.raises(ValueError, match="residues"):
        mpnn.score(model, s, ["AA"])


def test_score_graph_equals_eager(pdb):
    """From GRAPH_FROM_ORDERS on, the orders replay one capture: the same numbers."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("foldjet_engine.modules.mpnn")
    if not torch.cuda.is_available():
        pytest.skip("the capture needs a GPU")
    from foldjet.design.models import mpnn
    from foldjet.design.models.mpnn import core

    torch.manual_seed(0)
    built = mpnn.ProteinMPNN(mpnn.ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30))
    model = built.cuda().eval()
    s = read_structure(pdb)
    orders = core.GRAPH_FROM_ORDERS
    assert core._graphed(torch.device("cuda"), orders)
    assert not core._graphed(torch.device("cuda"), orders - 1)
    graphed = mpnn.score(model, s, orders=orders, seed=1)[0]
    eager_switch = core._graphed
    core._graphed = lambda device, n: False
    try:
        eager = mpnn.score(model, s, orders=orders, seed=1)[0]
    finally:
        core._graphed = eager_switch
    np.testing.assert_allclose(
        graphed.log_probabilities, eager.log_probabilities, rtol=0, atol=0
    )
    assert graphed.negative_log_likelihood == eager.negative_log_likelihood
