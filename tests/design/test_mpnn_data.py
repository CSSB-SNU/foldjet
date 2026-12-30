"""The unit-DB side of ProteinMPNN training, on made-up records (CPU)."""

import numpy as np

from foldjet.models.design.models.mpnn.data import (
    FIELDS,
    Split,
    collate,
    plan,
    select_units,
    tag_range,
    unit_chains,
)


def _record(sequences: list[str], missing: set[tuple[int, int]]) -> dict:
    residues = {"parent": [], "node": [], "cif_idx": []}
    atoms = {"atom_name": [], "res": [], "xyz": []}
    for node, sequence in enumerate(sequences):
        for position, letter in enumerate(sequence):
            row = len(residues["node"])
            residues["parent"].append(letter)
            residues["node"].append(node)
            residues["cif_idx"].append(position + 1)
            names = ("N", "CA", "C", "O", "CB")
            for name in names[1:] if (node, position) in missing else names:
                atoms["atom_name"].append(name)
                atoms["res"].append(row)
                atoms["xyz"].append([node, position, len(name)])
    kinds = ["protein"] * len(sequences) + ["ligand"]
    keys = [f"P:{s}" for s in sequences] + ["L:HEM"]
    return {
        "nodes": {"kind": kinds, "key": keys},
        "residues": residues,
        "atoms": atoms,
    }


def test_tag_range() -> None:
    body = "ACDEFGHIKLMNPQ"
    assert tag_range("HHHHHH" + body) == (6, 20)
    assert tag_range(body + "HHHHHH") == (0, 14)
    assert tag_range("M" + "HHHHHH" + body) == (7, 21)
    assert tag_range(body + "HHHHHHGS") == (0, 14)
    assert tag_range(body) == (0, 14)


def test_unit_chains_drops_tags_and_incomplete_residues() -> None:
    record = _record(["HHHHHHACDEFG", "KLMNPQ"], missing={(1, 2)})
    first, second = unit_chains(record)
    assert first[:2] == (0, 6)
    assert first[4].tolist() == [0, 1, 2, 3, 4, 5]
    assert second[:2] == (1, 6)
    assert second[4].tolist() == [0, 1, 3, 4, 5]
    assert second[2].shape == (5, 4, 3)
    assert second[3].tolist() == [8, 9, 11, 12, 13]  # K L N P Q


def _cache(tmp_path, clusters: list[int]) -> Split:
    chains = unit_chains(_record(["ACDEFGHIKL", "MNPQRSTV"], missing=set()))
    parts = {
        "coordinates": np.concatenate([c[2] for c in chains]),
        "residue_type": np.concatenate([c[3] for c in chains]),
        "position": np.concatenate([c[4] for c in chains]),
        "chain_residues": [len(c[4]) for c in chains],
        "chain_length": [c[1] for c in chains],
        "chain_cluster": clusters,
        "unit_chains": [2],
        "unit_novel": [0],
    }
    (tmp_path / "0000").mkdir()
    for name, dtype in FIELDS.items():
        np.save(tmp_path / "0000" / f"{name}.npy", np.asarray(parts[name], dtype))
    return Split(tmp_path)


def test_batch_designs_one_chain_and_decodes_context_first(tmp_path) -> None:
    split = _cache(tmp_path, clusters=[0, 1])
    rng = np.random.default_rng(0)
    ((shape, chains),) = plan(split, np.array([1]), tokens=200, step=64, rng=rng)
    assert (shape.batch, shape.length) == (3, 64)
    batch = collate(split, shape, chains, rng)
    assert batch["residue_mask"].sum() == 18
    assert batch["loss_mask"].sum() == 8  # chain 1 only
    assert batch["residue_mask"][1:].sum() == 0
    order = batch["decoding_order"][0]
    assert batch["loss_mask"][0][order[-8:]].sum() == 8
    index, chain = batch["residue_index"][0, :18], batch["chain_index"][0, :18]
    for number in (1, 2):
        assert (index[chain == number].diff() == 1).all()
    gap = index[chain == 2][0] - index[chain == 1][-1]
    assert gap == 101


def test_homologues_are_designed_together(tmp_path) -> None:
    split = _cache(tmp_path, clusters=[0, 0])
    item = split.sample(0, np.random.default_rng(0))
    assert item["designed"].all()


def test_select_units_reads_split_flags(tmp_path) -> None:
    (tmp_path / "split.tsv").write_text(
        "unit_id\tsplit\tnovel_protein\na\ttrain\t\nb\tvalid\t1\nc\tvalid\t0\n"
    )
    header = "unit_id\tn_protein\tresolution\tnode_c40\tnode_hashes\n"
    rows = "".join(f"{u}\t1\t2.0\tc{u}\th{u}\n" for u in "abc")
    (tmp_path / "manifest_full.tsv").write_text(header + rows)
    selected = select_units(tmp_path, 3.5)
    assert [u[2] for u in selected["valid"]] == [1, 0]
    assert [u[0] for u in selected["train"]] == ["a"]


def test_unit_ligand_keeps_heavy_non_protein_atoms_near_the_chains() -> None:
    from foldjet.models.design.models.mpnn.data import unit_ligand

    ca = np.zeros((2, 4, 3), np.float32)
    record = {
        "nodes": {"kind": ["protein", "ligand", "na"]},
        "atoms": {
            "node": [0, 1, 1, 1, 2, 1],
            "element": ["C", "FE", "H", "N", "P", "ZN"],
            "xyz": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [500, 0, 0]],
        },
    }
    xyz, numbers = unit_ligand(record, [(0, 2, ca, None, None)])
    # the protein atom, the hydrogen and the atom 500 A away are dropped; Fe, N, P stay
    assert numbers.tolist() == [26, 7, 15]
    assert xyz[:, 0].tolist() == [1.0, 3.0, 4.0]


def test_nearest_atoms_follow_the_original_parser_rule() -> None:
    from foldjet.models.design.models.mpnn.data import nearest_atoms
    from foldjet.models.design.shared.structure import Structure, nearest_ligand_atoms

    rng = np.random.default_rng(0)
    backbone = rng.normal(size=(6, 4, 3)).astype(np.float32) * 3
    xyz = rng.normal(size=(9, 3)).astype(np.float32) * 6
    elements = rng.integers(1, 80, 9).astype(np.uint8)
    ours = nearest_atoms(backbone, xyz, elements, 5)
    reference = nearest_ligand_atoms(
        Structure(
            backbone=backbone,
            residue_mask=np.ones(6, bool),
            residue_index=np.arange(6),
            chain_index=np.zeros(6, np.int64),
            chain_id=np.array(["A"] * 6),
            sequence="A" * 6,
            ligand_coordinates=xyz,
            ligand_types=elements.astype(np.int64),
        ),
        5,
    )
    for got, want in zip(ours, reference, strict=True):
        np.testing.assert_array_equal(got, want)
    # fewer atoms than slots: the rest is masked
    few = nearest_atoms(backbone, xyz[:2], elements[:2], 5)
    assert few[2].sum(1).tolist() == [2.0] * 6
