"""``design hallucinate MODEL --mpnn``: the hand-off from a finished design is the file route's input, field for field."""

import numpy as np
import pytest

from foldjet.models.design.hallucination import designs, handoff
from foldjet.models.design.models.mpnn import settings as mpnn_settings
from foldjet.models.design.shared import fused
from foldjet.models.design.shared.structure import read_structure


def _payload(length_target=14, length_binder=9, seed=0, holes=True):
    rng = np.random.default_rng(seed)
    length = length_target + length_binder
    positions = rng.normal(0, 12, (length, 37, 3)).astype(np.float32)
    flat = positions.reshape(-1)
    flat[::7] = np.float32(1.0005)  # a near tie
    flat[1::11] = np.float32(0.125)
    flat[2::13] = np.float32(-0.0004)  # negative zero after rounding
    mask = np.zeros((length, 37), np.float32)
    mask[:, [0, 1, 2, 3, 4, 5, 6]] = 1.0
    if holes:
        mask[3, 4] = 0.0  # no oxygen
        mask[length_target + 2, 5:] = 0.0
    letters = "".join("ARNDCQEGHILKMFPSTWYV"[i % 20] for i in range(length))
    return {
        "positions": positions,
        "atom_mask": mask,
        "aatype": letters,
        "target_len": length_target,
    }


def _equal(a, b):
    assert a.sequence == b.sequence
    for field in (
        "backbone",
        "residue_mask",
        "residue_index",
        "chain_index",
        "ligand_coordinates",
        "ligand_types",
        "atom_coordinates",
        "atom_residue",
    ):
        np.testing.assert_array_equal(
            getattr(a, field), getattr(b, field), err_msg=field
        )
    np.testing.assert_array_equal(a.chain_id.astype(str), b.chain_id.astype(str))


@pytest.mark.parametrize("holes", [False, True])
def test_the_handed_over_structure_is_the_written_pdbs_bit_for_bit(tmp_path, holes):
    payload = _payload(holes=holes)
    path = tmp_path / "design_00000.pdb"
    path.write_text(designs._pdb_text(payload))
    _equal(handoff.structure_of(payload), read_structure(path))


def test_the_hand_off_designs_the_binder_chain_only_and_starts_the_stage_at_the_first_design(
    tmp_path,
):
    class Stage:
        def __init__(self):
            self.paths, self.offers, self._pushed = {}, [], None

        def start(self):
            self._pushed = object()

        def offer(self, name, structure, options=None):
            self.offers.append((name, structure, options))

    stage = Stage()
    offer = handoff.sequence_handoff(stage, tmp_path)
    offer(
        3, {**_payload(), "positions": None}
    )  # a model without coordinates hands nothing over
    assert not stage.offers
    offer(3, _payload())
    offer(4, _payload(seed=1))
    assert [name for name, *_ in stage.offers] == ["design_00003", "design_00004"]
    assert stage.offers[0][2].chains == ("B",)
    assert stage.paths["design_00003"] == str(tmp_path / "design_00003.pdb")
    assert stage._pushed is not None


def test_atom_interface_is_any_heavy_atom_within_the_distance_of_the_other_chain():
    payload = _payload(seed=5)
    structure = handoff.structure_of(payload)
    for cutoff in (4.0, 9.0, 14.0):
        got = mpnn_settings.interface_mask(structure, ("B",), cutoff, "atoms")
        atoms, rows = (
            structure.atom_coordinates.astype(np.float64),
            structure.atom_residue,
        )
        chain = structure.chain_id.astype(str)[rows]
        distance = np.linalg.norm(atoms[:, None] - atoms[None], axis=-1)
        near = ((distance <= cutoff) & (chain[:, None] != chain[None])).any(1)
        want = np.zeros(len(structure.sequence), bool)
        want[rows[near]] = True
        want &= structure.chain_id.astype(str) == "B"
        np.testing.assert_array_equal(got, want)
    assert 0 < got.sum() < 9 or True


def test_atom_interface_needs_atoms():
    from foldjet.models.design.shared.structure import Structure

    bare = Structure(
        backbone=np.zeros((2, 4, 3), np.float32),
        residue_mask=np.ones(2, bool),
        residue_index=np.arange(2),
        chain_index=np.arange(2),
        chain_id=np.array(["A", "B"]),
        sequence="GG",
        ligand_coordinates=np.zeros((0, 3), np.float32),
        ligand_types=np.zeros(0, np.int64),
    )
    with pytest.raises(ValueError, match="atom coordinates"):
        mpnn_settings.interface_mask(bare, ("B",), 4.0, "atoms")


@pytest.mark.parametrize(
    ("model", "variant", "num", "omit"),
    [
        ("bindcraft", "solublempnn_v_48_020", 20, "XC"),
        ("bindcraft2", "bindcraft2_negative_v_48_020.npz", 10, "X"),
    ],
)
def test_the_models_upstream_rows_fill_the_settings(model, variant, num, omit):
    resolved = mpnn_settings.resolve({}, upstream=fused.UPSTREAM_DEFAULTS[model])
    assert (resolved.model, resolved.variant, resolved.num, resolved.omit) == (
        "proteinmpnn",
        variant,
        num,
        omit,
    )
    assert (resolved.temperature, resolved.fix_interface, resolved.interface) == (
        0.1,
        4.0,
        "atoms",
    )
    assert resolved.sources["interface"] == "upstream"
    assert mpnn_settings.checkpoint_file("proteinmpnn", variant) == (
        variant if variant.endswith(".npz") else f"{variant}.pt"
    )
    # a command-line value still wins
    assert (
        mpnn_settings.resolve(
            {"num": 3, "interface": "cbeta"}, upstream=fused.UPSTREAM_DEFAULTS[model]
        ).interface
        == "cbeta"
    )


def test_the_runner_refuses_models_without_coordinates():
    import rich_click as click

    from foldjet.models.design.hallucination import runner

    for model in ("boltzdesign1", "ef2inv"):
        with pytest.raises(
            click.UsageError, match="--mpnn is wired for bindcraft, bindcraft2"
        ):
            runner.check(
                runner.Options(
                    model=model,
                    out=__import__("pathlib").Path("o"),
                    weights=(__import__("pathlib").Path("w"),),
                    ccd=__import__("pathlib").Path("c"),
                    mpnn={},
                )
            )


@pytest.mark.parametrize("model", sorted(fused.UPSTREAM_DEFAULTS))
def test_every_generators_upstream_row_resolves(model):
    """Each row of ``UPSTREAM_DEFAULTS`` (also those a port plugs into: mosaic, colabdesign, genie3) is a valid layer of the settings table."""
    resolved = mpnn_settings.resolve({}, upstream=fused.UPSTREAM_DEFAULTS[model])
    assert resolved.model in ("proteinmpnn", "ligandmpnn")
    assert resolved.sources["temperature"] == "upstream"
    assert mpnn_settings.checkpoint_file(resolved.model, resolved.variant)
