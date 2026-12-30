"""``foldjet.data.structure.px_compat``: the ``biotite`` names PXDesign uses, on our container.

These tests need no ``biotite``.  The equality against ``biotite`` 1.0.1 (randomised arrays, corpus CIFs,
every CCD code, the PDL1 quick start end to end) is run in a scratch env that has it; the scripts are
``t_core.py``, ``t_cif.py``, ``t_write.py``, ``t_bonds.py`` and ``px_cpu_stage.py`` / ``t_e2e_cmp.py`` of the
io-px bench directory.
"""

from __future__ import annotations

import io
import sys
import types

import numpy as np
import pytest

from foldjet.data.structure import px_compat as P


def test_bondlist_keeps_first_duplicate_and_lower_index_first() -> None:
    bonds = P.BondList(5, np.array([(3, 1, 1), (1, 3, 2), (0, 4, 0)]))
    assert bonds.as_array().tolist() == [[1, 3, 1], [0, 4, 0]]
    assert bonds.as_array().dtype == np.uint32
    assert bonds._max_bonds_per_atom == 1


def test_bondlist_merge_takes_the_argument_first() -> None:
    a = P.BondList(4, np.array([(0, 1, P.BondType.SINGLE), (1, 2, P.BondType.SINGLE)]))
    b = P.BondList(4, np.array([(1, 2, P.BondType.DOUBLE), (2, 3, P.BondType.DOUBLE)]))
    # the types of the list given as argument win; its rows come first, then the caller's
    assert b.merge(a).as_array().tolist() == [[0, 1, 1], [1, 2, 1], [2, 3, 2]]


def test_bondlist_get_all_bonds_pads_with_minus_one() -> None:
    bonds = P.BondList(4, np.array([(0, 1, 1), (0, 2, 2)]))
    partners, kinds = bonds.get_all_bonds()
    assert partners.tolist() == [[1, 2], [0, -1], [0, -1], [-1, -1]]
    assert kinds.tolist() == [[1, 2], [1, -1], [2, -1], [-1, -1]]


def _array(n: int = 6) -> P.AtomArray:
    a = P.AtomArray(n)
    a.chain_id = np.array(["A", "A", "A", "A", "B", "B"])[:n]
    a.res_id = np.array([1, 1, 2, 3, 1, 1])[:n]
    a.res_name = np.array(["ALA", "ALA", "GLY", "GLY", "SER", "SER"])[:n]
    a.atom_name = np.array(["N", "CA", "N", "CA", "N", "CA"])[:n]
    a.coord = np.arange(3 * n, dtype=np.float32).reshape(n, 3)
    return a


def test_atomarray_indexing_and_concatenation() -> None:
    a = _array()
    assert isinstance(a[0], P.Atom)
    assert a[0].atom_name == "N"
    assert len(a[..., np.array([True, False, True, False, True, False])]) == 3
    assert (a + a).array_length() == 12
    other = _array()
    other.add_annotation("extra", int)
    assert (
        "extra" not in (a + other).get_annotation_categories()
    )  # only categories both have


def test_atomarray_set_annotation_promotes_the_dtype() -> None:
    a = _array()
    a.set_annotation("res_name", np.array(["LONGNAME"] * 6))
    assert a.res_name.dtype == np.dtype("<U8")
    assert a.res_name[0] == "LONGNAME"
    with pytest.raises(ValueError, match="not existing"):
        a.get_annotation("nope")


def test_chain_starts_follow_a_falling_residue_id() -> None:
    a = _array()
    a.chain_id = np.array(["A"] * 6)
    assert P.get_chain_starts(a).tolist() == [0, 4]  # res_id 3 -> 1
    assert P.get_residue_starts(a, add_exclusive_stop=True).tolist() == [0, 2, 3, 4, 6]
    assert P.get_residue_starts(P.AtomArray(0)).tolist() == [
        0
    ]  # as the reference: one start even when empty


def test_cif_roundtrip_with_quotes_and_text_fields() -> None:
    columns = {
        "a": ["x y", "a'b", 'c"d', "", "_u", "e\nf", "g'h\"i"],
        "b": [1, 2, 3, 4, 5, 6, 7],
    }
    text = P.CIFFile({"d": P.CIFBlock({"t": P.CIFCategory(columns)})}).serialize()
    back = P.CIFFile.read(io.StringIO(text)).block["t"]
    assert back["a"].as_array().tolist() == columns["a"]
    assert back["b"].as_array(int).tolist() == list(range(1, 8))
    assert back.row_count == 7


def test_cif_columns_mask_dot_and_question_mark() -> None:
    column = P.CIFColumn(["1", ".", "?"])
    assert column.as_array(int, -1).tolist() == [1, -1, -1]
    assert column.as_array().tolist() == ["1", ".", "?"]


def test_stub_raises_when_called_not_when_imported() -> None:
    real = sys.modules.get("biotite")
    if (
        real is not None
        and not getattr(real, "__px_compat__", False)
        and not getattr(real, "__fj_native__", False)
    ):
        pytest.skip(
            "the real biotite was imported at collection time by another test module (tests/design/test_pxdesign.py)"
        )
    undo = P.install()
    try:
        from biotite.structure import (
            sasa,
        )

        with pytest.raises(NotImplementedError, match=r"biotite.structure.sasa"):
            sasa(None)
        import biotite.structure as struc

        assert struc.AtomArray is P.AtomArray
        assert sys.modules["biotite.structure.io.pdbx"].CIFFile is P.CIFFile
    finally:
        undo()
    assert not getattr(sys.modules.get("biotite.structure"), "__px_compat__", False)


def test_install_refuses_when_the_real_package_is_already_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "biotite", types.ModuleType("biotite"))
    with pytest.raises(RuntimeError, match="already imported"):
        P.install()
