"""BondList keeps insertion order like biotite (expected rows measured with biotite 1.6.0 and 2.0.0)."""

from __future__ import annotations

import numpy as np

from foldjet.data.structure.atomarray import BondList

ROWS = np.array([[5, 2, 1], [0, 1, 2], [3, 1, 1], [2, 5, 2], [7, 6, 0], [1, 0, 3]])


def test_constructor_keeps_order_and_first_duplicate():
    assert BondList(8, ROWS).as_array().tolist() == [
        [2, 5, 1],
        [0, 1, 2],
        [1, 3, 1],
        [6, 7, 0],
    ]


def test_add_bond_appends_or_retypes():
    b = BondList(8, ROWS)
    b.add_bond(6, 7, 4)
    b.add_bond(0, 1, 5)
    b.add_bond(4, 3, 1)
    assert b.as_array().tolist() == [
        [2, 5, 1],
        [0, 1, 5],
        [1, 3, 1],
        [6, 7, 4],
        [3, 4, 1],
    ]


def test_merge_puts_other_first():
    a, o = BondList(8, ROWS), BondList(8, np.array([[2, 5, 7], [4, 0, 1]]))
    assert a.merge(o).as_array().tolist() == [
        [2, 5, 7],
        [0, 4, 1],
        [0, 1, 2],
        [1, 3, 1],
        [6, 7, 0],
    ]
    assert o.merge(a).as_array().tolist() == [
        [2, 5, 1],
        [0, 1, 2],
        [1, 3, 1],
        [6, 7, 0],
        [0, 4, 1],
    ]


def test_indexing_keeps_bond_order():
    b = BondList(8, ROWS)
    assert b[np.array([1, 1, 1, 1, 0, 1, 1, 1], bool)].as_array().tolist() == [
        [2, 4, 1],
        [0, 1, 2],
        [1, 3, 1],
        [5, 6, 0],
    ]
    assert b[np.array([6, 5, 2, 1, 0])].as_array().tolist() == [[1, 2, 1], [3, 4, 2]]
    assert b[::-1].as_array().tolist() == [[2, 5, 1], [6, 7, 2], [4, 6, 1], [0, 1, 0]]


def test_remove_bond_and_get_bonds_keep_order():
    b = BondList(8, ROWS)
    assert [x.tolist() for x in b.get_bonds(1)] == [[0, 3], [2, 1]]
    b.remove_bond(1, 0)
    assert b.as_array().tolist() == [[2, 5, 1], [1, 3, 1], [6, 7, 0]]
