"""The forked structure read: the same Structure as an in-process read, and the parent's own error otherwise."""

import numpy as np
import pytest
from test_mpnn_score import pdb  # noqa: F401  (the toy-structure fixture)

from foldjet.models.design.shared import prefetch as _prefetch
from foldjet.models.design.shared.structure import read_structure


def _same(a, b) -> None:
    assert a.sequence == b.sequence
    for field in ("backbone", "residue_index", "chain_id", "ligand_coordinates"):
        left, right = getattr(a, field, None), getattr(b, field, None)
        if left is not None:
            assert np.array_equal(left, right), field


def test_the_helper_gives_the_structure_the_parent_would_read(pdb):  # noqa: F811
    _same(_prefetch.start(pdb)(), read_structure(pdb))


def test_without_fork_it_reads_in_process(pdb, monkeypatch):  # noqa: F811
    monkeypatch.delattr("os.fork")
    _same(_prefetch.start(pdb)(), read_structure(pdb))


def test_a_file_that_cannot_be_read_raises_the_parents_own_error(tmp_path):
    bad = tmp_path / "empty.pdb"
    bad.write_text("")
    with pytest.raises(Exception) as helper:  # noqa: PT011
        _prefetch.start(bad)()
    with pytest.raises(Exception) as direct:  # noqa: PT011
        read_structure(bad)
    assert type(helper.value) is type(direct.value)
    assert str(helper.value) == str(direct.value)
