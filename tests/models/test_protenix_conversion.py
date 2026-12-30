"""Release-versus-graph validation of the in-repo Protenix converter."""

import pytest

from foldjet.models.checkpoints.converters import protenix
from foldjet.models.modules.dense.spec import SPECS


def _matching(model: str) -> dict[str, int]:
    spec = SPECS[model]
    return {
        "n_pairformer": spec.trunk_layers,
        "n_msa": spec.msa_layers,
        "n_diff_token": spec.diffusion_blocks,
        "c_z": spec.pair_channel,
    }


@pytest.mark.parametrize("model", ["protenix1", "protenix2"])
def test_matching_graph_is_mapped_after_all_dimension_checks(
    model, tmp_path, monkeypatch
):
    state = {"marker": 1}
    written = {}
    monkeypatch.setattr(protenix, "load", lambda _path: state)
    monkeypatch.setattr(protenix, "dimensions", lambda actual: _matching(model))
    monkeypatch.setattr(protenix, "parameters", lambda actual: {"a/b": actual})

    def write(path, params) -> object:
        written[path] = params
        return path

    monkeypatch.setattr(protenix, "write_blob", write)
    result = protenix.convert(model, tmp_path / "raw.pt", tmp_path)
    assert result == tmp_path / f"{model}.bin.zst"
    assert written[result] == {"a/b": state}


@pytest.mark.parametrize("dimension", ["n_pairformer", "n_msa", "n_diff_token", "c_z"])
@pytest.mark.parametrize("model", ["protenix1", "protenix2"])
def test_wrong_checkpoint_is_rejected_before_mapping(
    model, dimension, tmp_path, monkeypatch
):
    values = _matching(model)
    values[dimension] += 1
    monkeypatch.setattr(protenix, "load", lambda _path: {})
    monkeypatch.setattr(protenix, "dimensions", lambda _state: values)
    monkeypatch.setattr(
        protenix, "parameters", lambda _state: pytest.fail("mapped a wrong checkpoint")
    )
    with pytest.raises(ValueError, match=dimension):
        protenix.convert(model, tmp_path / "raw.pt", tmp_path)
    assert not (tmp_path / f"{model}.bin.zst").exists()
