"""Gather tables move per-atom tensors between layouts and zero padding slots."""

import pytest
import torch

from foldjet.runtime.utils.atom_layout import GatherInfo, convert


def _info() -> GatherInfo:
    idx = torch.tensor([[0, 5, 2], [7, 7, 1]])
    mask = torch.tensor([[True, True, False], [True, False, True]])
    return GatherInfo(idx, mask, (4, 2))


def test_dict_roundtrip_keeps_static_shape():
    info = _info()
    flat = info.as_dict(key_prefix="t")
    assert set(flat) == {"t:gather_idxs", "t:gather_mask", "t:input_shape"}
    back = GatherInfo.from_dict(flat, key_prefix="t")
    assert back.input_shape == (4, 2)
    assert torch.equal(back.gather_idxs, info.gather_idxs)
    assert back[1].shape == (3,)


@pytest.mark.parametrize("batch", [(), (2,), (2, 3)])
def test_convert_matches_a_loop(batch):
    info = _info()
    arr = torch.randn(*batch, 4, 2, 5)
    out = convert(info, arr, layout_axes=(len(batch), len(batch) + 1))
    flat = arr.reshape(*batch, 8, 5)
    assert out.shape == (*batch, 2, 3, 5)
    for i in range(2):
        for j in range(3):
            want = flat[..., int(info.gather_idxs[i, j]), :] * info.gather_mask[i, j]
            torch.testing.assert_close(out[..., i, j, :], want, rtol=0, atol=0)


def test_convert_accepts_a_longer_first_axis_only():
    info = _info()
    assert convert(info, torch.zeros(6, 2), layout_axes=(0, 1)).shape == (2, 3)
    with pytest.raises(ValueError, match="source layout"):
        convert(info, torch.zeros(4, 3), layout_axes=(0, 1))
    with pytest.raises(ValueError, match="consecutive"):
        convert(info, torch.zeros(4, 1, 2), layout_axes=(0, 2))
