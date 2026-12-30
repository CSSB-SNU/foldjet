"""Backbone frames as rotation matrices, the one rigid-body form ESM3 uses.

``esm.utils.structure.affine3d`` carries quaternion and matrix rotations; the model only
ever builds matrices (Gram-Schmidt of N, CA, C), so this is that, in fp32 throughout.
"""

from __future__ import annotations

import torch

from foldjet.models.design.models.esm3 import constants as C

_MAX_DISTANCE = 1e6


def graham_schmidt(
    neg_x_axis: torch.Tensor,
    origin: torch.Tensor,
    xy_plane: torch.Tensor,
    eps: float = 1e-10,
):
    """``(rot [..., 3, 3], trans [..., 3])`` of the frame at ``origin`` (columns x, y, z)."""
    x_axis = origin - neg_x_axis
    e1 = xy_plane - origin
    x_axis = x_axis / torch.sqrt((x_axis**2).sum(-1, keepdim=True) + eps)
    e1 = e1 - x_axis * (x_axis * e1).sum(-1, keepdim=True)
    e1 = e1 / torch.sqrt((e1**2).sum(-1, keepdim=True) + eps)
    e2 = torch.cross(x_axis, e1, dim=-1)
    return torch.stack([x_axis, e1, e2], dim=-1), origin


def frames_from_backbone(coords: torch.Tensor):
    """Frames of ``[B, L, 3, 3]`` N / CA / C coordinates: ``(rot, trans, valid)``.

    A residue with a non-finite (or >= 1e6) backbone atom has no frame: ``valid`` is False
    there and the frame is the identity, which the model masks (as keys) and zeroes (as
    queries), so its value never reaches an output.
    """
    coords = coords.float()
    valid = (torch.isfinite(coords) & (coords < _MAX_DISTANCE)).all(-1).all(-1)
    safe = coords.masked_fill(~valid[..., None, None], 0.0)
    n, ca, c = safe.unbind(dim=-2)
    rot, trans = graham_schmidt(c, ca, n)
    eye = torch.eye(3, device=coords.device, dtype=rot.dtype)
    rot = torch.where(valid[..., None, None], rot, eye)
    trans = torch.where(valid[..., None], trans, torch.zeros_like(trans))
    return rot, trans, valid


def backbone_from_frames(rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """N, CA, C positions ``[..., 3, 3]`` of frames, from the residue-frame backbone."""
    local = torch.tensor(C.BB_COORDINATES, device=rot.device, dtype=rot.dtype)
    return torch.einsum("...ij,aj->...ai", rot, local) + trans[..., None, :]


def infer_oxygen(backbone: torch.Tensor) -> torch.Tensor:
    """The carbonyl O of each residue of ``[L, 3, 3]`` (N, CA, C): from the CA-C-N frame, last residue NaN."""
    o_vector = torch.tensor(
        [0.6240, -1.0613, 0.0103], dtype=backbone.dtype, device=backbone.device
    )
    n, ca, c = backbone.unbind(dim=1)
    n_next = (
        torch.roll(n, -1, dims=0).clone()
    )  # the next residue's N (the release rolls the flattened tensor by 3 values)
    n_next[-1] = float("nan")
    rot, trans = graham_schmidt(ca, c, n_next)
    return torch.einsum("lij,j->li", rot, o_vector) + trans
