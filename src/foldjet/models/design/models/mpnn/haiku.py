"""BindCraft2's Haiku ProteinMPNN parameters (``weights_<variant>/v_48_020.npz``) as the released Dauparas layout.

One place for the rename: the sequence stage (``design generate/hallucinate --mpnn``, :func:`foldjet.models.design.models.mpnn.core.load_model` on an
``.npz``) and BindCraft2's validation stage (:mod:`foldjet.models.design.hallucination.validate`) both read these files.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["haiku_state_dict"]


def haiku_state_dict(
    arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, torch.Tensor], int]:
    """Rename BindCraft2's Haiku ProteinMPNN parameters onto the released Dauparas layout.

    Returns the ``model_state_dict`` the engine's ``load_dauparas_state_dict`` reads and
    the checkpoint's neighbour count. A Haiku linear holds ``w [in, out]``, a torch one
    ``weight [out, in]``; a layer norm's ``scale`` / ``offset`` are ``weight`` / ``bias``;
    the token embedding is ``W_s [21, 128]`` in both. Every Haiku leaf must land on a
    name, and every name must be a leaf.
    """
    out: dict[str, torch.Tensor] = {}
    used: set[str] = set()

    def take(key: str) -> torch.Tensor:
        used.add(key)
        return torch.as_tensor(np.asarray(arrays[key]), dtype=torch.float32)

    def linear(ours: str, theirs: str, *, bias: bool = True) -> None:
        out[f"{ours}.weight"] = take(f"{theirs}|w").T.contiguous()
        if bias:
            out[f"{ours}.bias"] = take(f"{theirs}|b")

    def norm(ours: str, theirs: str) -> None:
        out[f"{ours}.weight"] = take(f"{theirs}|scale")
        out[f"{ours}.bias"] = take(f"{theirs}|offset")

    base = "protein_mpnn/~/"
    linear(
        "features.embeddings.linear",
        f"{base}protein_features/~/positional_encodings/~/embedding_linear",
    )
    linear(
        "features.edge_embedding",
        f"{base}protein_features/~/edge_embedding",
        bias=False,
    )
    norm("features.norm_edges", f"{base}protein_features/~/norm_edges")
    linear("W_e", f"{base}W_e")
    out["W_s.weight"] = take(f"{base}embed_token|W_s")
    linear("W_out", f"{base}W_out")
    for stack, prefix, norms, linears in (
        (
            "encoder_layers",
            "enc",
            ("norm1", "norm2", "norm3"),
            ("W1", "W2", "W3", "W11", "W12", "W13"),
        ),
        ("decoder_layers", "dec", ("norm1", "norm2"), ("W1", "W2", "W3")),
    ):
        index = 0
        while True:
            scope = f"{base}{prefix}_layer" + (f"_{index}" if index else "")
            if f"{scope}/~/{prefix}{index}_norm1|scale" not in arrays:
                break
            ours = f"{stack}.{index}"
            for name in norms:
                norm(f"{ours}.{name}", f"{scope}/~/{prefix}{index}_{name}")
            for name in linears:
                linear(f"{ours}.{name}", f"{scope}/~/{prefix}{index}_{name}")
            ffn = f"{scope}/~/position_wise_feed_forward/~/{prefix}{index}_dense"
            linear(f"{ours}.dense.W_in", f"{ffn}_W_in")
            linear(f"{ours}.dense.W_out", f"{ffn}_W_out")
            index += 1
    leftover = sorted(
        k for k in arrays if "|" in k and k not in used
    )  # scalars (num_edges, noise_level) are not parameters
    if leftover:
        message = f"MPNN parameters not placed: {leftover[:4]}"
        raise ValueError(message)
    return out, int(np.asarray(arrays["num_edges"]))


def released_state(path: str) -> dict:
    """An ``.npz`` of BindCraft2's Haiku ProteinMPNN as the dict :func:`foldjet.models.design.models.mpnn.core.load_model` reads from a released ``.pt``."""
    with np.load(path, allow_pickle=False) as checkpoint:
        arrays = {key: checkpoint[key] for key in checkpoint.files}
    state, neighbours = haiku_state_dict(arrays)
    return {"model_state_dict": state, "num_edges": neighbours}
