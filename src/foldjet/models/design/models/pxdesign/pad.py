"""Shape buckets for PXDesign-d training: tokens padded to a multiple of 64, atoms to a fixed capacity per bucket.

A CUDA graph is captured once per shape; real examples all have a different shape, so without buckets every example
captures a graph (and the capture sits inside the steady window). With buckets a run holds a handful of graphs.

A padded example is the same example plus positions that no real position reads:

* tokens: ``bucket(n)`` = the next multiple of 64 strictly above ``n`` (so at least one padding token exists to own the
  padding atoms);
* atoms: ``ATOMS_PER_TOKEN`` x the bucket (a multiple of 512), the real atoms first; an example with more atoms than that is
  refused (``None``), and counted by the loader;
* padding atoms map to the last (padding) token, have ``ref_mask`` 0, a conformer id of their own, ``coordinate_mask`` 0;
* ``token_valid`` / ``atom_valid`` are the key masks the engine stacks take (:func:`foldjet.models.design.models.pxdesign.padding_masks`)
  and the upstream torch local attention takes (:func:`padding_masks` here, for the condition embedder, which is not on
  the engine). Every reduction over atoms or tokens in the step is weighted by a mask that is 0 on padding (augmentation
  centre, rigid alignment, MSE, smooth LDDT, distogram).
"""

from __future__ import annotations

from typing import Any

import torch

from foldjet.models.design.models import pxdesign
from foldjet.models.design.shared.connector import BUCKET

#: Atom capacity per bucketed token (measured on the PDB shards: at most 7.44 atoms per token; a protein side chain tops
#: out at 14, so a rare example can exceed it and is refused).
ATOMS_PER_TOKEN = 8

# the axes each feature has to grow: token axes / atom axes (everything else is left alone)
_TOKEN_AXES: dict[str, tuple[int, ...]] = {
    "token_index": (0,),
    "residue_index": (0,),
    "asym_id": (0,),
    "entity_id": (0,),
    "sym_id": (0,),
    "restype": (0,),
    "token_bonds": (0, 1),
    "has_frame": (0,),
    "frame_atom_index": (0,),
    "design_token_mask": (0,),
    "condition_token_mask": (0,),
    "conditional_templ": (0, 1),
    "conditional_templ_mask": (0, 1),
    "hotspot": (0,),
    "struct_cb_coords": (0,),
    "struct_cb_mask": (0,),
    "msa": (1,),
    "has_deletion": (1,),
    "deletion_value": (1,),
    "profile": (0,),
    "deletion_mean": (0,),
    "template_restype": (1,),
    "template_all_atom_mask": (1,),
    "template_all_atom_positions": (1,),
}
_ATOM_AXES: dict[str, tuple[int, ...]] = {
    "ref_pos": (0,),
    "ref_mask": (0,),
    "ref_element": (0,),
    "ref_charge": (0,),
    "ref_atom_name_chars": (0,),
    "ref_space_uid": (0,),
    "atom_to_token_idx": (0,),
    "atom_to_tokatom_idx": (0,),
    "is_protein": (0,),
    "is_ligand": (0,),
    "is_dna": (0,),
    "is_rna": (0,),
    "mol_id": (0,),
    "mol_atom_index": (0,),
    "entity_mol_id": (0,),
    "pae_rep_atom_mask": (0,),
    "plddt_m_rep_atom_mask": (0,),
    "distogram_rep_atom_mask": (0,),
    "modified_res_mask": (0,),
    "condition_atom_mask": (0,),
    "bond_mask": (0, 1),
}


def token_bucket(n_tokens: int) -> int:
    """The padded token count of an example with ``n_tokens`` tokens (at least one padding token)."""
    return (n_tokens // BUCKET + 1) * BUCKET


def atom_capacity(tokens: int) -> int:
    """The padded atom count of a ``tokens`` bucket."""
    return tokens * ATOMS_PER_TOKEN


def _grow(
    x: torch.Tensor, axes: tuple[int, ...], size: int, value: float | bool = 0
) -> torch.Tensor:
    shape = list(x.shape)
    for axis in axes:
        shape[axis] = size
    out = x.new_full(shape, value)
    out[tuple(slice(0, s) for s in x.shape)] = x
    return out


def pad_example(
    feats: dict[str, Any], label: dict[str, torch.Tensor]
) -> tuple[dict[str, Any], dict[str, torch.Tensor]] | None:
    """``(feats, label)`` grown to their bucket, or ``None`` if the atoms do not fit the bucket's capacity."""
    n = int(feats["token_index"].numel())
    a = int(feats["ref_pos"].shape[0])
    tokens = token_bucket(n)
    atoms = atom_capacity(tokens)
    if a >= atoms:  # at least one padding atom is kept
        return None
    out: dict[str, Any] = dict(feats)
    out.pop(
        "label_dict", None
    )  # per-example metadata (atom-count shaped) no step reads; it would make every example its own graph shape
    for key, axes in _TOKEN_AXES.items():
        if key in out:
            out[key] = _grow(out[key], axes, tokens)
    for key, axes in _ATOM_AXES.items():
        if key in out:
            out[key] = _grow(out[key], axes, atoms)
    # the padding atoms belong to the last (padding) token, which makes the aggregation over atoms yield the bucket's token count, and form a conformer of their own
    out["atom_to_token_idx"][a:] = tokens - 1
    out["ref_space_uid"][a:] = int(feats["ref_space_uid"].max()) + 1
    out["token_valid"] = torch.arange(tokens) < n
    out["atom_valid"] = torch.arange(atoms) < a
    # one representative atom per token: the real ones, then a padding atom for each padding token (coordinate_mask 0)
    rep = torch.nonzero(feats["distogram_rep_atom_mask"])[:, 0]
    out["distogram_rep_index"] = torch.cat(
        [rep, torch.full((tokens - rep.numel(),), atoms - 1, dtype=rep.dtype)]
    )
    padded_label = {k: _grow(v, (0,), atoms) for k, v in label.items()}
    return out, padded_label


_STATE: dict[str, torch.Tensor | None] = {"atom": None}
_INSTALLED: list[bool] = [False]


def _install() -> None:
    """Replace upstream's ``_local_attention`` by one that also masks the padding atoms out of the keys (once)."""
    if _INSTALLED[0]:
        return
    from protenix.model.modules import primitives

    inner = primitives._local_attention

    def local_attention(q, k, v, n_queries, n_keys, attn_bias=None, **options):
        atom = _STATE["atom"]
        if atom is None:
            return inner(q, k, v, n_queries, n_keys, attn_bias=attn_bias, **options)
        n = q.shape[-2]
        off = (~atom)[:n].to(q.dtype) * -options.get("inf", 1e10)
        extra = off.reshape(*(1,) * (q.dim() - 1), n).expand(
            *(1,) * (q.dim() - 2), n, n
        )
        return inner(
            q,
            k,
            v,
            n_queries,
            n_keys,
            attn_bias=extra if attn_bias is None else attn_bias + extra,
            **options,
        )

    primitives._local_attention = local_attention
    _INSTALLED[0] = True


def padding_masks(feats: dict[str, Any]) -> None:
    """Make ``feats``' padding (``token_valid`` / ``atom_valid``; none: no padding) the one every key read masks out.

    Sticky, not a context: upstream checkpoints its blocks, and the recomputation runs inside ``backward()``, after the forward
    returned. A mask that ended with the forward would make the recomputed block unmasked (a different graph, wrong gradients).
    It stays until the next micro-step sets its own; under a CUDA graph the masks are the graph's static input tensors.
    """
    _install()
    token, atom = feats.get("token_valid"), feats.get("atom_valid")
    _STATE["atom"] = atom
    pxdesign.padding_masks(token, atom)
