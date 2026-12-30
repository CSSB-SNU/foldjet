"""ef2inv's step with no host in it: the binder's features are built ON THE DEVICE.

Upstream's cookbook (``binder_design.fold_and_get_distogram``) reads the binder's argmax
on the host every step, builds a new ``StructurePredictionInput`` from it, featurises it
(RDKit-free for standard residues, but a Python loop over every atom), and folds. Three
things in that make the step host-bound and keep it out of a CUDA graph:

* the **argmax read** (a device-to-host copy that stops the host until the GPU caught up);
* the **atom features**, whose number depends on the sequence (GLY has 4 heavy atoms, TRP
  14), so every shape the model sees changes with the argmax;
* syncs inside upstream's model on those features (``nonzero`` / ``.max().item()`` in the
  atom encoder, ``torch.unique`` / ``nonzero`` in the ESM-C wrapping, the ``.item()`` of the
  confidence head's chain count).

This module removes all three for the one case ef2inv is -- a standard-residue protein
target and a standard-residue protein binder of fixed length -- without changing what is
computed:

* :class:`StaticComplex` holds the per-amino-acid atom tables (taken from upstream's own
  featuriser, one residue at a time) and builds the binder's atoms from the argmax **on the
  device**: the atoms of the binder are the concatenation, in order, of each residue's
  atoms, so atom ``a`` belongs to token ``searchsorted(end, a)`` and slot ``a - start``.
  The atom axis has a **fixed capacity** (the target's atoms plus 14 per binder residue);
  the real atoms are a prefix and the rest is masked padding, exactly as upstream pads to a
  multiple of 32. ``tests/design/test_ef2inv_static.py`` and the probe in
  ``docs/guides/DESIGN.md`` compare every tensor with upstream's featuriser.
* the atom attention's window is *by rank among the valid atoms* (upstream's fallback
  path, ``SWA3DRoPEAttention.forward``), and the valid atoms are a prefix, so rank is the
  atom index and the mask needs no ``nonzero``: :func:`_attend`.
* the ESM-C input is ``[BOS] target [EOS BOS] binder [EOS]`` with static positions
  (:meth:`StaticComplex.lm_hidden_states`), where upstream derives the same layout with
  ``unique`` / ``nonzero``.
* the step needs only the **distogram** (ef2inv's four loss terms read nothing else), so the
  one-step diffusion sample and the confidence head -- 11 % of upstream's step and every
  one of its host syncs -- are not run per step. The structure and the confidences of the
  design are produced once, from the best step's sequence, by upstream's own forward
  (:func:`finish`).

**What the outputs are, against upstream's cookbook (a behaviour change to know).** The
trajectory (sequence, loss, parameters, ``summary.csv``) is the same procedure. Upstream's
loop folds the diffusion sample and the confidence head at every step; this one does not, so:

* ``design_NNNNN.npz`` ``atom_coords`` and ``plddt`` (and ``summary`` ``plddt``) are those of the
  **best step's sequence** (lowest loss), folded once at the end with upstream's own forward
  (that step's soft sequence, its replicate, ``num_sampling_steps=1``) -- not carried from the
  best step as it ran;
* the **per-step** ``ptm`` / ``iptm`` / ``plddt`` of the log rows are **0.0** (ef2inv's loss has no
  such term). They cannot be recorded for free: ptm/iptm come from the confidence head, which
  needs the diffusion sample, and that is the ~11 % of the step (about 25 ms) and the host
  syncs this module removes. ``--no-graph`` runs the previous per-step path, which records them.

Run-to-run reproducibility: upstream's ``scatter_reduce(mean)`` of atoms into tokens adds in bf16
with atomics, which made two same-seed runs differ (structure by up to 3 A);
:func:`mean_by_token` sums in a fixed order and is used in the step and (scoped, by
:func:`deterministic_scatter`) in the final fold.

The model code that runs is upstream's (``esm.models.esmfold2``, MIT): the input embedder's
atom encoder, ``z_init``, the relative positions, the language-model shim, the MSA encoder
where a checkpoint has one, the trunk (the engine's, through :func:`foldjet.models.design.hallucination.ef2inv
.connect`) and the distogram head; :meth:`StaticComplex.distogram` is
``EsmFold2ExperimentalModel.forward`` up to ``distogram_head``, statement for statement.
"""

from __future__ import annotations

import contextlib
import types
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["StaticComplex", "deterministic_scatter", "finish"]

#: Most heavy atoms a standard residue has (TRP).
MAX_ATOMS = 14


def _attend(self: torch.nn.Module, x: torch.Tensor, params: tuple) -> torch.Tensor:
    """``SWA3DRoPEAttention.forward``'s pure-PyTorch branch with a device-side window.

    ``params = (cos, sin, valid, allowed)``: ``valid`` ``[B, N]`` and ``allowed``
    ``[B, 1, N, N]`` are built once per encoder call from the atom count (a device scalar).
    A call with upstream's own parameters (indices, cu_seqlens) is upstream's.
    """
    if len(params) != 4 or params[2].dtype != torch.bool:
        return self._upstream_forward(x, params)
    bsz, n = x.shape[:2]
    cos, sin, valid, allowed = params
    x_input = x
    q, k, v, input_dtype = self._project_qkv(x, cos, sin)
    if q.dtype == torch.float32:
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=allowed,
        scale=self.scale,
    ).transpose(1, 2)
    out = out * valid.unsqueeze(-1).unsqueeze(-1)
    out = out.to(input_dtype).reshape(bsz, n, -1)
    out = out * torch.sigmoid(self.gate_proj(x_input))
    return self.out_proj(out)


def _patch_attention(encoder: torch.nn.Module) -> None:
    """Give the atom encoder's attention modules the device-window branch (idempotent)."""
    for block in encoder.atom_transformer.blocks:
        attn = block.attn
        if hasattr(attn, "_upstream_forward"):
            continue
        attn._upstream_forward = attn.forward
        attn.forward = types.MethodType(_attend, attn)


class StaticComplex:
    """One target plus a binder of fixed length, featurised on the device.

    ``target_sequence`` and ``binder_length`` fix every shape. ``featurize(sequence)`` is
    upstream's ``prepare_esmfold2_input`` for a ``[target, binder]`` pair given as strings
    (returning the batch-less tensor dictionary); ``letters`` is the order of the
    ``soft_sequence``'s 20 columns (``AA_ALPHABET``).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        target_sequence: str,
        binder_length: int,
        letters: str,
        featurize: Any,
        device: torch.device,
    ) -> None:
        self.model = model
        self.device = device
        self.target_len = len(target_sequence)
        self.binder_len = binder_length
        # ---- the target and the token features: any binder gives the same ones
        template = featurize(target_sequence, "A" * binder_length)
        atom_ok = template["atom_attention_mask"].bool()
        to_token = template["atom_to_token"]
        n_target = int((atom_ok & (to_token < self.target_len)).sum())
        self.target_atoms = n_target
        self.capacity = n_target + MAX_ATOMS * binder_length
        self.capacity += (-self.capacity) % 32
        self.n_tokens = self.target_len + binder_length

        def to_device(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(0).to(device)

        self.tokens = {
            name: to_device(template[name])
            for name in (
                "token_index",
                "residue_index",
                "asym_id",
                "sym_id",
                "entity_id",
                "mol_type",
                "token_attention_mask",
            )
        }
        self.token_bonds = to_device(template["token_bonds"])
        self.deletion_mean = torch.zeros(1, self.n_tokens, device=device)
        # the pair mask is one tensor for the life of the process: the engine's mask check
        # remembers a mask by its address, so a fresh one per call would repeat the check
        # (a host read) inside a capture
        tok = self.tokens["token_attention_mask"]
        self.pair_mask = tok[:, :, None].float() * tok[:, None, :].float()
        ids = template["input_ids"]
        self.target_ids = ids[: self.target_len].to(device)

        # ---- the target's atoms, padded to capacity
        def pad_target(t: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((self.capacity, *t.shape[1:]), dtype=t.dtype)
            out[:n_target] = t[:n_target]
            return out.to(device)

        self.t_pos = pad_target(template["ref_pos"])
        self.t_element = pad_target(template["ref_element"])
        self.t_charge = pad_target(template["ref_charge"])
        self.t_chars = pad_target(template["ref_atom_name_chars"])
        self.t_uid = pad_target(template["ref_space_uid"])
        self.t_token = pad_target(template["atom_to_token"])
        # ---- per-token space uid of the binder's residues
        import numpy as np

        owner = to_token[atom_ok].numpy()
        _, first = np.unique(owner, return_index=True)  # the first atom of each token
        first = torch.as_tensor(first)[self.target_len :]
        self.binder_uid = template["ref_space_uid"][atom_ok][first].to(device)
        # ---- per-amino-acid tables, from upstream's featuriser one residue at a time
        counts, pos, element, charge, chars, vocab = [], [], [], [], [], []
        for letter in letters:
            one = featurize("", letter)
            ok = one["atom_attention_mask"].bool()
            n = int(ok.sum())
            assert 0 < n <= MAX_ATOMS, (letter, n)
            counts.append(n)
            vocab.append(int(one["input_ids"][-1]))

            def row(t: torch.Tensor, n: int = n) -> torch.Tensor:
                out = torch.zeros((MAX_ATOMS, *t.shape[1:]), dtype=t.dtype)
                out[:n] = t[:n]
                return out

            pos.append(row(one["ref_pos"]))
            element.append(row(one["ref_element"]))
            charge.append(row(one["ref_charge"]))
            chars.append(row(one["ref_atom_name_chars"]))
        self.n_atoms = torch.tensor(counts, device=device)
        self.tab_pos = torch.stack(pos).to(device)
        self.tab_element = torch.stack(element).to(device)
        self.tab_charge = torch.stack(charge).to(device)
        self.tab_chars = torch.stack(chars).to(device)
        self.tab_vocab = torch.tensor(vocab, device=device)
        self.arange = torch.arange(self.capacity, device=device)
        self.is_target = self.arange < n_target
        # ---- ESM-C layout: [BOS] target [EOS BOS] binder [EOS]
        lt, lb = self.target_len, binder_length
        self.lm_positions = torch.cat(
            [torch.arange(1, lt + 1), torch.arange(lt + 3, lt + 3 + lb)]
        ).to(device)
        self.lm_head = torch.tensor([0], device=device)
        self.lm_mid = torch.tensor([2, 0], device=device)
        self.lm_tail = torch.tensor([2], device=device)
        _patch_attention(model.inputs_embedder.atom_attention_encoder)

    # -- features --------------------------------------------------------------
    def atoms(self, index: torch.Tensor) -> dict[str, torch.Tensor]:
        """The atom features of the complex whose binder is ``index`` (``[Lb]``, device)."""
        n = self.n_atoms[index]
        end = self.target_atoms + n.cumsum(0)
        start = end - n
        token = torch.searchsorted(end, self.arange, right=True).clamp_(
            max=self.binder_len - 1
        )
        slot = (self.arange - start[token]).clamp_(0, MAX_ATOMS - 1)
        letter = index[token]
        live = self.is_target | (self.arange < end[-1])
        binder = ~self.is_target

        def pick(target: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            mine = table[letter, slot]
            shape = (-1,) + (1,) * (mine.dim() - 1)
            return torch.where(binder.reshape(shape), mine, target)

        def zero(t: torch.Tensor) -> torch.Tensor:
            return t * live.reshape((-1,) + (1,) * (t.dim() - 1)).to(t.dtype)

        return {
            "ref_pos": zero(pick(self.t_pos, self.tab_pos)).unsqueeze(0),
            "ref_element": zero(pick(self.t_element, self.tab_element)).unsqueeze(0),
            "ref_charge": zero(pick(self.t_charge, self.tab_charge)).unsqueeze(0),
            "ref_atom_name_chars": zero(pick(self.t_chars, self.tab_chars)).unsqueeze(
                0
            ),
            "ref_space_uid": zero(
                torch.where(binder, self.binder_uid[token], self.t_uid)
            ).unsqueeze(0),
            "atom_to_token": zero(
                torch.where(binder, self.target_len + token, self.t_token)
            ).unsqueeze(0),
            "atom_attention_mask": live.unsqueeze(0),
            "n_valid": end[-1].to(torch.int32),
        }

    # -- the model --------------------------------------------------------------
    def _encode(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        """``EsmFold2AtomEncoder.forward`` for the inputs embedder, window on the device."""
        encoder = self.model.inputs_embedder.atom_attention_encoder
        ref_pos = feats["ref_pos"]
        mask = feats["atom_attention_mask"]
        bsz, n = ref_pos.shape[:2]
        atom_feats = torch.cat(
            [
                ref_pos,
                feats["ref_charge"].unsqueeze(-1),
                mask.unsqueeze(-1),
                feats["ref_element"],
                feats["ref_atom_name_chars"].reshape(bsz, n, -1),
            ],
            dim=-1,
        )
        c_base = encoder.atom_norm(encoder.atom_linear(atom_feats))
        cos, sin = encoder.atom_transformer._build_3d_rope(
            ref_pos, feats["ref_space_uid"]
        )
        rank = self.arange
        near = (rank[:, None] - rank[None, :]).abs()
        half = encoder.atom_transformer.blocks[0].attn.half_window
        allowed = (near <= half) & mask[0][:, None] & mask[0][None, :]
        allowed = (allowed | torch.eye(n, dtype=torch.bool, device=mask.device))[
            None, None
        ]
        params = (cos, sin, mask, allowed)
        q = encoder.atom_transformer(
            q_l=c_base, c_l=c_base, attention_params=params, inference_cache=None
        )
        q_to_a = F.relu(encoder.atom_to_token_linear(q))
        return mean_by_token(
            q_to_a, feats["atom_to_token"], self.n_tokens, atom_mask=mask
        )

    def lm_hidden_states(self, index: torch.Tensor) -> torch.Tensor:
        """``compute_lm_hidden_states`` for this complex: static positions, no ``unique``."""
        model = self.model
        binder_ids = self.tab_vocab[index]
        ids = torch.cat(
            [self.lm_head, self.target_ids, self.lm_mid, binder_ids, self.lm_tail]
        )[None].to(self.target_ids.dtype)
        pct = float(model.config.lm_mask_pct)
        if pct > 0.0:
            special = (ids == 0) | (ids == 1) | (ids == 2)
            hit = (torch.rand(ids.shape, device=ids.device) < pct) & ~special
            ids = ids.masked_fill(hit, 32)
        sequence_id = (ids == 0).cumsum(dim=1) - 1
        with torch.inference_mode():
            out = model.esmc(
                input_ids=ids, sequence_id=sequence_id, output_hidden_states=True
            )
        hs = out.hidden_states  # [layers + 1, 1, Lm, D]
        return hs[:, 0, self.lm_positions].permute(1, 0, 2)[None].detach()

    def distogram(
        self, soft_sequence: torch.Tensor, num_loops: int = 1, *, oracle: bool = False
    ) -> torch.Tensor:
        """``[L, 20]`` soft sequence -> ``[L, L, bins]`` distogram logits, with no host read."""
        CHAR_VOCAB_SIZE = 64
        MAX_ATOMIC_NUMBER = 128

        model = self.model
        config = model.config
        fp = (
            torch.float64 if oracle else torch.float32
        )  # oracle: the fp64 reference path
        index = soft_sequence[self.target_len :].detach().argmax(-1)
        feats = self.atoms(index)
        mask = feats["atom_attention_mask"]
        element = F.one_hot(
            feats["ref_element"].long(), num_classes=MAX_ATOMIC_NUMBER
        ).to(fp)
        chars = F.one_hot(
            feats["ref_atom_name_chars"].long(), num_classes=CHAR_VOCAB_SIZE
        ).to(fp)
        mask_f = mask.to(fp)
        feats["ref_element"] = element * mask_f.unsqueeze(-1)
        feats["ref_atom_name_chars"] = chars * mask_f.unsqueeze(-1).unsqueeze(-1)
        feats["atom_to_token"] = feats["atom_to_token"] * mask.long()

        tok_mask = self.tokens["token_attention_mask"]
        res_type_oh = F.pad(soft_sequence, (2, 11)).unsqueeze(0).to(fp)
        profile = res_type_oh
        msa = res_type_oh.unsqueeze(1)
        msa_attention_mask = tok_mask.unsqueeze(1)
        deletion_mean = self.deletion_mean
        if getattr(config, "disable_msa_features", False):
            profile = torch.zeros_like(profile)
            deletion_mean = torch.zeros_like(deletion_mean)

        with (
            torch.set_grad_enabled(True),
            torch.amp.autocast("cuda", enabled=not oracle, dtype=torch.bfloat16),
        ):
            a = self._encode(feats)
            x_inputs = torch.cat(
                [a, res_type_oh, profile.to(fp), deletion_mean.to(fp).unsqueeze(-1)],
                dim=-1,
            )
            z_init = model.z_init_1(x_inputs).unsqueeze(2) + model.z_init_2(
                x_inputs
            ).unsqueeze(1)
            relative = model.rel_pos(
                residue_index=self.tokens["residue_index"],
                asym_id=self.tokens["asym_id"],
                sym_id=self.tokens["sym_id"],
                entity_id=self.tokens["entity_id"],
                token_index=self.tokens["token_index"],
            ).to(fp)
            z_init = z_init + relative + model.token_bonds(self.token_bonds.to(fp))
            lm = self.lm_hidden_states(index)
            if oracle:
                lm = lm.to(fp)
            z_init = z_init + model.language_model(
                lm.detach(), lm_dropout=config.lm_dropout
            ).to(z_init.dtype)

            msa_inputs = None
            if model.msa_encoder is not None:
                msa_cfg = config.msa_encoder
                col_rate = getattr(msa_cfg, "column_mask_rate", 0.0) or 0.0
                if col_rate > 0.0 and model.training:
                    col_keep = (
                        torch.rand(
                            msa_attention_mask.shape[0],
                            1,
                            msa_attention_mask.shape[2],
                            device=msa_attention_mask.device,
                        )
                        >= col_rate
                    )
                    msa_attention_mask = msa_attention_mask * col_keep.to(
                        msa_attention_mask.dtype
                    )
                msa_inputs = (msa, msa_attention_mask, msa_cfg.max_depth)
            z = torch.zeros_like(z_init)
            for _ in range(num_loops + 1):
                z = z_init + model.pair_loop_proj(z)
                if msa_inputs is not None:
                    msa_i, mask_i, max_depth = msa_inputs
                    if max_depth is not None and msa_i.shape[1] > max_depth:
                        msa_i = msa_i[:, :max_depth]
                        mask_i = mask_i[:, :max_depth]
                    bsz, m, length, _ = msa_i.shape
                    msa_oh = msa_i.permute(0, 2, 1, 3).float()
                    msa_attn = mask_i.permute(0, 2, 1).float()
                    msa_oh = msa_oh * msa_attn.unsqueeze(-1)
                    zeros = torch.zeros(bsz, length, m, device=msa_i.device)
                    z = z + model.msa_encoder(
                        x_pair=z,
                        x_inputs=x_inputs,
                        msa_oh=msa_oh,
                        has_deletion=zeros,
                        deletion_value=zeros,
                        msa_attention_mask=msa_attn,
                    ).to(z.dtype)
                z = model.folding_trunk(
                    z,
                    pair_attention_mask=self.pair_mask.to(z.dtype)
                    if oracle
                    else self.pair_mask,
                )
            return model.distogram_head(z + z.transpose(-2, -3))


def finish(
    model: torch.nn.Module,
    features: dict[str, torch.Tensor],
    soft_sequence: torch.Tensor,
    *,
    num_sampling_steps: int,
    num_loops: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Upstream's whole forward once, for the structure and confidences of one sequence."""
    with torch.no_grad():
        return model(
            **features,
            res_type_soft=F.pad(soft_sequence, (2, 11)).unsqueeze(0),
            num_diffusion_samples=1,
            num_sampling_steps=num_sampling_steps,
            num_loops=num_loops,
            seed=seed,
        )


def mean_by_token(
    atom_features: torch.Tensor,
    atom_to_token: torch.Tensor,
    n_tokens: int,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``scatter_atom_to_token`` (mean of each token's atoms) with a fixed summation order.

    Upstream's ``scatter_reduce_(reduce="mean")`` adds with atomics in the feature dtype
    (bf16 under autocast), so the sum depends on thread arrival: two identical runs differ.
    This is a one-hot matmul in fp32 -- the same mean, the same atoms, in a fixed order.
    """
    out_dtype = atom_features.dtype
    acc = torch.float64 if out_dtype == torch.float64 else torch.float32
    hot = F.one_hot(atom_to_token, n_tokens).to(acc)  # [B, A, T]
    if atom_mask is not None:
        hot = hot * atom_mask.unsqueeze(-1).to(acc)
    with torch.amp.autocast("cuda", enabled=False):
        total = hot.transpose(1, 2) @ atom_features.to(acc)
    count = hot.sum(1).clamp_min(1.0).unsqueeze(-1)
    return (total / count).to(out_dtype)


@contextlib.contextmanager
def deterministic_scatter() -> Iterator[None]:
    """Run atom-to-token mean with fixed order if a loaded module exposes ``scatter_atom_to_token``."""
    import sys

    layers = sys.modules.get("esm.models.esmfold2.layers")
    if layers is None or not hasattr(layers, "scatter_atom_to_token"):
        yield
        return
    saved = layers.scatter_atom_to_token
    layers.scatter_atom_to_token = mean_by_token
    try:
        yield
    finally:
        layers.scatter_atom_to_token = saved
