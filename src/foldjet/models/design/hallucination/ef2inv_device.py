"""ef2inv's binder features built ON THE DEVICE, so the whole step is one CUDA graph.

The step of ef2inv folds the binder's current argmax sequence. Through ``foldjet.data.featurise`` that is a host
featurisation (about 1 s) and an ESM-C pass with host-derived token positions for every new sequence, and the argmax is
read back with ``.cpu()``: the card idles between steps (whole util 34 %, no 1-s window above 58 %). Everything in the
featurisation that depends on the binder is a function of its argmax alone:

* the **per-token atom tables** (``ref_pos``, ``ref_element``, ``ref_charge``, ``ref_atom_name_chars``, ``ref_mask``,
  the pseudo-beta slot, ``aatype``, ``profile``, ``msa``) are one row per amino acid, taken from the featuriser itself
  (a three-residue chain of each letter; the interior residue's row and the C-terminal residue's, which has the OXT);
* the **atom attention gathers** (``token_atoms_to_queries``, ``tokens_to_queries``, ``queries_to_token_atoms``,
  ``queries_to_keys``, ``tokens_to_keys``) pack the real atoms in token order into blocks of 32 queries with a fixed
  window of keys per block (``foldjet.data.featurise.tokens.atom_cross_att``): with ``mask`` the ``[tokens, slots]``
  atom mask, an atom's rank is ``cumsum(mask) - 1`` and the gathers are scatters / affine windows of that rank, all of
  fixed shape (the atom count ``N`` is a device scalar, the padding is masked, as the featuriser pads);
* the **ESM-C input** is ``[BOS] target [EOS BOS] binder [EOS]`` at static positions
  (``foldjet.models.modules.language_model.build_lm_inputs``'s layout for two protein chains), the binder's ids a table lookup.

``tests/design/test_ef2inv_device.py`` compares every tensor with ``foldjet.data.featurise`` for random binders.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from foldjet.config import get_config

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["DeviceComplex"]

#: ``True``: the ESM-C pair of a step runs the tower over the binder chain alone and reads the target chain's hidden states from a copy made once (the chains do
#: not attend to each other and rotary is relative, so the binder rows are the same function of the same inputs). ``False`` (or ``runtime.off=ef2lmbinder``): the
#: whole complex every step.
BINDER_ONLY_PAIR = "ef2lmbinder" not in get_config().runtime.off

#: Keys whose value depends on the binder; every other key of the featuriser's output is the template's.
_TABLE_KEYS = (
    "ref_pos",
    "ref_element",
    "ref_charge",
    "ref_atom_name_chars",
    "ref_mask",
    "pred_dense_atom_mask",
)


class DeviceComplex:
    """One target plus a binder of fixed length: the binder's features from its argmax, on the device.

    ``featurise(chains)`` maps ``[(chain id, sequence), ...]`` to the featuriser's tensor dictionary on ``device``
    (``targets._native_featurise_chains``); ``letters`` is the order of the soft sequence's 20 columns.
    """

    def __init__(
        self,
        *,
        target_sequence: str,
        binder_length: int,
        letters: str,
        featurise: Callable[[list[tuple[str, str]]], dict[str, torch.Tensor]],
        device: torch.device,
    ) -> None:
        self.device = device
        self.target_len = len(target_sequence)
        self.binder_len = binder_length
        self.letters = letters
        template = featurise([("A", target_sequence), ("B", "A" * binder_length)])
        # the gathers' ``input_shape`` is read as Python ints (``utils.atom_layout._shape_tuple``): a host tensor, so a capture does not copy
        template = {
            k: (v.cpu() if k.endswith(":input_shape") else v)
            for k, v in template.items()
        }
        self.template = template
        self.tokens, self.slots = template["ref_mask"].shape
        self.rows = slice(self.target_len, self.target_len + binder_length)
        blocks, self.query_size = template["token_atoms_to_queries:gather_idxs"].shape
        self.blocks = blocks
        self.padded_atoms = blocks * self.query_size
        self.key_size = template["queries_to_keys:gather_idxs"].shape[1]
        # ---- per-amino-acid rows, from the featuriser's own output: [20, 2 (interior / C-terminal), ...]
        tables: dict[str, list[torch.Tensor]] = {}
        for letter in letters:
            one = featurise([("B", letter * 3)])
            for name in (*_TABLE_KEYS, "aatype", "profile"):
                tables.setdefault(name, []).append(
                    torch.stack([one[name][1], one[name][2]])
                )
            slot = one["token_atoms_to_pseudo_beta:gather_idxs"]
            tables.setdefault("pseudo_beta_slot", []).append(
                torch.stack([slot[1] - 1 * self.slots, slot[2] - 2 * self.slots])
            )
            msa = one["msa"]
            tables.setdefault("msa", []).append(torch.stack([msa[0, 1], msa[0, 2]]))
        self.table = {
            name: torch.stack(rows).to(device) for name, rows in tables.items()
        }
        self.terminal = torch.zeros(binder_length, dtype=torch.long, device=device)
        self.terminal[-1] = 1
        self.arange_slots = torch.arange(self.tokens * self.slots, device=device)
        self.arange_atoms = torch.arange(self.padded_atoms, device=device)
        self.centres = torch.arange(
            self.query_size // 2, self.padded_atoms, self.query_size, device=device
        )
        self.offsets = torch.arange(
            -self.key_size // 2, self.key_size // 2, device=device
        )
        self.token_of_slot = self.arange_slots // self.slots
        # ---- ESM-C input: [BOS] target [EOS BOS] binder [EOS]
        from foldjet.models.modules import language_model as lm

        self.lm = lm
        target_ids = lm.residue_tokens(
            template["aatype"][: self.target_len].to(device), lm.ESMC_VOCAB
        )
        binder_ids = lm.residue_tokens(self.table["aatype"][:, 0], lm.ESMC_VOCAB)
        self.binder_ids = binder_ids
        lt, lb = self.target_len, binder_length
        self.lm_prefix = torch.cat(
            [
                torch.tensor([lm.BOS], device=device),
                target_ids,
                torch.tensor([lm.EOS, lm.BOS], device=device),
            ]
        )
        self.lm_suffix = torch.tensor([lm.EOS], device=device)
        self.lm_positions = torch.cat(
            [torch.arange(1, lt + 1), torch.arange(lt + 3, lt + 3 + lb)]
        ).to(device)

    # -- the featuriser's dictionary ------------------------------------------------
    def features(self, index: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the featuriser's tensors for the complex whose binder is ``index`` (``[Lb]`` long, on the device)."""
        out = dict(self.template)
        rows, term = self.rows, self.terminal

        def put(name: str, values: torch.Tensor, *, key: str | None = None) -> None:
            tensor = self.template[key or name].clone()
            tensor[rows] = values.to(tensor.dtype)
            out[key or name] = tensor

        for name in _TABLE_KEYS:
            put(name, self.table[name][index, term])
        put("aatype", self.table["aatype"][index, term])
        put("profile", self.table["profile"][index, term])
        msa = self.template["msa"].clone()
        msa[0, rows] = self.table["msa"][index, term].to(msa.dtype)
        out["msa"] = msa

        mask = out["ref_mask"].reshape(-1)
        n_atoms = mask.sum()
        rank = mask.cumsum(0) - 1
        dump = self.padded_atoms
        target = torch.where(mask, rank, torch.full_like(rank, dump))
        live = (self.arange_atoms < n_atoms).reshape(self.blocks, self.query_size)

        def pack(values: torch.Tensor, like: torch.Tensor, pad: int) -> torch.Tensor:
            """Per-slot ``values`` -> the packed ``[blocks, query]`` layout; the padding entries read ``pad``."""
            packed = torch.full(
                (self.padded_atoms + 1,), pad, dtype=values.dtype, device=values.device
            )
            packed.scatter_(0, target, values)
            return (
                packed[: self.padded_atoms]
                .reshape(self.blocks, self.query_size)
                .to(like.dtype)
            )

        t = self.template
        # the featuriser's padding atoms are found in the layouts they are gathered from (the last padding slot / token), so the
        # padded entries of the first gathers point at it and are True; ``tokens_to_queries`` is masked by the atom mask (False)
        last_slot = self.tokens * self.slots - 1
        out["token_atoms_to_queries:gather_idxs"] = pack(
            self.arange_slots, t["token_atoms_to_queries:gather_idxs"], last_slot
        )
        out["token_atoms_to_queries:gather_mask"] = torch.ones_like(live).to(
            t["token_atoms_to_queries:gather_mask"].dtype
        )
        out["tokens_to_queries:gather_idxs"] = pack(
            self.token_of_slot, t["tokens_to_queries:gather_idxs"], self.tokens - 1
        )
        out["tokens_to_queries:gather_mask"] = live.to(
            t["tokens_to_queries:gather_mask"].dtype
        )
        padding_token = ~out["seq_mask"].bool()[
            :, None
        ]  # a padding token's slots are the padded queries' atoms
        out["queries_to_token_atoms:gather_idxs"] = (
            torch.where(
                mask,
                rank,
                torch.where(
                    padding_token.expand(-1, self.slots).reshape(-1),
                    torch.full_like(rank, self.padded_atoms - 1),
                    0,
                ),
            )
            .reshape(self.tokens, self.slots)
            .to(t["queries_to_token_atoms:gather_idxs"].dtype)
        )
        out["queries_to_token_atoms:gather_mask"] = (
            mask.reshape(self.tokens, self.slots) | padding_token
        ).to(t["queries_to_token_atoms:gather_mask"].dtype)
        # the key windows: centred on each block, shifted back inside [0, N - 1] (``tokens.atom_cross_att``)
        windows = self.centres[:, None] + self.offsets[None, :]
        first, last = windows[:, 0], windows[:, -1]
        shift = torch.where(
            first < 0,
            -first,
            torch.where(
                last > n_atoms - 1, -(last - (n_atoms - 1)), torch.zeros_like(first)
            ),
        )
        windows = windows + shift[:, None]
        valid = (windows >= 0) & (windows < n_atoms)
        out["queries_to_keys:gather_idxs"] = torch.where(
            valid, windows, torch.zeros_like(windows)
        ).to(t["queries_to_keys:gather_idxs"].dtype)
        out["queries_to_keys:gather_mask"] = valid.to(
            t["queries_to_keys:gather_mask"].dtype
        )
        flat_tokens = out["tokens_to_queries:gather_idxs"].reshape(-1)
        safe = windows.clamp(0, self.padded_atoms - 1)
        out["tokens_to_keys:gather_idxs"] = torch.where(
            valid, flat_tokens[safe], torch.zeros_like(safe)
        ).to(t["tokens_to_keys:gather_idxs"].dtype)
        out["tokens_to_keys:gather_mask"] = valid.to(
            t["tokens_to_keys:gather_mask"].dtype
        )
        # each token's pseudo-beta atom: its slot in the token's own row of the atom layout
        beta = t["token_atoms_to_pseudo_beta:gather_idxs"].clone()
        slot = self.table["pseudo_beta_slot"][index, term]
        beta[rows] = (
            torch.arange(self.rows.start, self.rows.stop, device=self.device)
            * self.slots
            + slot
        ).to(beta.dtype)
        out["token_atoms_to_pseudo_beta:gather_idxs"] = beta
        return out

    # -- ESM-C ----------------------------------------------------------------------
    def lm_pair(
        self,
        index: torch.Tensor,
        *,
        tower: torch.nn.Module,
        shim: torch.nn.Module,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the trunk's language-model pair for the binder ``index``: static positions, no ``unique`` / ``nonzero``."""
        lm = self.lm
        if BINDER_ONLY_PAIR and self.lm_target_ready(tower, shim):
            return self._lm_pair_binder(index, tower=tower, shim=shim, dtype=dtype)
        ids = torch.cat([self.lm_prefix, self.binder_ids[index], self.lm_suffix])[
            None
        ].to(torch.long)
        sequence_id = (ids == lm.BOS).cumsum(dim=1) - 1
        with torch.no_grad():
            output = tower(ids, sequence_id=sequence_id, output_hidden_states=True)
            hidden = torch.stack(list(output.hidden_states))  # [n_lm, 1, M, D]
            taken = hidden[:, 0, self.lm_positions].permute(1, 0, 2)  # [Ltot, n_lm, D]
            full = taken.new_zeros(self.tokens, *taken.shape[1:])
            full[: taken.shape[0]] = taken
            return shim(full).to(dtype)

    def lm_target_ready(self, tower: torch.nn.Module, shim: torch.nn.Module) -> bool:
        """Whether the target chain's language-model features are held (made on the first call outside a capture; inside one, the whole complex runs instead)."""
        if getattr(self, "_lm_x", None) is not None:
            return True
        if torch.cuda.is_current_stream_capturing():
            return False
        lt = self.target_len
        ids = torch.cat([self.lm_prefix[: lt + 1], self.lm_suffix])[None].to(
            torch.long
        )  # [BOS] target [EOS]
        with torch.no_grad():
            hidden = torch.stack(
                list(tower(ids, output_hidden_states=True).hidden_states)
            )  # [n_lm, 1, lt + 2, D]
            target = hidden[:, 0, 1 : lt + 1].permute(1, 0, 2)
            # the rows past the two chains (the pair's padding) read an all-zero hidden state, as in the complex route
            rows = self.tokens - lt - self.binder_len
            pad = (
                shim.tokens(hidden.new_zeros(rows, *target.shape[1:])) if rows else None
            )
            self._lm_x = (shim.tokens(target), pad)
        return True

    def _lm_pair_binder(
        self,
        index: torch.Tensor,
        *,
        tower: torch.nn.Module,
        shim: torch.nn.Module,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """:meth:`lm_pair` with the tower over ``[BOS] binder [EOS]`` only and the shim's per-token features of the binder rows only: the target and padding rows
        are the held ones.
        """
        lb = self.binder_len
        ids = torch.cat([self.lm_prefix[:1], self.binder_ids[index], self.lm_suffix])[
            None
        ].to(torch.long)
        with torch.no_grad():
            # the stack itself: `tower(...)` reads `mask.all()` on the host (a sync a capture refuses) to learn that one chain needs no mask
            states = tower.transformer(
                tower.embed(ids),
                sequence_id=None,
                layers_to_collect=list(range(len(tower.transformer.blocks) + 1)),
            )[2]
            return self.pair_from_binder_rows(
                [h[0, 1 : lb + 1] for h in states], shim, dtype
            )

    def pair_from_binder_rows(
        self, rows: list[torch.Tensor], shim: torch.nn.Module, dtype: torch.dtype
    ) -> torch.Tensor:
        """The pair of :meth:`lm_pair` from the binder rows of every language-model layer (``[binder_len, D]`` each); the target and padding rows are the
        held ones (:meth:`lm_target_ready` first).
        """
        binder = torch.stack(rows, dim=1)  # [lb, n_lm, D]
        target, pad = self._lm_x
        return shim.pair(
            torch.cat(
                [target, shim.tokens(binder)]
                if pad is None
                else [target, shim.tokens(binder), pad]
            )
        ).to(dtype)


def device_features_equal(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    """Names of the keys on which two feature dictionaries differ (for the test and the probe).

    The per-atom ``ref_*`` values of a slot that is not an atom (``ref_mask`` False: a dropped OXT keeps the featuriser's leftover
    conformer coordinates) are not compared: no gather reads them.
    """
    bad = []
    for name in sorted(set(left) | set(right)):
        a, b = left.get(name), right.get(name)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            bad.append(name)
            continue
        a, b = a.cpu(), b.cpu()
        if name.startswith("ref_") and name not in {"ref_mask", "ref_space_uid"}:
            real = (
                left["ref_mask"]
                .cpu()
                .bool()
                .reshape(*a.shape[:2], *([1] * (a.dim() - 2)))
            )
            a, b = (
                torch.where(real, a, torch.zeros_like(a)),
                torch.where(real, b, torch.zeros_like(b)),
            )
        if not torch.equal(a, b):
            bad.append(name)
    return bad
