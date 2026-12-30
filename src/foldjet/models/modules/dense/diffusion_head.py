"""The EDM denoiser of the dense families (AF3 paper, Algorithms 20-21).

One call maps noisy atom coordinates and their noise level to denoised ones:
the trunk output is turned into a pair and a single conditioning (the pair part
and the noise-independent single part are made once per fold and reused by
every sampler step), the atoms are pooled to tokens, a conditioned token
transformer runs, and the tokens are broadcast back to atom updates. Input and
output scaling follow EDM preconditioning (``preconditioning.py``).
"""

from typing import Any, cast

import torch
import torch.nn as nn

from foldjet.data.features import dense_batch as feat_batch
from foldjet.models.diffusion.edm.schedules import PowerLawSchedule
from foldjet.models.modules.dense import featurization
from foldjet.models.modules.dense.atom_cross_attention import (
    AtomCrossAttDecoder,
    AtomCrossAttEncoder,
    hoist_conditioning,
)
from foldjet.models.modules.dense.preconditioning import (
    reconstruct_coordinates,
    scale_coordinates,
)
from foldjet.models.modules.dense.spec import ALPHAFOLD3, DenseSpec
from foldjet.models.modules.engine import graph as engine_graph
from foldjet.models.modules.engine import modules as engine_modules


def _plus_transition(transition: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``x + transition(x)``.

    The engine ``Transition`` owns its residual and returns the sum itself: adding its delta back would
    round twice in bf16.
    """
    if isinstance(transition, engine_modules.Transition):
        return transition(x)
    return x + transition(x)


#: EDM's data standard deviation in Angstrom (the paper's sigma_data).
SIGMA_DATA = 16.0

#: Width of the raw relative-position encoding (``create_relative_encoding``).
_RELPOS_FEATURES = 139
#: Width of the noise-level Fourier embedding.
_NOISE_FEATURES = 256
#: Token activation width inside the denoiser.
_TOKEN_WIDTH = 768

#: Rows (steps x tokens) the batched conditioning of a whole trajectory passes through
#:the transitions at once.
MAX_TABLE_ROWS = 32768

#: Banded pair conditioning (`DiffusionHead._fold_conditioning_banded`): the pair part of a fold's conditioning is computed
#: ``PAIR_BAND_BYTES`` of fp32 rows at a time, so the whole-pair fp32 copy and the ``[S, S, c_pair + c_relpe]`` concatenation are never
#: materialized (22.5 GiB each at OpenDDE n=16). Every op of the chain is per token pair, so the bands equal the unbanded result bit
#: for bit.
#:
#: The decision is made on the real peak of the unbanded chain (`DiffusionHead._unbanded_peak_bytes`: the fp32 pair copy, the relative
#: features, the concatenation and the LayerNorm output are live together, 3.2 KB per token pair for AF3), not on the size of the pair
#: copy alone (the copy is 1/6 of that peak). The chain runs banded when that peak exceeds the smaller of
#:  - ``PAIR_BAND_THRESHOLD_BYTES`` (a fixed cap, also the rule on a CPU tensor; 24 GiB is where the old pair-copy rule of 4 GiB
#:    switched on for the 128-channel AF3 pair), and
#:  - ``PAIR_BAND_FREE_FRACTION`` of what the allocator can still hand out on the pair's device (free device memory + cached-but-unused
#:    blocks), so a 32 GB card bands at AF3 n=13 and up, where the 24 GiB rule left n=19..22 to run out of memory in this very step.
#: Below both the unbanded code runs unchanged.
PAIR_BAND_THRESHOLD_BYTES = 24 << 30
PAIR_BAND_FREE_FRACTION = 0.4
PAIR_BAND_BYTES = 1 << 30


def fourier_features(
    value: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """``cos(2 pi (value * weight + bias))`` for scalar noise levels, with the checkpoint's fixed projection."""
    return torch.cos(2 * torch.pi * (value[..., None] * weight + bias))


class FourierEmbeddings(nn.Module):
    """Fixed random Fourier features of the noise level; ``weight`` / ``bias`` come from the checkpoint."""

    weight: torch.Tensor
    bias: torch.Tensor

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed ``x`` [...] as [..., dim]."""
        if not hasattr(self, "weight") or not hasattr(self, "bias"):
            msg = "FourierEmbeddings not initialized"
            raise RuntimeError(msg)
        return fourier_features(x, self.weight, self.bias)


class DiffusionHead(nn.Module):
    """The denoiser: conditioning, atom encoder, token transformer, atom decoder."""

    def __init__(self, spec: DenseSpec = ALPHAFOLD3) -> None:
        super().__init__()
        self.spec = spec
        affine = spec.affine_norms
        width_pair = spec.diffusion_pair_channel
        width_single = spec.diffusion_seq_channel
        trunk_pair = spec.pair_channel
        self.padded_single_cond = spec.padded_single_cond
        self.c_act = _TOKEN_WIDTH
        self.pair_channel = width_pair
        self.seq_channel = width_single

        def norm(name: str, width: int) -> nn.Module:
            return engine_modules.layer_norm(width, bias=name in affine)

        # -- pair conditioning: [trunk pair | relative positions] -> width_pair
        self.relpe_projection = (
            nn.Linear(_RELPOS_FEATURES, width_pair, bias=False)
            if spec.diffusion_projected_relpos
            else None
        )
        self.pair_init_cond = spec.diffusion_pair_init_cond
        # A denoiser pair narrower than the trunk pair: the trunk pair is
        # normed and projected down on its own before the concatenation (the
        # joint norm would otherwise run at the trunk width, a different path).
        self.compress_trunk_pair = trunk_pair != width_pair
        if self.compress_trunk_pair:
            self.z_trunk_norm = engine_modules.layer_norm(trunk_pair, bias=False)
            self.z_trunk_projection = nn.Linear(trunk_pair, width_pair, bias=False)
        if self.pair_init_cond:
            second = trunk_pair
        elif spec.diffusion_projected_relpos:
            second = width_pair
        else:
            second = _RELPOS_FEATURES
        self.c_pair_cond_initial = (
            width_pair if self.compress_trunk_pair else trunk_pair
        ) + second
        self.pair_cond_initial_norm = norm(
            "pair_cond_initial_norm", self.c_pair_cond_initial
        )
        self.pair_cond_initial_projection = nn.Linear(
            self.c_pair_cond_initial, width_pair, bias=False
        )
        self.pair_transition_0 = self._transition(spec, width_pair)
        self.pair_transition_1 = self._transition(spec, width_pair)
        self.cond_final_norm = spec.diffusion_cond_final_norm
        if self.cond_final_norm:
            self.pair_cond_final_norm = engine_modules.layer_norm(width_pair, bias=True)

        # -- single conditioning: [trunk single | target features] (the
        # features alone for a trunk without a single track) + noise term
        self.pair_only_trunk = not spec.trunk_single_track
        if self.pair_only_trunk:
            self.c_single_cond_initial = spec.single_cond_channel
        else:
            self.c_single_cond_initial = (
                spec.seq_channel
                + spec.target_feat_channel
                + 2 * self.padded_single_cond
            )
        self.single_cond_initial_norm = norm(
            "single_cond_initial_norm", self.c_single_cond_initial
        )
        self.single_cond_initial_projection = nn.Linear(
            self.c_single_cond_initial,
            width_single,
            bias=spec.single_cond_projection_bias,
        )
        self._fold = None
        self._fold_epoch = 0
        self.c_noise_embedding = _NOISE_FEATURES
        self.noise_embedding_initial_norm = norm(
            "noise_embedding_initial_norm", _NOISE_FEATURES
        )
        self.noise_embedding_initial_projection = nn.Linear(
            _NOISE_FEATURES, width_single, bias=False
        )
        self.single_transition_0 = self._transition(spec, width_single)
        self.single_transition_1 = self._transition(spec, width_single)
        if self.cond_final_norm:
            self.single_cond_final_norm = engine_modules.layer_norm(
                width_single, bias=True
            )

        # -- atoms -> tokens -> transformer -> atoms
        self.atom_cross_att_encoder = AtomCrossAttEncoder(
            per_token_channels=_TOKEN_WIDTH,
            with_token_atoms_act=True,
            with_trunk_pair_cond=True,
            with_trunk_single_cond=True,
            trunk_pair_channels=width_pair,
            trunk_single_channels=spec.seq_channel,
            spec=spec,
        )
        self.single_cond_embedding_norm = (
            norm("single_cond_embedding_norm", width_single)
            if spec.single_cond_embedding_norm
            else None
        )
        self.single_cond_embedding_projection = nn.Linear(
            width_single, _TOKEN_WIDTH, bias=False
        )
        self.transformer = engine_graph.make_token_transformer(
            spec,
            c_act=_TOKEN_WIDTH,
            d_cond=width_single,
            d_pair=width_pair,
            num_blocks=spec.diffusion_blocks,
        )
        self.output_norm = norm("output_norm", _TOKEN_WIDTH)
        self.atom_cross_att_decoder = AtomCrossAttDecoder(spec=spec)
        self.fourier_embeddings = FourierEmbeddings(dim=_NOISE_FEATURES)

    @staticmethod
    def _transition(spec: DenseSpec, width: int) -> nn.Module:  # noqa: ARG004
        """A conditioning transition (no conditioning input, factor 2): the engine `Transition`."""
        return engine_graph.make_conditioning_transition(width)

    def fold_state_bytes(self) -> int:
        """Bytes of the fold-scoped state this head keeps between sampler calls (the fold conditioning and the token transformer's kept pair)."""
        seen: set[int] = set()
        total = 0
        leaves = list(torch.utils._pytree.tree_leaves(self._fold))  # pyright: ignore[reportAttributeAccessIssue]  # loaded by torch at import
        kept = getattr(self.transformer, "fold_state_tensors", None)
        if kept is not None:
            leaves.extend(kept())
        for leaf in leaves:
            if isinstance(leaf, torch.Tensor):
                storage = leaf.untyped_storage()
                if storage.data_ptr() not in seen:
                    seen.add(storage.data_ptr())
                    total += storage.nbytes()
        return total

    def release_fold_state(self) -> None:
        """Drop the fold-scoped state this head keeps between sampler calls: the fold conditioning and the token transformer's kept pair."""
        self._fold = None
        release = getattr(self.transformer, "release_fold", None)
        if release is not None:
            release()

    def _pair_chain(
        self,
        batch,
        pair_embedding: torch.Tensor,
        pair_init: torch.Tensor | None,
        rows: slice | None = None,
    ) -> torch.Tensor:
        """The pair conditioning of the token rows ``rows`` (all when ``None``).

        ``pair_embedding`` is the (already gated and cast) trunk pair of those
        rows; ``pair_init`` the matching initial pair of a family conditioned
        on it. Every op is per token pair, so any row split gives the same bits.
        """
        if self.compress_trunk_pair:
            pair_embedding = self.z_trunk_projection(self.z_trunk_norm(pair_embedding))
        if self.pair_init_cond:
            extra = cast("torch.Tensor", pair_init).to(dtype=pair_embedding.dtype)
        else:
            band = {} if rows is None else {"rows": rows}
            extra = featurization.create_relative_encoding(
                batch.token_features,
                max_relative_idx=32,
                max_relative_chain=2,
                chain_bucket_on_same_chain=self.spec.chain_bucket_on_same_chain,
                dtype=pair_embedding.dtype,
                **band,
            )
            if self.relpe_projection is not None:
                extra = self.relpe_projection(extra)
        joined = torch.concatenate([pair_embedding, extra], dim=-1)
        out = self.pair_cond_initial_projection(self.pair_cond_initial_norm(joined))
        for transition in (self.pair_transition_0, self.pair_transition_1):
            out = _plus_transition(transition, out)
        return self.pair_cond_final_norm(out) if self.cond_final_norm else out

    def _fold_conditioning(
        self,
        batch,
        embeddings: dict[str, torch.Tensor],
        use_conditioning: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(single, pair)`` conditioning of one fold, without the noise term.

        Neither reads the noise level or the coordinates, so a fold computes
        them once for all of its sampler steps.
        """
        if self._pair_band_rows(embeddings["pair"]) is not None:
            return cast(
                "tuple[torch.Tensor, torch.Tensor]",
                self._fold_conditioning_banded(batch, embeddings, use_conditioning),
            )
        # An fp32 denoiser reads fp32 trunk outputs even after a bf16 trunk.
        if self.single_cond_initial_projection.weight.dtype == torch.float32:
            embeddings = {name: value.float() for name, value in embeddings.items()}
        pair_cond = self._pair_chain(
            batch,
            use_conditioning * embeddings["pair"],
            embeddings.get("pair_init"),
        )
        # The single side reads the structure projection of the target
        # features where a family trained one, the trunk's otherwise.
        single = self._single_conditioning(
            embeddings, use_conditioning * embeddings["single"]
        )
        return single, pair_cond

    def _single_conditioning(self, embeddings, single_embedding) -> torch.Tensor:
        """The noise-independent single conditioning of one fold (``single_embedding`` = ``use_conditioning * single``)."""
        target_feat = embeddings.get("structure_target_feat", embeddings["target_feat"])
        if self.spec.single_cond_layout == "esm":
            target_feat = featurization.widen_to_esm_classes(target_feat)
        features_1d = (
            target_feat
            if self.pair_only_trunk
            else torch.concatenate([single_embedding, target_feat], dim=-1)
        )
        if self.padded_single_cond:
            # One zero column after each 31-class block (restype, then profile).
            pad = torch.zeros_like(features_1d[..., :1])
            restype_end = single_embedding.shape[-1] + 31
            features_1d = torch.concatenate(
                [
                    features_1d[..., :restype_end],
                    pad,
                    features_1d[..., restype_end : restype_end + 31],
                    pad,
                    features_1d[..., restype_end + 31 :],
                ],
                dim=-1,
            )
        return self.single_cond_initial_projection(
            self.single_cond_initial_norm(features_1d)
        )

    def _pair_band_rows(self, pair: torch.Tensor) -> int | None:
        """Rows per band when the fold's pair conditioning runs banded, else None (the unbanded path)."""
        f32 = self.single_cond_initial_projection.weight.dtype == torch.float32
        row_bytes = pair[0].numel() * (4 if f32 else pair.element_size())
        if self._unbanded_peak_bytes(pair) <= self._band_limit_bytes(pair):
            return None
        return max(1, PAIR_BAND_BYTES // row_bytes)

    def _unbanded_peak_bytes(self, pair: torch.Tensor) -> int:
        """Bytes the unbanded pair conditioning holds at its peak (the working dtype is fp32 for an fp32 denoiser, else the pair's).

        Stage 1, live together: the cast pair copy (+ the compressed pair and its LayerNorm output when the trunk pair is compressed),
        the relative / init features, the concatenation and its LayerNorm output. Stage 2: the projected pair and the two transitions'
        hidden activations (x, 2x up, 2x gated, out: 5 widths). The estimate is the larger stage.
        """
        f32 = self.single_cond_initial_projection.weight.dtype == torch.float32
        element = 4 if f32 else pair.element_size()
        c_trunk = pair.shape[-1]
        c_cat = self.c_pair_cond_initial
        c_first = self.pair_channel if self.compress_trunk_pair else c_trunk
        stage1 = (
            c_trunk
            + (2 * c_first if self.compress_trunk_pair else 0)
            + (c_cat - c_first)
            + 2 * c_cat
        )
        stage2 = 5 * self.pair_channel
        return pair.shape[0] * pair.shape[1] * element * max(stage1, stage2)

    @staticmethod
    def _band_limit_bytes(pair: torch.Tensor) -> float:
        """The peak above which the pair conditioning runs banded (see ``PAIR_BAND_FREE_FRACTION``)."""
        limit = float(PAIR_BAND_THRESHOLD_BYTES)
        if pair.is_cuda:
            try:
                free, _ = torch.cuda.mem_get_info(pair.device)
                spare = (
                    free
                    + torch.cuda.memory_reserved(pair.device)
                    - torch.cuda.memory_allocated(pair.device)
                )
                limit = min(limit, PAIR_BAND_FREE_FRACTION * spare)
            except (
                RuntimeError
            ):  # no query possible (e.g. during capture): the fixed cap alone
                pass
        return limit

    def _fold_conditioning_banded(self, batch, embeddings, use_conditioning):
        """`_fold_conditioning` with the pair part in row bands (same arithmetic per token pair, bit-identical; see ``PAIR_BAND_BYTES``)."""
        f32 = self.single_cond_initial_projection.weight.dtype == torch.float32
        pair = embeddings["pair"]
        rows = cast("int", self._pair_band_rows(pair))  # only called when banded
        # The fp32 boundary is applied to the token-sized tensors here and to
        # the pair ones band by band.
        small = {
            name: embeddings[name]
            for name in ("single", "target_feat", "structure_target_feat")
            if name in embeddings
        }
        if f32:
            small = {name: value.float() for name, value in small.items()}
        single_cond = self._single_conditioning(
            small, use_conditioning * small["single"]
        )
        dtype = torch.float32 if f32 else pair.dtype
        pair_cond = None
        for start in range(0, pair.shape[0], rows):
            band = slice(start, start + rows)
            init = (
                embeddings["pair_init"][band].to(dtype) if self.pair_init_cond else None
            )
            piece = self._pair_chain(
                batch, use_conditioning * pair[band].to(dtype), init, rows=band
            )
            if pair_cond is None:
                pair_cond = piece.new_empty((pair.shape[0], *piece.shape[1:]))
            pair_cond[band] = piece
        return single_cond, pair_cond

    def _fold_atom_state(self, batch, embeddings, pair_cond):
        """Run  fold atom state.

        The atom encoder's fold-invariant part (atom conditioning, atom-pair
        activations, rotary tables).
        """
        single = embeddings["single"]
        # An fp32 head running without autocast (af3_default's denoiser) reads the
        # trunk single in fp32, as `_fold_conditioning` does for its own inputs: a
        # bf16 trunk single otherwise meets the fp32 trunk-single projection of
        # the atom encoder (OpenDDE) as a bf16 activation. Under an enabled
        # autocast the projection casts it anyway, and the input stays as it was.
        if (
            self.single_cond_initial_projection.weight.dtype == torch.float32
            and not torch.is_autocast_enabled(single.device.type)
        ):
            single = single.float()
        state = self.atom_cross_att_encoder.prepare(
            batch,
            trunk_single_cond=single,
            trunk_pair_cond=pair_cond,
        )
        return hoist_conditioning(
            state, self.atom_cross_att_encoder, self.atom_cross_att_decoder
        )

    def _noise_term(self, noise_level: torch.Tensor) -> torch.Tensor:
        """Run  noise term.

        The noise-level embedding the single conditioning adds (one row per noise
        level).
        """
        noise_embedding = self.fourier_embeddings(
            (1 / 4) * torch.log(noise_level / SIGMA_DATA)
        )
        return self.noise_embedding_initial_projection(
            self.noise_embedding_initial_norm(noise_embedding)
        )

    def _finish_single_conditioning(self, single_cond: torch.Tensor) -> torch.Tensor:
        """Run  finish single conditioning.

        The conditioning transitions (and the closing norm) over the fold's single
        plus the noise term.
        """
        single_cond = _plus_transition(self.single_transition_0, single_cond)
        single_cond = _plus_transition(self.single_transition_1, single_cond)
        if self.cond_final_norm:
            single_cond = self.single_cond_final_norm(single_cond)
        return single_cond

    def _complete_single_conditioning(
        self, single_base: torch.Tensor, noise_level: torch.Tensor
    ) -> torch.Tensor:
        """Run  complete single conditioning.

        Add the noise-level embedding to the fold's single conditioning (per step).
        """
        return self._finish_single_conditioning(
            single_base + self._noise_term(noise_level)
        )

    def conditioning_table(
        self,
        batch: feat_batch.Batch,
        embeddings: dict[str, torch.Tensor],
        noise_levels: torch.Tensor,
    ) -> torch.Tensor:
        """Run conditioning table.

        The single conditioning of every step of a trajectory at once: ``[steps,
        *single_base.shape]``.

        It depends on the fold and the noise level only, not on the iterate, so a
        sampler that knows its whole schedule makes it in one batched pass instead
        of one small pass per step (``_step(..., single_cond=table[i])``).
        """
        single_base = self._conditioned(batch, embeddings, use_conditioning=True)[0]
        # The transitions widen every row 8x: bound the rows of one pass, not
        # the length of the trajectory.
        per_pass = max(
            1, MAX_TABLE_ROWS // max(1, single_base.numel() // single_base.shape[-1])
        )
        rows = []
        for levels in noise_levels.split(per_pass):
            term = self._noise_term(levels)
            term = term.reshape(
                term.shape[0], *(1,) * (single_base.ndim - 1), term.shape[-1]
            )
            rows.append(self._finish_single_conditioning(single_base[None] + term))
        return rows[0] if len(rows) == 1 else torch.cat(rows)

    def forward(
        self,
        positions_noisy: torch.Tensor,
        noise_level: torch.Tensor,
        batch: feat_batch.Batch,
        embeddings: dict[str, torch.Tensor],
        use_conditioning: bool,
        single_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run forward.

        Compute the module output (``single_cond``: this step's row of
        :meth:`conditioning_table`, else made here).
        """
        single_base, pair_cond, lite, epoch, key_mask, atom_state = self._conditioned(
            batch, embeddings, use_conditioning
        )
        return self._step(
            positions_noisy,
            noise_level,
            batch,
            lite,
            single_base,
            pair_cond,
            key_mask,
            atom_state,
            fold_epoch=epoch,
            single_cond=single_cond,
        )

    @staticmethod
    def _fold_key(batch, embeddings, use_conditioning):
        """The identity (and in-place version) of everything a fold's conditioning was made from."""
        try:
            return (
                id(batch),
                bool(use_conditioning),
                tuple(
                    (name, id(value), value._version, tuple(value.shape))
                    for name, value in sorted(embeddings.items())
                ),
            )
        except RuntimeError:  # inference tensors carry no version counter
            return (
                id(batch),
                bool(use_conditioning),
                tuple(
                    (name, id(value), value.data_ptr(), tuple(value.shape))
                    for name, value in sorted(embeddings.items())
                ),
            )

    def fold_tree(self) -> dict[str, Any]:
        """The per-fold tensors the current fold's step reads (the entry ``_conditioned`` made last), without the identity key and the epoch.

        What a sampler graph reused over folds keeps in static buffers (``models.sampler_graph``): ``adopt_fold`` installs a copy of it."""
        entry = self._fold
        if entry is None:
            raise RuntimeError("no fold conditioning has been made")
        return {
            "single_base": entry[1],
            "pair_cond": entry[2],
            "lite": entry[3],
            "key_mask": entry[5],
            "atom_state": entry[6],
        }

    def adopt_fold(
        self, batch, embeddings, tree: dict[str, Any], use_conditioning: bool = True
    ) -> None:
        """Make ``tree`` (a ``fold_tree``, possibly cloned) the conditioning of the fold ``(batch, embeddings)``: the next ``_conditioned`` of
        that pair serves it instead of making it."""
        self._fold = (
            self._fold_key(batch, embeddings, use_conditioning),
            tree["single_base"],
            tree["pair_cond"],
            tree["lite"],
            self._fold_epoch,
            tree["key_mask"],
            tree["atom_state"],
            (batch, embeddings),
        )

    def _conditioned(self, batch, embeddings, use_conditioning):
        """Run  conditioned.

        The fold's conditioning, made once and reused by every step that reads the
        same trunk output.

        The key is the identity and version of every trunk tensor (and the batch): a
        new fold has new tensors, an in-place change bumps a version. The entry
        keeps its tensors alive, so an address cannot be reused while the entry
        stands.
        """
        key = self._fold_key(batch, embeddings, use_conditioning)
        entry = self._fold
        if entry is None or entry[0] != key:
            single_base, pair_cond = self._fold_conditioning(
                batch, embeddings, use_conditioning
            )
            lite = {
                name: embeddings[name]
                for name in ("single", "structural_pair_attn_bias")
                if name in embeddings
            }
            self._fold_epoch += 1
            # The key mask is one tensor for the whole fold: the engine
            # keys its hoisted pair bias
            # on its address, and a mask made inside the (compiled,
            # captured) step is a new
            # tensor at every call.
            key_mask = (batch.token_features.mask > 0)[None]
            atom_state = self._fold_atom_state(batch, embeddings, pair_cond)
            entry = self._fold = (
                key,
                single_base,
                pair_cond,
                lite,
                self._fold_epoch,
                key_mask,
                atom_state,
                (batch, embeddings),
            )
        return entry[1], entry[2], entry[3], entry[4], entry[5], entry[6]

    def _step(
        self,
        positions_noisy: torch.Tensor,
        noise_level: torch.Tensor,
        batch: feat_batch.Batch,
        embeddings: dict[str, torch.Tensor],
        single_base: torch.Tensor,
        trunk_pair_cond: torch.Tensor,
        key_mask: torch.Tensor,
        atom_state,
        fold_epoch: int = 0,
        single_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One denoiser evaluation on a fold's prepared conditioning (what CUDA graphs capture).

        ``fold_epoch`` only keys the graph: it changes when the conditioning was
        remade for another fold, so a captured graph never outlives the tensors it
        was captured with.
        """
        if single_cond is None:
            single_cond = self._complete_single_conditioning(single_base, noise_level)
        atom_mask = batch.predicted_structure_info.atom_mask

        # EDM input scaling, then atoms -> tokens.
        scaled = scale_coordinates(
            positions_noisy, noise_level, SIGMA_DATA, mask=atom_mask
        )
        encoded = self.atom_cross_att_encoder.step(batch, scaled, atom_state)
        tokens = encoded.token_act
        if self.single_cond_embedding_norm is None:
            # Conditioning that already ends in a norm is not normed again: a
            # LayerNorm re-centres and re-scales even at unit scale.
            tokens = tokens + self.single_cond_embedding_projection(single_cond)
        else:
            tokens += self.single_cond_embedding_projection(
                self.single_cond_embedding_norm(single_cond)
            )
        tokens = self.transformer(
            act=tokens,
            single_cond=single_cond,
            mask=batch.token_features.mask,
            pair_cond=trunk_pair_cond,
            # Only the structural-token path supplies one: which token pairs
            # its expander groups together.
            extra_pair_bias=embeddings.get("structural_pair_attn_bias"),
            key_mask=key_mask,
        )
        tokens = self.output_norm(tokens)

        # Tokens -> atom updates, then EDM output scaling.
        update = self.atom_cross_att_decoder(batch=batch, token_act=tokens, enc=encoded)
        return reconstruct_coordinates(
            positions_noisy, update, noise_level, SIGMA_DATA, mask=atom_mask
        )


# Compatibility names; shared implementations preserve the dense checkpoint layout.


def noise_schedule(t, smin: float = 0.0004, smax: float = 160.0, p: int = 7):
    """Compute noise schedule."""
    return PowerLawSchedule(
        PowerLawSchedule.Config(
            sigma_data=SIGMA_DATA,
            sigma_min=smin,
            sigma_max=smax,
            rho=p,
            terminal_zero=False,
        )
    ).levels(t)
