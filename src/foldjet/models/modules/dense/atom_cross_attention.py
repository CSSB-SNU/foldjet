"""Atom-level encoder and decoder of the denoiser (AF3 paper, Algorithms 5-6).

The encoder embeds each atom's reference-conformer features, builds the
query/key atom-pair conditioning over sliding atom windows, runs the atom
transformer and pools atoms to tokens. The decoder broadcasts token activations
back to atoms, adds the encoder's skip connection, runs a second atom
transformer and projects to per-atom position updates.
"""

import dataclasses
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from foldjet.data.features import dense_batch as feat_batch
from foldjet.models.modules.dense import utils
from foldjet.models.modules.dense.chirality import dihedral_error_gradient
from foldjet.models.modules.dense.diffusion_transformer import (
    DiffusionCrossAttTransformer,
)
from foldjet.models.modules.dense.spec import ALPHAFOLD3, DenseSpec
from foldjet.models.modules.engine import graph as engine_graph
from foldjet.models.modules.engine import modules as engine_modules
from foldjet.models.modules.engine.sampler_ops import pool_atoms
from foldjet.models.modules.engine.transformers import atom_dit_stack, engine_key_window
from foldjet.runtime.utils import atom_layout


def _like(mask: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    """``mask`` (0 / 1, fp32 or bool) in ``act``'s floating dtype.

    Exact, and the product stays one vectorized same-dtype pass: a bf16 x fp32
    product runs torch's mixed-dtype elementwise loop, ~5x slower over the atoms.
    """
    if act.is_floating_point() and mask.dtype != act.dtype:
        return mask.to(act.dtype)
    return mask


def _mask_atoms(act: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``act * mask[..., None]``: in place without autograd, a new tensor with it.

    The engine's atom blocks (2.5.1) may return a view made inside a custom autograd Function; torch refuses an in-place write to such a view when a
    gradient is recorded. Inference (no grad) keeps the in-place form, so its memory and speed are unchanged.
    """
    if torch.is_grad_enabled():
        return act * mask[..., None]
    act *= _like(mask, act)[..., None]
    return act


def _pool_engine(queries_act, gather, atom_mask):
    """Pool atom features to tokens with the engine, or None where it does not serve.

    The pooled token activation from the engine's one-pass gather + relu + masked
    mean (``PoolAtoms.unsupported`` decides per call), for bf16 atom features
    ``[samples, subsets, queries, C]``; None keeps the torch pooling below.
    """
    module = pool_atoms(queries_act.device)
    if module is None or queries_act.ndim != 4:
        return None
    flat = queries_act.reshape(queries_act.shape[0], -1, queries_act.shape[-1])
    args = (flat, gather.gather_idxs, gather.gather_mask, atom_mask)
    if module.unsupported(*args) is not None:
        return None
    return module(*args)


def _atom_transformer(spec: DenseSpec, c_query: int) -> nn.Module:
    """The three-block atom transformer: engine ``AtomDiT`` blocks, or FoldJet's own :class:`DiffusionCrossAttTransformer` for ESMFold2 (and
    for the converter's released-layout graph, where ``uses_engine`` is off)."""
    # esmfold2_*: the engine's ESMFold2 atom block is pair-free SWA; FoldJet's ESMFold2 atom stack has atom pair + rope, so it stays
    # FoldJet-own (docs/ENGINE-UNSUPPORTED.md). ``atom_dit is None`` in the family's ModelKeys is that fact.
    if engine_graph.uses_engine() and engine_graph.has_engine_atom_dit(spec):
        return atom_dit_stack(
            spec.family,
            n_blocks=3,
            d_single=c_query,
            d_cond=c_query,
            d_pair=16,
            n_head=4,
            key_window=engine_key_window(spec.atom_key_window)[0],
            adaln_eps=engine_graph.chai1_adaln_eps(spec),
        )
    return DiffusionCrossAttTransformer(c_query=c_query, spec=spec)


@dataclasses.dataclass(frozen=True)
class AtomCrossAttEncoderOutput:
    """Represent atom cross att encoder output."""

    token_act: torch.Tensor  # (num_tokens, ch)
    skip_connection: torch.Tensor  # (num_subsets, num_queries, ch)
    queries_mask: torch.Tensor  # (num_subsets, num_queries)
    queries_single_cond: torch.Tensor  # (num_subsets, num_queries, ch)
    keys_mask: torch.Tensor  # (num_subsets, num_keys)
    keys_single_cond: torch.Tensor  # (num_subsets, num_keys, ch)
    pair_cond: torch.Tensor  # (num_subsets, num_queries, num_keys, ch)
    #: Which query/key atom pairs the attention may open, where the family
    #: restricts them; None lets every atom in the window attend.
    pair_mask: torch.Tensor | None = None
    #: The rotary tables and the sliding-window mask, carried rather than
    #: rebuilt: the queries' and the keys' rotations are gathers of the same
    #: flat atom list, and rebuilding them is where a mismatch would go.
    rope_q: tuple[torch.Tensor, torch.Tensor] | None = None
    rope_k: tuple[torch.Tensor, torch.Tensor] | None = None
    #: The engine's layout of the atom pair and key mask (see ``AtomFoldState``).
    engine_pair: torch.Tensor | None = None
    engine_key_mask: torch.Tensor | None = None
    engine_uid: torch.Tensor | None = None
    engine_even: tuple[torch.Tensor | None, ...] | None = None
    #: The decoder's own conditioning of the fold (``hoist_conditioning``): its atom conditioning after the post norm, and every projection of
    #: it the decoder's blocks read. ``None`` when the decoder projects them at each step.
    hoisted_decoder: tuple | None = None


@dataclasses.dataclass(frozen=True)
class AtomFoldState:
    """Run AtomFoldState.

    What the atom encoder builds from the batch and the trunk alone: the same at
    every sampler step of a fold.
    """

    query_base: torch.Tensor  # (num_subsets, num_queries, ch)
    queries_mask: torch.Tensor
    queries_single_cond: torch.Tensor
    keys_mask: torch.Tensor
    keys_single_cond: torch.Tensor
    pair_cond: torch.Tensor  # (num_subsets, num_queries, num_keys, ch)
    pair_mask: torch.Tensor | None = None
    rope_q: tuple[torch.Tensor, torch.Tensor] | None = None
    rope_k: tuple[torch.Tensor, torch.Tensor] | None = None
    #: The engine's layout of the atom pair and key mask, made once per fold: the engine
    #: hoists its pair bias per tensor OBJECT, and a view made at every call is a
    #:new object.
    engine_pair: torch.Tensor | None = None
    engine_key_mask: torch.Tensor | None = None
    #: The atoms' reference-conformer ids in the engine's flat layout, for a
    #:family whose pair
    #: mask is same-conformer (the engine's variant stack rebuilds the mask from them).
    engine_uid: torch.Tensor | None = None
    #: The same three with one empty window appended, when the atoms make an odd
    #:number of
    #: 32-atom windows: the variant stack's window kernel takes pairs of windows,
    #:and padding
    #: inside its call would be a new tensor (a new pair bias) at every step.
    engine_even: tuple[torch.Tensor | None, ...] | None = None
    #: ``(encoder projections, decoder conditioning)`` made once per fold by :func:`hoist_conditioning`, or ``None``.
    hoisted: tuple | None = None


def hoist_conditioning(
    state: AtomFoldState, encoder: nn.Module, decoder: nn.Module
) -> AtomFoldState:
    """Make every projection of the atoms' single conditioning once per fold instead of once per sampler step.

    The conditioning (reference conformer + trunk) is the same at every step, so what the atom blocks compute from it alone -- the AdaLN scales
    and shifts of the query and key norms and of the transition, and the output gates -- is too. Only FoldJet's own atom stack
    (:class:`DiffusionCrossAttTransformer`, ESMFold2's) reads the projections back; an engine ``AtomDiT`` stack, a gradient-recording call
    (training) and a state without conditioning are returned as they are. The projections are made by the very modules and ops of the unhoisted
    path, under the caller's autocast, so the step computes the same values.
    """
    encoder_stack = encoder.atom_transformer_encoder
    decoder_stack = decoder.atom_transformer_decoder
    if torch.is_grad_enabled() or state.queries_single_cond is None:
        return state
    norm = cast("nn.Module | None", decoder.post_atom_cond_layer_norm)
    if not isinstance(encoder_stack, DiffusionCrossAttTransformer) or not isinstance(
        decoder_stack, DiffusionCrossAttTransformer
    ):
        # An engine stack projects its own conditioning; only the post norm is made here, once per fold, because inside the compiled
        # step inductor autotunes the block size of its (persistent-reduction) kernel by timing, and the pick changes the sum
        # order: two processes gave different structures. Eagerly it is one fixed kernel.
        if norm is None:
            return state
        return dataclasses.replace(
            state,
            hoisted=(
                None,
                (norm(state.queries_single_cond), norm(state.keys_single_cond), None),
            ),
        )
    decoder_queries = (
        state.queries_single_cond if norm is None else norm(state.queries_single_cond)
    )
    decoder_keys = (
        state.keys_single_cond if norm is None else norm(state.keys_single_cond)
    )
    return dataclasses.replace(
        state,
        hoisted=(
            encoder_stack.project_cond(
                state.queries_single_cond, state.keys_single_cond
            ),
            (
                decoder_queries,
                decoder_keys,
                decoder_stack.project_cond(decoder_queries, decoder_keys),
            ),
        ),
    )


def build_atom_rope(
    ref_pos: torch.Tensor,
    ref_space_uid: torch.Tensor,
    head_dim: int,
    config: dict[str, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """A 3D rotary from the reference conformer, in whatever layout it is given.

    Three spatial axes times `n_spatial` pairs, plus `n_uid` pairs of the reference
    space uid. Queries and keys must be built SEPARATELY: they are different subsets
    of the same flat atom list, so one rotation does not serve both -- passing the
    query table for the keys rotates them as if they sat at the query positions.
    """

    def inverse(count: int, base: float) -> torch.Tensor:
        steps = torch.arange(count, dtype=torch.float32, device=ref_pos.device)
        return 1.0 / (base ** (steps / count))

    spatial = inverse(int(config["n_spatial"]), config["spatial_base"])
    uid = inverse(int(config["n_uid"]), config["uid_base"])
    frequencies = torch.concatenate(
        [
            (ref_pos.float()[..., None] * spatial).reshape(*ref_pos.shape[:-1], -1),
            ref_space_uid.float()[..., None] * uid,
        ],
        dim=-1,
    )
    half = head_dim // 2
    if frequencies.shape[-1] < half:
        pad = frequencies.new_zeros(
            (*frequencies.shape[:-1], half - frequencies.shape[-1])
        )
        frequencies = torch.concatenate([frequencies, pad], dim=-1)
    return torch.cos(frequencies), torch.sin(frequencies)


def sliding_window_mask(
    queries_mask: torch.Tensor,
    keys_mask: torch.Tensor,
    queries_to_keys: atom_layout.GatherInfo,
    half: int,
) -> torch.Tensor:
    """The window of +/- ``half`` by RANK among VALID atoms.

    AF3's key subset is only block-aligned, so this is what actually defines the
    window; the subset is merely wide enough to contain it.
    """
    rank = torch.cumsum(queries_mask.reshape(-1).to(torch.int64), dim=0) - 1
    rank = rank.reshape(queries_mask.shape)
    key_rank = atom_layout.convert(queries_to_keys, rank, layout_axes=(-2, -1))
    window = (rank[:, :, None] - key_rank[:, None, :]).abs() <= half
    window = window & queries_mask[:, :, None].to(torch.bool)
    return window & keys_mask[:, None, :].to(torch.bool)


#: Input widths of the per-atom reference features (AF3 paper, Alg. 5 inputs).
_POS = 3
_ELEMENTS = 128  # one-hot over atomic number
_NAME_CLASSES = 64  # one-hot per name character (ASCII - 32)
_NAME_CHARS = 4
_ATOM_WIDTH = 128
_TOKEN_IN = 768


def _gather(info: atom_layout.GatherInfo, x: torch.Tensor, *axes: int) -> torch.Tensor:
    return atom_layout.convert(info, x, layout_axes=axes)


def _outer_sum(rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """[..., Q, C] (+) [..., K, C] -> [..., Q, K, C]."""
    return rows[:, :, None, :] + cols[:, None, :, :]


def _trunk_pair_gather(
    tokens_to_queries: atom_layout.GatherInfo,
    tokens_to_keys: atom_layout.GatherInfo,
    num_tokens: int,
) -> atom_layout.GatherInfo:
    """Gather from the flattened [tokens, tokens] trunk pair to [subsets, queries, keys]."""
    return atom_layout.GatherInfo(
        gather_idxs=(
            num_tokens * tokens_to_queries.gather_idxs[:, :, None]
            + tokens_to_keys.gather_idxs[:, None, :]
        ),
        gather_mask=(
            tokens_to_queries.gather_mask[:, :, None]
            & tokens_to_keys.gather_mask[:, None, :]
        ),
        input_shape=(num_tokens, num_tokens),
    )


def _check_presence(value: object, expected: bool, name: str) -> None:
    if (value is not None) != expected:
        message = f"{name} must be given exactly when the encoder is built with it"
        raise ValueError(message)


class AtomCrossAttEncoder(nn.Module):
    """Atoms -> tokens (AF3 paper, Alg. 5): reference-conformer conditioning, atom transformer, pooling.

    ``prepare`` builds everything that depends on the batch and the trunk only
    (atom conditioning, atom-pair activations, masks, rotary tables); ``step``
    adds the noisy coordinates and runs the atom transformer.
    """

    #: Distance class edges of the fused atom-pair feature. The index is the
    #: number of edges strictly below the distance, and an invalid pair takes the
    #: class after the last, so the one-hot is two wider than this list.
    ATOM_PAIR_BINS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0)
    #: Registered in ``__init__`` as a non-persistent buffer.
    atom_pair_edges: torch.Tensor

    def __init__(
        self,
        per_token_channels: int = 384,
        per_atom_channels: int = 128,
        per_atom_pair_channels: int = 16,
        with_token_atoms_act: bool = False,
        with_trunk_single_cond: bool = False,
        with_trunk_pair_cond: bool = False,
        trunk_pair_channels: int = 128,
        trunk_single_channels: int = 384,
        spec: DenseSpec = ALPHAFOLD3,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.with_token_atoms_act = with_token_atoms_act
        self.with_trunk_single_cond = with_trunk_single_cond
        self.with_trunk_pair_cond = with_trunk_pair_cond
        self.c_positions = _POS
        self.c_mask = 1
        self.c_element = _ELEMENTS
        self.c_charge = 1
        self.c_atom_name = _NAME_CLASSES * _NAME_CHARS
        self.c_pair_distance = 1
        self.per_token_channels = per_token_channels
        self.per_atom_channels = per_atom_channels
        self.per_atom_pair_channels = per_atom_pair_channels
        atom, pair = per_atom_channels, per_atom_pair_channels

        def linear(fan_in: int, fan_out: int, *, bias: bool = False) -> nn.Linear:
            return nn.Linear(fan_in, fan_out, bias=bias)

        # Per-atom reference features: one bias-free projection each.
        for name, width in (
            ("embed_ref_pos", _POS),
            ("embed_ref_mask", 1),
            ("embed_ref_element", _ELEMENTS),
            ("embed_ref_charge", 1),
            ("embed_ref_atom_name", self.c_atom_name),
        ):
            self.add_module(name, linear(width, atom))
        if spec.conformer_embedding_bias:
            # A vendor conformer MLP with biases and a final norm: an all-zero
            # input still yields this constant vector on every atom.
            self.conformer_embedding_bias = nn.Parameter(torch.zeros(atom))
        self.atom_features_norm = (
            engine_modules.layer_norm(atom, bias=True)
            if spec.normed_atom_features
            else None
        )
        if spec.atom_features_bias:
            # One biased Linear over the concatenated features (the vendor's),
            # where AF3 sums bias-free per-feature projections.
            self.embed_atom_features_bias = nn.Parameter(torch.zeros(atom))

        # Per-token-atom pair features (computed by ``_per_atom_conditioning``).
        self.single_to_pair_cond_row = linear(atom, pair)
        self.single_to_pair_cond_col = linear(atom, pair)
        self.atom_pair_distogram = spec.atom_pair_distogram_feature
        if not self.atom_pair_distogram:
            self.embed_pair_offsets = linear(_POS, pair)
            self.embed_pair_distances = linear(1, pair)

        # Query/key atom-pair conditioning.
        self.single_to_pair_cond_row_1 = linear(_ATOM_WIDTH, pair)
        self.single_to_pair_cond_col_1 = linear(_ATOM_WIDTH, pair)
        if self.atom_pair_distogram:
            # [distance-class one-hot, 1/(1+d^2), validity] in one biased
            # projection (a one-hot is not linear in the offsets, so this does
            # not fold into the per-feature form; the bias reaches invalid pairs).
            self.embed_atom_pair_feat = linear(
                len(self.ATOM_PAIR_BINS) + 4, pair, bias=True
            )
        else:
            self.embed_pair_offsets_1 = linear(_POS, pair)
            self.embed_pair_distances_1 = linear(1, pair)
            self.embed_pair_offsets_valid = linear(1, pair)
        self.pair_mlp_1 = linear(pair, pair)
        self.pair_mlp_2 = linear(pair, pair)
        if not self.atom_pair_distogram:
            self.pair_mlp_3 = linear(pair, pair)

        # A buffer, not built in forward: a host-to-device copy cannot be captured.
        self.register_buffer(
            "atom_pair_edges", torch.tensor(self.ATOM_PAIR_BINS), persistent=False
        )
        self.c_query = _ATOM_WIDTH
        self.atom_transformer_encoder = _atom_transformer(spec, _ATOM_WIDTH)
        self.project_atom_features_for_aggr = linear(_ATOM_WIDTH, per_token_channels)

        if with_trunk_single_cond:
            self.c_trunk_single_cond = trunk_single_channels
            self.lnorm_trunk_single_cond = engine_modules.layer_norm(
                trunk_single_channels,
                bias="lnorm_trunk_single_cond" in spec.affine_norms,
            )
            self.embed_trunk_single_cond = linear(trunk_single_channels, atom)
        if with_token_atoms_act:
            self.atom_positions_to_features = linear(_POS, atom)
            if spec.atom_chiral_features:
                # The gradient of the chiral-centre dihedral error w.r.t. the
                # noisy coordinates (``_chiral_features``), which the release
                # feeds (669 rows on 3PTB).
                self.atom_chiral_to_features = linear(_POS, atom)
        if with_trunk_pair_cond:
            self.c_trunk_pair_cond = trunk_pair_channels
            self.lnorm_trunk_pair_cond = engine_modules.layer_norm(
                trunk_pair_channels,
                bias="lnorm_trunk_pair_cond" in spec.affine_norms,
            )
            self.embed_trunk_pair_cond = linear(trunk_pair_channels, pair)

        # The parameter-free norm of the conditioning sum (``spec.atom_cond_norm``):
        # an engine LayerNorm without an affine, so no state-dict key.
        self.atom_cond_layer_norm = (
            engine_modules.layer_norm(atom, bias=False, elementwise_affine=False)
            if spec.atom_cond_norm
            else None
        )

    def _chiral_features(
        self, batch: feat_batch.Batch, token_atoms_act: torch.Tensor
    ) -> torch.Tensor | float:
        """Embed the chiral-centre dihedral-error gradient of the noisy positions.

        Taken on the same scaled noisy coordinates the position embedding reads, in
        float32 whatever the trunk runs in, as the release does.
        """
        ref = batch.ref_structure
        if ref.chiral_centres is None or ref.chiral_centres.shape[0] == 0:
            return 0.0
        flat = token_atoms_act.flatten(-3, -2)
        grads = dihedral_error_gradient(
            flat, ref.chiral_centres.long(), cast("torch.Tensor", ref.chiral_dihedrals)
        ).nan_to_num()
        grads = grads.reshape(token_atoms_act.shape).to(token_atoms_act.dtype)
        return self.atom_chiral_to_features(
            _gather(batch.atom_cross_att.token_atoms_to_queries, grads, -3, -2)
        )

    def _embed_reference(self, ref) -> torch.Tensor:
        """[tokens, atoms, C] embedding of the reference conformer features."""

        def one_hot(
            values: torch.Tensor, classes: int, like: nn.Linear
        ) -> torch.Tensor:
            return F.one_hot(values.to(dtype=torch.int64), classes).to(
                dtype=like.weight.dtype
            )

        out = self.embed_ref_pos(ref.positions)
        out += self.embed_ref_mask(
            ref.mask[:, :, None].to(dtype=self.embed_ref_mask.weight.dtype)
        )
        out += self.embed_ref_element(
            one_hot(ref.element, _ELEMENTS, self.embed_ref_element)
        )
        charge = ref.charge if self.spec.raw_ref_charge else torch.arcsinh(ref.charge)
        out += self.embed_ref_charge(charge[:, :, None])
        names = one_hot(ref.atom_name_chars, _NAME_CLASSES, self.embed_ref_atom_name)
        tokens, atoms, _ = out.shape
        out += self.embed_ref_atom_name(names.reshape(tokens, atoms, -1))
        if self.spec.atom_features_bias:
            out = out + self.embed_atom_features_bias
        if self.spec.conformer_embedding_bias:
            out = out + self.conformer_embedding_bias
        if self.atom_features_norm is not None:
            # ESMFold2 norms the summed features; AF3 leaves them as they are.
            out = self.atom_features_norm(out)
        out *= ref.mask[:, :, None]
        return out

    def _per_atom_conditioning(
        self, batch: feat_batch.Batch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(single [tokens, atoms, C], pair [tokens, atoms, atoms, C'])`` within each token."""
        ref = batch.ref_structure
        single = self._embed_reference(ref)
        rectified = torch.relu(single)
        pair = _outer_sum(
            self.single_to_pair_cond_row(rectified),
            self.single_to_pair_cond_col(rectified),
        )
        if not self.atom_pair_distogram:
            pos = ref.positions
            pair += self.embed_pair_offsets(pos[:, :, None, :] - pos[:, None, :, :])
            d2 = torch.sum(
                torch.square(pos[:, :, None, :] - pos[:, None, :, :]), dim=-1
            )
            pair += self.embed_pair_distances(1.0 / (1 + d2[:, :, :, None]))
        return single, pair

    def forward(
        self,
        batch: feat_batch.Batch,
        token_atoms_act: torch.Tensor | None = None,
        trunk_single_cond: torch.Tensor | None = None,
        trunk_pair_cond: torch.Tensor | None = None,
    ) -> AtomCrossAttEncoderOutput:
        """The fold's conditioning, then one step on it."""
        _check_presence(token_atoms_act, self.with_token_atoms_act, "token_atoms_act")
        state = self.prepare(batch, trunk_single_cond, trunk_pair_cond)
        return self.step(batch, token_atoms_act, state)

    def _pair_reference_features(
        self, pair: torch.Tensor, offsets: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Add the reference-offset features of each query/key pair (same conformer only) and the pair MLP."""
        d2 = torch.sum(torch.square(offsets), dim=-1)
        if self.atom_pair_distogram:
            # Classes from SQUARED distances against squared edges: a square
            # root would need an epsilon that pushes every self-pair (d = 0)
            # one class up.
            edges = self.atom_pair_edges.to(device=d2.device, dtype=d2.dtype)
            classes = (d2[..., None] > edges.square()).sum(-1)
            invalid_class = len(self.ATOM_PAIR_BINS) + 1
            classes = torch.where(valid, classes, classes.new_full((), invalid_class))
            dtype = self.embed_atom_pair_feat.weight.dtype
            feature = torch.cat(
                [
                    F.one_hot(classes, invalid_class + 1).to(dtype),
                    # Unmasked: validity has its own column.
                    (1.0 / (1.0 + d2))[..., None].to(dtype),
                    valid[..., None].to(dtype),
                ],
                dim=-1,
            )
            pair += self.embed_atom_pair_feat(feature)
            # Two layers, no rectifier in front, one residual.
            return pair + self.pair_mlp_2(torch.relu(self.pair_mlp_1(pair)))
        keep = valid[:, :, :, None]
        pair += self.embed_pair_offsets_1(offsets) * keep
        pair += self.embed_pair_distances_1(1.0 / (1 + d2[:, :, :, None])) * keep
        pair += self.embed_pair_offsets_valid(
            keep.to(dtype=self.embed_pair_offsets_valid.weight.dtype)
        )
        hidden = self.pair_mlp_2(torch.relu(self.pair_mlp_1(torch.relu(pair))))
        pair += self.pair_mlp_3(torch.relu(hidden))
        return pair

    def prepare(
        self,
        batch: feat_batch.Batch,
        trunk_single_cond: torch.Tensor | None = None,
        trunk_pair_cond: torch.Tensor | None = None,
    ) -> AtomFoldState:
        """Everything the encoder builds from the batch and the trunk (never the noisy coordinates).

        The atom conditioning, the atom-pair activations (trunk pair, reference
        offsets, MLP), the masks and the rotary tables are the same at every sampler
        step of a fold; the coordinates enter only through ``step``.
        """
        _check_presence(
            trunk_single_cond, self.with_trunk_single_cond, "trunk_single_cond"
        )
        _check_presence(trunk_pair_cond, self.with_trunk_pair_cond, "trunk_pair_cond")
        layout = batch.atom_cross_att
        ref = batch.ref_structure
        to_queries = layout.token_atoms_to_queries
        to_keys = layout.queries_to_keys

        atom_single, _ = self._per_atom_conditioning(batch)
        queries_cond = _gather(to_queries, atom_single, -3, -2)
        queries_mask = _gather(
            to_queries, batch.predicted_structure_info.atom_mask, -2, -1
        )
        # Before the trunk term (added in place below): the query start of a
        # family that queries on the atom features alone.
        query_base = queries_cond.clone()
        if trunk_single_cond is not None:
            trunk_single = cast(
                "torch.Tensor",
                self.embed_trunk_single_cond(
                    self.lnorm_trunk_single_cond(trunk_single_cond)
                ),
            )
            queries_cond += _gather(layout.tokens_to_queries, trunk_single, -2)
        if self.atom_cond_layer_norm is not None:
            # The parameter-free norm of the conditioning SUM: every (s + 1)
            # adaptive norm of the atom stacks scales off this vector, so
            # without it the atom representation runs away.
            queries_cond = self.atom_cond_layer_norm(queries_cond)
        if not self.spec.pre_trunk_atom_query:
            query_base = queries_cond
        keys_cond = _gather(to_keys, queries_cond, -3, -2)
        keys_mask = _gather(to_keys, queries_mask, -2, -1)

        pair = _outer_sum(
            self.single_to_pair_cond_row_1(torch.relu(queries_cond)),
            self.single_to_pair_cond_col_1(
                torch.relu(_gather(to_keys, queries_cond, -3, -2))
            ),
        )
        if trunk_pair_cond is not None:
            trunk_pair = cast(
                "torch.Tensor",
                self.embed_trunk_pair_cond(self.lnorm_trunk_pair_cond(trunk_pair_cond)),
            )
            to_atom_pairs = _trunk_pair_gather(
                layout.tokens_to_queries, layout.tokens_to_keys, trunk_pair.shape[0]
            )
            pair += _gather(to_atom_pairs, trunk_pair, -3, -2)

        q_pos = _gather(to_queries, ref.positions, -3, -2)
        q_uid = _gather(to_queries, ref.ref_space_uid, -2, -1)
        k_pos = _gather(to_keys, q_pos, -3, -2)
        k_uid = _gather(to_keys, q_uid, -2, -1)
        same_conformer = q_uid[:, :, None] == k_uid[:, None, :]
        pair = self._pair_reference_features(
            pair, q_pos[:, :, None, :] - k_pos[:, None, :, :], same_conformer
        )

        pair_mask = None
        if self.spec.same_conformer_atom_attention:
            # Real query/key atoms of one conformer: one token on a protein,
            # the whole molecule on a ligand.
            pair_mask = (
                same_conformer
                & queries_mask[..., :, None].to(torch.bool)
                & keys_mask[..., None, :].to(torch.bool)
            )
        rope_q = rope_k = None
        if self.spec.atom_rope is not None:
            head_dim: int = self.atom_transformer_encoder.key_dim_per_head  # pyright: ignore[reportAssignmentType]
            rope_q = build_atom_rope(q_pos, q_uid, head_dim, self.spec.atom_rope)
            rope_k = build_atom_rope(k_pos, k_uid, head_dim, self.spec.atom_rope)
        if self.spec.atom_window_half is not None:
            pair_mask = sliding_window_mask(
                queries_mask, keys_mask, to_keys, self.spec.atom_window_half
            )

        subsets, queries, _ = queries_cond.shape[-3:]
        engine_pair = pair.reshape(1, subsets, queries, -1, pair.shape[-1])
        engine_key_mask = (queries_mask > 0).reshape(1, subsets * queries)
        engine_uid = (
            q_uid.reshape(subsets * queries)
            if self.spec.same_conformer_atom_attention
            else None
        )
        engine_even = None
        if subsets % 2:
            engine_even = (
                F.pad(engine_pair, (0, 0, 0, 0, 0, 0, 0, 1)),
                F.pad(engine_key_mask, (0, queries)),
                None
                if engine_uid is None
                else F.pad(engine_uid, (0, queries), value=-1),
            )
        return AtomFoldState(
            engine_pair=engine_pair,
            engine_key_mask=engine_key_mask,
            engine_uid=engine_uid,
            engine_even=engine_even,
            query_base=query_base,
            queries_mask=queries_mask,
            queries_single_cond=queries_cond,
            keys_mask=keys_mask,
            keys_single_cond=keys_cond,
            pair_cond=pair,
            pair_mask=pair_mask,
            rope_q=rope_q,
            rope_k=rope_k,
        )

    def _pool(self, batch: feat_batch.Batch, queries_act: torch.Tensor) -> torch.Tensor:
        """Token activation: masked mean over each token's atoms of relu(atoms)."""
        layout = batch.atom_cross_att
        atom_mask = batch.predicted_structure_info.atom_mask
        if getattr(self, "foldjet_sampler_ops", True):
            pooled = _pool_engine(queries_act, layout.queries_to_token_atoms, atom_mask)
            if pooled is not None:
                return pooled
        per_token = _gather(layout.queries_to_token_atoms, queries_act, -3, -2)
        lead = (1,) * (per_token.ndim - atom_mask.ndim - 1)
        # The fp32 denominator may promote bf16 features; the token stream
        # keeps the feature dtype.
        return utils.mask_mean(
            atom_mask.reshape((*lead, *atom_mask.shape, 1)),
            torch.relu(per_token),
            dim=-2,
        ).to(per_token.dtype)

    def step(
        self,
        batch: feat_batch.Batch,
        token_atoms_act: torch.Tensor | None,
        state: AtomFoldState,
    ) -> AtomCrossAttEncoderOutput:
        """One encoder evaluation on the fold's ``state``."""
        layout = batch.atom_cross_att
        if token_atoms_act is None:
            queries_act = state.query_base.clone()
        else:
            queries_act = self.atom_positions_to_features(
                _gather(layout.token_atoms_to_queries, token_atoms_act, -3, -2)
            )
            if self.spec.atom_chiral_features:
                queries_act = queries_act + self._chiral_features(
                    batch, token_atoms_act
                )
            queries_act *= _like(state.queries_mask, queries_act)[..., None]
            queries_act += state.query_base

        extra = (
            {}
            if state.hoisted is None or state.hoisted[0] is None
            else {"hoisted": state.hoisted[0]}
        )
        queries_act = self.atom_transformer_encoder(
            queries_act=queries_act,
            queries_mask=state.queries_mask,
            queries_to_keys=layout.queries_to_keys,
            keys_mask=state.keys_mask,
            queries_single_cond=state.queries_single_cond,
            keys_single_cond=state.keys_single_cond,
            pair_cond=state.pair_cond,
            pair_mask=state.pair_mask,
            rope_q=state.rope_q,
            rope_k=state.rope_k,
            engine_inputs=(
                state.engine_pair,
                state.engine_key_mask,
                state.engine_uid,
                state.engine_even,
            ),
            **extra,
        )
        queries_act = _mask_atoms(queries_act, state.queries_mask)
        skip = queries_act.clone()
        token_act = self._pool(batch, self.project_atom_features_for_aggr(queries_act))
        return AtomCrossAttEncoderOutput(
            token_act=token_act,
            skip_connection=skip,
            queries_mask=state.queries_mask,
            queries_single_cond=state.queries_single_cond,
            keys_mask=state.keys_mask,
            keys_single_cond=state.keys_single_cond,
            pair_cond=state.pair_cond,
            pair_mask=state.pair_mask,
            rope_q=state.rope_q,
            rope_k=state.rope_k,
            engine_pair=state.engine_pair,
            engine_key_mask=state.engine_key_mask,
            engine_uid=state.engine_uid,
            engine_even=state.engine_even,
            hoisted_decoder=None if state.hoisted is None else state.hoisted[1],
        )


class AtomCrossAttDecoder(nn.Module):
    """Tokens -> atom position updates (AF3 paper, Alg. 6): broadcast, encoder skip, atom transformer."""

    def __init__(self, spec: DenseSpec = ALPHAFOLD3) -> None:
        super().__init__()
        self.per_atom_channels = _ATOM_WIDTH
        self.project_token_features_for_broadcast = nn.Linear(
            _TOKEN_IN, _ATOM_WIDTH, bias=False
        )
        self.atom_transformer_decoder = _atom_transformer(spec, _ATOM_WIDTH)
        # An extra affine norm over the encoder's atom conditioning (AF3 reads
        # the encoder's as it is).
        self.post_atom_cond_layer_norm = (
            engine_modules.layer_norm(_ATOM_WIDTH, bias=True)
            if spec.post_atom_cond_norm
            else None
        )
        self.atom_features_layer_norm = engine_modules.layer_norm(
            _ATOM_WIDTH, bias="atom_features_layer_norm" in spec.affine_norms
        )
        self.atom_features_to_position_update = nn.Linear(_ATOM_WIDTH, 3, bias=False)

    def _conditioning(self, enc: AtomCrossAttEncoderOutput):
        """``(queries cond, keys cond, transformer kwargs)`` of the decoder stack."""
        if enc.hoisted_decoder is not None:
            q_cond, k_cond, projections = enc.hoisted_decoder
            return (
                q_cond,
                k_cond,
                {} if projections is None else {"hoisted": projections},
            )
        norm = self.post_atom_cond_layer_norm
        if norm is None:
            return enc.queries_single_cond, enc.keys_single_cond, {}
        return norm(enc.queries_single_cond), norm(enc.keys_single_cond), {}

    def forward(
        self,
        batch: feat_batch.Batch,
        token_act: torch.Tensor,  # (num_tokens, ch)
        enc: AtomCrossAttEncoderOutput,
    ) -> torch.Tensor:
        """Per-atom position updates in the token-atoms layout."""
        layout = batch.atom_cross_att
        token_act = self.project_token_features_for_broadcast(token_act)
        tokens, atoms_per_token = layout.queries_to_token_atoms.shape
        if torch.is_grad_enabled():
            per_atom = torch.broadcast_to(
                token_act[..., :, None, :],
                (*token_act.shape[:-2], tokens, atoms_per_token, _ATOM_WIDTH),
            )
            queries_act = _gather(layout.token_atoms_to_queries, per_atom, -3, -2)
            queries_act = queries_act + enc.skip_connection
        else:
            # The same values without the broadcast [tokens, atoms per token] copy: a
            # query's slot holds its token's row, so gather the token rows directly
            # (source index // atoms per token), then zero the padding slots.
            info = layout.token_atoms_to_queries
            lead = (slice(None),) * (token_act.ndim - 2)
            queries_act = token_act[(*lead, info.gather_idxs // atoms_per_token)]
            queries_act *= _like(info.gather_mask, queries_act)[..., None]
            queries_act = queries_act.add_(enc.skip_connection)
        queries_act = _mask_atoms(queries_act, enc.queries_mask)
        q_cond, k_cond, extra = self._conditioning(enc)
        queries_act = self.atom_transformer_decoder(
            queries_act=queries_act,
            queries_mask=enc.queries_mask,
            queries_to_keys=layout.queries_to_keys,
            keys_mask=enc.keys_mask,
            pair_mask=enc.pair_mask,
            engine_inputs=(
                enc.engine_pair,
                enc.engine_key_mask,
                enc.engine_uid,
                enc.engine_even,
            ),
            queries_single_cond=q_cond,
            keys_single_cond=k_cond,
            pair_cond=enc.pair_cond,
            # The encoder's rotation tables: both are gathers of one atom list.
            rope_q=enc.rope_q,
            rope_k=enc.rope_k,
            **extra,
        )
        queries_act = _mask_atoms(queries_act, enc.queries_mask)
        update = self.atom_features_to_position_update(
            self.atom_features_layer_norm(queries_act)
        )
        return _gather(layout.queries_to_token_atoms, update, -3, -2)
