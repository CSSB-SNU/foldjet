"""Template embedder: per-template pair features through a small pair stack, averaged.

For each template the input pair features are (in the order of the
``template_pair_embedding_<i>`` projections, which the checkpoints fix):

0. a 39-class distogram of the pseudo-beta atoms, 1. its pair mask,
2. / 3. the template residue types one-hot along rows / columns,
4. - 6. the unit vector from residue i's backbone frame to residue j's origin,
7. the backbone-frame pair mask, 8. the (normalised) query pair embedding.

The nine projections are summed, run through the pair-stack blocks and a final
norm; the templates are then averaged and projected to the pair channel.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn

from foldjet.data.constants import residue_names
from foldjet.data.features import dense as features
from foldjet.data.features import dense_protein
from foldjet.models.modules.dense import confidence as scoring
from foldjet.models.modules.dense.spec import ALPHAFOLD3, DenseSpec
from foldjet.models.modules.engine import graph as engine_graph
from foldjet.models.modules.engine import modules as engine_modules
from foldjet.runtime.utils.device_constants import on_device

type _Vec = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def template_embedding_mean(
    count: int,
    *,
    embed: Callable[[int], torch.Tensor],
    empty: torch.Tensor,
    project: Callable[[torch.Tensor], torch.Tensor],
    eps: float = 1e-7,
    present: Callable[[int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Aggregate model-specific template features after their shared pair stack.

    Sequential accumulation preserves the released BF16 reduction order. The empty tensor supplies shape/device/dtype when there are no
    templates.

    ``present`` makes the divisor the number of slots that carry a template rather than the number of slots. The two agree on a fully
    populated input and differ by the padding factor on any other, which is a rescaling of the whole term and not a small one. It returns a
    0-d boolean tensor and the count stays on the device: a host read would break a CUDA-graph capture.
    """
    if count < 0:
        raise ValueError("Template count cannot be negative")
    total = empty
    filled = torch.zeros((), device=empty.device)
    for index in range(count):
        total = total + embed(index)
        if present is not None:
            filled = filled + present(index)
    divisor = filled.clamp_min(1.0) if present is not None else count + eps
    return project(torch.relu(total / divisor))


@dataclass
class DistogramFeaturesConfig:
    """Distance classes of the template / head distogram features.

    ``num_bins`` classes whose lower edges run linearly from ``min_bin`` to
    ``max_bin`` angstrom; the last class is open-ended.
    """

    min_bin: float = 3.25
    max_bin: float = 50.75
    num_bins: int = 39


def dgram_from_positions(
    positions: torch.Tensor, config: DistogramFeaturesConfig
) -> torch.Tensor:
    """One-hot distance class [..., N, N, num_bins] of every pair of points [..., N, 3].

    Compared on squared distances: class k holds lower_k^2 < d^2 < lower_{k+1}^2,
    and the last class has an upper edge of 1e8.
    """
    lower = torch.linspace(
        config.min_bin, config.max_bin, config.num_bins, device=positions.device
    ).square()
    upper = torch.cat([lower[1:], lower.new_full((1,), 1e8)])
    delta = positions[..., :, None, :] - positions[..., None, :, :]
    d2 = delta.square().sum(dim=-1, keepdim=True)
    return (d2 > lower).float() * (d2 < upper).float()


def _dot(u: _Vec, v: _Vec) -> torch.Tensor:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _unit(u: _Vec, eps: float = 1e-6) -> _Vec:
    sq = _dot(u, u)
    length = torch.maximum(sq, torch.full_like(sq, eps * eps)).sqrt()
    return (u[0] / length, u[1] / length, u[2] / length)


def _sub(u: _Vec, v: _Vec) -> _Vec:
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def _axpy(u: _Vec, scale: torch.Tensor, v: _Vec) -> _Vec:
    """u - scale * v."""
    return (u[0] - v[0] * scale, u[1] - v[1] * scale, u[2] - v[2] * scale)


def _cross(u: _Vec, v: _Vec) -> _Vec:
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def backbone_frame_directions(
    positions: torch.Tensor, mask: torch.Tensor, aatype: torch.Tensor
) -> tuple[_Vec, torch.Tensor]:
    """Unit vectors [N, N] x3 from each residue's backbone frame to every residue's CA.

    The frame of residue i has its origin at CA, its x axis along CA->C and its
    xy plane through N (Gram-Schmidt); the vector to residue j is CA_j expressed
    in that frame, normalised. Also returns the frame mask [N] (C, CA and N all
    present, float). ``positions`` [N, 24, 3] and ``mask`` [N, 24] are dense.
    """
    table = on_device(dense_protein.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX, aatype.device)
    slots = table.long()[aatype.long()][:, 0]  # [N, 3]: dense slots of C, CA, N

    def pick(values: torch.Tensor, k: int) -> torch.Tensor:
        return torch.gather(values, 1, slots[:, k : k + 1]).squeeze(1)

    frame_mask = pick(mask, 2) * pick(mask, 1) * pick(mask, 0)
    xyz = [positions[..., axis] for axis in range(3)]
    c_atom, ca_atom, n_atom = (tuple(pick(coord, k) for coord in xyz) for k in range(3))

    e0 = _unit(_sub(c_atom, ca_atom))
    to_n = _sub(n_atom, ca_atom)
    e1 = _unit(_axpy(to_n, _dot(to_n, e0), e0))
    e2 = _cross(e0, e1)

    # Frame i's rotation is the matrix with columns e0, e1, e2; its inverse is the
    # transpose. CA_j in frame i is R_i^T CA_j + R_i^T (-CA_i).
    rows = tuple(
        tuple(axis[comp][:, None] for comp in range(3)) for axis in (e0, e1, e2)
    )
    origin = tuple(-c[:, None] for c in ca_atom)
    shift = tuple(_dot(row, origin) for row in rows)
    local = tuple(_dot(row, ca_atom) + s for row, s in zip(rows, shift, strict=True))
    return _unit(local), frame_mask.float()


class TemplateEmbedding(nn.Module):
    """Average of the per-template embeddings, projected to the pair channel."""

    def __init__(self, spec: DenseSpec = ALPHAFOLD3) -> None:
        super().__init__()
        self.pair_channel = spec.pair_channel
        self.num_channels = spec.template_channel
        self.present_denominator = spec.template_present_denominator
        self.single_template_embedding = SingleTemplateEmbedding(spec)
        self.output_linear = nn.Linear(self.num_channels, self.pair_channel, bias=False)

    def forward(
        self,
        query_embedding: torch.Tensor,
        templates: features.Templates,
        padding_mask_2d: torch.Tensor,
        multichain_mask_2d: torch.Tensor,
    ) -> torch.Tensor:
        """Pair update [N, N, pair_channel] from all template slots."""
        single = self.single_template_embedding
        count = templates.aatype.shape[0]
        if count > 1 and single.supports_batch():
            # One pair-stack call for all slots; the slots are still summed one by one below.
            stacked = single.forward_batch(
                query_embedding, templates, count, padding_mask_2d, multichain_mask_2d
            )

            def embed(index: int) -> torch.Tensor:
                return stacked[index]

        else:

            def embed(index: int) -> torch.Tensor:
                return single(
                    query_embedding,
                    templates[index],
                    padding_mask_2d,
                    multichain_mask_2d,
                )

        present = None
        if self.present_denominator:

            def present(index: int) -> torch.Tensor:
                return templates.atom_mask[index].any()

        return template_embedding_mean(
            count,
            embed=embed,
            empty=query_embedding.new_zeros(
                *query_embedding.shape[:-1], self.num_channels
            ),
            project=self.output_linear,
            present=present,
        )


class SingleTemplateEmbedding(nn.Module):
    """Pair features of one template through the template pair stack."""

    # Input width of each feature projection, in feature order (see module docstring).
    _FEATURE_WIDTHS = (39, 1, 31, 31, 1, 1, 1, 1, None)

    def __init__(self, spec: DenseSpec = ALPHAFOLD3) -> None:
        super().__init__()
        self.spec = spec
        self.num_channels = spec.template_channel
        self.template_stack_num_layer = 2
        self.dgram_features_config = DistogramFeaturesConfig()

        self.query_embedding_norm = engine_modules.layer_norm(spec.pair_channel)
        self.template_feature_bias = (
            nn.Parameter(torch.zeros(self.num_channels))
            if spec.template_feature_bias
            else None
        )
        for i, width in enumerate(self._FEATURE_WIDTHS):
            self.add_module(
                f"template_pair_embedding_{i}",
                nn.Linear(width or spec.pair_channel, self.num_channels, bias=False),
            )
        self.template_embedding_iteration = nn.ModuleList(
            [self._block(spec) for _ in range(self.template_stack_num_layer)]
        )
        self.output_layer_norm = engine_modules.layer_norm(self.num_channels)

    def _block(self, spec: DenseSpec) -> nn.Module:
        """One pair-stack block of the template embedder."""
        return engine_graph.make_pairformer_block(
            spec,
            d_pair=self.num_channels,
            n_head_pair=spec.template_heads or spec.pair_heads,
            qkv_dim=spec.template_qkv_dim,
            transition_n=2,
            batched="template",
        )

    def _masked_class_distogram(
        self, positions: torch.Tensor, covered: torch.Tensor
    ) -> torch.Tensor:
        """Distance classes whose last is reserved for an uncovered pair (exact mode).

        AF3 instead multiplies its distogram by the coverage mask, feeding an
        all-zero row there, so its top class is never once activated.
        """
        config = self.dgram_features_config
        classes = config.num_bins - 1
        edges = torch.linspace(
            config.min_bin, config.max_bin, classes - 1, device=positions.device
        )
        distance = (
            (positions[:, None] - positions[None]).square().sum(-1) + 1e-10
        ).sqrt()
        index = (distance[..., None] > edges).sum(-1)
        index = torch.where(covered.bool(), index, classes)
        return torch.nn.functional.one_hot(index, classes + 1)

    def _restype_one_hot(
        self, aatype: torch.Tensor, coverage: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """One-hot the template restypes, gapping uncovered ones in exact mode.

        Telling the embedder a residue identity for a position with no
        structure is a different input from saying there is none.
        """
        if self.spec.template_gap_uncovered:
            gap = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP.index("-")
            aatype = torch.where(coverage.sum(-1) > 0, aatype, aatype.new_full((), gap))
        return torch.nn.functional.one_hot(
            aatype.to(dtype=torch.int64),
            residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP,
        ).to(dtype=dtype)

    def _feature_list(
        self,
        query_embedding: torch.Tensor,
        templates: features.Templates,
        multichain_mask_2d: torch.Tensor,
    ) -> list[torch.Tensor]:
        """The nine pair features of one template, each with a trailing channel axis."""
        dtype = query_embedding.dtype
        atom_mask = templates.atom_mask
        positions = templates.atom_positions
        # In place, as the release did: the masked positions are what every
        # later reader of this template slot sees.
        positions *= atom_mask[..., None]

        beta, beta_mask = scoring.pseudo_beta_fn(templates.aatype, positions, atom_mask)
        beta_pair = beta_mask[:, None] * beta_mask[None, :]
        beta_pair *= multichain_mask_2d
        if self.spec.template_mask_class:
            dgram = self._masked_class_distogram(beta, beta_pair).to(dtype=dtype)
        else:
            dgram = dgram_from_positions(beta, self.dgram_features_config)
            dgram *= beta_pair[..., None]
            dgram = dgram.to(dtype=dtype)
        beta_pair = beta_pair.to(dtype=dtype)
        if self.spec.template_coverage_mask:
            # Kept for the aggregation: each template's normalised embedding is
            # multiplied by its own coverage before the sum. Not a no-op, because
            # the norm has a bias, so a pair the template does not cover is
            # NONZERO after it.
            self._coverage_2d = beta_pair

        restype = self._restype_one_hot(templates.aatype, atom_mask, dtype)

        direction, frame_mask = backbone_frame_directions(
            positions, atom_mask, templates.aatype
        )
        frame_mask = frame_mask.to(dtype=dtype)
        frame_pair = frame_mask[:, None] * frame_mask[None, :]
        frame_pair *= multichain_mask_2d
        direction = [d.to(dtype=dtype) * frame_pair for d in direction]

        return [
            dgram,
            beta_pair[..., None],
            restype[None, :, :],
            restype[:, None, :],
            *(d[..., None] for d in direction),
            frame_pair[..., None],
            self.query_embedding_norm(query_embedding),
        ]

    def construct_input(
        self,
        query_embedding: torch.Tensor,
        templates: features.Templates,
        multichain_mask_2d: torch.Tensor,
    ) -> torch.Tensor:
        """Sum of the nine projected pair features of one template [N, N, C]."""
        act = None
        for i, x in enumerate(
            self._feature_list(query_embedding, templates, multichain_mask_2d)
        ):
            term = self.get_submodule(f"template_pair_embedding_{i}")(x)
            if act is None:
                act = term
            else:
                act += term
        if act is None:
            raise TypeError("Template embedding requires at least one feature")
        if self.template_feature_bias is not None:
            # A fused feature projection's bias; nine bias-free Linears summed
            # cannot express it, so it is added once here.
            act = act + self.template_feature_bias
        return act

    def supports_batch(self) -> bool:
        """Whether every pair-stack block takes the template slots as one batch."""
        return len(self.template_embedding_iteration) > 0 and all(
            getattr(block, "supports_template_batch", False)
            for block in self.template_embedding_iteration
        )

    def _stack_and_norm(
        self,
        act: torch.Tensor,
        padding_mask_2d: torch.Tensor,
        coverage: torch.Tensor | None,
    ) -> torch.Tensor:
        for block in self.template_embedding_iteration:
            act = engine_graph.run_block(block, act, padding_mask_2d)
        act = self.output_layer_norm(act)
        if coverage is not None:
            act = act * coverage[..., None].to(act.dtype)
        return act

    def forward_batch(
        self,
        query_embedding: torch.Tensor,
        templates: features.Templates,
        count: int,
        padding_mask_2d: torch.Tensor,
        multichain_mask_2d: torch.Tensor,
    ) -> torch.Tensor:
        """``[count, N, N, C]``: every template slot through the pair stack as one batch.

        Each slot's input is built on its own (it reads the slot's features), the stack runs once
        over all slots, and the output norm and coverage mask are applied per slot. Slot ``i`` of
        the result is the result of ``forward`` on slot ``i``.
        """
        # Each slot's input is written straight into the batch: a list of the slots followed by
        # torch.stack held every slot twice (the list stays alive until return) while the pair
        # stack ran on the batch.
        act: torch.Tensor | None = None
        coverage = []
        for index in range(count):
            slot = self.construct_input(
                query_embedding, templates[index], multichain_mask_2d
            )
            if act is None:
                act = slot.new_empty((count, *slot.shape))
            act[index] = slot
            del slot
            if self.spec.template_coverage_mask:
                coverage.append(self._coverage_2d)
        if act is None:
            raise ValueError("forward_batch needs at least one template slot")
        return self._stack_and_norm(
            act, padding_mask_2d, torch.stack(coverage) if coverage else None
        )

    def forward(
        self,
        query_embedding: torch.Tensor,
        templates: features.Templates,
        padding_mask_2d: torch.Tensor,
        multichain_mask_2d: torch.Tensor,
    ) -> torch.Tensor:
        """Embedding [N, N, C] of one template slot."""
        act = self.construct_input(query_embedding, templates, multichain_mask_2d)
        coverage = self._coverage_2d if self.spec.template_coverage_mask else None
        return self._stack_and_norm(act, padding_mask_2d, coverage)
