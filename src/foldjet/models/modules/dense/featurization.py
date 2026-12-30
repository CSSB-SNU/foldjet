"""Input features of the dense trunk: MSA, target and relative-position encodings.

The trunk's input projections read these in a fixed channel order (the checkpoints
fix it); each builder below documents its order.
"""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from foldjet.data.constants import residue_names
from foldjet.data.features import dense as features
from foldjet.data.features import dense_batch as feat_batch
from foldjet.models.modules.dense import utils


def gumbel_noise(
    shape: Sequence[int],
    device: torch.device,
    eps: float = 1e-6,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Standard Gumbel samples ``-log(eps - log(u + eps))`` with ``u ~ U[0, 1)`` (float32)."""
    u = torch.rand(shape, dtype=torch.float32, device=device, generator=generator)
    return -torch.log(eps - torch.log(u + eps))


def gumbel_argsort_sample_idx(
    logits: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """A random ordering of the last axis, drawn with weights ``exp(logits)``.

    Sorting ``logits + Gumbel noise`` in descending order draws the items one by
    one without replacement, each with probability proportional to its weight.
    """
    perturbed = logits + gumbel_noise(
        logits.shape, device=logits.device, generator=generator
    )
    return torch.argsort(perturbed, dim=-1, descending=True)


#: Chains the vendor's paired-row feature distinguishes; more than any complex
#: this runs on.
_PAIRED_CHAIN_BOUND = 16
#: Database labels of the vendor's MSA source feature: the query row, then the
#: rest. A row from a third source is not distinguishable to us.
_MSA_SOURCE_CLASSES = 6
_MSA_SOURCE_QUERY = 4
_MSA_SOURCE_OTHER = 2


def _deletion_channels(deletions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(has a deletion, 2/pi * arctan(count / 3)), each with a trailing channel axis."""
    present = deletions.clamp(0.0, 1.0)
    scaled = torch.arctan(deletions / 3.0) * (2.0 / torch.pi)
    return present[..., None], scaled[..., None]


def create_msa_feat(
    msa: features.MSA,
    layout: str = "af3",
    is_ligand: torch.Tensor | None = None,
    asym_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-row, per-token MSA features in the channel order the weights expect.

    ``af3``: residue one-hot (polymer classes + 1 mask class), has-deletion,
    deletion value. ``chai1``: see the comments below.
    """
    classes = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP + 1
    rows = msa.rows.to(dtype=torch.int64)
    if layout == "chai1" and is_ligand is not None:
        # A non-polymer token has no MSA, and the vendor does not mark it as a
        # gap: its QUERY row carries the unknown residue and every other row the
        # mask class, where AF3 puts a gap on all of them.
        unknown = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP.index(
            residue_names.UNK
        )
        mask_class = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
        ligand = is_ligand.to(torch.bool)[None, :]
        query = torch.arange(rows.shape[0], device=rows.device)[:, None] == 0
        rows = torch.where(ligand, torch.where(query, unknown, mask_class), rows)
    residue = F.one_hot(rows, classes)
    has_deletion, deletion_value = _deletion_channels(msa.deletion_matrix)

    if layout != "chai1":
        return torch.cat([residue, has_deletion, deletion_value], dim=-1)

    # Alphabetical feature order, and deletion VALUE precedes HAS-deletion --
    # the opposite of AF3's.
    dtype = residue.dtype
    depth, tokens = residue.shape[:2]
    if asym_id is not None:
        # A row is paired exactly when it covers tokens of more than one chain,
        # which is what pairing means. Zero throughout for a monomer.
        chains = F.one_hot(
            asym_id.to(torch.int64).clamp(0, _PAIRED_CHAIN_BOUND - 1),
            _PAIRED_CHAIN_BOUND,
        ).to(torch.float32)
        covers = msa.mask.to(torch.float32) @ chains > 0
        paired = (covers.sum(-1) > 1).to(dtype)
        is_paired = paired[:, None, None].expand(depth, tokens, 1)
    else:
        is_paired = residue.new_zeros((depth, tokens, 1))
    source = torch.where(
        torch.arange(depth, device=rows.device) == 0,
        _MSA_SOURCE_QUERY,
        _MSA_SOURCE_OTHER,
    )
    source = F.one_hot(source, _MSA_SOURCE_CLASSES).to(dtype)
    source = source[:, None, :].expand(depth, tokens, _MSA_SOURCE_CLASSES)
    return torch.cat([is_paired, source, deletion_value, has_deletion, residue], dim=-1)


def truncate_msa_batch(msa: features.MSA, num_msa: int) -> features.MSA:
    """The first ``num_msa`` rows of the alignment."""
    return msa.index_msa_rows(
        torch.arange(num_msa, device=msa.rows.device, dtype=torch.int64)
    )


def create_target_feat(
    batch: feat_batch.Batch,
    append_per_atom_features: bool,
) -> torch.Tensor:
    """Per-token target features, in channel order.

    Residue-type one-hot (31), MSA profile (31), mean deletion (1); with
    ``append_per_atom_features`` also the mean element one-hot of the token's
    reference atoms (128), the flattened reference positions and the reference
    atom mask.
    """
    tokens = batch.token_features
    parts = [
        F.one_hot(
            tokens.aatype.to(dtype=torch.int64),
            residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP,
        ),
        batch.msa.profile,
        batch.msa.deletion_mean[..., None],
    ]
    if append_per_atom_features:
        ref = batch.ref_structure
        elements = F.one_hot(ref.element, 128)
        parts.append(utils.mask_mean(ref.mask[..., None], elements, dim=-2, eps=1e-6))
        parts.append(ref.positions.reshape(ref.positions.shape[0], -1))
        parts.append(ref.mask)
    return torch.cat(parts, dim=-1)


def create_relative_encoding(
    seq_features: features.TokenFeatures,
    max_relative_idx: int,
    max_relative_chain: int,
    *,
    chain_bucket_on_same_chain: bool = False,
    dtype: torch.dtype | None = None,
    rows: slice | None = None,
) -> torch.Tensor:
    """Pair features from token positions and chain bookkeeping, in channel order.

    1. residue offset i - j, clipped to [-r, r], one class per offset plus one for
       "different chain" (2r + 2 classes, r = ``max_relative_idx``);
    2. token offset, clipped likewise, with the extra class for "not the same
       residue of the same chain";
    3. same entity (1 channel);
    4. copy offset sym_i - sym_j clipped to [-c, c] (c = ``max_relative_chain``),
       with the extra class for "different entity" (2c + 2 classes).

    ``dtype`` is the dtype of the result (int64 when None). The 0/1 values are the
    same either way; a caller that casts the result anyway asks for the dtype here and
    never builds the int64 one-hot (8 bytes per entry, ``[N, N, 139]``).

    ``rows`` (a slice of the left token axis) returns only those rows of the result: row i of the band is row ``rows.start + i`` of the
    whole, bit for bit (every entry is a function of one token pair).
    """

    def one_hot(index: torch.Tensor, classes: int) -> torch.Tensor:
        if dtype is None:
            return F.one_hot(index.to(dtype=torch.int64), classes)
        axis = torch.arange(classes, device=index.device, dtype=torch.int64)
        return (index.to(dtype=torch.int64)[..., None] == axis).to(dtype)

    def pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(row values [n, 1], column values [1, N])."""
        return (x if rows is None else x[rows])[:, None], x[None, :]

    def bucket(delta: torch.Tensor, keep: torch.Tensor, bound: int) -> torch.Tensor:
        """``delta`` clipped to [-bound, bound] and shifted to a class; ``2 bound + 1`` where not ``keep``."""
        clipped = torch.clip(delta + bound, min=0, max=2 * bound)
        return torch.where(keep, clipped, (2 * bound + 1) * torch.ones_like(clipped))

    chain_i, chain_j = pair(seq_features.asym_id)
    res_i, res_j = pair(seq_features.residue_index)
    tok_i, tok_j = pair(seq_features.token_index)
    ent_i, ent_j = pair(seq_features.entity_id)
    sym_i, sym_j = pair(seq_features.sym_id)

    same_chain = chain_i == chain_j
    same_entity = ent_i == ent_j
    r, c = max_relative_idx, max_relative_chain

    residue_class = one_hot(bucket(res_i - res_j, same_chain, r), 2 * r + 2)
    same_residue = same_chain & (res_i == res_j)
    token_class = one_hot(bucket(tok_i - tok_j, same_residue, r), 2 * r + 2)
    entity_channel = same_entity.to(dtype=residue_class.dtype)[..., None]

    if chain_bucket_on_same_chain:
        # Keyed on same-CHAIN, sending the MATCH to the pad class, where AF3
        # keys on same-ENTITY and sends the MISMATCH there. On a MONOMER this
        # flips every pair: same-chain is universally true, so one convention
        # makes the whole one-hot the pad class and the other the zero-offset
        # class -- a different constant column into a trained projection.
        copy_index = bucket(sym_i - sym_j, ~same_chain, c)
    else:
        copy_index = bucket(sym_i - sym_j, same_entity, c)
    copy_class = one_hot(copy_index, 2 * c + 2)

    return torch.cat([residue_class, token_class, entity_channel, copy_class], dim=-1)


def shuffle_msa(msa: features.MSA) -> features.MSA:
    """The alignment rows in a random order; empty (fully masked) rows go last."""
    has_any = torch.clip(torch.sum(msa.mask, dim=-1), 0.0, 1.0)
    return msa.index_msa_rows(gumbel_argsort_sample_idx((has_any - 1.0) * 1e6))


def subsample_msa_keep_query(msa: features.MSA, num_msa: int) -> features.MSA:
    """Subsample to ``num_msa`` rows KEEPING THE QUERY at row 0, in a3m order.

    AF3's shuffle-then-truncate is a different function. Its gumbel shuffle
    ranks EVERY row including row 0, so the query lands somewhere random and the
    truncation drops it outright with probability 1 - num_msa/depth -- about
    half the time on a 2145-row alignment at depth 1024. A trunk handed an
    alignment with no query in it folds WORSE the moment it is given a real one,
    which is how this was found.

    Depth one is the case that hides it: a self-MSA has nothing to shuffle and
    nothing to drop, so every gate that folds from a single sequence agrees.
    """
    logits = (torch.clip(torch.sum(msa.mask, dim=-1), 0.0, 1.0) - 1.0) * 1e6
    # Row 0 is taken explicitly, so it must not also be drawn into the tail:
    # the query would occupy two slots and one real sequence would be lost.
    # Pushing it below the padded rows is enough, since padding sits at -1e6
    # and only the first num_msa - 1 draws are used.
    logits = logits.clone()
    logits[0] -= 2e6
    order = gumbel_argsort_sample_idx(logits)
    index = torch.concatenate([order.new_zeros(1), order[: num_msa - 1]])
    # Sorted, as the vendor sorts: an a3m is ordered by similarity to the
    # query, so its row order is information and a permutation of it is a
    # different input to any module that is not row-equivariant.
    return msa.index_msa_rows(torch.sort(index).values)


def chai_relative_encoding(
    token_features: features.TokenFeatures, dtype: torch.dtype
) -> torch.Tensor:
    """Two separation one-hots, the vendor's own, in place of AF3's four blocks.

    Sequence separation is a searchsorted over bins -32..32, which collapses to
    ``clip(rel + 33, 0, 65)`` -- so +32 and anything beyond SHARE the top class --
    with a class of its own for an inter-chain pair. Token separation is over the
    TOKEN index rather than the residue index, and takes that same out-of-range
    class wherever the pair is not in one residue of one chain, so on a plain
    protein everything off the diagonal lands there.

    Then the chain and entity relations, which only a complex exercises:
    AF-Multimer's relative chain (six classes: the copy offset within one entity,
    clipped to +-2, and one class for a pair across entities) and the sign of
    the entity offset (three). They were once folded into the bias at their
    single-chain values, so every pair across chains read as one inside a
    chain -- exact on one protein chain, wrong on every complex.

    The rest of the vendor's token-pair stream (restraints, docking) is constant
    for a fold and the converter folds it into this projection's bias.
    """
    classes = 67
    outside = classes - 1
    residue = token_features.residue_index.to(torch.int64)
    token = token_features.token_index.to(torch.int64)
    same_chain = token_features.asym_id[:, None] == token_features.asym_id[None, :]

    separation = torch.clamp(residue[:, None] - residue[None, :] + 33, 0, 65)
    separation = torch.where(same_chain, separation, outside)

    same_residue = (residue[:, None] == residue[None, :]) & same_chain
    token_separation = torch.clamp(token[:, None] - token[None, :] + 32, 0, 65)
    token_separation = torch.where(same_residue, token_separation, outside)

    entity = token_features.entity_id.to(torch.int64)
    same_entity = entity[:, None] == entity[None, :]
    sym = token_features.sym_id.to(torch.int64)
    chain_offset = torch.clamp(sym[:, None] - sym[None, :] + 2, 0, 4)
    chain_offset = torch.where(same_entity, chain_offset, 5)
    entity_order = torch.clamp(entity[:, None] - entity[None, :] + 1, 0, 2)

    return torch.cat(
        [
            F.one_hot(separation, classes),
            F.one_hot(token_separation, classes),
            F.one_hot(chain_offset, 6),
            F.one_hot(entity_order, 3),
        ],
        dim=-1,
    ).to(dtype)


#: AF3's polymer classes: 20 residues, UNK, the gap, then the nucleic acids.
_AF3_POLYMER_CLASSES = 31
#: ESMFold2's: slot 0 unused, 1 the gap, 2..22 the residues and UNK, 23..26 the
#: ribonucleotides, 27 the unknown one, 28..31 the deoxyribonucleotides, 32 the
#: unknown deoxyribonucleotide AF3's block does not carry.
_ESM_POLYMER_CLASSES = 33
#: AF3's nucleic block reads A G C U DA DG DC DT N (classes 22..30); ESMFold2's
#: reads A G C U N DA DG DC DT. This is AF3's order re-laid in ESMFold2's, as
#: indices into AF3's classes. Taken in AF3's order instead, every DNA base
#: reads as the class below it (DA as N, DG as DA, ...) and 1A1K's duplex
#: folded 9.9 A from the release's while no protein fold moved.
AF3_NUCLEIC_IN_ESM_ORDER = (22, 23, 24, 25, 30, 26, 27, 28, 29)


def _contiguous_runs(indices: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """``indices`` as (start, stop) slices: a list index is a host-to-device copy, which a CUDA graph capture refuses."""
    runs = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index != previous + 1:
            runs.append((start, previous + 1))
            start = index
        previous = index
    runs.append((start, previous + 1))
    return tuple(runs)


_NUCLEIC_RUNS = _contiguous_runs(AF3_NUCLEIC_IN_ESM_ORDER)


def widen_to_esm_classes(features: torch.Tensor) -> torch.Tensor:
    """Re-lay a 31-class restype and profile pair out over ESMFold2's 33.

    The widening is a PERMUTATION, not a shift: ESMFold2 puts the gap at class
    one, BELOW the residues, where AF3 puts it at 21 between UNK and the nucleic
    acids, and it puts the unknown ribonucleotide BETWEEN the RNA and DNA bases,
    where AF3 puts it last. A shift misreads every nucleic class, which no
    single-sequence protein fold can see.

    ``features`` is (..., 447): restype, profile, deletion mean, token act.
    """
    n = _AF3_POLYMER_CLASSES
    zero = torch.zeros_like(features[..., :1])

    def widen(block: torch.Tensor) -> list[torch.Tensor]:
        nucleic = torch.concatenate([block[..., a:b] for a, b in _NUCLEIC_RUNS], dim=-1)
        return [zero, block[..., 21:22], block[..., :21], nucleic, zero]

    return torch.concatenate(
        [
            *widen(features[..., :n]),
            *widen(features[..., n : 2 * n]),
            features[..., 2 * n :],
        ],
        dim=-1,
    )
