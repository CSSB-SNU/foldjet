"""MSA features: per-chain alignments, cross-chain pairing by species, one MSA.

Each standard polymer chain contributes its unpaired alignment (deduplicated,
insertions ignored) and, for proteins in a heteromer, its paired alignment.
Paired rows are lined up across chains by UniProt species, then the unpaired rows
follow (minus rows already in the paired block). Columns are residues; a
non-standard residue flattened into several tokens repeats its column.
"""

from __future__ import annotations

import re
import string
from typing import TYPE_CHECKING

import numpy as np

from foldjet.data.constants import residue_names
from foldjet.data.featurise.structure import (
    DNA_CHAIN,
    NUCLEIC_ACID_CHAIN_TYPES,
    PEPTIDE_CHAIN_TYPES,
    POLYMER_CHAIN_TYPES,
    PROTEIN_CHAIN,
    RNA_CHAIN,
)
from foldjet.data.featurise.tokens import (
    STANDARD_POLYMER_CHAIN_TYPES,
    PaddingShapes,
    pad_to,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from foldjet.data.featurise.layout import AtomLayout
    from foldjet.data.featurise.query import FoldInput

MSA_GAP = residue_names.PROTEIN_TYPES_ONE_LETTER_WITH_UNKNOWN_AND_GAP.index("-")
_PAD = {"msa": MSA_GAP, "deletion_matrix": 0}
_ROW_FEATURES = ("msa", "deletion_matrix")
MAX_PAIRED_PER_SPECIES = 600
MAX_LENGTH_WITHOUT_MSA = 4  # chains this short get only their query row


def _alphabet(pairs: dict[str, int]) -> np.ndarray:
    table = np.full(256, -1, dtype=np.int32)
    for char, index in pairs.items():
        table[ord(char)] = index
    return table


_PROTEIN = {
    **{one: i for i, one in enumerate(residue_names.PROTEIN_TYPES_ONE_LETTER)},
    "B": 3,  # D
    "J": 20,  # X
    "O": 20,  # X
    "U": 4,  # C
    "X": 20,
    "Z": 6,  # E
    "-": MSA_GAP,
}
_RNA = {
    **dict.fromkeys(string.ascii_uppercase, 30),
    "-": MSA_GAP,
    "A": 22,
    "G": 23,
    "C": 24,
    "U": 25,
}
_DNA = {
    **dict.fromkeys(string.ascii_uppercase, 30),
    "-": MSA_GAP,
    "A": 26,
    "G": 27,
    "C": 28,
    "T": 29,
}
_ALPHABETS = {
    PROTEIN_CHAIN: (_PROTEIN, _alphabet(_PROTEIN)),
    RNA_CHAIN: (_RNA, _alphabet(_RNA)),
    DNA_CHAIN: (_DNA, _alphabet(_DNA)),
}
_LOWERCASE = str.maketrans("", "", string.ascii_lowercase)
_UNIPROT_SPECIES = re.compile(
    r"(?:tr|sp)\|(?:[A-Z0-9]{6,10})(?:_\d+)?\|(?:[A-Z0-9]{1,10}_)(?P<SpeciesId>[A-Z0-9]{1,5})"
)
_DNA_LETTERS = ("A", "G", "C", "T")
_RNA_LETTERS_WITH_UNKNOWN = ("A", "G", "C", "U", "N")


class MsaError(ValueError):
    """An alignment that cannot be featurised."""


def parse_fasta(text: str) -> tuple[list[str], list[str]]:
    """Return the sequences and descriptions (``>`` dropped) of a FASTA / A3M text.

    Lines are stripped of surrounding whitespace; sequence lines before the first
    description and empty lines are ignored.
    """
    sequences: list[list[str]] = []
    descriptions: list[str] = []
    for raw in text.split("\n"):
        line = raw.strip(" \t\n\v\f\r")
        if line.startswith(">"):
            descriptions.append(line[1:])
            sequences.append([])
        elif line and sequences:
            sequences[-1].append(line)
    return ["".join(parts) for parts in sequences], descriptions


def _row_python(
    sequence: str, chars: dict[str, int], num_cols: int, row: int
) -> tuple[list[int], list[int]]:
    ids, deletions, count, problems = [], [], 0, []
    for col, char in enumerate(sequence):
        index = chars.get(char, -1)
        if index == -1:
            if not char.islower():
                problems.append(f"({row}, {col}):{char}")
            count += 1
        else:
            ids.append(index)
            deletions.append(count)
            count = 0
    if problems:
        message = f"Unknown residues in MSA: {', '.join(problems)}."
        raise MsaError(message)
    if len(ids) != num_cols:
        message = f"MSA row {row} has {len(ids)} aligned residues, not {num_cols}."
        raise MsaError(message)
    return ids, deletions


def extract_features(
    sequences: Sequence[str], chain_type: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the residue ids and the deletions before each aligned residue.

    Upper-case letters and ``-`` are aligned columns; lower-case letters are
    insertions, counted into the next column's deletion number.
    """
    if chain_type not in _ALPHABETS:
        message = f"chain_poly_type={chain_type!r} invalid."
        raise MsaError(message)
    chars, table = _ALPHABETS[chain_type]
    if not sequences:
        empty = np.zeros((0, 0), dtype=np.int32)
        return empty, empty.copy()
    num_cols = sum(1 for c in sequences[0] if c in chars)
    if not all(s and s.isascii() for s in sequences):
        rows = [_row_python(s, chars, num_cols, i) for i, s in enumerate(sequences)]
        msa = np.array([r[0] for r in rows], dtype=np.int32).reshape(-1, num_cols)
        dels = np.array([r[1] for r in rows], dtype=np.int32).reshape(-1, num_cols)
        return msa, dels
    lengths = np.fromiter((len(s) for s in sequences), dtype=np.int64)
    data = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    ids = table[data]
    aligned = ids >= 0
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    per_row = np.add.reduceat(aligned, starts)
    bad = (~aligned) & ~((data >= ord("a")) & (data <= ord("z")))
    if bad.any() or (per_row != num_cols).any():
        for i, sequence in enumerate(sequences):  # the first bad row's message
            _row_python(sequence, chars, num_cols, i)
    positions = np.flatnonzero(aligned)
    previous = np.concatenate(([-1], positions[:-1]))
    first = np.arange(positions.size) % max(num_cols, 1) == 0
    previous[first] = np.repeat(starts, num_cols)[first] - 1
    msa = ids[positions].reshape(len(sequences), num_cols)
    dels = (positions - previous - 1).astype(np.int32).reshape(len(sequences), num_cols)
    return msa, dels


def species_ids(descriptions: Sequence[str]) -> list[str]:
    """Return the UniProt species of each description ('' when it names none)."""
    out = []
    for description in descriptions:
        match = _UNIPROT_SPECIES.match(description.strip())
        out.append(match.group("SpeciesId") if match else "")
    return out


def alignment(
    query: str,
    chain_type: str,
    a3m: str | None,
    *,
    deduplicate: bool,
) -> tuple[list[str], list[str]]:
    """Return the rows (query first) and descriptions of one chain's alignment."""
    if a3m is None:
        sequences, descriptions = [], []
    else:
        sequences, descriptions = parse_fasta(a3m)
    if deduplicate:
        seen: set[str] = set()
        kept = []
        for sequence, description in zip(sequences, descriptions, strict=True):
            key = sequence.translate(_LOWERCASE)
            if key not in seen:
                seen.add(key)
                kept.append((sequence, description))
        sequences = [s for s, _ in kept]
        descriptions = [d for _, d in kept]
    sequences = sequences or [query]
    descriptions = descriptions or ["Original query"]
    if chain_type in _ALPHABETS:
        same = (
            extract_features([sequences[0]], chain_type)[0].tolist()
            == extract_features([query], chain_type)[0].tolist()
        )
    else:
        same = sequences[0] == query
    if not same:
        message = f"First MSA sequence {sequences[0]} is not the query={query!r}"
        raise MsaError(message)
    return sequences, descriptions


def _featurise(
    sequences: list[str], descriptions: list[str], chain_type: str
) -> dict[str, np.ndarray]:
    msa, deletions = extract_features(sequences, chain_type)
    if msa.shape == (0, 0):
        message = "Empty MSA feature."
        raise MsaError(message)
    return {
        "msa_species_identifiers": np.array(species_ids(descriptions), dtype=object),
        "msa": msa,
        "deletion_matrix": deletions,
    }


def profile(msa: np.ndarray, num_types: int) -> np.ndarray:
    """Return the frequency of each residue type in each column (float32)."""
    counts = np.zeros((msa.shape[1], num_types), dtype=np.float64)
    columns = np.broadcast_to(np.arange(msa.shape[1]), msa.shape)
    np.add.at(counts, (columns.ravel(), msa.ravel()), 1.0)
    return (counts / msa.shape[0]).astype(np.float32)


def _chains_of(all_tokens: AtomLayout) -> list[tuple[str, str, str]]:
    """Return (chain id, chain type, one-letter sequence) per chain, in token order."""
    order: dict[str, tuple[str, list[str]]] = {}
    last = None
    for chain_id, chain_type, res_id, res_name in zip(
        all_tokens.chain_id,
        all_tokens.chain_type,  # pyright: ignore[reportArgumentType]
        all_tokens.res_id,
        all_tokens.res_name,  # pyright: ignore[reportArgumentType]
        strict=True,
    ):
        entry = order.setdefault(chain_id, (chain_type, []))
        if (chain_id, res_id) != last:
            entry[1].append(res_name)
            last = (chain_id, res_id)
    out = []
    for chain_id, (chain_type, names) in order.items():
        if chain_type in PEPTIDE_CHAIN_TYPES:
            letters = "".join(residue_names.one_letter(n, "X") for n in names)
        elif chain_type in NUCLEIC_ACID_CHAIN_TYPES:
            letters = "".join(residue_names.one_letter(n, "N") for n in names)
        else:
            letters = "X" * len(names)
        out.append((chain_id, chain_type, letters))
    return out


def _align_species(
    species: list[str],
    chains_species_rows: list[dict[str, np.ndarray]],
    min_hits: dict[str, int],
) -> np.ndarray:
    blocks = []
    for name in species:
        columns = []
        for species_rows in chains_species_rows:
            size = min_hits[name]
            if name not in species_rows:
                columns.append(np.full(size, -1, dtype=np.int32))
            else:
                columns.append(species_rows[name][:size])
        blocks.append(np.stack(columns, axis=1))
    return np.concatenate(blocks, axis=0)


def _pair(  # noqa: C901 - species bookkeeping, then the row selection
    chains: list[dict], max_paired: int, max_per_species: int
) -> list[dict]:
    """Line up the paired rows of all chains by species (row 0: the queries)."""
    species_chains: dict[str, int] = {}
    chains_species_rows: list[dict[str, np.ndarray]] = []
    min_hits: dict[str, int] = {}
    for chain in chains:
        ids = chain["msa_species_identifiers_all_seq"]
        if ids.size == 0 or (ids.size == 1 and not ids[0]):
            chains_species_rows.append({})
            continue
        rows = np.arange(len(ids))
        order = ids.argsort()
        ids, rows = ids[order], rows[order]
        names, firsts = np.unique(ids, return_index=True)
        species_rows = dict(zip(names, np.split(rows, firsts[1:]), strict=True))
        chains_species_rows.append(species_rows)
        for name in names:
            species_chains[name] = species_chains.get(name, 0) + 1
        for name, members in species_rows.items():
            min_hits[name] = min(min_hits.get(name, max_per_species), len(members))
    by_count: dict[int, list[str]] = {}
    for name, count in species_chains.items():
        if name and count > 1:
            by_count.setdefault(count, []).append(name)
    seen = 0
    all_rows = [np.array([[0] * len(chains)], dtype=np.int32)]
    for count in sorted(by_count, reverse=True):
        rows = _align_species(by_count[count], chains_species_rows, min_hits)
        rank = np.abs(np.prod(rows.astype(np.float32), axis=1))
        all_rows.append(rows[np.argsort(rank), :])
        seen += rows.shape[0]
        if seen >= max_paired:
            break
    selected = np.concatenate(all_rows, axis=0)[:max_paired, :]
    out = []
    for i, chain in enumerate(chains):
        new = {k: v for k, v in chain.items() if "all_seq" not in k}
        for name in _ROW_FEATURES:
            value = chain[f"{name}_all_seq"]
            value = np.concatenate(
                [value, np.full((1, value.shape[1]), _PAD[name], value.dtype)]
            )
            new[f"{name}_all_seq"] = value[selected[:, i], :]
        out.append(new)
    return out


def _drop_paired_duplicates(chains: list[dict]) -> None:
    """Remove unpaired rows that also occur in the chain's paired block."""
    for chain in chains:
        paired = {row.tobytes() for row in chain["msa_all_seq"].astype(np.int8)}
        keep = [
            i
            for i, row in enumerate(chain["msa"].astype(np.int8))
            if row.tobytes() not in paired
        ]
        for name in ("msa_species_identifiers", *_ROW_FEATURES):
            chain[name] = chain[name][keep]


def _drop_all_gap_paired_rows(chains: list[dict]) -> None:
    merged = np.concatenate([c["msa_all_seq"] for c in chains], axis=1)
    keep = np.any(merged != MSA_GAP, axis=1)
    for chain in chains:
        for name in (*_ROW_FEATURES, "msa_species_identifiers"):
            key = f"{name}_all_seq"
            if key in chain:
                chain[key] = chain[key][keep]


def _chain_features(
    source: object, chain_type: str, letters: str, num_tokens: int, *, pairing: bool
) -> dict:
    """Return the unpaired and paired (``*_all_seq``) features of one chain."""
    sequence = letters
    if chain_type in NUCLEIC_ACID_CHAIN_TYPES:
        allowed = (*_DNA_LETTERS, *_RNA_LETTERS_WITH_UNKNOWN)
        sequence = "".join(b if b in allowed else "N" for b in letters)
    if chain_type not in POLYMER_CHAIN_TYPES:
        sequence = "X" * num_tokens
    if chain_type in STANDARD_POLYMER_CHAIN_TYPES:
        kind = getattr(source, "kind", None)
        unpaired_a3m = paired_a3m = ""
        if len(sequence) > MAX_LENGTH_WITHOUT_MSA:
            if pairing and kind == "protein":
                paired_a3m = getattr(source, "paired_msa", "")
            if kind in ("protein", "rna"):
                unpaired_a3m = getattr(source, "unpaired_msa", "")
        unpaired = _featurise(
            *alignment(sequence, chain_type, unpaired_a3m, deduplicate=True),
            chain_type,
        )
        paired = _featurise(
            *alignment(sequence, chain_type, paired_a3m, deduplicate=False),
            chain_type,
        )
    else:
        gaps = "-" * len(sequence)
        unpaired = _featurise([gaps], ["Original query"], PROTEIN_CHAIN)
        paired = _featurise([gaps], ["Original query"], PROTEIN_CHAIN)
    features = {**unpaired, **{f"{k}_all_seq": v for k, v in paired.items()}}
    features["profile"] = profile(
        features["msa"], residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
    )
    features["deletion_mean"] = np.mean(features["deletion_matrix"], axis=0)
    return features


def msa_features(
    all_tokens: AtomLayout,
    standard_token_idxs: np.ndarray,
    padding: PaddingShapes,
    query: FoldInput,
    max_paired_per_species: int = MAX_PAIRED_PER_SPECIES,
) -> dict[str, np.ndarray]:
    """Return msa, msa_mask, deletion_matrix, profile, deletion_mean, num_alignments."""
    chain_rows = _chains_of(all_tokens)
    proteins = {seq for _, kind, seq in chain_rows if kind == PROTEIN_CHAIN}
    pairing = len(proteins) > 1
    inputs = {chain.id: chain for chain in query.chains}
    chains = [
        _chain_features(
            inputs.get(chain_id),
            chain_type,
            letters,
            int(np.sum(all_tokens.chain_id == chain_id)),
            pairing=pairing,
        )
        for chain_id, chain_type, letters in chain_rows
    ]
    max_paired = padding.msa_size // 2
    if pairing:
        chains = _pair(chains, max_paired, max_paired_per_species)
        _drop_paired_duplicates(chains)
    _drop_all_gap_paired_rows(chains)
    for chain in chains:
        paired_rows = min(chain["msa_all_seq"].shape[0], max_paired)
        unpaired_rows = min(chain["msa"].shape[0], padding.msa_size - paired_rows)
        for name in _ROW_FEATURES:
            chain[name] = chain[name][:unpaired_rows]
            chain[f"{name}_all_seq"] = chain[f"{name}_all_seq"][:paired_rows]
    rows = max(c["msa"].shape[0] for c in chains)
    merged = {}
    for name in _ROW_FEATURES:
        unpaired = np.concatenate(
            [
                np.pad(
                    c[name],
                    ((0, rows - c[name].shape[0]), (0, 0)),
                    constant_values=_PAD[name],
                )
                for c in chains
            ],
            axis=1,
        )
        paired = np.concatenate([c[f"{name}_all_seq"] for c in chains], axis=1)
        merged[name] = np.concatenate([paired, unpaired], axis=0)[
            :, standard_token_idxs
        ]
    profiles = np.concatenate([c["profile"] for c in chains], axis=0)
    deletion_mean = np.concatenate([c["deletion_mean"] for c in chains], axis=0)
    shape = (padding.msa_size, padding.num_tokens)

    def int8(x: np.ndarray) -> np.ndarray:
        return np.clip(x, -128, 127).astype(np.int8)

    return {
        "msa": pad_to(int8(merged["msa"]), shape),
        "msa_mask": pad_to(np.ones(merged["msa"].shape, dtype=bool), shape),
        "deletion_matrix": pad_to(int8(merged["deletion_matrix"]), shape),
        "profile": pad_to(profiles[standard_token_idxs], (padding.num_tokens, None)),
        "deletion_mean": pad_to(
            deletion_mean[standard_token_idxs], (padding.num_tokens,)
        ),
        "num_alignments": np.array(merged["msa"].shape[0], dtype=np.int32),
    }
