"""The function and residue-annotation tracks of ESM3, natively (numpy and torch only).

Written from the release's ``esm.tokenization.function_tokenizer`` / ``residue_tokenizer``,
``esm.models.function_decoder`` and ``esm.utils.function.*`` (MIT): the TF-IDF vector of an
annotation's keywords, hashed by 8 tables of 8 random hyperplanes into 8 tokens of 8 bits; the
decoder that turns those 8 tokens of a position back into InterPro ids and keywords.

The tables are plain files that the upstream code repository carries in ``esm/data`` (a keyword
vocabulary, its IDF values as ``.npy``, InterPro -> keyword and the InterPro entry list as text) and
the Hugging Face repository in ``data`` (the hyperplanes as ``.npz``, the residue-annotation
counts as ``.csv``). They are read from ``<weights>/data``; nothing here is pickled and no
scikit-learn is involved (the release mimics ``TfidfVectorizer`` with ``numpy`` itself).
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from foldjet.models.design.models.esm3.model import tf32_matmul
from foldjet.models.design.shared.loading import meta_build

DEPTH = 8
LSH_BITS = 8
#: ids of the special tokens of both tracks: pad (also BOS / EOS / mask), motif, unk, none
PAD, MOTIF, UNK, NONE = 0, 1, 2, 3
LSH_OFFSET = 4
MAX_RESIDUE_ANNOTATIONS = 16

DATA_FILES = {
    "keyword_vocabulary": "keyword_vocabulary_safety_filtered_58641.txt",
    "keyword_idf": "keyword_idf_safety_filtered_58641.npy",
    "interpro_keywords": "interpro_29026_to_keywords_58641.csv",
    "interpro_entries": "entry_list_safety_29026.list",
    "hyperplanes": "hyperplanes_8bit_58641.npz",
    "residue_annotations": "uniref90_and_mgnify90_residue_annotations_gt_1k_proteins.csv",
    "decoder": "weights/esm3_function_decoder_v0.pth",
}


@dataclass(frozen=True)
class Annotation:
    """A labelled range of residues, 1-based and inclusive (``esm.utils.types.FunctionAnnotation``)."""

    label: str
    start: int
    end: int


def merge_ranges(ranges: list[range], gap: int | None = None) -> list[range]:
    ranges = sorted(ranges, key=lambda r: r.start)
    gap = gap if gap is not None else 0
    merged: list[range] = []
    for r in ranges:
        if merged and merged[-1].stop + gap >= r.start:
            merged[-1] = range(merged[-1].start, max(merged[-1].stop, r.stop))
        else:
            merged.append(r)
    return merged


def merge_annotations(
    annotations: list[Annotation], gap: int | None = None
) -> list[Annotation]:
    grouped: dict[str, list[range]] = defaultdict(list)
    for a in annotations:
        grouped[a.label].append(range(a.start, a.end + 1))
    return [
        Annotation(label, r.start, r.stop - 1)
        for label, ranges in grouped.items()
        for r in merge_ranges(ranges, gap)
    ]


class FunctionData:
    """The tables of the two annotation tracks, read once from ``<weights>/data``."""

    def __init__(self, weights: str | Path) -> None:
        root = Path(weights) / "data"
        missing = [
            name
            for key, name in DATA_FILES.items()
            if key != "decoder" and not (root / name).is_file()
        ]
        if missing:
            message = (
                f"the function / residue-annotation tables {missing} are missing from {root}. The first four of "
                "keyword_vocabulary_*, keyword_idf_*, interpro_*_to_keywords_*, entry_list_* are the files of "
                "`esm/data` in https://github.com/evolutionaryscale/esm; copy them next to the other files of data/."
            )
            raise FileNotFoundError(message)
        self.root = root
        self.keywords = (
            (root / DATA_FILES["keyword_vocabulary"]).read_text().strip().split("\n")
        )
        self.keyword_index = {k: i for i, k in enumerate(self.keywords)}
        self.idf = np.load(root / DATA_FILES["keyword_idf"])
        if self.idf.ndim != 1 or len(self.idf) != len(self.keywords):
            message = f"keyword IDF has {self.idf.shape}, the vocabulary {len(self.keywords)} entries"
            raise ValueError(message)
        with (root / DATA_FILES["interpro_keywords"]).open(newline="") as f:
            self.interpro_keywords = {
                row["interpro_id"]: row["keywords"].split(",")
                for row in csv.DictReader(f)
            }
        self.interpro_labels = sorted(self.interpro_keywords)
        self.interpro_index = set(self.interpro_labels)
        with (root / DATA_FILES["interpro_entries"]).open(newline="") as f:
            entries = list(csv.DictReader(f, delimiter="\t"))
        self.interpro_ids = sorted(row["ENTRY_AC"] for row in entries)
        self.interpro_names = {row["ENTRY_AC"]: row["ENTRY_NAME"] for row in entries}
        with np.load(root / DATA_FILES["hyperplanes"]) as table:
            self.hyperplanes = [np.asarray(table[str(i)]) for i in range(DEPTH)]
        # residue annotations: labels ordered by total count (descending, ties alphabetical), ids from 4
        counts: dict[str, int] = defaultdict(int)
        with (root / DATA_FILES["residue_annotations"]).open(newline="") as f:
            for row in csv.DictReader(f):
                counts[row["label_clean"]] += int(row["count"])
        self.residue_labels = sorted(sorted(counts), key=lambda label: -counts[label])
        self.residue_index = {
            label: LSH_OFFSET + i for i, label in enumerate(self.residue_labels)
        }
        self._hash_cache: dict[frozenset, tuple[int, ...] | None] = {}

    # ------------------------------------------------------------------ tf-idf and lsh
    def tfidf(self, terms: list[str]) -> dict[int, float]:
        """The sublinear-TF, L2-normalised TF-IDF vector (as ``{keyword index: value}``) of the terms in the vocabulary."""
        counter = Counter(t for t in terms if t in self.keyword_index)
        if not counter:
            return {}
        indices = [self.keyword_index[t] for t in counter]
        values = (1.0 + np.log(np.array(list(counter.values())))) * self.idf[indices]
        values = values / np.linalg.norm(values)
        return dict(zip(indices, values.tolist(), strict=True))

    def hash_labels(self, labels: frozenset[str]) -> tuple[int, ...] | None:
        """LSH of a set of InterPro ids / keywords: 8 tokens of 8 bits, None when there is no keyword to hash."""
        if labels in self._hash_cache:
            return self._hash_cache[labels]
        interpro, keywords = [], []
        for label in labels:
            match = re.search(r"IPR\d+", label)
            if match and match.group() in self.interpro_index:
                interpro.append(match.group())
            elif label in self.keyword_index:
                keywords.append(label)
            else:
                message = f"Unsupported: {label}"
                raise ValueError(message)
        vector = self.tfidf(keywords)
        for ipr in interpro:  # element-wise maximum over the tags, so that similar tags do not wash one out
            for index, value in self.tfidf(self.interpro_keywords.get(ipr, [])).items():
                vector[index] = max(vector.get(index, 0.0), value)
        result: tuple[int, ...] | None = None
        if sum(vector.values()) != 0:
            columns = np.fromiter(vector.keys(), np.int64, len(vector))
            values = np.fromiter(vector.values(), np.float64, len(vector))
            bits = 1 << np.arange(LSH_BITS)
            result = tuple(
                int(((h[:, columns] @ values) >= 0).astype(np.int64) @ bits)
                for h in self.hyperplanes
            )
        self._hash_cache[labels] = result
        return result

    # ------------------------------------------------------------------ encoding
    def encode(
        self, sequence_length: int, annotations: list[Annotation]
    ) -> tuple[np.ndarray, np.ndarray]:
        """``([L + 2, 8] function tokens, [L + 2, 16] residue-annotation tokens)`` of a prompt, BOS and EOS = pad.

        ``annotations`` are 1-based inclusive ranges whose label is an InterPro id, a function keyword or a
        residue annotation. With none, the function track is not prompted at all (all pad), not "none"
        everywhere, as in the release.
        """
        function_ranges: list[Annotation] = []
        residue_ranges: list[Annotation] = []
        for a in annotations:
            if not 1 <= a.start <= a.end <= sequence_length:
                message = f"invalid range [{a.start}, {a.end}] for {a.label!r}: residues are 1-based, inclusive, 1..{sequence_length}"
                raise ValueError(message)
            known = False
            match = re.search(r"IPR\d+", a.label)
            if (
                match and match.group() in self.interpro_index
            ) or a.label in self.keyword_index:
                function_ranges.append(a)
                known = True
            if a.label in self.residue_index:
                residue_ranges.append(a)
                known = True
            if not known:
                message = f"unknown label in a function annotation: {a.label!r}"
                raise ValueError(message)

        function = np.full((sequence_length + 2, DEPTH), PAD, np.int64)
        if function_ranges:
            labels: list[set[str]] = [set() for _ in range(sequence_length)]
            for a in function_ranges:
                for i in range(a.start - 1, a.end):
                    labels[i].add(a.label)
            for i, group in enumerate(labels):
                if not group:
                    function[i + 1] = NONE
                    continue
                hashed = self.hash_labels(frozenset(group))
                function[i + 1] = (
                    UNK if hashed is None else [LSH_OFFSET + h for h in hashed]
                )
        residue = np.full((sequence_length + 2, MAX_RESIDUE_ANNOTATIONS), PAD, np.int64)
        if residue_ranges:
            ids: list[set[int]] = [set() for _ in range(sequence_length)]
            for a in residue_ranges:
                for i in range(a.start - 1, a.end):
                    ids[i].add(self.residue_index[a.label])
            for i, group in enumerate(ids):
                row = sorted(group)[:MAX_RESIDUE_ANNOTATIONS] if group else [NONE]
                residue[i + 1, : len(row)] = row
            # positions without annotation read "none"; all-pad would be "not annotated"
        return function, residue

    def name(self, interpro_id: str) -> str | None:
        return self.interpro_names.get(interpro_id)

    def format(self, annotation: Annotation) -> str:
        name = self.name(annotation.label)
        return f"{name} ({annotation.label})" if name is not None else annotation.label

    def decode_residue_annotations(
        self, tokens: np.ndarray, *, min_length: int | None = 5, gap: int | None = 3
    ) -> list[Annotation]:
        """Annotations of ``[L + 2, 16]`` residue-annotation tokens (the release's ``decode_residue_annotation_tokens``)."""
        vocabulary = ["<pad>", "<motif>", "<unk>", "<none>", *self.residue_labels]
        out: list[Annotation] = []
        for depth in range(MAX_RESIDUE_ANNOTATIONS):
            for position in np.flatnonzero(tokens[:, depth]):
                label = vocabulary[int(tokens[position, depth])]
                if label not in vocabulary[:4]:
                    out.append(Annotation(label, int(position), int(position)))
        out = merge_annotations(out, gap)
        return [
            a for a in out if min_length is None or a.end - a.start + 1 >= min_length
        ]


class _Block(nn.Module):
    """A pre-LN block of the function decoder: biased rotary attention and a GELU FFN, residuals unscaled."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        from foldjet_engine.modules import LayerNorm

        from foldjet.models.design.models.esm3.model import Attention

        self.attn = Attention(d_model, n_heads, bias=True, qk_layernorm=False)
        self.ffn = nn.Sequential(
            LayerNorm(d_model),
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x, rope):
        x = x + self.attn(x, rope, None)
        return x + self.ffn(x)


class FunctionDecoder(nn.Module):
    """``esm.models.function_decoder.FunctionTokenDecoder``: the 8 tokens of a position -> InterPro and keyword logits."""

    D_MODEL, HEADS, LAYERS = 1024, 8, 3
    KEYWORDS, INTERPRO = 58641, 29026

    def __init__(self) -> None:
        super().__init__()
        from foldjet_engine.modules import LayerNorm

        d = self.D_MODEL
        self.embedding = nn.Embedding(2 * DEPTH * LSH_BITS, d)
        self.decoder = nn.Module()
        self.decoder.blocks = nn.ModuleList(
            _Block(d, self.HEADS) for _ in range(self.LAYERS)
        )
        self.decoder.norm = LayerNorm(d, bias=False)

        def head(out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(d, 4 * d), nn.GELU(), LayerNorm(4 * d), nn.Linear(4 * d, out)
            )

        self.heads = nn.ModuleDict(
            {
                "keyword_logits": head(self.KEYWORDS),
                "interpro_logits": head(self.INTERPRO),
            }
        )

    def forward(
        self, tokens: torch.Tensor, heads: tuple[str, ...] | None = None
    ) -> dict[str, torch.Tensor]:
        """``tokens [N, 8]`` function ids -> the heads' ``[N, ...]`` logits (both, or the ``heads`` asked for)."""
        from foldjet.models.design.models.esm3.model import rotary_tables

        bits = (tokens - LSH_OFFSET).unsqueeze(1) & (
            1 << torch.arange(LSH_BITS, device=tokens.device)
        ).view(1, -1, 1)  # [N, 8 bits, 8 depth]
        bits = (bits > 0).to(torch.long).reshape(tokens.shape[0], LSH_BITS * DEPTH)
        # the release concatenates by bit: for each bit, the 8 depth values
        inputs = 2 * torch.arange(DEPTH * LSH_BITS, device=tokens.device)[None] + bits
        special = (tokens < LSH_OFFSET).any(dim=1, keepdim=True)
        inputs = torch.where(special, torch.zeros_like(inputs), inputs)
        x = self.embedding(inputs)
        rope = rotary_tables(x.shape[1], self.D_MODEL // self.HEADS, x.device)
        for block in self.decoder.blocks:
            x = block(x, rope)
        pooled = self.decoder.norm(x).mean(dim=1)
        return {
            name: head(pooled)
            for name, head in self.heads.items()
            if heads is None or name in heads
        }

    @torch.no_grad()
    def warm(self, rows: int = 2048) -> None:
        """Run the network once on a full chunk (library plans, allocator), so the first decode is not the cold one."""
        device = next(self.parameters()).device
        with tf32_matmul():
            self(
                torch.full((rows, DEPTH), LSH_OFFSET, dtype=torch.long, device=device),
                ("interpro_logits", "keyword_logits"),
            )

    @torch.no_grad()
    def decode_many(
        self, data: FunctionData, token_sets: list[torch.Tensor], *, threshold: float = 0.1, keyword_threshold: float = 0.5,
        min_length: int | None = 5, gap: int | None = 3, chunk: int = 2048, rows_per_read: int = 8192,
    ) -> list[list[Annotation]]:  # fmt: skip
        """Annotations of each ``[L + 2, 8]`` token set (BOS / EOS included), as ``decode_function_tokens`` of the release.

        Only the positions that carry function tokens (not pad, none or unk) go through the network, all designs
        together in chunks, and the thresholded predictions come back to the host once per chunk: what the release
        computes at the other positions is masked away (no interpro prediction, keyword logit -inf).
        """
        device = next(self.parameters()).device
        rows, owner, position = [], [], []
        for i, tokens in enumerate(token_sets):
            tokens = tokens.to(device)
            index = (
                ((tokens != PAD) & (tokens != NONE) & (tokens != UNK))
                .all(dim=1)
                .nonzero()
                .squeeze(1)
            )
            rows.append(tokens[index])
            owner.append(torch.full_like(index, i))
            position.append(index)
        rows, owner, position = torch.cat(rows), torch.cat(owner), torch.cat(position)
        limits = {"interpro_logits": threshold, "keyword_logits": keyword_threshold}
        hits: dict[str, list[torch.Tensor]] = {name: [] for name in limits}
        masks: dict[str, list[torch.Tensor]] = {name: [] for name in limits}
        # no host wait inside the loop: the thresholded masks of a few chunks are collected on the card and
        # read once (a single `nonzero` per head and super-chunk of `rows_per_read` rows)
        for lo in range(0, len(rows), chunk):
            # fp32 GEMMs on TF32 tensor cores (IEEE FFMA otherwise: 4x slower)
            with tf32_matmul():
                # the TF-IDF head is not used to decode
                out = self(rows[lo : lo + chunk], tuple(limits))
            for name, limit in limits.items():
                masks[name].append(out[name].sigmoid_() >= limit)
            if (lo + chunk) % rows_per_read == 0 or lo + chunk >= len(rows):
                for name in limits:
                    r, c = torch.cat(masks[name]).nonzero(as_tuple=True)
                    base = min(lo + chunk, len(rows)) - sum(
                        m.shape[0] for m in masks[name]
                    )
                    hits[name].append(
                        torch.stack([owner[base + r], position[base + r], c], dim=1)
                    )
                    masks[name] = []
        found = {
            name: (
                torch.cat(parts).cpu().numpy() if parts else np.zeros((0, 3), np.int64)
            )
            for name, parts in hits.items()
        }

        def runs(pairs: np.ndarray, label_of) -> list[Annotation]:
            """Annotations of consecutive positions per class from ``[n, 2]`` (position, class) pairs."""
            if len(pairs) == 0:
                return []
            order = np.lexsort((pairs[:, 0], pairs[:, 1]))
            position_, klass = pairs[order, 0], pairs[order, 1]
            new = np.ones(len(order), bool)
            new[1:] = (klass[1:] != klass[:-1]) | (position_[1:] != position_[:-1] + 1)
            starts = np.flatnonzero(new)
            stops = np.append(starts[1:], len(order)) - 1
            return [
                Annotation(
                    label_of(int(klass[a])), int(position_[a]), int(position_[b])
                )
                for a, b in zip(starts, stops, strict=True)
            ]

        results = []
        for i in range(len(token_sets)):
            ipr = found["interpro_logits"][found["interpro_logits"][:, 0] == i][:, 1:]
            kws = found["keyword_logits"][found["keyword_logits"][:, 0] == i][:, 1:]
            interpro = merge_annotations(runs(ipr, lambda c: data.interpro_ids[c]), gap)
            keywords = merge_annotations(runs(kws, lambda c: data.keywords[c]), gap)
            if min_length is not None:
                interpro = [a for a in interpro if a.end - a.start + 1 >= min_length]
                keywords = [a for a in keywords if a.end - a.start + 1 >= min_length]
            results.append(
                keywords
                + [Annotation(data.format(a), a.start, a.end) for a in interpro]
            )
        return results

    def decode(
        self, data: FunctionData, tokens: torch.Tensor, **kwargs
    ) -> list[Annotation]:
        """Annotations of one ``[L + 2, 8]`` token set."""
        return self.decode_many(data, [tokens], **kwargs)[0]


def read_decoder_state(weights: str | Path) -> dict:
    """The decoder checkpoint on the CPU (safe to call from a thread while the card is busy)."""
    return torch.load(
        Path(weights) / "data" / DATA_FILES["decoder"],
        map_location="cpu",
        weights_only=True,
    )


def load_decoder(
    weights: str | Path, device: torch.device | str, state: dict | None = None
) -> FunctionDecoder:
    with meta_build():
        model = FunctionDecoder()
    state = read_decoder_state(weights) if state is None else state
    # the TF-IDF head (a third of the checkpoint) is not used to decode: not built, not copied
    state = {k: v for k, v in state.items() if not k.startswith("heads.keyword_tfidf.")}
    model.load_state_dict(state, assign=True, strict=True)
    model = model.to(device=device).to(
        torch.float32
    )  # copy as stored (bf16), widen on the card
    return model.eval().requires_grad_(False)


def parse_annotation(text: str) -> Annotation:
    """``START-END=LABEL`` (1-based, inclusive; ``START`` alone for one residue)."""
    span, sep, label = text.partition("=")
    if not sep or not label:
        message = f"annotation {text!r}: write START-END=LABEL, for example 12-60=IPR000719 or 5-20=kinase"
        raise ValueError(message)
    start, _, end = span.partition("-")
    return Annotation(label.strip(), int(start), int(end or start))


__all__ = [
    "Annotation", "FunctionData", "FunctionDecoder", "load_decoder", "merge_annotations", "parse_annotation",
]  # fmt: skip
