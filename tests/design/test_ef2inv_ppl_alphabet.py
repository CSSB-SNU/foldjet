"""ef2inv's pseudo-perplexity term feeds ESM-C the right amino acids: the design's 20 columns are AlphaFold's order (ARND...), ESM-C's ids 4..23 are
``L A G V S E R T ...``; the term maps one onto the other (the cookbook's ``_folding_trunk_to_lm_aa_vocab_matrix``). A known sequence through the design-column path
must give the ids of the plain ESM-C tokenizer path (``language_model.ESMC_VOCAB``), and the scored target must be the same permuted distribution."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from foldjet.models.design.hallucination import ef2inv
from foldjet.models.design.hallucination.spec import AA_ALPHABET
from foldjet.models.modules.language_model import ESMC_VOCAB

SEQUENCE = "ACDEFGHIKLMNPQRSTVWY"  # every amino acid once
VOCAB, MASK = 64, 32


def _term():
    embed = torch.nn.Embedding(VOCAB, 8)
    model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=VOCAB, mask_token_id=MASK),
        esmc=SimpleNamespace(embed=embed),
        lm_head=None,
    )
    return ef2inv.pseudo_perplexity_gradient(model, passes=4, mask_fraction=0.25)


def test_the_matrix_is_a_permutation_onto_esmc_ids_4_to_24():
    matrix = ef2inv.design_to_lm_matrix(torch.device("cpu"))
    assert torch.equal(matrix.sum(0), torch.ones(20)) and torch.equal(
        matrix.sum(1), torch.ones(20)
    )
    for column, letter in enumerate(AA_ALPHABET):
        assert int(matrix[column].argmax()) + 4 == ESMC_VOCAB.index(letter)


def test_a_known_sequence_reaches_esmc_as_the_tokenizer_path_writes_it():
    term = _term()
    columns = torch.tensor([AA_ALPHABET.index(c) for c in SEQUENCE])
    params = torch.nn.functional.one_hot(columns, 20).float() * 30.0
    params.requires_grad_()
    loop = SimpleNamespace(sequence=lambda p, v: {"soft": torch.softmax(p, -1)})
    design, copies, _rows, cols = term.inputs(loop, params, None)
    tokenizer_ids = torch.tensor([ESMC_VOCAB.index(c) for c in SEQUENCE])
    # the scored target is the sequence in ESM-C's columns
    assert torch.equal(design[0].argmax(-1) + 4, tokenizer_ids)
    ids = copies.argmax(-1)  # [passes, L + 2]
    assert torch.all(ids[:, 0] == 0) and torch.all(ids[:, -1] == 2)
    for row in range(ids.shape[0]):
        masked = ids[row, 1:-1] == MASK
        assert masked.sum() == cols.shape[1]
        assert torch.equal(ids[row, 1:-1][~masked], tokenizer_ids[~masked])
    # and the binder the fold reads is the same sequence in the design's own columns
    assert torch.equal(term_index(term), columns)


def term_index(term):
    return term.held_index()
