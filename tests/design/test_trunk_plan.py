"""The distogram folds' trunk plan: how many Pairformer blocks keep their activations."""

from foldjet.models.design.hallucination import targets

GIB = 2**30


def test_small_fold_keeps_every_block() -> None:
    assert targets.trunk_kept_blocks(192, 64, 70 * GIB) == 64


def test_large_fold_keeps_only_what_fits() -> None:
    kept = targets.trunk_kept_blocks(448, 64, 70 * GIB)
    from foldjet.config import get_config

    hallucination = get_config().design.hallucination
    per_block = hallucination.saved_bytes_per_pair_entry * 448 * 448
    assert 0 < kept < 64
    assert (
        kept * per_block
        <= hallucination.activation_share * 70 * GIB
        < (kept + 1) * per_block
    )


def test_recycle_passes_each_keep_their_own_activations() -> None:
    assert targets.trunk_kept_blocks(
        320, 64, 70 * GIB, passes=2
    ) < targets.trunk_kept_blocks(320, 64, 70 * GIB, passes=1)


def test_no_memory_checkpoints_everything() -> None:
    assert targets.trunk_kept_blocks(192, 64, 0) == 0
