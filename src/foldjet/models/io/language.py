"""Locating and running the language model a family's token stream needs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from foldjet.modules import language_model as lm

if TYPE_CHECKING:
    from collections.abc import Callable

    from foldjet.modules.engine.backends import BackendPlan

#: Vocabulary and released file name of each tower, by the name a spec declares.
_TOWERS = {
    "esm2": (lm.ESM2_VOCAB, "esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt"),
    # ESM-C is a released directory rather than one traced file, and it is
    # shared across a family's releases, so it resolves through the checkpoint
    # registry instead of sitting beside one model's weights.
    "esmc": (lm.ESMC_VOCAB, None),
}

#: Which families read the tower as a PAIR through a shim, rather than as one
#: embedding per token. The two are different graphs, not two settings.
_PAIR_TOWERS = frozenset({"esmc"})


def _component(cache: dict[str, Any] | None, key: str, load: Callable[[], Any]) -> Any:
    """Keep auxiliary weights with a predictor, never in a process-wide model pool."""
    if cache is None:
        return load()
    if key not in cache:
        cache[key] = load()
    return cache[key]


def _install_plan(
    model: torch.nn.Module, plan: BackendPlan | None, device: torch.device
) -> torch.nn.Module:
    """Give the tower's engine modules the predictor's backend plan.

    The tower (its LayerNorms: modules/language_model.py) loads at the first
    fold, after ``install_engine`` placed the model's own modules, so without
    this its LayerNorms kept the engine default ``pytorch`` (ESMFold2 on H100:
    161 LayerNorm calls per fold on ``[1, L + 2, 2560]`` bf16).
    ``plan=None``: FoldJet's default plan (``miniworld``), as ``install_engine``.
    """
    from foldjet.modules.engine.backends import BackendPlan  # noqa: PLC0415
    from foldjet.modules.engine.policy import apply_plan  # noqa: PLC0415

    if isinstance(model, torch.nn.Module):
        # what each module connected to, kept for a caller that prints the run's backend line
        model.foldjet_engine_report = apply_plan(model, BackendPlan.make() if plan is None else plan, device)  # type: ignore[assignment]
    return model


def reads_pair(name: str) -> bool:
    """Whether ``name``'s output reaches the trunk as a pair representation."""
    return name in _PAIR_TOWERS


def tower_path(name: str, checkpoint: Path) -> Path:
    """Return the tower beside the model's own weights.

    It lives next to them rather than at a path of its own so that a checkpoint
    directory is self-contained: moving the weights moves the tower with them.
    """
    try:
        _, relative = _TOWERS[name]
    except KeyError:
        message = f"unknown language model {name!r}; known: {', '.join(_TOWERS)}"
        raise KeyError(message) from None
    if relative is None:
        message = f"{name} is not a file beside the weights; it has its own entry"
        raise ValueError(message)
    root = checkpoint if checkpoint.is_dir() else checkpoint.parent
    path = root / relative
    if not path.is_file():
        message = (
            f"{name} is most of this model's token stream and is not at {path}; "
            "folding without it is a different model"
        )
        raise FileNotFoundError(message)
    return path


def token_embeddings(
    name: str,
    checkpoint: Path | str | None,
    *,
    aatype: torch.Tensor,
    asym_id: torch.Tensor,
    mask: torch.Tensor,
    is_protein: torch.Tensor,
    dtype: torch.dtype,
    cache: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Run the tower once and return one embedding per protein token, zero elsewhere."""
    if checkpoint is None:
        message = f"{name} lives beside the model's weights; none were given"
        raise ValueError(message)
    vocab, _ = _TOWERS[name]
    model = _component(
        cache,
        "tower",
        lambda: lm.load_traced(
            tower_path(name, Path(checkpoint)), device=aatype.device
        ),
    )
    with torch.no_grad():
        out = lm.embed_chains(model, aatype, asym_id, mask, is_protein, vocab)
    del model
    if cache is None:
        torch.cuda.empty_cache()
    return out.to(dtype)


def _shim_path(name: str, checkpoint: Path) -> Path:
    """Validate the release-specific shim before its first load."""
    root = checkpoint if checkpoint.is_dir() else checkpoint.parent
    shims = sorted(root.glob("*.lm.npz"))
    if len(shims) != 1:
        message = (
            f"expected exactly one {name} shim (*.lm.npz) in {root}, found "
            f"{len(shims)}; the shim is trained per release and cannot be shared"
        )
        raise FileNotFoundError(message)
    return shims[0]


def pair_components(
    name: str,
    checkpoint: Path | str | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    cache: dict[str, Any] | None = None,
    plan: BackendPlan | None = None,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    """The pair shim (beside ``checkpoint``) and the tower, loaded once into ``cache``.

    What :func:`pair_representation` runs, for a caller that runs the same two modules inside its own
    CUDA graph (``foldjet.design.hallucination.ef2inv_device``).
    """
    # The tower pulls in a pinned Transformers fork; import it only when a
    # family actually asks for one.
    from foldjet.models import checkpoints  # noqa: PLC0415
    from foldjet.modules import language_model as tower  # noqa: PLC0415

    if checkpoint is None:
        message = f"{name}'s shim lives beside the model's weights; none were given"
        raise ValueError(message)
    shim = _component(
        cache,
        "shim",
        lambda: lm.load_pair_shim(_shim_path(name, Path(checkpoint))).to(device),
    )
    model = _component(
        cache,
        "tower",
        lambda: _install_plan(
            tower.load_esmc(str(checkpoints.resolve("esmc-6b")), device=device, dtype=dtype),
            plan,
            device,
        ),
    )
    return shim, model


def pair_representation(
    name: str,
    checkpoint: Path | str | None,
    *,
    aatype: torch.Tensor,
    asym_id: torch.Tensor,
    residue_index: torch.Tensor,
    is_protein: torch.Tensor,
    mask: torch.Tensor,
    dtype: torch.dtype,
    cache: dict[str, Any] | None = None,
    plan: BackendPlan | None = None,
) -> torch.Tensor:
    """Run the tower and its shim once, returning the trunk's pair injection.

    The shim is trained PER MODEL where the tower is shared across a family's
    releases, so it is loaded from beside this model's own weights. Feeding one
    release another's reads correlation 0.03 against its native output, which
    is exactly the mistake one shared filename invites.
    """
    from foldjet.modules import language_model as tower  # noqa: PLC0415

    shim, model = pair_components(
        name, checkpoint, device=aatype.device, dtype=dtype, cache=cache, plan=plan
    )

    # The tower is written for the sequence layout, which carries a leading
    # batch axis; the dense one does not.
    def batched(x: torch.Tensor) -> torch.Tensor:
        return x[None] if x.ndim == 1 else x

    # The tower reads its OWN alphabet. Handing it the structure-side residue
    # types verbatim folded every ESMFold2 input on a scrambled sequence
    # (alanine read as <cls>, cysteine as leucine): layer-0 correlation 0.13
    # against the release, and a fold that still ran.
    vocab, _ = _TOWERS[name]
    tokens = lm.residue_tokens(aatype, vocab)
    try:
        with torch.no_grad():
            hidden = tower.compute_lm_hidden_states(
                model,
                batched(tokens),
                batched(asym_id),
                batched(residue_index),
                batched(is_protein),
                batched(mask),
                # an RNA / DNA / ligand-only input (is_protein: from the molecule types)
                allow_no_protein=True,
            )
    finally:
        del model
        if cache is None:
            torch.cuda.empty_cache()

    with torch.no_grad():
        pair = shim(hidden.squeeze(0) if hidden.ndim == 4 else hidden)  # noqa: PLR2004 - a leading batch axis or not
    return pair.to(dtype)
