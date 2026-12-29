"""Read a Genie 3 / Genie 2 PyTorch-Lightning checkpoint without running anything it contains.

The release's ``step=N.ckpt`` is a pickle: next to the ``state_dict`` it holds the optimiser state, the Lightning loop counters and the
data module (``GenieDataModule``, an arbitrary object). ``torch.load(weights_only=True)`` refuses that, and ``weights_only=False`` would
execute whatever the file names. Here the pickle is read by an unpickler that resolves only tensor reconstruction (``torch._utils._rebuild_*``,
storages, dtypes, ``OrderedDict``); every other global becomes an inert placeholder, so the file's own classes are never imported or called.
"""

from __future__ import annotations

import collections
import pickle
import re
import types
from pathlib import Path
from typing import Any

import torch

__all__ = ["find_checkpoint", "read_state_dict", "variant_of"]

_TORCH_NAMES = re.compile(
    r"^(_rebuild_[A-Za-z0-9_]+|[A-Za-z]*Storage|Size|device|(float|bfloat|int|uint|complex)[0-9]*|half|double|bool|long)$"
)


class _Inert:
    """Stands in for any class the checkpoint names that is not tensor plumbing: absorbs construction and state, does nothing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> _Inert:
        return _Inert()


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module in {
            "torch",
            "torch._utils",
            "torch.storage",
            "torch._tensor",
        } and _TORCH_NAMES.match(name):
            return super().find_class(module, name)
        return _Inert


_SAFE = types.SimpleNamespace(
    Unpickler=_Unpickler,
    UnpicklingError=pickle.UnpicklingError,
    load=lambda file, **kwargs: _Unpickler(file, **kwargs).load(),
    __name__="foldjet_genie3_safe_pickle",
)


def find_checkpoint(path: str | Path) -> tuple[Path, Path | None]:
    """``(ckpt, config.yaml or None)`` of ``path``: a ``.ckpt`` file, a directory of them (``step=N.ckpt``, the highest N; also under
    ``checkpoints/``), as the release's ``pretrained/<name>/`` lays them out.
    """
    root = Path(path)
    if root.is_file():
        config = (
            root.parent.parent / "config.yaml"
            if root.parent.name == "checkpoints"
            else root.parent / "config.yaml"
        )
        return root, config if config.is_file() else None
    found = sorted(
        (p for d in (root, root / "checkpoints") for p in d.glob("step=*.ckpt")),
        key=lambda p: int(p.stem.split("=")[1]),
    )
    if not found:
        msg = f"no step=*.ckpt under {root} (the release lays it out as pretrained/<name>/checkpoints/step=N.ckpt)"
        raise FileNotFoundError(msg)
    config = root / "config.yaml"
    return found[-1], config if config.is_file() else None


def read_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """The model's tensors of a checkpoint (``model.`` and Lightning's ``_orig_mod.`` prefixes removed), as stored (fp32)."""
    raw = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_SAFE)
    state = raw["state_dict"] if isinstance(raw, dict) else raw.state_dict
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            out[key.removeprefix("model.").replace("_orig_mod.", "")] = value
    return out


def variant_of(state: dict[str, torch.Tensor]) -> str:
    """``"v1"`` (Genie 3) or ``"legacy"`` (Genie 2), from the parameter names."""
    if "pair_feature_net.linear_zi.weight" in state:
        return "v1"
    if "pair_feature_net.linear_s_p_i.weight" in state:
        return "legacy"
    msg = "not a Genie checkpoint (no pair_feature_net.linear_zi / linear_s_p_i)"
    raise ValueError(msg)
