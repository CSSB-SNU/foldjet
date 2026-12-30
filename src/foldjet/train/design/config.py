"""``--set KEY=VALUE`` overrides onto a config dataclass (every trainer's parser)."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

TRUE = ("1", "true", "yes")


def parse_value(default: object, raw: str) -> object:
    """Convert ``raw`` to the type of ``default``.

    bool: 1 / true / yes; str: as is; tuple and numbers: JSON.
    """
    if isinstance(default, bool):
        return raw.lower() in TRUE
    if isinstance(default, str):
        return raw
    if isinstance(default, tuple):
        return tuple(json.loads(raw))
    return type(default)(json.loads(raw))


def parse_overrides[T](
    config: T,
    items: Sequence[str],
    *,
    reserved: Collection[str] = (),
    label: str = "training",
) -> dict[str, object]:
    """Return ``{field: value}`` of the ``KEY=VALUE`` items, typed like ``config``.

    ``reserved``: fields that have their own command-line option (refused here).
    """
    fields = dataclasses.fields(config)  # type: ignore[arg-type]
    known = {f.name for f in fields} - set(reserved)
    values: dict[str, object] = {}
    for item in items:
        key, _, raw = item.partition("=")
        if key not in known:
            message = (
                f"--set {item}: not a {label} hyper-parameter (one of {sorted(known)})"
            )
            raise ValueError(message)
        values[key] = parse_value(getattr(config, key), raw)
    return values


def apply_overrides[T](
    config: T,
    items: Sequence[str],
    *,
    reserved: Collection[str] = (),
    label: str = "training",
) -> T:
    """Set the ``KEY=VALUE`` items on ``config`` (in place) and return it."""
    for key, value in parse_overrides(
        config, items, reserved=reserved, label=label
    ).items():
        setattr(config, key, value)
    return config
