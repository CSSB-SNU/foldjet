"""Checks of a release against FoldJet's spec, before anything is mapped.

A converter reads block counts and widths off the checkpoint; the graph that
loads the blob is built from FoldJet's spec of the model name. If the two
disagree the blob would still load and be wrong everywhere, so a converter
compares them first with :func:`check_dimensions`, and a release that ships
its sampler settings is compared with :func:`check_sampler`.
"""

# SPDX-License-Identifier: Apache-2.0
# Builds on af3-any-model (sokrypton/alphafold3, branch af3-any-model; now
# sokrypton/colabfold-jax). Notice: licenses/THIRD_PARTY_NOTICES.md.
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

#: Absolute tolerance of a released float setting against the spec's value.
SAMPLER_TOLERANCE = 1e-9


def check_dimensions(
    model: str, actual: Mapping[str, object], expected: Mapping[str, object]
) -> None:
    """Refuse ``actual`` (read off the release) unless it has ``expected``'s values."""
    differences = [
        f"{name} is {actual[name]}, expected {value}"
        for name, value in expected.items()
        if actual[name] != value
    ]
    if differences:
        message = f"Checkpoint does not match {model}: " + "; ".join(differences)
        raise ValueError(message)


def check_sampler(
    model: str,
    released: Mapping[str, object],
    expected: Mapping[str, float],
    tolerance: float = SAMPLER_TOLERANCE,
) -> None:
    """Refuse released sampler settings that differ from ``expected``.

    A setting the release does not state is not compared.
    """
    differences = {
        name: (released[name], value)
        for name, value in expected.items()
        if released.get(name) is not None
        and abs(float(released[name]) - value) > tolerance  # type: ignore[arg-type]
    }
    if differences:
        message = f"Release sampler does not match {model}: {differences}"
        raise ValueError(message)
