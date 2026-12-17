"""Public prediction results, independent of CLI parsing and automatic persistence."""
# ruff: noqa: PLC0415 - output/Torch dependencies stay behind result operations

# ruff: noqa: TC001, TC002, TC003 - public runtime type introspection

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from foldjet.models.io.output import Decoded
from foldjet.prediction import Prediction


@dataclass(frozen=True, repr=False)
class PredictionResult:
    """One target's CPU prediction, mmCIF strings and execution metadata."""

    name: str
    prediction: Prediction
    cifs: tuple[str, ...]
    report: dict[str, Any]
    _decoded: Decoded = field(repr=False, compare=False)
    output_dir: Path | None = None
    _images: tuple[str, ...] = field(default=(), repr=False)

    def __repr__(self) -> str:
        where = f", output_dir={str(self.output_dir)!r}" if self.output_dir else ""
        return (
            f"PredictionResult(name={self.name!r}, samples={len(self.cifs)}, "
            f"coords_shape={tuple(self.coords.shape)}{where})"
        )

    @property
    def coords(self) -> torch.Tensor:
        """Coordinates in angstroms, shaped [samples, atoms, 3]."""
        return self.prediction.coords

    @property
    def plddt(self) -> torch.Tensor | None:
        """Per-token confidence on [0, 1], when the model provides it."""
        return self.prediction.plddt

    @classmethod
    def from_decoded(
        cls, decoded: Decoded, *, expected_samples: int, images: tuple[str, ...] = ()
    ) -> PredictionResult:
        """Detach outputs from model/graph storage and validate without writing."""
        import json

        from foldjet.models.io.output import (
            cpu_tree,
            json_value,
            prediction_report,
            validate_decoded,
        )
        from foldjet.prediction import Prediction

        prediction = Prediction(**validate_decoded(decoded, expected_samples))
        report = json_value(prediction_report(decoded))
        json.dumps(report, allow_nan=False)
        detached = replace(
            decoded,
            prediction=prediction,
            report=report,
            raw=cpu_tree(decoded.raw),
            arrays=cpu_tree(decoded.arrays),
            image_distogram=cpu_tree(decoded.image_distogram),
        )
        return cls(
            decoded.name,
            prediction,
            tuple(decoded.cifs),
            report,
            detached,
            _images=images,
        )

    def save(self, directory: str | Path) -> PredictionResult:
        """Save standard prediction artifacts to a caller-owned directory."""
        from foldjet.models.io.output import write_output
        from foldjet.models.io.paths import output_directory

        path = output_directory(directory)
        report = write_output(
            replace(self._decoded, report=dict(self.report)),
            path,
            expected_samples=self.prediction.n_samples,
            images=self._images,
            within_runs=False,
        )
        return replace(self, report=report, output_dir=path)


class DeferredFinish:
    """The CPU end of one sample (decode -> PredictionResult), run off the GPU thread.

    Returned by the staged entries (`Predictor.sample_diffusion`,
    `Predictor.sample_diffusion_group`) under ``execution.deferred_finish``: the
    sample's GPU work is queued, its outputs are copied and an event is recorded.
    """

    def __init__(
        self, fn: Callable[[], PredictionResult], event: torch.cuda.Event
    ) -> None:
        self._fn = fn
        self._event = event

    def result(self) -> PredictionResult:
        """Wait for the sample's GPU work (polling: the GIL stays free), then decode."""
        while not self._event.query():
            time.sleep(0.001)
        return self._fn()
