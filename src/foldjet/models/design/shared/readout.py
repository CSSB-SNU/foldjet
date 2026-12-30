"""What a design loop reads off a structure predictor, whichever predictor it is.

A hallucination loop never calls AlphaFold 2, Boltz-1 or ESMFold2 by name. It folds
something and then reads a distogram, a confidence, a pTM, some coordinates -- and
every one of those three releases produces exactly those quantities. This module is
that reading, written once:

* :class:`Prediction` is the record, every field optional but ``distogram_logits``,
  because a loss term asks for what it needs and a predictor that has no such head
  simply cannot carry the term (:meth:`Prediction.require`, which raises by name
  rather than by ``AttributeError`` three frames in);
* :class:`DistogramBins` is the one thing the three really do spell differently --
  AlphaFold's 64 edges, Boltz-1's 64 midpoints over 2..22 A, ESMFold2's 128 over
  2..52 -- so the bin centres are data on the model's spec, not a lookup on a bin
  count;
* :class:`Predicted` is the structural contract: anything with these attributes is a
  prediction, which is what lets :class:`foldjet.models.design.models.af2.AF2Output` be one without
  importing anything from here.

**Not** :class:`foldjet.runtime.prediction.Prediction`, and the two should stay apart.
That one is what every predictor in this repo *returns*, for a writer, a scorer
or a benchmark to read, and it is built for that: ``coords`` is required and
validated as ``(n_samples, n_atoms, 3)``, every confidence head must match that
sample axis, and the record is frozen and checked on construction. A design step
has no sample axis, folds one thing, may not run the structure module at all --
so ``distogram_logits`` is what it cannot do without, not ``coords`` -- carries
tensors that are on the autograd graph, and builds one of these on every one of
a few hundred steps. Merging the two would mean dropping the validation that
makes the first one worth having.

``AF2Output`` is kept as an alias of :class:`Prediction` so that code written against
that name while there was only AlphaFold 2 keeps working. The alias is NOT
:class:`foldjet.models.design.models.af2.AF2Output`: that class is the AF2 network's own output and
stays where it is, field for field identical to this one, so it satisfies
:class:`Predicted` and every loss takes it unchanged.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "AF2Output",
    "DistogramBins",
    "Predicted",
    "Prediction",
]


@dataclasses.dataclass(frozen=True)
class DistogramBins:
    """Where a release's distogram bins sit, in angstrom.

    The three predictors a design loop folds with disagree only in how they say this,
    so it is a field and not a lookup on the bin count:

    ``kind="edges"`` is ColabDesign's ``get_dgram_bins`` for AlphaFold: a zero
    followed by ``linspace(first, last, bins - 1)``, which is what every BindCraft
    contact term was fitted against.

    ``kind="midpoints"`` is what Boltz-1 and ESMFold2 both build (BoltzDesign1's
    ``get_mid_points``, the ESM cookbook's of the same name): take
    ``linspace(first, last, bins - 1)``, put ``below`` in front and ``above`` behind,
    and the bin values are the midpoints of that ladder.

    ``kind="linspace"`` is Mosaic's reading of Boltz-2: ``linspace(first, last, bins)``,
    the bin index read straight as a distance (``DISTOGRAM_BINS = np.linspace(2, 22,
    64)``), which is neither of the two above.

    A contact cutoff is then compared against :meth:`values`, and nothing downstream
    has to know which release it came from.
    """

    bins: int
    first: float
    last: float
    kind: str = "edges"
    #: ``kind="midpoints"`` only: the edge below the first and above the last.
    below: float = 0.0
    above: float = 0.0
    #: :meth:`values` per ``(device, dtype)``; not part of what this record *is*, so
    #: it is out of the comparison and out of the hash.
    _cache: dict[tuple[torch.device | None, torch.dtype], Tensor] = dataclasses.field(
        default_factory=dict, compare=False, repr=False
    )

    def values(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """The ``[bins]`` distance each bin stands for.

        A hallucination asks for this once a step and the answer never changes, so it
        is built once per ``(device, dtype)`` and handed back. The tensor is shared:
        every reader here is a comparison or a weighted sum, none of them writes to
        it, and a caller that means to must take its own copy.

        It is built with ``full`` and ``linspace`` rather than from a Python list,
        which matters beyond the saving: ``torch.tensor([x], device="cuda")`` is a
        host-to-device copy, and a step that holds one cannot be captured as a CUDA
        graph.
        """
        key = (device, dtype)
        cached = self._cache.get(key)
        if cached is None:
            cached = self._build(device=device, dtype=dtype)
            self._cache[key] = cached
        return cached

    def _build(self, *, device: torch.device | None, dtype: torch.dtype) -> Tensor:
        """Build the bin values this release's ``kind`` describes."""
        if self.kind == "edges":
            zero = torch.zeros(1, device=device, dtype=dtype)
            inner = torch.linspace(
                self.first, self.last, self.bins - 1, device=device, dtype=dtype
            )
            return torch.cat([zero, inner])
        if self.kind == "midpoints":
            inner = torch.linspace(
                self.first, self.last, self.bins - 1, device=device, dtype=dtype
            )
            ladder = torch.cat(
                [
                    torch.full((1,), self.below, device=device, dtype=dtype),
                    inner,
                    torch.full((1,), self.above, device=device, dtype=dtype),
                ]
            )
            return (ladder[:-1] + ladder[1:]) / 2
        if self.kind == "linspace":
            return torch.linspace(
                self.first, self.last, self.bins, device=device, dtype=dtype
            )
        msg = (
            f"unknown distogram bin kind {self.kind!r}; "
            "expected edges, midpoints or linspace"
        )
        raise ValueError(msg)


#: AlphaFold's 64 bins as ColabDesign reads them, which is what BindCraft descends.
ALPHAFOLD_BINS = DistogramBins(bins=64, first=2.3125, last=21.6875, kind="edges")

#: AlphaFold's 39-bin template distogram.
ALPHAFOLD_TEMPLATE_BINS = DistogramBins(bins=39, first=4.5, last=52.0, kind="edges")

#: Boltz-1's 64 bins, 2 to 22 A, as BoltzDesign1's ``get_mid_points`` builds them.
BOLTZ1_BINS = DistogramBins(
    bins=64, first=2.0, last=22.0, kind="midpoints", below=1.0, above=27.0
)

#: Boltz-2's 64 bins as Mosaic reads them (``mosaic.models.boltz2.DISTOGRAM_BINS``).
MOSAIC_BOLTZ2_BINS = DistogramBins(bins=64, first=2.0, last=22.0, kind="linspace")

#: ESMFold2's 128 bins, 2 to 52 A, as the ESM cookbook's ``get_mid_points`` builds them.
ESMFOLD2_BINS = DistogramBins(
    bins=128, first=2.0, last=52.0, kind="midpoints", below=1.0, above=57.0
)


@runtime_checkable
class Predicted(Protocol):
    """What a design loop needs a folded structure to be.

    A structural protocol on purpose: :class:`foldjet.models.design.models.af2.AF2Output` is the AF2
    network's own output type and satisfies this without importing it, and a stub in a
    test satisfies it by having the attributes. Everything but
    ``distogram_logits`` may be absent -- read one through
    :meth:`Prediction.require` so a missing head is named.
    """

    distogram_logits: Tensor


@dataclasses.dataclass
class Prediction:
    """One folded structure, with the autograd graph intact.

    The fields are AlphaFold 2's, which is the widest of the three: a predictor that
    has no such head leaves it ``None`` and a loss term that wanted it refuses by name.
    Every float field is a real part of the graph whenever the sequence was.

    This is the record a predictor adapter builds; it is not the only accepted type.
    Anything with these attributes is a prediction (:class:`Predicted`), which is why
    the AF2 network's own :class:`foldjet.models.design.models.af2.AF2Output` -- the same ten fields,
    none of them optional -- goes into every loss unchanged.
    """

    distogram_logits: Tensor
    """``[L, L, bins]``; the only field every predictor has."""

    positions: Tensor | None = None
    """``[L, atoms, 3]`` coordinates, angstrom."""

    atom_mask: Tensor | None = None
    """``[L, atoms]``, which atom slots are real. Carries no gradient."""

    plddt: Tensor | None = None
    """``[L]``, 0..1 (NOT 0..100: the adapter divides)."""

    pae: Tensor | None = None
    """``[L, L]``, angstrom."""

    ptm: Tensor | None = None
    """Scalar."""

    iptm: Tensor | None = None
    """Scalar."""

    aligned_error_logits: Tensor | None = None
    """``[L, L, bins]``."""

    single: Tensor | None = None
    """``[L, d_single]``."""

    pair: Tensor | None = None
    """``[L, L, d_pair]``."""

    def require(self, field: str, *, term: str) -> Tensor:
        """The named field, or a refusal that says which loss term wanted it.

        ``spec.terms`` asks for a term, the term asks for a field; a predictor that
        has no such head is a configuration mistake and this is where it is caught,
        rather than as an ``AttributeError`` inside an arithmetic expression.
        """
        value = getattr(self, field, None)
        if value is None:
            msg = (
                f"the {term!r} loss needs {field!r}, which this prediction has not "
                "got: the predictor has no such head"
            )
            raise ValueError(msg)
        return value

    def detach(self) -> Prediction:
        """A copy off the autograd graph (for logging a trajectory)."""
        return Prediction(
            **{
                f.name: (None if (v := getattr(self, f.name)) is None else v.detach())
                for f in dataclasses.fields(self)
            }
        )


#: The name the contract had while AlphaFold 2 was the only predictor. It is this
#: record, not :class:`foldjet.models.design.models.af2.AF2Output` -- that one is the network's own
#: output and is accepted everywhere by :class:`Predicted`, unchanged.
AF2Output = Prediction


def require(prediction: Predicted, field: str, *, term: str) -> Tensor:
    """:meth:`Prediction.require` for any :class:`Predicted`, AF2's included."""
    own = getattr(prediction, "require", None)
    if own is not None:
        return own(field, term=term)
    value = getattr(prediction, field, None)
    if value is None:
        msg = (
            f"the {term!r} loss needs {field!r}, which this prediction has not got: "
            "the predictor has no such head"
        )
        raise ValueError(msg)
    return value
