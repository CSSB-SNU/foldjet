"""The one hallucination loop: a spec, a predictor, and gradient descent on a sequence.

This is the procedure :mod:`foldjet.design.hallucination.spec` describes, written
once. A step draws the continuous sequence out of the parameters
(:func:`soft_sequence`), folds the complex, sums the terms
:mod:`foldjet.design.hallucination.losses` computes, rescales the gradient
(:func:`norm_seq_grad`) and takes the SGD step; a stage ramps the options over its
iterations and a schedule is a list of stages. Nothing in here names a predictor.

The parameterisation is ColabDesign's ``soft_seq``, which BoltzDesign1 transcribes and
ef2inv runs the ``soft = 1`` corner of: ``logits = alpha * params + bias``,
``soft = softmax(logits / temp)``, ``hard`` the argmax one-hot with a straight-through
estimator, and the sequence the predictor actually sees is

    ``pseudo = hard * hard_seq + (1 - hard) * (soft * soft_seq + (1 - soft) * params)``

-- note the raw **params**, not the softmax, in the ``soft = 0`` limit: in a logits
stage the predictor is handed unnormalised logits, which is what makes it one.

The update is ColabDesign's too. ``optax.sgd(1.0)`` is the identity on the gradient,
so the whole optimiser is :func:`norm_seq_grad` -- rescale the gradient to
``sqrt(number of live positions)`` -- followed by
``params -= learning_rate * lr_scale * grad``.

One of the three adds a term there that is **not** a loss. ef2inv's step is

    ``logits.grad = norm(structure_grad) + 0.15 * norm(plm_grad)``

-- two gradients, each rescaled on its own and then summed. That cannot be written as
a loss term: ``norm(a) + w * norm(b)`` is not ``norm(d(total)/d(params))`` for any
weighted total, because the rescaling is per gradient and happens after the backward.
It is also not a reason to give ef2inv its own loop, because everything around it is
the same procedure -- so the loop takes :attr:`Hallucination.extra_gradients`, a
callable returning ``(weight, gradient)`` terms, and ``None`` for the two programs
that have none.

The predictor is any callable with the AF2 network's interface,
``model(feats, soft_sequence=..., num_recycles=...)`` returning something that
satisfies :class:`foldjet.design.readout.Predicted`, so the loop can be exercised
against a stub. Three things cross that interface and are handed over beside it: which
of a release's parameter sets a step runs (``select_models``), whether the trunk runs
with dropout (:attr:`Stage.dropout`), and whatever the predictor needs in its own
``feats``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from foldjet.design.hallucination._nvtx import phase
from foldjet.design.hallucination.losses import (
    Layout,
    binder_losses,
    offset_from_residue_index,
    weighted_total,
)
from foldjet.design.hallucination.spec import (
    AA_ALPHABET,
    BINDCRAFT,
    Stage,
    StepValues,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from foldjet.design.hallucination.spec import HallucinationSpec
    from foldjet.design.readout import Predicted

    #: What :attr:`Hallucination.extra_gradients` is: given the loop, the step's
    #: parameters and its options, the ``(weight, gradient)`` terms to add to the
    #: parameter gradient AFTER each has been rescaled by :func:`norm_seq_grad`.
    ExtraGradients = Callable[
        ["Hallucination", Tensor, "StepValues"], Sequence[tuple[float, Tensor]]
    ]

__all__ = [
    "AA_ALPHABET",
    "Hallucination",
    "Stage",
    "StepRecord",
    "StepValues",
    "Trajectory",
    "default_residue_index",
    "initial_sequence",
    "norm_seq_grad",
    "sequence_bias",
    "sequence_string",
    "soft_sequence",
    "stage_trajectory",
]

#: ColabDesign's defaults for a binder trajectory, which BoltzDesign1 and ef2inv keep.
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_ALPHA = 2.0

#: ``_prep_binder`` numbers the hallucinated binder from the target's last residue
#: index plus this, which is what puts the chain break into ``offset``.
BINDER_INDEX_GAP = 50

#: What ``_mutate`` subtracts from the current amino acid so it is never redrawn.
MUTATE_EXCLUDE = 1e8

#: The pLDDT a stage must reach to go on, where a release gates at all.
STAGE_PLDDT_GATE = 0.65


# --------------------------------------------------------------------------------
# the sequence parameterisation
# --------------------------------------------------------------------------------
def sequence_bias(
    binder_len: int,
    spec: HallucinationSpec = BINDCRAFT,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """The ``[binder_len, spec.width]`` sequence bias, pushing the omitted columns out.

    ``spec.omit`` names them as letters of ``spec.alphabet`` (ColabDesign's
    ``omit_AAs``, "C" by default) and ``spec.omit_columns`` by index, which is how
    BoltzDesign1 masks the thirteen entries of Boltz-1's token vocabulary that are not
    a designable amino acid.
    """
    bias = torch.zeros(binder_len, spec.width, device=device, dtype=dtype)
    columns = set(spec.omit_columns)
    for aa in (spec.omit or "").split(","):
        if aa:
            columns.add(spec.alphabet.index(aa))
    for column in sorted(columns):
        bias[..., column] -= spec.omit_bias
    return bias


def initial_sequence(
    binder_len: int,
    spec: HallucinationSpec = BINDCRAFT,
    *,
    seed: int | None = None,
    rng: np.random.RandomState | None = None,
    bias: Tensor | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Draw the initial sequence parameters this release starts from.

    ``spec.init = "normal"`` is ColabDesign's ``scale * normal`` (ef2inv's
    ``build_initial_soft_sequence_logits`` is the same statement); ``"gumbel"`` is
    BoltzDesign1's ``scale * softmax(Gumbel(0, 1) + bias)``, which starts from a
    normalised draw rather than from logits.

    Upstream seeds numpy's global generator in ``set_seed`` and draws the sequence as
    the very first thing afterwards, so seeding here the same way reproduces the exact
    starting point of a BindCraft trajectory. The draw comes from a private
    ``RandomState(seed)`` (the same Mersenne-Twister stream, so the same numbers) and
    not from the global one, which nothing else then moves; ``rng`` hands in the
    run's own, so the trajectory's later draws continue the same stream.
    """
    if rng is None:
        rng = np.random.RandomState(seed) if seed is not None else np.random.mtrand._rand
    if spec.init == "normal":
        x = spec.init_scale * rng.normal(size=(binder_len, spec.width))
        return torch.as_tensor(x, device=device, dtype=dtype)
    if spec.init == "gumbel":
        uniform = rng.uniform(size=(binder_len, spec.width))
        gumbel = torch.as_tensor(-np.log(-np.log(uniform)), device=device, dtype=dtype)
        if bias is not None:
            gumbel = gumbel + bias
        return spec.init_scale * F.softmax(gumbel, dim=-1)
    msg = f"unknown sequence initialisation {spec.init!r}; expected normal or gumbel"
    raise ValueError(msg)


def soft_sequence(
    params: Tensor,
    bias: Tensor | None = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    temp: float | Tensor = 1.0,
    soft: float | Tensor = 0.0,
    hard: float | Tensor = 0.0,
) -> dict[str, Tensor]:
    """Compute ColabDesign's ``soft_seq``: logits -> soft -> hard -> pseudo.

    The returned ``hard`` carries the straight-through estimator
    (``(onehot - soft).detach() + soft``), and ``pseudo`` -- the sequence handed to
    the predictor -- interpolates from the raw parameters through the softmax to the
    one-hot.

    ``temp``, ``soft`` and ``hard`` are the three a stage ramps, and each may be a
    zero-dimensional tensor instead of a float: every use of them here is arithmetic
    that takes either, which is what lets a captured step
    (:mod:`foldjet.design.hallucination.graph`) change them between replays.
    """
    logits = params * alpha
    if bias is not None:
        logits = logits + bias
    soft_seq = F.softmax(logits / temp, dim=-1)
    onehot = F.one_hot(soft_seq.argmax(-1), logits.shape[-1]).to(logits.dtype)
    hard_seq = (onehot - soft_seq).detach() + soft_seq
    pseudo = soft * soft_seq + (1 - soft) * params
    pseudo = hard * hard_seq + (1 - hard) * pseudo
    return {
        "input": params,
        "logits": logits,
        "pssm": F.softmax(logits, dim=-1),
        "soft": soft_seq,
        "hard": hard_seq,
        "pseudo": pseudo,
    }


def norm_seq_grad(grad: Tensor) -> Tensor:
    """Rescale a sequence gradient the way ColabDesign's ``_norm_seq_grad`` does.

    The gradient is renormalised to ``sqrt(number of positions with any gradient)``,
    which makes the step size independent of the binder's length and of how large the
    loss happens to be. BoltzDesign1's ``norm_seq_grad`` and ef2inv's
    ``normalized_gradient_tensor`` are the same four lines. The count is taken, as
    upstream's is, from the squared gradient in its own dtype -- in float32 a position
    whose gradient is below about 1e-22 squares to zero and does not count, and late
    in a trajectory that is half of them -- so this reproduces upstream only when it
    is fed the same dtype.
    """
    eff_len = (grad.square().sum(-1, keepdim=True) > 0).sum(-2, keepdim=True)
    norm = torch.linalg.vector_norm(grad, dim=(-1, -2), keepdim=True)
    return grad * eff_len.to(grad.dtype).sqrt() / (norm + 1e-7)


def sequence_string(seq: Tensor, alphabet: str = AA_ALPHABET) -> str:
    """Turn a one-hot or index sequence into its amino-acid string."""
    index = seq.argmax(-1) if seq.ndim > 1 else seq
    return "".join(alphabet[int(i)] for i in index.flatten())


def default_residue_index(
    target_len: int, binder_len: int, *, gap: int = BINDER_INDEX_GAP
) -> Tensor:
    """ColabDesign's ``_prep_binder`` residue index: target, then a 50-gap."""
    target = torch.arange(target_len)
    binder = target[-1] + gap + torch.arange(binder_len)
    return torch.cat([target, binder])


def stage_trajectory(stages: Sequence[Stage]) -> Iterator[tuple[str, StepValues]]:
    """Yield ``(stage name, options)`` for every step of a schedule.

    The schedule is the part of a hallucination that can be checked without folding
    anything, so it is exposed on its own.
    """
    for stage in stages:
        for i in range(stage.iters):
            yield stage.name, stage.values(i)


# --------------------------------------------------------------------------------
# what the loop records
# --------------------------------------------------------------------------------
@dataclass
class StepRecord:
    """One row of the trajectory log, the fields ColabDesign's ``aux["log"]`` has."""

    step: int
    stage: str
    loss: float
    losses: dict[str, float]
    plddt: float
    ptm: float
    i_ptm: float
    soft: float
    temp: float
    hard: float
    models: list[int]


@dataclass
class Trajectory:
    """What a finished trajectory leaves behind.

    ``terminate`` is BindCraft's own flag -- ``""`` for a trajectory worth optimising,
    ``"Clashing"`` or ``"LowConfidence"`` otherwise -- and ``failures`` the names it
    would have counted in ``failure_csv.csv``. The loop fills ``failures`` from the
    stage gates the spec declares; the structural verdict is the model's own
    (:func:`foldjet.design.bindcraft.verdict`), because only BindCraft has one.
    """

    sequence: str
    positions: Tensor | None
    atom_mask: Tensor | None
    plddt: Tensor
    final_plddt: float
    log: list[StepRecord]
    terminate: str = ""
    failures: list[str] = field(default_factory=list)
    stage_plddt: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------------
class Hallucination:
    """One binder trajectory: the parameters, the schedule and the loop.

    ``model`` is the differentiable predictor, ``feats`` whatever it needs besides the
    sequence (passed through untouched), and ``target_aatype`` the target's sequence
    as the predictor's residue indices -- the loop concatenates its one-hot in front
    of the binder's continuous sequence, which is the ``[L, width]`` the predictor
    differentiates. ``spec`` is the model's row of
    :mod:`foldjet.design.hallucination.spec`; everything it carries can still be
    overridden per run, which is what a release's own settings file does.

    ``extra_gradients`` is for a program that adds a gradient the losses cannot say
    (ef2inv's ESM-C pseudo-perplexity term: see the module docstring, and
    :func:`foldjet.design.ef2inv.pseudo_perplexity_gradient` for the one there is).
    It is called after the loss backward, with ``(loop, params, values)``, and returns
    ``(weight, gradient)`` pairs; each gradient is rescaled by :func:`norm_seq_grad`
    on its own -- as upstream rescales each of its two -- and then added.
    """

    def __init__(
        self,
        model: Any,
        feats: Mapping[str, Any],
        *,
        spec: HallucinationSpec,
        target_aatype: Tensor,
        binder_len: int,
        hotspot: Tensor | None = None,
        residue_index: Tensor | None = None,
        seq_mask: Tensor | None = None,
        learning_rate: float | None = None,
        alpha: float | None = None,
        num_recycles: int | None = None,
        num_models: int | None = None,
        model_count: int | None = None,
        sample_models: bool | None = None,
        select_models: Callable[[list[int]], None] | None = None,
        swap_models: bool = False,
        extra_gradients: ExtraGradients | None = None,
        seed: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model
        self.select_models = select_models
        #: ``select_models`` writes the chosen parameter set into the live storage in
        #: place, so a captured step may be replayed under a different draw each step.
        self.swap_models = swap_models and select_models is not None
        self.extra_gradients = extra_gradients
        self.feats = feats
        self.spec = spec
        self.binder_len = binder_len
        self.target_len = int(target_aatype.shape[0])
        self.alpha = spec.alpha if alpha is None else alpha
        self.learning_rate = (
            spec.learning_rate if learning_rate is None else learning_rate
        )
        self.num_recycles = spec.num_recycles if num_recycles is None else num_recycles
        self.num_models = spec.num_models if num_models is None else num_models
        self.model_count = spec.model_count if model_count is None else model_count
        self.sample_models = (
            spec.sample_models if sample_models is None else sample_models
        )
        self.device = device
        self.dtype = dtype

        self.target_onehot = F.one_hot(target_aatype.to(torch.long), spec.width).to(
            device=device, dtype=dtype
        )
        self.bias = sequence_bias(binder_len, spec, device=device, dtype=dtype)
        # one private stream for the whole trajectory (initial draw, model sampling,
        # mutations): nothing else that draws from NumPy's global generator moves it
        self.rng = (
            np.random.RandomState(seed) if seed is not None else np.random.mtrand._rand
        )
        self.params = initial_sequence(
            binder_len, spec, rng=self.rng, bias=self.bias, device=device, dtype=dtype
        )
        if residue_index is None:
            residue_index = default_residue_index(self.target_len, binder_len)
        self.residue_index = residue_index.to(device=device)
        self.layout = Layout(
            target_len=self.target_len,
            binder_len=binder_len,
            offset=offset_from_residue_index(self.residue_index),
            hotspot=None if hotspot is None else hotspot.to(device=device),
            seq_mask=seq_mask,
        )

        self.step_index = 0
        #: :attr:`bias` on the host, for :meth:`mutate`'s numpy draw; built on demand.
        self._bias_host: np.ndarray | None = None
        #: One captured step per parameter shape, empty unless :meth:`capture` ran;
        #: see :mod:`foldjet.design.hallucination.graph`.
        self.graphs: dict[tuple[int, ...], Any] = {}
        self.log: list[StepRecord] = []
        self.best: dict[str, Any] = {}
        self._pending: list[Any] = []
        self.last: dict[str, Any] = {}

    def restart(self, seed: int | None = None) -> None:
        """Begin another design against the same target, keeping everything built.

        What a second design of one target must not pay again is the model, the
        features, the layout and -- by far the largest -- the captured step: those
        stay. What is a design's own is redrawn: the random stream, the initial
        parameters (written **in place** into the buffer a capture replays, never
        rebound), the step counter, the log and the best-so-far. ``seed`` seeds the new
        stream as ``seed=`` does the constructor's.
        """
        self.flush()
        self.rng = (
            np.random.RandomState(seed) if seed is not None else np.random.mtrand._rand
        )
        fresh = initial_sequence(
            self.binder_len,
            self.spec,
            rng=self.rng,
            bias=self.bias,
            device=self.device,
            dtype=self.dtype,
        )
        with torch.no_grad():
            self.params.copy_(fresh)
        self.step_index = 0
        self.log = []
        self.best = {}
        self.last = {}
        self._pending = []

    @property
    def offset(self) -> Tensor:
        """The residue-index difference matrix the contact terms read."""
        return self.layout.offset

    @property
    def hotspot(self) -> Tensor | None:
        """The target residues a cross-chain term restricts itself to."""
        return self.layout.hotspot

    # -- the model ----------------------------------------------------------------
    def full_sequence(self, binder_seq: Tensor) -> Tensor:
        """Concatenate the target's one-hot in front of the binder's sequence."""
        return torch.cat([self.target_onehot, binder_seq], dim=0)

    def model_numbers(self) -> list[int]:
        """Pick the parameter sets this step runs (ColabDesign ``_get_model_nums``)."""
        count = min(self.num_models, self.model_count)
        if self.sample_models and count != self.model_count:
            return [
                int(i)
                for i in self.rng.choice(
                    list(range(self.model_count)), (count,), replace=False
                )
            ]
        return list(range(count))

    def forward(
        self, binder_seq: Tensor, *, models: Sequence[int], select: bool = True
    ) -> Predicted:
        """Fold the complex for one continuous binder sequence.

        The predictor contract takes the sequence and the recycle count only, so which
        of a release's parameter sets a step runs is handed to ``select_models``
        (BindCraft's ``sample_models``: one of the five, drawn per step; ef2inv's
        ``replicate_choice``: one of two) before the call rather than passed through it.
        """
        if select and self.select_models is not None:
            self.select_models(list(models))
        return self.model(
            self.feats,
            soft_sequence=self.full_sequence(binder_seq),
            num_recycles=self.num_recycles,
        )

    def losses(
        self, output: Predicted, seq: Mapping[str, Tensor], temp: float | Tensor
    ) -> dict[str, Tensor]:
        """Compute every loss term for one forward pass."""
        return binder_losses(
            output, self.spec, self.layout, seq_logits=seq["logits"], temp=temp
        )

    # -- one step -----------------------------------------------------------------
    def binder_plddt(self, output: Predicted) -> Tensor:
        """Return the pLDDT of the binder residues only."""
        return output.plddt[-self.binder_len :]

    def record(
        self,
        stage: Stage,
        values: StepValues,
        output: Predicted,
        *,
        losses: Mapping[str, Tensor],
        total: Tensor,
        models: Sequence[int],
        params: Tensor | None = None,
        defer: bool = False,
    ) -> StepRecord:
        """Append one row to the log and update the best-so-far (by ``loss``).

        ``defer``: do not read the row's numbers now. The row is appended with NaN
        placeholders, the numbers stay on the device, the best-so-far is chosen on the
        device (``torch.where`` over the same strict ``<``), and :meth:`flush` fills
        every pending row in one transfer, so a captured step's host never waits for
        the step it just replayed. :meth:`run_stage`, :meth:`best_plddt` and
        :meth:`finish` flush; read ``log`` after one of them.

        ``params``: the parameters this row's loss was computed from, where they are
        not the loop's current ones -- a captured step updates in place, so by the
        time the row is built ``self.params`` holds the *next* step's parameters and
        the sequence this row is about is the copy the capture kept.

        The numbers a row holds are device scalars and ``float()`` on each of them is
        a synchronising copy, so BindCraft's row -- the total, eleven terms and the
        two confidences -- would stop the host fourteen times a step for numbers that
        all finished at the same moment. They are read in one transfer instead
        (:func:`_read_scalars`): the same floats, one synchronisation.
        """
        plddt = getattr(output, "plddt", None)
        names = list(losses)
        heads = [
            name for name in ("ptm", "iptm") if getattr(output, name, None) is not None
        ]
        if defer:
            return self._record_deferred(
                stage,
                values,
                output,
                losses=losses,
                total=total,
                models=models,
                params=params,
                names=names,
                heads=heads,
            )
        read = _read_scalars(
            [
                total.detach(),
                *(losses[k].detach() for k in names),
                *(getattr(output, name).detach() for name in heads),
            ]
        )
        values_by_name = dict(zip(names, read[1 : 1 + len(names)], strict=True))
        heads_by_name = dict(zip(heads, read[1 + len(names) :], strict=True))
        row = StepRecord(
            step=self.step_index,
            stage=stage.name,
            loss=read[0],
            losses=values_by_name,
            plddt=1 - values_by_name["plddt"] if "plddt" in values_by_name else 0.0,
            ptm=heads_by_name.get("ptm", 0.0),
            i_ptm=heads_by_name.get("iptm", 0.0),
            soft=values.soft,
            temp=values.temp,
            hard=values.hard,
            models=list(models),
        )
        self.log.append(row)
        aux = {
            "loss": row.loss,
            "plddt": None
            if plddt is None
            else (plddt.detach().clone() if params is not None else plddt.detach()),
            "positions": _detached(output, "positions", keep=params is not None),
            "atom_mask": _detached(output, "atom_mask", keep=params is not None),
            "params": (self.params if params is None else params).detach().clone(),
            "step": self.step_index,
        }
        self.last = aux
        if not self.best or row.loss < self.best["loss"]:
            self.best = aux
        return row

    def _record_deferred(
        self,
        stage: Stage,
        values: StepValues,
        output: Predicted,
        *,
        losses: Mapping[str, Tensor],
        total: Tensor,
        models: Sequence[int],
        params: Tensor | None,
        names: list[str],
        heads: list[str],
    ) -> StepRecord:
        """:meth:`record` without a host read: see its ``defer``."""
        plddt = getattr(output, "plddt", None)
        nan = float("nan")
        row = StepRecord(
            step=self.step_index,
            stage=stage.name,
            loss=nan,
            losses=dict.fromkeys(names, nan),
            plddt=nan if "plddt" in names else 0.0,
            ptm=nan if "ptm" in heads else 0.0,
            i_ptm=nan if "iptm" in heads else 0.0,
            soft=values.soft,
            temp=values.temp,
            hard=values.hard,
            models=list(models),
        )
        vector = torch.stack(
            [
                total.detach().reshape(()),
                *(losses[k].detach().reshape(()) for k in names),
                *(getattr(output, name).detach().reshape(()) for name in heads),
            ]
        ).to(torch.float64)
        self.log.append(row)
        self._pending.append((row, vector, names, heads))
        loss = vector[0]
        aux = {
            "loss": loss,
            "plddt": None if plddt is None else plddt.detach().clone(),
            "positions": _detached(output, "positions", keep=True),
            "atom_mask": _detached(output, "atom_mask", keep=True),
            "params": (self.params if params is None else params).detach().clone(),
            "step": torch.tensor(self.step_index, device=loss.device),
        }
        self.last = aux
        best = self.best
        if not best:
            self.best = aux
            return row
        old = {
            key: (
                torch.as_tensor(value, dtype=aux[key].dtype, device=loss.device)
                if key in ("loss", "step")
                else value
            )
            for key, value in best.items()
        }
        better = loss < old["loss"]  # the host path's strict <, on the device
        self.best = {
            key: (
                new
                if new is None
                else torch.where(better.reshape((1,) * new.dim()), new, old[key])
            )
            for key, new in aux.items()
        }
        return row

    def flush(self) -> None:
        """Fill the rows a deferred :meth:`record` left pending, in one transfer."""
        pending, self._pending = self._pending, []
        if not pending:
            return
        host = torch.stack([vector for _, vector, _, _ in pending]).tolist()
        for (row, _, names, heads), numbers in zip(pending, host, strict=True):
            row.loss = numbers[0]
            row.losses = dict(zip(names, numbers[1 : 1 + len(names)], strict=True))
            tail = dict(zip(heads, numbers[1 + len(names) :], strict=True))
            if "plddt" in row.losses:
                row.plddt = 1 - row.losses["plddt"]
            row.ptm = tail.get("ptm", 0.0)
            row.i_ptm = tail.get("iptm", 0.0)

    def clear_best(self) -> None:
        """Forget the best-so-far, as BindCraft does between stages."""
        self.best = {}

    def _best_plddt_tensor(self) -> Tensor | None:
        """The best step's mean binder pLDDT as a device scalar copy (no host read)."""
        best = self.best or self.last
        if not best or best.get("plddt") is None:
            return None
        return best["plddt"][-self.binder_len :].mean().detach().clone()

    def best_plddt(self) -> float:
        """Return the binder pLDDT of the best step, rounded as BindCraft rounds it."""
        self.flush()
        best = self.best or self.last
        if not best or best.get("plddt") is None:
            return 0.0
        return round(float(best["plddt"][-self.binder_len :].mean()), 2)

    def sequence(self, params: Tensor, values: StepValues) -> dict[str, Tensor]:
        """Draw this step's sequence out of ``params`` (:func:`soft_sequence`).

        A step builds this once for the fold, and an
        :attr:`extra_gradients` term builds its own -- the fold's graph is gone by the
        time it runs, which is exactly why upstream's ef2inv recomputes
        ``design = softmax(logits / T)`` before its second backward.
        """
        return soft_sequence(
            params,
            self.bias,
            alpha=self.alpha,
            temp=values.temp,
            soft=values.soft,
            hard=values.hard,
        )

    def gradient_step(
        self, stage: Stage, values: StepValues, *, defer: bool = False
    ) -> StepRecord:
        """Run one forward, one backward and one update.

        Upstream draws the parameters with numpy (float64) and updates them outside
        the jitted program, where jax's promotion makes them float32 from the first
        step on; we keep them in ``dtype`` throughout, which is the same thing from
        step 1.

        If this shape has a captured step (:meth:`capture`), the step is that graph's
        replay -- the same seven lines, issued once.
        """
        captured = self.graphs.get(tuple(self.params.shape))
        if captured is not None:
            return captured.step(stage, values, defer=defer)
        params = self.params.detach().requires_grad_(requires_grad=True)
        seq = self.sequence(params, values)
        models = self.model_numbers()
        output = self.forward(seq["pseudo"], models=models)
        losses = self.losses(output, seq, values.temp)
        total = weighted_total(losses, self.spec.weights)
        (grad,) = torch.autograd.grad(total, params)
        row = self.record(
            stage, values, output, losses=losses, total=total, models=models
        )
        normalise = norm_seq_grad if self.spec.normalise_gradient else (lambda g: g)
        update = normalise(grad)
        if self.extra_gradients is not None:
            for weight, extra in self.extra_gradients(self, params, values):
                update = update + weight * normalise(extra)
        scale = values.lr_scale if self.spec.scale_learning_rate else 1.0
        self.params = params.detach() - self.learning_rate * scale * update
        self.step_index += 1
        return row

    def capture(self, stage: Stage, values: StepValues, **kwargs: Any) -> Any:
        """Capture this shape's gradient step as one CUDA graph, and keep it.

        A trajectory folds one complex at one length, so the capture is made once and
        every later step of that shape replays it; :meth:`run_stage` and
        :meth:`gradient_step` use it as soon as it exists. See
        :mod:`foldjet.design.hallucination.graph` for what has to be true of the
        predictor for a capture to succeed, and for what a refusal tells you.
        """
        from foldjet.design.hallucination.graph import capture_step  # noqa: PLC0415

        captured = capture_step(self, stage, values, **kwargs)
        self.graphs[tuple(self.params.shape)] = captured
        return captured

    # -- the stages ---------------------------------------------------------------
    def run_stage(self, stage: Stage) -> None:
        """Run one stage of the schedule to its end."""
        if stage.clear_best:
            self.clear_best()
        if stage.kind == "semigreedy":
            self.run_semigreedy(stage)
            return
        for i in range(stage.iters):
            self.gradient_step(stage, stage.values(i), defer=True)

    def predict(self, index: Tensor, *, models: Sequence[int]) -> dict[str, Any]:
        """Fold one discrete sequence the way ColabDesign's ``predict`` does.

        ``predict`` sets ``hard=1, soft=0, temp=1`` and no dropout, so the model sees
        the one-hot of ``index`` exactly. It also re-sets the sequence *without* a
        bias -- upstream's ``predict`` passes ``bias=None`` into ``set_seq``, which
        zeroes it for the duration of the call -- so the logits of a greedy step carry
        no ``-1e6`` on the omitted amino acids. Nothing downstream of ``pseudo``
        depends on it (the parameters are already one-hot), and the mutation step
        reads the trajectory's own bias, which is restored.
        """
        params = F.one_hot(index.to(torch.long), self.spec.width).to(
            device=self.device, dtype=self.dtype
        )
        with torch.no_grad():
            seq = soft_sequence(
                params,
                None,
                alpha=self.alpha,
                temp=1.0,
                soft=0.0,
                hard=1.0,
            )
            output = self.forward(seq["pseudo"], models=models)
            losses = self.losses(output, seq, 1.0)
            total = weighted_total(losses, self.spec.weights)
        return {
            "params": params,
            "index": index,
            "output": output,
            "losses": losses,
            "total": total,
            "seq": seq,
        }

    def mutate(
        self, index: np.ndarray, plddt: np.ndarray, mutation_rate: int = 1
    ) -> np.ndarray:
        """Draw one point mutation, ColabDesign's ``_mutate``.

        The position is drawn with probability ``max(1 - pLDDT, 0)`` and the new amino
        acid from the softmax of the bias with the current one excluded, which is what
        keeps the omitted amino acids out of the greedy stage too. BoltzDesign1's
        ``_mutate`` is the same draw with ``torch.multinomial``.

        The draw is numpy's, so the bias has to be on the host; it is the same bias
        every time (nothing writes :attr:`bias` after the trajectory is built), so it
        is copied once per trajectory rather than once per try -- a greedy step makes
        one try per binder residue.
        """
        out = np.array(index)
        i_prob = np.maximum(1 - plddt, 0)
        i_prob[np.isnan(i_prob)] = 0
        if self._bias_host is None:
            self._bias_host = self.bias.detach().cpu().numpy()
        bias = self._bias_host
        width = self.spec.width
        for _ in range(mutation_rate):
            i = self.rng.choice(np.arange(out.shape[-1]), p=i_prob / i_prob.sum())
            a_logits = bias[i] - np.eye(width)[out[i]] * MUTATE_EXCLUDE
            p = np.exp(a_logits - a_logits.max())
            p = p / p.sum()
            out[i] = int((p.cumsum(-1) >= self.rng.uniform()).argmax(-1))
        return out

    def run_semigreedy(self, stage: Stage) -> None:
        """Run the point-mutation stage: ``tries`` mutations a step, keep the best.

        ColabDesign's ``design_pssm_semigreedy`` can bias the mutations with the PSSM
        the gradient stages ended on, but BindCraft calls it with ``soft_iters=0``,
        which is the branch that never sets ``seq_logits`` -- so the mutations here
        are drawn from the bias alone, as upstream's are.
        """
        values = stage.values(0)
        index = self.current_index()
        state = self.predict(index, models=self.model_numbers())
        plddt = self.binder_plddt(state["output"]).cpu().numpy()
        for _ in range(stage.iters):
            models = self.model_numbers()
            tries = [
                self.predict(
                    torch.as_tensor(self.mutate(index.cpu().numpy(), plddt)),
                    models=models,
                )
                for _ in range(stage.tries)
            ]
            state = min(tries, key=lambda t: float(t["total"]))
            index = state["index"].to(self.params.device)
            self.params = state["params"]
            self.record(
                stage,
                values,
                state["output"],
                losses=state["losses"],
                total=state["total"],
                models=models,
            )
            plddt = self.binder_plddt(state["output"]).cpu().numpy()
            self.step_index += 1

    def current_index(self) -> Tensor:
        """Return the current sequence as indices, ``aux["seq"]["logits"].argmax``."""
        logits = self.params * self.alpha + self.bias
        return logits.argmax(-1)

    # -- the whole trajectory -----------------------------------------------------
    def run(
        self,
        stages: Sequence[Stage] | None = None,
        *,
        gate: float | None = None,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> Trajectory:
        """Run the schedule, stopping early when a stage misses the pLDDT gate.

        ``stages`` defaults to the spec's own schedule. BindCraft gates after the
        logit stages, after the softmax stage and after the one-hot stage, each on the
        binder pLDDT of the best step so far, and records which gate a trajectory died
        at (``spec.gate_failures``); BoltzDesign1 and ef2inv declare no gate and run
        every stage.
        """
        if stages is None:
            stages = self.spec.stages
        if gate is None:
            gate = self.spec.stage_gate
        stage_plddt: dict[str, float] = {}
        failures: list[str] = []
        snapshots: list[tuple[str, Tensor | None]] = []
        for stage in stages:
            with phase(f"stage:{stage.name}"):
                self.run_stage(stage)
            failure = self.spec.gate_failures.get(stage.name)
            gated = gate is not None and failure is not None
            if not gated and on_stage is None:
                # nobody decides on this stage's pLDDT now: keep it on the device and
                # read every such stage in one transfer at the end, so the host does
                # not stop the card between stages
                snapshots.append((stage.name, self._best_plddt_tensor()))
                continue
            with phase("stage.gate_read"):
                plddt = self.best_plddt()
            stage_plddt[stage.name] = plddt
            if on_stage is not None:
                on_stage(stage.name, plddt)
            if gated and plddt <= gate:
                failures.append(failure)
                break
        with phase("run.flush"):
            self.flush()
        for name, value in snapshots:
            stage_plddt[name] = 0.0 if value is None else round(float(value), 2)
        return self.finish(stage_plddt, failures)

    def finish(
        self, stage_plddt: Mapping[str, float], failures: Sequence[str]
    ) -> Trajectory:
        """Build the trajectory record of the best step this run saw."""
        self.flush()
        best = self.best or self.last
        if not best:
            msg = "no step was run, so there is no trajectory to finish"
            raise RuntimeError(msg)
        return Trajectory(
            sequence=sequence_string(
                (best["params"] * self.alpha + self.bias).argmax(-1),
                self.spec.alphabet,
            ),
            positions=best["positions"],
            atom_mask=best["atom_mask"],
            plddt=best["plddt"],
            final_plddt=self.best_plddt(),
            log=self.log,
            failures=list(failures),
            stage_plddt=dict(stage_plddt),
        )


def _read_scalars(values: Sequence[Tensor]) -> list[float]:
    """Bring several device scalars to the host in one transfer.

    ``float(t)`` on a CUDA tensor synchronises, so reading a row's numbers one at a
    time pays one stall per number for values that were all finished together.
    Stacked, they come back in one copy, and as the same floats -- widening a scalar
    to Python's double is exact from every float dtype. A list that cannot be stacked
    (mixed dtype or device: a float64 check, a head a predictor left on the host) is
    read one by one, as it always was.
    """
    if not values:
        return []
    first = values[0]
    if all(v.dtype == first.dtype and v.device == first.device for v in values):
        return torch.stack([v.reshape(()) for v in values]).tolist()
    return [float(v) for v in values]


def _detached(output: Predicted, name: str, *, keep: bool = False) -> Tensor | None:
    """A field of a prediction off the autograd graph, ``None`` where it has none.

    ``keep``: copy it. A captured step's outputs are the graph's own memory, which the
    next replay overwrites, so a best-so-far that outlives the step must not be a view.
    """
    value = getattr(output, name, None)
    if value is None:
        return None
    return value.detach().clone() if keep else value.detach()


#: The name the loop had while BindCraft was the only one of these in the repository.
BinderHallucination = Hallucination
