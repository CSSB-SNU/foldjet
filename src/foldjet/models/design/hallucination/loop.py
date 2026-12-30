"""The one hallucination loop: a spec, a predictor, and gradient descent on a sequence.

This is the procedure :mod:`foldjet.models.design.hallucination.spec` describes, written
once. A step draws the continuous sequence out of the parameters
(:func:`soft_sequence`), folds the complex, sums the terms
:mod:`foldjet.models.design.hallucination.losses` computes, rescales the gradient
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
satisfies :class:`foldjet.models.design.shared.readout.Predicted`, so the loop can be exercised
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

from foldjet.models.design.hallucination._nvtx import phase
from foldjet.models.design.hallucination.losses import (
    Layout,
    binder_losses,
    offset_from_residue_index,
    weighted_total,
)
from foldjet.models.design.hallucination.optim import make_optimiser
from foldjet.models.design.hallucination.optimiser import (
    apgm_input,
    apgm_next,
    project_simplex,
)
from foldjet.models.design.hallucination.spec import (
    AA_ALPHABET,
    BINDCRAFT,
    Stage,
    StepValues,
)
from foldjet.runtime.utils import seed as seed_module

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from foldjet.models.design.hallucination.spec import HallucinationSpec
    from foldjet.models.design.shared.readout import Predicted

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

#: A sequence-bias entry at or below this is an omitted amino acid (the bias is -1e6).
_OMIT_THRESHOLD = -1e5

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
    starting point of a BindCraft trajectory. The draw comes from a
    private legacy NumPy state (``legacy_random_state``: the same Mersenne-Twister stream, so the same numbers) and
    not from the global one, which nothing else then moves; ``rng`` hands in the
    run's own, so the trajectory's later draws continue the same stream.
    """
    if rng is None:
        rng = seed_module.legacy_random_state(seed)
    if spec.init == "normal":
        x = spec.init_scale * rng.normal(size=(binder_len, spec.width))
        return torch.as_tensor(x, device=device, dtype=dtype)
    if spec.init == "gumbel":
        uniform = rng.uniform(size=(binder_len, spec.width))
        gumbel = torch.as_tensor(-np.log(-np.log(uniform)), device=device, dtype=dtype)
        if bias is not None:
            gumbel = gumbel + bias
        return spec.init_scale * F.softmax(gumbel, dim=-1)
    if spec.init == "softmax_gumbel":
        uniform = rng.uniform(size=(binder_len, spec.width))
        gumbel = torch.as_tensor(-np.log(-np.log(uniform)), device=device, dtype=dtype)
        if bias is not None:
            gumbel = gumbel + bias
        # Mosaic's ``softmax(scale * Gumbel)``; the scale multiplies the noise, not the
        # probabilities as BoltzDesign1's ``gumbel`` does
        return F.softmax(spec.init_scale * gumbel, dim=-1)
    msg = (
        f"unknown sequence initialisation {spec.init!r}; "
        "expected normal, gumbel or softmax_gumbel"
    )
    raise ValueError(msg)


def soft_sequence(
    params: Tensor,
    bias: Tensor | None = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    temp: float | Tensor = 1.0,
    soft: float | Tensor = 0.0,
    hard: float | Tensor = 0.0,
    linear_omit: bool = False,
) -> dict[str, Tensor]:
    """Compute ColabDesign's ``soft_seq``: logits -> soft -> hard -> pseudo.

    The returned ``hard`` carries the straight-through estimator
    (``(onehot - soft).detach() + soft``), and ``pseudo`` -- the sequence handed to
    the predictor -- interpolates from the raw parameters through the softmax to the
    one-hot.

    ``temp``, ``soft`` and ``hard`` are the three a stage ramps, and each may be a
    zero-dimensional tensor instead of a float: every use of them here is arithmetic
    that takes either, which is what lets a captured step
    (:mod:`foldjet.models.design.hallucination.graph`) change them between replays.
    """
    logits = params * alpha
    if bias is not None:
        logits = logits + bias
    soft_seq = F.softmax(logits / temp, dim=-1)
    onehot = F.one_hot(soft_seq.argmax(-1), logits.shape[-1]).to(logits.dtype)
    hard_seq = (onehot - soft_seq).detach() + soft_seq
    linear = params
    if linear_omit and bias is not None:
        # BindCraft2 pins an omitted logit at -10000 and reads it back as 0 on the linear
        # path; here the omission is the bias, so the raw parameter is masked instead
        linear = torch.where(bias <= _OMIT_THRESHOLD, torch.zeros_like(params), params)
    pseudo = soft * soft_seq + (1 - soft) * linear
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
    (:func:`foldjet.models.design.hallucination.bindcraft.verdict`), because only BindCraft has one.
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
    :mod:`foldjet.models.design.hallucination.spec`; everything it carries can still be
    overridden per run, which is what a release's own settings file does.

    ``extra_gradients`` is for a program that adds a gradient the losses cannot say
    (ef2inv's ESM-C pseudo-perplexity term: see the module docstring, and
    :func:`foldjet.models.design.hallucination.ef2inv.pseudo_perplexity_gradient` for the one there is).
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
        frozen_weights: bool = False,
        extra_gradients: ExtraGradients | None = None,
        protocol: Any | None = None,
        seed: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model
        self.select_models = select_models
        #: ``select_models`` writes the chosen parameter set into the live storage in
        #: place, so a captured step may be replayed under a different draw each step.
        self.swap_models = swap_models and select_models is not None
        #: No weight changes while the run lasts (a single frozen network): the captured step is served the engine's weight packs of its warm-up
        #: (``static_weights``) and a replay runs none of the packing kernels. Never with ``swap_models``.
        self.frozen_weights = frozen_weights and not self.swap_models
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
        self.rng = seed_module.legacy_random_state(seed)
        self.params = initial_sequence(
            binder_len, spec, rng=self.rng, bias=self.bias, device=device, dtype=dtype
        )
        #: ``simplex_apgm``: the iterate before this one, which the extrapolated point
        #: reads; a persistent buffer, so a captured step updates it in place. ``None``
        #: for every other optimiser.
        self.previous: Tensor | None = None
        if spec.optimiser == "simplex_apgm":
            self.params = project_simplex(self.params)
            self.previous = self.params.clone()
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
        #: ColabDesign's protocol data (:class:`~foldjet.models.design.hallucination.colabdesign.Protocol`);
        #: ``None`` is BindCraft's own target-plus-binder complex.
        self.protocol = protocol
        self.copies = 1 if protocol is None else int(protocol.copies)
        self.chain_lengths = (
            (self.target_len, binder_len)
            if protocol is None
            else tuple(protocol.chain_lengths)
        )
        #: Which rows of a prediction are the designed sequence (of the first copy).
        self.design_slice = (
            slice(-binder_len, None)
            if protocol is None
            else slice(self.target_len, self.target_len + binder_len)
        )
        self.optimiser = make_optimiser(spec.optimiser, self.params)
        #: ``design_pssm_semigreedy``: the logits a mutation is biased by (set by a
        #: ``keep_logits`` stage).
        self.pssm_logits: Tensor | None = None

        #: Whether the trunk runs with dropout (set per stage by :meth:`run_stage`).
        self.dropout = False
        self.step_index = 0
        #: :attr:`bias` on the host, for :meth:`mutate`'s numpy draw; built on demand.
        self._bias_host: np.ndarray | None = None
        #: One captured step per parameter shape, empty unless :meth:`capture` ran;
        #: see :mod:`foldjet.models.design.hallucination.graph`.
        self.graphs: dict[tuple[Any, ...], Any] = {}
        #: What each graph made ahead of time by :meth:`capture_ahead` would have drawn from the random streams had it been captured
        #: where the step first needed it; paid (:meth:`_pay_capture_debt`) at that step, so the streams run as they always did.
        self._capture_debt: dict[tuple[Any, ...], tuple[int, int]] = {}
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
        self.rng = seed_module.legacy_random_state(seed)
        fresh = initial_sequence(
            self.binder_len,
            self.spec,
            rng=self.rng,
            bias=self.bias,
            device=self.device,
            dtype=self.dtype,
        )
        with torch.no_grad():
            if self.previous is not None:
                fresh = project_simplex(fresh)
                self.previous.copy_(fresh)
            self.params.copy_(fresh)
        if self.optimiser is not None:
            self.optimiser.reset()
        self.pssm_logits = None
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
        """Concatenate the target's one-hot in front of the binder's sequence.

        With ``copies`` the designed sequence is tiled (ColabDesign's ``expand_copies``:
        every copy of a homo-oligomer or repeat reads the same parameters).
        """
        if self.copies > 1:
            binder_seq = binder_seq.repeat(self.copies, 1)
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
        self,
        binder_seq: Tensor,
        *,
        models: Sequence[int],
        select: bool = True,
        hard: Tensor | None = None,
    ) -> Predicted:
        """Fold the complex for one continuous binder sequence.

        The predictor contract takes the sequence and the recycle count only, so which
        of a release's parameter sets a step runs is handed to ``select_models``
        (BindCraft's ``sample_models``: one of the five, drawn per step; ef2inv's
        ``replicate_choice``: one of two) before the call rather than passed through it.
        """
        if select and self.select_models is not None:
            self.select_models(list(models))
        extra: dict[str, Any] = {}
        if self.spec.profile_hard and hard is not None:
            extra["hard_sequence"] = self.full_sequence(hard)
        if self.dropout:
            extra["dropout"] = True
        return self.model(
            self.feats,
            soft_sequence=self.full_sequence(binder_seq),
            num_recycles=self.num_recycles,
            **extra,
        )

    def grad_scope(self) -> Any:
        """Hold the predictor's dropout across forward and backward (see ``dropout_scope``)."""
        import contextlib

        scope = getattr(self.model, "dropout_scope", None)
        if self.dropout and scope is not None:
            return scope(True)
        return contextlib.nullcontext()

    def losses(
        self, output: Predicted, seq: Mapping[str, Tensor], temp: float | Tensor
    ) -> dict[str, Tensor]:
        """Compute every loss term for one forward pass."""
        if self.protocol is not None:
            from foldjet.models.design.hallucination.colabdesign import (
                protocol_losses,
            )

            return protocol_losses(
                output,
                self.spec,
                self.layout,
                self.protocol,
                aatype=self.full_sequence(seq["pseudo"]).argmax(-1),
                seq_logits=seq["logits"],
                temp=temp,
            )
        return binder_losses(
            output, self.spec, self.layout, seq_logits=seq["logits"], temp=temp
        )

    # -- one step -----------------------------------------------------------------
    def binder_plddt(self, output: Predicted) -> Tensor:
        """Return the pLDDT of the binder residues only."""
        return output.plddt[self.design_slice]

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
            "iptm": _own(getattr(output, "iptm", None)),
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
            "iptm": _own(getattr(output, "iptm", None)),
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

    def best_plddt(self, *, rounded: bool = True) -> float:
        """Return the binder pLDDT of the best step, rounded as BindCraft rounds it.

        ``rounded=False`` is the value BindCraft2's filters compare.
        """
        self.flush()
        best = self.best or self.last
        if not best or best.get("plddt") is None:
            return 0.0
        value = float(best["plddt"][self.design_slice].mean())
        return round(value, 2) if rounded else value

    def best_iptm(self) -> float | None:
        """The ipTM of the best step, or ``None`` when the predictor has no such head."""
        self.flush()
        best = self.best or self.last
        if not best or best.get("iptm") is None:
            return None
        return float(best["iptm"])

    def check_stage(self, name: str) -> list[str]:
        """The checks BindCraft2's ``min_plddt_<name>`` / ``min_iptm_<name>`` fail.

        Read on the best step, unrounded and with ``>=``, as upstream's
        ``evaluate_design_filters`` does; a stage with no entry has none.
        """
        want = self.spec.stage_checks.get(name)
        if want is None:
            return []
        failed: list[str] = []
        floor, iptm_floor = want
        if floor is not None and self.best_plddt(rounded=False) < floor:
            failed.append("pLDDT")
        if iptm_floor is not None:
            iptm = self.best_iptm()
            if iptm is not None and iptm < iptm_floor:
                failed.append("i_pTM")
        return failed

    def sequence(self, params: Tensor, values: StepValues) -> dict[str, Tensor]:
        """Draw this step's sequence out of ``params`` (:func:`soft_sequence`).

        A step builds this once for the fold, and an
        :attr:`extra_gradients` term builds its own -- the fold's graph is gone by the
        time it runs, which is exactly why upstream's ef2inv recomputes
        ``design = softmax(logits / T)`` before its second backward.

        ``simplex_apgm`` hands the predictor the extrapolated point itself
        (:func:`~foldjet.models.design.hallucination.optimiser.apgm_input`) and nothing else.
        """
        if self.previous is not None:
            point = apgm_input(params, self.previous, self.spec.momentum)
            return {
                "input": params,
                "logits": point,
                "pssm": params,
                "soft": point,
                "hard": point,
                "pseudo": point,
            }
        return self.hold_fixed(
            soft_sequence(
                params,
                self.bias,
                alpha=self.alpha,
                temp=values.temp,
                soft=values.soft,
                hard=values.hard,
                linear_omit=self.spec.linear_omit_zero,
            )
        )

    def hold_fixed(self, seq: dict[str, Tensor]) -> dict[str, Tensor]:
        """ColabDesign's ``_fix_pos``: rows held at their native amino acid, in every view.

        Every entry of the sequence dictionary -- the parameters, the logits, the
        softmaxes and the sequence the predictor sees -- has those rows replaced by the
        native one-hot, so they carry no gradient and the update never moves them.
        """
        protocol = self.protocol
        if protocol is None or protocol.fix_rows is None:
            return seq
        rows, onehot = protocol.fix_rows, protocol.fix_onehot
        return {
            k: torch.index_copy(v, 0, rows, onehot.to(v.dtype)) for k, v in seq.items()
        }

    def _models_this_stage(self) -> int:
        """How many parameter sets one step averages (a stage may ask for more than one)."""
        return min(self.num_models, self.model_count)

    def _descend(
        self,
        params: Tensor,
        seq: Mapping[str, Tensor],
        values: StepValues,
        models: Sequence[int],
    ) -> tuple[Predicted, dict[str, Tensor], Tensor, Tensor]:
        """One forward and backward per parameter set, averaged (ColabDesign's ``run``).

        Upstream stacks the auxiliary outputs of every model of the step and takes their
        mean (the first one's coordinates, and every integer output): the loss, the
        gradient and the confidences are averaged, which is what this does.
        """
        outputs, all_losses, totals, grads = [], [], [], []
        for index, model in enumerate(models):
            if index:
                # a fresh sequence graph per model: retaining the first one would keep
                # every earlier model's activations alive until the last backward
                seq = self.sequence(params, values)
            with self.grad_scope():
                output = self.forward(seq["pseudo"], models=[model], hard=seq["hard"])
                losses = self.losses(output, seq, values.temp)
                total = weighted_total(losses, self.spec.weights)
                (grad,) = torch.autograd.grad(total, params)
            outputs.append(output)
            all_losses.append(losses)
            totals.append(total)
            grads.append(grad)
        if len(models) == 1:
            return outputs[0], all_losses[0], totals[0], grads[0]
        losses = {
            k: torch.stack([d[k] for d in all_losses]).mean(0) for k in all_losses[0]
        }
        return (
            _average_outputs(outputs),
            losses,
            torch.stack(totals).mean(0),
            torch.stack(grads).mean(0),
        )

    def _graph_key(self) -> tuple[Any, ...]:
        """One capture per shape, dropout, recycle count and number of models folded."""
        key = (tuple(self.params.shape), bool(self.dropout))
        if self.protocol is None:
            return key  # the other models keep one capture per (shape, dropout)
        return (*key, self.num_recycles, self._models_this_stage())

    def _needs_eager(self, stage: Stage) -> bool:
        """A step folding a random subset of several parameter sets cannot be captured.

        The subset is drawn on the host each step; a capture would repeat one draw.
        Every other stage -- ramped recycles, all models -- is a graph of its own key.
        """
        count = self._models_this_stage()
        if self.protocol is None:  # the other models: one capture per shape, as before
            return bool(stage.ramp_recycles or count > 1)
        return bool(self.sample_models and 1 < count < self.model_count)

    def update(self, params: Tensor, grad: Tensor, values: StepValues) -> Tensor:
        """The parameters after one step: ColabDesign's normalise, optimiser and ``-lr * g``."""
        normalise = norm_seq_grad if self.spec.normalise_gradient else (lambda g: g)
        update = normalise(grad)
        if self.optimiser is not None:
            update = self.optimiser(update)
        if self.extra_gradients is not None:
            for weight, extra in self.extra_gradients(self, params, values):
                update = update + weight * normalise(extra)
        scale = values.lr_scale if self.spec.scale_learning_rate else 1.0
        return params.detach() - self.learning_rate * scale * update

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
        key = self._graph_key()
        captured = self.graphs.get(key)
        if (
            captured is None
            and self.protocol is not None
            and self.graphs
            and not self._needs_eager(stage)
        ):
            # a ColabDesign stage that changes the recycle count or the models folded:
            # one more graph, sharing the first capture's buffers and stream
            captured = self.capture(stage, values, warmup=1)
        if captured is not None and not self._needs_eager(stage):
            self._pay_capture_debt(key)
            return captured.step(stage, values, defer=defer)
        params = self.params.detach().requires_grad_(requires_grad=True)
        seq = self.sequence(params, values)
        models = self.model_numbers()
        output, losses, total, grad = self._descend(params, seq, values, models)
        if self.previous is not None:
            # the design a row is filed against is the iterate the step led to (Mosaic's
            # ``best_x``), so the update runs before the row is recorded
            new = apgm_next(
                params.detach(),
                self.previous,
                grad,
                momentum=self.spec.momentum,
                stepsize=self.learning_rate,
            )
            row = self.record(
                stage,
                values,
                output,
                losses=losses,
                total=total,
                models=models,
                params=new,
            )
            self.previous = params.detach()
            self.params = new
            self.step_index += 1
            return row
        row = self.record(
            stage, values, output, losses=losses, total=total, models=models
        )
        new = self.update(params, grad, values)
        if self.graphs:
            # a captured step owns the buffer the parameters live in: write into it
            with torch.no_grad():
                self.params.copy_(new)
        else:
            self.params = new
        self.step_index += 1
        return row

    def capture_ahead(self, stages: Sequence[Stage]) -> int:
        """Capture, before the first step, every further graph the gradient stages will ask :meth:`gradient_step` for.

        A stage that changes the recycle count, the models folded or the dropout is another graph key, and captured where the step
        first needs it the capture's host work (an eager warm-up step and the capture, seconds at L=512) leaves the card idle in
        the middle of a run. Made here it is paid before the first step. The capture is not a step of the trajectory, so every
        random stream is put back: the CUDA generator (seed and Philox offset), NumPy's global state, torch's CPU generator and the
        loop's own stream. What the capture drew *would have* moved them at its old place, so the amounts (Philox increment, loop
        stream draws) are kept as a debt and drawn at that step (:meth:`_pay_capture_debt`): the streams, and so the trajectory
        for a seed, are those of the lazy capture. Returns the number of graphs captured.
        """
        if self.protocol is None or not self.graphs:
            return 0
        run_dropout, run_models, run_recycles = (
            self.dropout,
            self.num_models,
            self.num_recycles,
        )
        made = 0
        try:
            for stage in stages:
                if stage.kind != "gradient":
                    continue
                self.dropout = bool(self.spec.stage_dropout and stage.dropout)
                self.num_models = (
                    run_models if stage.num_models is None else stage.num_models
                )
                for i in range(stage.iters):
                    self.num_recycles = (
                        round(run_recycles * (i + 1) / stage.iters)
                        if stage.ramp_recycles
                        else run_recycles
                    )
                    key = self._graph_key()
                    if key in self.graphs or self._needs_eager(stage):
                        continue
                    self._capture_keeping_streams(stage, stage.values(i), key)
                    made += 1
        finally:
            self.dropout, self.num_models, self.num_recycles = (
                run_dropout,
                run_models,
                run_recycles,
            )
        return made

    def _capture_keeping_streams(
        self, stage: Stage, values: StepValues, key: tuple[Any, ...]
    ) -> None:
        """One lazy-style capture (one eager warm-up step) that leaves every random stream where it was; the debt is recorded."""
        device = self.params.device
        cuda_state = seed_module.cuda_rng_state(device)
        offset = seed_module.cuda_rng_offset(device)
        numpy_state = seed_module.numpy_global_state()
        torch_cpu = seed_module.torch_cpu_state()
        own = self.rng.get_state()
        draws = 0
        original = self.model_numbers

        def counted() -> list[int]:
            nonlocal draws
            draws += 1
            return original()

        self.model_numbers = counted  # type: ignore[method-assign]
        try:
            self.capture(stage, values, warmup=1)
            torch.cuda.synchronize(device)
        finally:
            del self.model_numbers  # the class method again
        moved = seed_module.cuda_rng_offset(device) - offset
        if (
            not _same_numpy_state(numpy_state, seed_module.numpy_global_state())
            and self.rng is not np.random.mtrand._rand
        ):
            msg = "a graph capture drew from NumPy's global stream: not reproducible ahead of time"
            raise RuntimeError(msg)
        if not seed_module.torch_cpu_state_unchanged(torch_cpu):
            msg = "a graph capture drew from torch's CPU stream: not reproducible ahead of time"
            raise RuntimeError(msg)
        seed_module.restore_cuda_rng_state(cuda_state, device)
        seed_module.restore_numpy_global_state(numpy_state)
        self.rng.set_state(own)
        self._capture_debt[key] = (moved, draws)

    def _pay_capture_debt(self, key: tuple[Any, ...]) -> None:
        """At the step that first uses a graph made by :meth:`capture_ahead`: draw what its lazy capture would have drawn."""
        owed = self._capture_debt.pop(key, None)
        if owed is None:
            return
        moved, draws = owed
        if moved:
            seed_module.advance_cuda_offset(moved, self.params.device)
        for _ in range(draws):
            self.model_numbers()

    def capture(self, stage: Stage, values: StepValues, **kwargs: Any) -> Any:
        """Capture this shape's gradient step as one CUDA graph, and keep it.

        A trajectory folds one complex at one length, so the capture is made once and
        every later step of that shape replays it; :meth:`run_stage` and
        :meth:`gradient_step` use it as soon as it exists. See
        :mod:`foldjet.models.design.hallucination.graph` for what has to be true of the
        predictor for a capture to succeed, and for what a refusal tells you.
        """
        from foldjet.models.design.hallucination.graph import capture_step

        saved = None
        if self.optimiser is not None:
            saved = [
                t.clone()
                for t in (
                    self.optimiser.count,
                    self.optimiser.first,
                    self.optimiser.second,
                )
            ]
        try:
            captured = capture_step(self, stage, values, **kwargs)
        finally:
            if saved is not None:
                # the warm-up steps are not steps of the trajectory: put the state back
                with torch.no_grad():
                    for tensor, value in zip(
                        (
                            self.optimiser.count,
                            self.optimiser.first,
                            self.optimiser.second,
                        ),
                        saved,
                        strict=True,
                    ):
                        tensor.copy_(value)
        self.graphs[self._graph_key()] = captured
        return captured

    # -- the stages ---------------------------------------------------------------
    def run_stage(self, stage: Stage) -> None:
        """Run one stage of the schedule to its end."""
        for _ in self.run_stage_iter(stage):
            pass

    def run_stage_iter(self, stage: Stage) -> Iterator[None]:
        """:meth:`run_stage` as a generator that yields after every gradient step.

        A driver that holds several loops (:func:`foldjet.models.design.hallucination.designs.run_lockstep`)
        advances them round-robin so the replays of different designs overlap on the card.
        """
        if stage.clear_best:
            self.clear_best()
        self.dropout = bool(self.spec.stage_dropout and stage.dropout)
        run_models, run_recycles = self.num_models, self.num_recycles
        if stage.num_models is not None:
            self.num_models = stage.num_models
        try:
            if stage.kind == "semigreedy":
                with phase(f"stage.{stage.name}"):
                    if self.spec.mutation_weighting == "interface_iptm":
                        self.run_mutation(stage)
                    else:
                        self.run_semigreedy(stage)
                return
            for i in range(stage.iters):
                if stage.ramp_recycles:
                    # ColabDesign: round(0 + (num_recycles - 0) * (i + 1) / iters)  # noqa: ERA001 - what ColabDesign computes here, for comparison
                    self.num_recycles = round(run_recycles * (i + 1) / stage.iters)
                self.gradient_step(stage, stage.values(i), defer=True)
                yield
        finally:
            self.num_models, self.num_recycles = run_models, run_recycles
        if stage.keep_logits:
            self.flush()
            # upstream keeps the last step's logits (before that step's update)
            logits = self.last["params"] * self.alpha + self.bias
            self.pssm_logits = (
                self.hold_fixed({"logits": logits})["logits"].detach().clone()
            )
        with phase("stage.flush"):
            self.flush()
            if stage.resume_best:
                self.resume_from_best()

    def resume_from_best(self) -> None:
        """Continue from the parameters of the stage's lowest-loss step.

        BindCraft2 returns the states of its best round, not its last, from every
        gradient stage, so the next stage starts there. The copy is in place: a captured
        step owns the buffer the loop's parameters live in.
        """
        self.flush()
        if self.best:
            self._set_params(self.best["params"])

    def _set_params(self, value: Tensor) -> None:
        """Write ``value`` into the parameters, in place so a capture still sees them."""
        with torch.no_grad():
            if value.shape == self.params.shape:
                self.params.copy_(value)
            else:
                self.params = value.clone()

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
        captured = getattr(self, "predict_graph", None)
        if captured is not None and not self.dropout:
            return captured.run(index, models)
        with phase("predict.eager"):
            return self._predict_eager(index, models=models)

    def capture_predict(self) -> Any:
        """Capture :meth:`predict` at this shape once a gradient capture exists."""
        from foldjet.models.design.hallucination.graph import CapturedPredict

        sibling = next(
            c for c in self.graphs.values() if c.params.shape == self.params.shape
        )
        self.predict_graph = CapturedPredict(self, sibling)
        return self.predict_graph

    def _predict_eager(
        self, index: Tensor, *, models: Sequence[int] | None = None, select: bool = True
    ) -> dict[str, Any]:
        if models is None:
            models = self.model_numbers()
        params = F.one_hot(index.to(torch.long), self.spec.width).to(
            device=self.device, dtype=self.dtype
        )
        with torch.no_grad():
            seq = self.hold_fixed(
                soft_sequence(
                    params,
                    None,
                    alpha=self.alpha,
                    temp=1.0,
                    soft=0.0,
                    hard=1.0,
                )
            )
            outputs, all_losses = [], []
            for model in models if len(models) > 1 else [None]:
                output = self.forward(
                    seq["pseudo"],
                    models=models if model is None else [model],
                    select=select,
                    hard=seq["hard"],
                )
                outputs.append(output)
                all_losses.append(self.losses(output, seq, 1.0))
            if len(outputs) == 1:
                output, losses = outputs[0], all_losses[0]
            else:
                output = _average_outputs(outputs)
                losses = {
                    k: torch.stack([d[k] for d in all_losses]).mean(0)
                    for k in all_losses[0]
                }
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
        self,
        index: np.ndarray,
        plddt: np.ndarray,
        mutation_rate: int = 1,
        weight: np.ndarray | None = None,
        *,
        use_pssm: bool = False,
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
        if weight is not None:
            i_prob = i_prob * weight
        i_prob[np.isnan(i_prob)] = 0
        if self._bias_host is None:
            self._bias_host = self.bias.detach().cpu().numpy()
        bias = self._bias_host
        pssm = (
            None
            if self.pssm_logits is None or not use_pssm
            else self.pssm_logits.cpu().numpy()
        )
        fixed = self.protocol.fix_rows if self.protocol is not None else None
        if fixed is not None:
            rows = fixed.cpu().numpy()
            out[rows] = self.protocol.fix_onehot.argmax(-1).cpu().numpy()
            i_prob[rows] = 0
        width = self.spec.width
        for _ in range(mutation_rate):
            i = self.rng.choice(np.arange(out.shape[-1]), p=i_prob / i_prob.sum())
            a_logits = bias[i] + (0 if pssm is None else pssm[i])
            a_logits = a_logits - np.eye(width)[out[i]] * MUTATE_EXCLUDE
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
        last = stage.tries if stage.end_tries is None else stage.end_tries
        for it in range(stage.iters):
            models = self.model_numbers()
            index_np = index.cpu().numpy()
            # ColabDesign: int(tries + (e_tries - tries) * (i + 1) / iters)  # noqa: ERA001 - what ColabDesign computes here, for comparison
            tries_now = int(
                stage.tries + (last - stage.tries) * ((it + 1) / stage.iters)
            )
            candidates = [
                torch.as_tensor(
                    self.mutate(index_np, plddt, use_pssm=stage.pssm),
                    device=self.params.device,
                )
                for _ in range(tries_now)
            ]
            tries = [self.predict(cand, models=models) for cand in candidates]
            totals = torch.stack([t["total"].detach() for t in tries]).cpu().tolist()
            best_i = min(range(len(totals)), key=totals.__getitem__)
            state = tries[best_i]
            index = state["index"].to(self.params.device)
            self._set_params(state["params"])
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

    def run_mutation(self, stage: Stage) -> None:
        """BindCraft2's point-mutation polish: ``stage.iters`` predictions and one more.

        The first prediction is the sequence the gradient stages ended on; each later one
        is one point mutation of the best sequence so far, drawn with probability
        ``(1 - pLDDT) * w`` where ``pLDDT`` and the interface weight ``w`` are read off
        the **latest** prediction (accepted or not), as upstream's
        ``SemigreedySequenceSampler`` keeps them. A candidate replaces the best when its
        loss is strictly lower. Every prediction draws its own parameter set and runs
        without dropout. Then the best sequence is folded once more -- upstream's
        ``gate_predictions`` -- and that structure is the trajectory's: the next gate
        (``mutate``, then ``final``) reads it.
        """
        from foldjet.models.design.hallucination import bindcraft2 as bc2

        values = stage.values(0)
        best: dict[str, Any] | None = None
        best_total = float("inf")
        best_index = self.current_index()
        plddt = weight = None
        for step in range(stage.iters):
            models = self.model_numbers()
            candidate = best_index
            if step:
                with phase("mut.draw"):
                    candidate = torch.as_tensor(
                        self.mutate(best_index.cpu().numpy(), plddt, weight=weight),
                        device=self.params.device,
                    )
            with phase("mut.predict"):
                state = self.predict(candidate, models=models)
            with phase("mut.total"):
                total = float(state["total"])
            with phase("mut.record"):
                self.record(
                    stage,
                    values,
                    state["output"],
                    losses=state["losses"],
                    total=state["total"],
                    models=models,
                    params=state["params"],
                )
            self.step_index += 1
            with phase("mut.weights"):
                plddt = self.binder_plddt(state["output"]).float().cpu().numpy()
                weight = bc2.interface_weights(
                    state["output"], self.layout.target_len, self.binder_len
                )
            if total < best_total:
                best, best_total, best_index = state, total, candidate
        models = self.model_numbers()
        with phase("mut.final"):
            final = self.predict(best["index"], models=models)
        self.record(
            stage,
            values,
            final["output"],
            losses=final["losses"],
            total=final["total"],
            models=models,
            params=final["params"],
        )
        self.step_index += 1
        # the structure the gates read is this last fold, not the lowest-loss candidate's
        self.best = self.last
        self._set_params(final["params"])

    def current_index(self) -> Tensor:
        """Return the current sequence as indices, ``aux["seq"]["logits"].argmax``."""
        logits = self.params * self.alpha + self.bias
        index = logits.argmax(-1)
        if self.protocol is not None and self.protocol.fix_rows is not None:
            index = index.clone()
            index[self.protocol.fix_rows] = self.protocol.fix_onehot.argmax(-1)
        return index

    # -- the whole trajectory -----------------------------------------------------
    def run(
        self,
        stages: Sequence[Stage] | None = None,
        *,
        gate: float | None = None,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> Trajectory:
        """The schedule to its end: :meth:`run_iter` drained."""
        iterator = self.run_iter(stages, gate=gate, on_stage=on_stage)
        while True:
            try:
                next(iterator)
            except StopIteration as done:
                return done.value

    def run_iter(
        self,
        stages: Sequence[Stage] | None = None,
        *,
        gate: float | None = None,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> Iterator[None]:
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
        for stage in stages:
            yield from self.run_stage_iter(stage)
            checks = self.spec.stage_checks
            with phase("stage.gate_read"):
                plddt = self.best_plddt(rounded=not checks)
            stage_plddt[stage.name] = plddt
            if on_stage is not None:
                on_stage(stage.name, plddt)
            if checks:
                with phase("stage.checks"):
                    failed = self.check_stage(stage.name)
                    if stage.kind == "semigreedy":
                        failed += [
                            n for n in self.check_stage("final") if n not in failed
                        ]
                if failed:
                    failures.append(f"{stage.name}:{'+'.join(failed)}")
                    break
                continue
            failure = self.spec.gate_failures.get(stage.name)
            if gate is not None and failure is not None and plddt <= gate:
                failures.append(failure)
                break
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


def _own(value: Tensor | None) -> Tensor | None:
    """A detached copy of ``value``: a captured step's outputs are overwritten by the next replay."""
    return None if value is None else value.detach().clone()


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


def _average_outputs(outputs: Sequence[Predicted]) -> Predicted:
    """The mean of several models' predictions, ColabDesign's ``avg_or_first``.

    Floating-point heads (confidences, logits) are averaged; the coordinates, the atom
    mask and anything that is not a floating-point tensor are the first model's.
    """
    import dataclasses

    first = outputs[0]
    if not dataclasses.is_dataclass(first):
        return first
    keep = {"positions", "atom_mask"}
    changes: dict[str, Any] = {}
    for fld in dataclasses.fields(first):
        value = getattr(first, fld.name)
        if fld.name in keep or not (
            isinstance(value, Tensor) and value.is_floating_point()
        ):
            continue
        changes[fld.name] = torch.stack([getattr(o, fld.name) for o in outputs]).mean(0)
    return dataclasses.replace(first, **changes)


def _same_numpy_state(a: Any, b: Any) -> bool:
    """Whether two ``np.random.get_state()`` tuples are the same state."""
    return bool(a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:])
