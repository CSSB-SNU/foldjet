"""BindCraft's binder hallucination protocol in PyTorch.

BindCraft (Pacesa et al.) designs a binder for a fixed target by hallucinating with
AlphaFold2-Multimer: a continuous sequence is the only parameter, the complex is
folded, and AF2's own confidence heads are the loss. Upstream runs ColabDesign's
``AfDesign`` binder protocol under ``jax.jit(jax.value_and_grad(...))``; this module is
the same protocol written against :mod:`torch.autograd`, so the fold can be the
engine's.

What is reproduced, statement for statement, from
``functions/colabdesign_utils.py`` (``binder_hallucination``) and ColabDesign's
``af/design.py``, ``af/inputs.py`` and ``shared/model.py``:

**The parameterisation.** The parameter is ``[binder_len, 20]`` of logits, initialised
``0.01 * normal`` from the *numpy* generator upstream seeds, with a ``-1e6`` bias on
every omitted amino acid. :func:`soft_sequence` is ColabDesign's ``soft_seq``:
``logits = alpha * params + bias``, ``soft = softmax(logits / temp)``, ``hard`` the
argmax one-hot with a straight-through estimator, and the sequence the model actually
sees is

    ``pseudo = hard * hard_seq + (1 - hard) * (soft * soft_seq + (1 - soft) * params)``

-- note the raw **params**, not the softmax, in the ``soft = 0`` limit: in the first
stage AF2 is handed unnormalised logits, which is what makes it a "logits" stage.

**The four stages** (``default_4stage_multimer.json``, so 75/45/5/15):

====  ==================  =======================================================
#     stage               trajectory
====  ==================  =======================================================
1a    50 logit steps      ``soft`` ramps 0 -> 0.9, ``temp`` 1, ``hard`` 0
1b    ``soft_iters - 50`` ``soft`` **restarts at 0** and ramps to 1
2     ``temp_iters``      ``soft`` 1, ``temp`` 1 -> 0.01 as ``(1 - i/n)**2``
3     ``hard_iters``      ``soft`` 1, ``hard`` 1, ``temp`` 0.01, no dropout
4     ``greedy_iters``    semigreedy point mutations, no gradient
====  ==================  =======================================================

with ``lr_scale = step * ((1 - soft) + soft * temp)`` decaying the learning rate, and
a pLDDT gate of 0.65 between stages.

**The update.** ``optax.sgd(1.0)`` is the identity on the gradient, so the whole
optimiser is ColabDesign's ``norm_seq_grad`` -- rescale the gradient to
``sqrt(number of live positions)`` -- followed by
``params -= learning_rate * lr_scale * grad``, with ``learning_rate = 0.1``.

The AF2 network is :class:`foldjet.design.af2.AF2Multimer`; this module only ever
calls it as ``model(feats, soft_sequence=..., num_recycles=...)`` and reads the fields
of :class:`foldjet.design.af2.AF2Output`, so it can be exercised against any stub with
that interface. Three things upstream does cross that interface and are handed over
beside it instead: which of the five multimer parameter sets a step runs
(``select_models``, drawn from numpy in upstream's own order), whether the trunk runs
with dropout (``Stage.dropout``: on for the first three stages, off for the one-hot
and greedy ones), and the fact that AlphaFold-Multimer is given the *hard* sequence
in the profile channels of ``msa_feat`` while ``pseudo`` goes into the one-hot ones
(ColabDesign forces ``pssm_hard`` for multimer) -- a single ``soft_sequence`` cannot
say both.

One piece of BindCraft is deliberately absent: ``optimise_beta``. Upstream writes the
trajectory out after the first 50 steps, runs DSSP on it, and if more than 15 % of the
binder is beta sheet it lengthens the soft and temperature stages and raises the
recycle count to 3. That needs a secondary-structure assignment, which belongs
somewhere else; the reference trajectory this module was checked against ran with it
off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from foldjet.design.bindcraft_losses import (
    CA_INDEX,
    binder_losses,
    offset_from_residue_index,
    weighted_total,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from foldjet.design.af2 import AF2Multimer, AF2Output
    from foldjet.design.bindcraft_losses import LossSpec

#: AlphaFold's amino-acid order (``residue_constants.restypes``), which is the order
#: of the 20 columns of the designed sequence.
AA_ALPHABET = "ARNDCQEGHILKMFPSTWYV"

#: Size of the sequence alphabet the binder is designed over.
ALPHABET_SIZE = 20

#: ColabDesign's defaults for a binder trajectory.
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_ALPHA = 2.0

#: ``_prep_binder`` numbers the hallucinated binder from the target's last residue
#: index plus this, which is what puts the chain break into ``offset``.
BINDER_INDEX_GAP = 50

#: The bias a removed amino acid (``omit_AAs``) gets, and the one a fixed one gets.
OMIT_AA_BIAS = 1e6
#: What ``_mutate`` subtracts from the current amino acid so it is never redrawn.
MUTATE_EXCLUDE = 1e8

#: BindCraft's gates: the per-stage pLDDT a trajectory must reach to go on, the final
#: pLDDT below which it is "LowConfidence", how many interface residues it needs, and
#: the CA-CA distance that counts as a clash.
STAGE_PLDDT_GATE = 0.65
FINAL_PLDDT_GATE = 0.7
MIN_INTERFACE_RESIDUES = 3
CA_CLASH_DISTANCE = 2.5
INTERFACE_DISTANCE = 4.0


# --------------------------------------------------------------------------------
# the sequence parameterisation
# --------------------------------------------------------------------------------
def sequence_bias(
    binder_len: int,
    omit_aa: str | None = "C",
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return the ``[binder_len, 20]`` sequence bias, ``-1e6`` on the omitted ones."""
    bias = torch.zeros(binder_len, ALPHABET_SIZE, device=device, dtype=dtype)
    for aa in (omit_aa or "").split(","):
        if aa:
            bias[..., AA_ALPHABET.index(aa)] -= OMIT_AA_BIAS
    return bias


def initial_sequence(
    binder_len: int,
    *,
    seed: int | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Draw ColabDesign's initial sequence parameters, ``0.01 * normal``.

    Upstream seeds numpy's global generator in ``set_seed`` and draws the sequence as
    the very first thing afterwards, so seeding here the same way reproduces the exact
    starting point of a BindCraft trajectory.
    """
    if seed is not None:
        np.random.seed(seed)
    x = 0.01 * np.random.normal(size=(binder_len, ALPHABET_SIZE))
    return torch.as_tensor(x, device=device, dtype=dtype)


def soft_sequence(
    params: Tensor,
    bias: Tensor | None = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    temp: float = 1.0,
    soft: float = 0.0,
    hard: float = 0.0,
) -> dict[str, Tensor]:
    """Compute ColabDesign's ``soft_seq``: logits -> soft -> hard -> pseudo.

    The returned ``hard`` carries the straight-through estimator
    (``(onehot - soft).detach() + soft``), and ``pseudo`` -- the sequence handed to
    AF2 -- interpolates from the raw parameters through the softmax to the one-hot.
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
    loss happens to be. The count is taken, as upstream's is, from the squared
    gradient in its own dtype -- in float32 a position whose gradient is below about
    1e-22 squares to zero and does not count, and late in a trajectory that is half
    of them -- so this reproduces upstream only when it is fed the same dtype.
    """
    eff_len = (grad.square().sum(-1, keepdim=True) > 0).sum(-2, keepdim=True)
    norm = torch.linalg.vector_norm(grad, dim=(-1, -2), keepdim=True)
    return grad * eff_len.to(grad.dtype).sqrt() / (norm + 1e-7)


def sequence_string(seq: Tensor) -> str:
    """Turn a one-hot or index sequence into its amino-acid string."""
    index = seq.argmax(-1) if seq.ndim > 1 else seq
    return "".join(AA_ALPHABET[int(i)] for i in index.flatten())


# --------------------------------------------------------------------------------
# the stage schedule
# --------------------------------------------------------------------------------
@dataclass(frozen=True)
class StepValues:
    """The options one optimisation step runs with."""

    soft: float
    temp: float
    hard: float
    step: float
    lr_scale: float


@dataclass(frozen=True)
class Stage:
    """One stage of the schedule: how many steps, and what ramps over them.

    ``end_*`` default to the start value, which is ColabDesign's ``e_x is None``
    behaviour. ``kind`` is ``"gradient"`` for the three descent stages and
    ``"semigreedy"`` for the final point-mutation search.
    """

    name: str
    iters: int
    soft: float = 0.0
    end_soft: float | None = None
    temp: float = 1.0
    end_temp: float | None = None
    hard: float = 0.0
    end_hard: float | None = None
    step: float = 1.0
    end_step: float | None = None
    dropout: bool = True
    kind: str = "gradient"
    tries: int = 1
    clear_best: bool = False

    def values(self, i: int) -> StepValues:
        """Return the options of step ``i`` (0-based) of this stage.

        ``soft``, ``hard`` and ``step`` ramp linearly over the stage while ``temp``
        follows ColabDesign's quadratic ``e + (s - e) * (1 - (i + 1) / n) ** 2``, and
        the learning rate is scaled by ``step * ((1 - soft) + soft * temp)``.
        """
        frac = (i + 1) / self.iters

        def ramp(start: float, end: float | None) -> float:
            stop = start if end is None else end
            return start + (stop - start) * frac

        soft = ramp(self.soft, self.end_soft)
        hard = ramp(self.hard, self.end_hard)
        step = ramp(self.step, self.end_step)
        end_temp = self.temp if self.end_temp is None else self.end_temp
        temp = end_temp + (self.temp - end_temp) * (1 - frac) ** 2
        return StepValues(
            soft=soft,
            temp=temp,
            hard=hard,
            step=step,
            lr_scale=step * ((1 - soft) + soft * temp),
        )


def four_stage_schedule(settings: Mapping[str, Any], binder_len: int) -> list[Stage]:
    """Build BindCraft's ``4stage`` schedule out of an advanced-settings mapping.

    The first 50 logit steps are BindCraft's prescreen (hard-coded upstream, with
    ``e_soft=0.9``); the rest of ``soft_iterations`` follows as a second logit stage
    that restarts ``soft`` at 0 and ramps it to 1.
    """
    soft_iters = int(settings["soft_iterations"])
    stages = [Stage("logits_test", 50, soft=0.0, end_soft=0.9)]
    if soft_iters - 50 > 0:
        stages.append(
            Stage("logits", soft_iters - 50, soft=0.0, end_soft=1.0, clear_best=True)
        )
    if int(settings["temporary_iterations"]) > 0:
        stages.append(
            Stage(
                "soft",
                int(settings["temporary_iterations"]),
                soft=1.0,
                temp=1.0,
                end_temp=1e-2,
                clear_best=True,
            )
        )
    if int(settings["hard_iterations"]) > 0:
        stages.append(
            Stage(
                "hard",
                int(settings["hard_iterations"]),
                soft=1.0,
                hard=1.0,
                temp=1e-2,
                dropout=False,
                clear_best=True,
            )
        )
    if int(settings["greedy_iterations"]) > 0:
        tries = math.ceil(binder_len * (float(settings["greedy_percentage"]) / 100))
        stages.append(
            Stage(
                "greedy",
                int(settings["greedy_iterations"]),
                kind="semigreedy",
                tries=tries,
                dropout=False,
            )
        )
    return stages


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

    ``terminate`` is BindCraft's own flag: ``""`` for a trajectory worth optimising,
    ``"Clashing"`` or ``"LowConfidence"`` otherwise, and ``failures`` the names it
    would have counted in ``failure_csv.csv``.
    """

    sequence: str
    positions: Tensor
    atom_mask: Tensor
    plddt: Tensor
    final_plddt: float
    log: list[StepRecord]
    terminate: str = ""
    failures: list[str] = field(default_factory=list)
    stage_plddt: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------------
# structure checks the loop ends on
# --------------------------------------------------------------------------------
def ca_clash_count(
    positions: Tensor,
    *,
    target_len: int,
    threshold: float = CA_CLASH_DISTANCE,
) -> int:
    """Count CA-CA clashes the way BindCraft's ``calculate_clash_score`` does.

    Pairs closer than ``threshold`` count unless they are neighbours in the same
    chain; everything is a CA, so the same-residue case cannot arise.
    """
    ca = positions[:, CA_INDEX]
    n = ca.shape[0]
    dist = torch.cdist(ca, ca)
    close = torch.triu(dist < threshold, diagonal=1)
    index = torch.arange(n, device=ca.device)
    chain = (index >= target_len).to(torch.int64)
    same_chain = chain[:, None] == chain[None, :]
    neighbour = (index[:, None] - index[None, :]).abs() == 1
    return int((close & ~(same_chain & neighbour)).sum())


def interface_residues(
    positions: Tensor,
    atom_mask: Tensor,
    *,
    target_len: int,
    cutoff: float = INTERFACE_DISTANCE,
) -> Tensor:
    """Return the binder residues with an atom within ``cutoff`` of the target.

    BindCraft's ``hotspot_residues`` on the written PDB: every (heavy) atom of the
    binder against every atom of the target, 4 angstrom.
    """
    mask = atom_mask.to(torch.bool)
    target = positions[:target_len][mask[:target_len]]
    binder = positions[target_len:]
    binder_mask = mask[target_len:]
    dist = torch.cdist(binder.reshape(-1, 3), target)
    close = (dist < cutoff).reshape(binder.shape[0], binder.shape[1], -1).any(-1)
    return torch.nonzero((close & binder_mask).any(-1)).flatten()


# --------------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------------
class BinderHallucination:
    """BindCraft's binder trajectory: the parameters, the schedule and the loop.

    ``model`` is the AF2 network, ``feats`` whatever it needs besides the sequence
    (it is passed through untouched), and ``target_aatype`` the target's sequence as
    AlphaFold indices -- the loop concatenates its one-hot in front of the binder's
    continuous sequence, which is the ``[L, 20]`` the model differentiates.
    """

    def __init__(
        self,
        model: AF2Multimer,
        feats: Mapping[str, Any],
        *,
        target_aatype: Tensor,
        binder_len: int,
        spec: LossSpec,
        hotspot: Tensor | None = None,
        residue_index: Tensor | None = None,
        omit_aa: str | None = "C",
        learning_rate: float = DEFAULT_LEARNING_RATE,
        alpha: float = DEFAULT_ALPHA,
        num_recycles: int = 1,
        num_models: int = 1,
        model_count: int = 5,
        sample_models: bool = True,
        select_models: Callable[[list[int]], None] | None = None,
        seed: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model
        self.select_models = select_models
        self.feats = feats
        self.spec = spec
        self.binder_len = binder_len
        self.target_len = int(target_aatype.shape[0])
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.num_recycles = num_recycles
        self.num_models = num_models
        self.model_count = model_count
        self.sample_models = sample_models
        self.device = device
        self.dtype = dtype

        self.target_onehot = F.one_hot(
            target_aatype.to(torch.long), ALPHABET_SIZE
        ).to(device=device, dtype=dtype)
        self.bias = sequence_bias(binder_len, omit_aa, device=device, dtype=dtype)
        self.params = initial_sequence(
            binder_len, seed=seed, device=device, dtype=dtype
        )
        if residue_index is None:
            residue_index = default_residue_index(self.target_len, binder_len)
        self.residue_index = residue_index.to(device=device)
        self.offset = offset_from_residue_index(self.residue_index)
        self.hotspot = None if hotspot is None else hotspot.to(device=device)

        self.step_index = 0
        self.log: list[StepRecord] = []
        self.best: dict[str, Any] = {}
        self.last: dict[str, Any] = {}

    # -- the model ----------------------------------------------------------------
    def full_sequence(self, binder_seq: Tensor) -> Tensor:
        """Concatenate the target's one-hot in front of the binder's sequence."""
        return torch.cat([self.target_onehot, binder_seq], dim=0)

    def model_numbers(self) -> list[int]:
        """Pick which AF2 parameter sets this step runs, ``_get_model_nums``."""
        count = min(self.num_models, self.model_count)
        if self.sample_models and count != self.model_count:
            return [
                int(i)
                for i in np.random.choice(
                    list(range(self.model_count)), (count,), replace=False
                )
            ]
        return list(range(count))

    def forward(self, binder_seq: Tensor, *, models: Sequence[int]) -> AF2Output:
        """Fold the complex for one continuous binder sequence.

        The AF2 contract takes the sequence and the recycle count only, so which of
        the five multimer parameter sets a step runs is handed to ``select_models``
        (BindCraft's ``sample_models``: one of the five, drawn per step) before the
        call rather than passed through it.
        """
        if self.select_models is not None:
            self.select_models(list(models))
        return self.model(
            self.feats,
            soft_sequence=self.full_sequence(binder_seq),
            num_recycles=self.num_recycles,
        )

    def losses(
        self, output: AF2Output, seq: Mapping[str, Tensor], temp: float
    ) -> dict[str, Tensor]:
        """Compute every loss term for one forward pass."""
        return binder_losses(
            output,
            self.spec,
            offset=self.offset,
            hotspot=self.hotspot,
            seq_logits=seq["logits"],
            temp=temp,
        )

    # -- one step -----------------------------------------------------------------
    def binder_plddt(self, output: AF2Output) -> Tensor:
        """Return the pLDDT of the binder residues only."""
        return output.plddt[-self.binder_len :]

    def record(
        self,
        stage: Stage,
        values: StepValues,
        output: AF2Output,
        losses: Mapping[str, Tensor],
        total: Tensor,
        models: Sequence[int],
    ) -> StepRecord:
        """Append one row to the log and update the best-so-far (by ``loss``)."""
        row = StepRecord(
            step=self.step_index,
            stage=stage.name,
            loss=float(total.detach()),
            losses={k: float(v.detach()) for k, v in losses.items()},
            plddt=1 - float(losses["plddt"].detach()),
            ptm=float(output.ptm.detach()),
            i_ptm=float(output.iptm.detach()),
            soft=values.soft,
            temp=values.temp,
            hard=values.hard,
            models=list(models),
        )
        self.log.append(row)
        aux = {
            "loss": row.loss,
            "plddt": output.plddt.detach(),
            "positions": output.positions.detach(),
            "atom_mask": output.atom_mask.detach(),
            "params": self.params.detach().clone(),
            "step": self.step_index,
        }
        self.last = aux
        if not self.best or row.loss < self.best["loss"]:
            self.best = aux
        return row

    def clear_best(self) -> None:
        """Forget the best-so-far, as BindCraft does between stages."""
        self.best = {}

    def best_plddt(self) -> float:
        """Return the binder pLDDT of the best step, rounded as BindCraft rounds it."""
        best = self.best or self.last
        if not best:
            return 0.0
        return round(float(best["plddt"][-self.binder_len :].mean()), 2)

    def gradient_step(self, stage: Stage, values: StepValues) -> StepRecord:
        """Run one forward, one backward and one update.

        Upstream draws the parameters with numpy (float64) and updates them outside
        the jitted program, where jax's promotion makes them float32 from the first
        step on; we keep them in ``dtype`` throughout, which is the same thing from
        step 1.
        """
        params = self.params.detach().requires_grad_(requires_grad=True)
        seq = soft_sequence(
            params,
            self.bias,
            alpha=self.alpha,
            temp=values.temp,
            soft=values.soft,
            hard=values.hard,
        )
        models = self.model_numbers()
        output = self.forward(seq["pseudo"], models=models)
        losses = self.losses(output, seq, values.temp)
        total = weighted_total(losses, self.spec.weights)
        (grad,) = torch.autograd.grad(total, params)
        row = self.record(stage, values, output, losses, total, models)
        update = norm_seq_grad(grad)
        self.params = params.detach() - self.learning_rate * values.lr_scale * update
        self.step_index += 1
        return row

    # -- the stages ---------------------------------------------------------------
    def run_stage(self, stage: Stage) -> None:
        """Run one stage of the schedule to its end."""
        if stage.clear_best:
            self.clear_best()
        if stage.kind == "semigreedy":
            self.run_semigreedy(stage)
            return
        for i in range(stage.iters):
            self.gradient_step(stage, stage.values(i))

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
        params = F.one_hot(index.to(torch.long), ALPHABET_SIZE).to(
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
        keeps the omitted amino acids out of the greedy stage too.
        """
        out = np.array(index)
        i_prob = np.maximum(1 - plddt, 0)
        i_prob[np.isnan(i_prob)] = 0
        bias = self.bias.detach().cpu().numpy()
        for _ in range(mutation_rate):
            i = np.random.choice(np.arange(out.shape[-1]), p=i_prob / i_prob.sum())
            a_logits = bias[i] - np.eye(ALPHABET_SIZE)[out[i]] * MUTATE_EXCLUDE
            p = np.exp(a_logits - a_logits.max())
            p = p / p.sum()
            out[i] = int((p.cumsum(-1) >= np.random.uniform()).argmax(-1))
        return out

    def run_semigreedy(self, stage: Stage) -> None:
        """Run BindCraft's stage 4: ``tries`` point mutations a step, keep the best.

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
                state["losses"],
                state["total"],
                models,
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
        stages: Sequence[Stage],
        *,
        gate: float = STAGE_PLDDT_GATE,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> Trajectory:
        """Run the schedule, stopping early when a stage misses the pLDDT gate.

        BindCraft gates after the logit stages, after the softmax stage and after the
        one-hot stage, each on the binder pLDDT of the best step so far, and records
        which gate a trajectory died at.
        """
        stage_plddt: dict[str, float] = {}
        failures: list[str] = []
        for stage in stages:
            self.run_stage(stage)
            plddt = self.best_plddt()
            stage_plddt[stage.name] = plddt
            if on_stage is not None:
                on_stage(stage.name, plddt)
            failure = _GATE_FAILURE.get(stage.name)
            if failure is not None and plddt <= gate:
                failures.append(failure)
                break
        return self.finish(stage_plddt, failures)

    def finish(
        self, stage_plddt: Mapping[str, float], failures: Sequence[str]
    ) -> Trajectory:
        """Build the trajectory record and run BindCraft's final two checks."""
        best = self.best or self.last
        if not best:
            msg = "no step was run, so there is no trajectory to finish"
            raise RuntimeError(msg)
        final_plddt = self.best_plddt()
        out = Trajectory(
            sequence=sequence_string(
                (best["params"] * self.alpha + self.bias).argmax(-1)
            ),
            positions=best["positions"],
            atom_mask=best["atom_mask"],
            plddt=best["plddt"],
            final_plddt=final_plddt,
            log=self.log,
            failures=list(failures),
            stage_plddt=dict(stage_plddt),
        )
        if ca_clash_count(out.positions, target_len=self.target_len) > 0:
            out.terminate = "Clashing"
            out.failures.append("Trajectory_Clashes")
        elif final_plddt < FINAL_PLDDT_GATE:
            out.terminate = "LowConfidence"
            out.failures.append("Trajectory_final_pLDDT")
        else:
            contacts = interface_residues(
                out.positions, out.atom_mask, target_len=self.target_len
            )
            if int(contacts.numel()) < MIN_INTERFACE_RESIDUES:
                out.terminate = "LowConfidence"
                out.failures.append("Trajectory_Contacts")
        return out


#: Which failure BindCraft counts when a stage misses the pLDDT gate.
_GATE_FAILURE = {
    "logits_test": "Trajectory_logits_pLDDT",
    "soft": "Trajectory_softmax_pLDDT",
    "hard": "Trajectory_one-hot_pLDDT",
}


def default_residue_index(target_len: int, binder_len: int) -> Tensor:
    """Return ``_prep_binder``'s residue index: the target, then a 50-residue gap."""
    target = torch.arange(target_len)
    binder = target[-1] + BINDER_INDEX_GAP + torch.arange(binder_len)
    return torch.cat([target, binder])


def stage_trajectory(stages: Sequence[Stage]) -> Iterator[tuple[str, StepValues]]:
    """Yield ``(stage name, options)`` for every step of a schedule.

    The schedule is the part of BindCraft that can be checked without folding
    anything, so it is exposed on its own.
    """
    for stage in stages:
        for i in range(stage.iters):
            yield stage.name, stage.values(i)
