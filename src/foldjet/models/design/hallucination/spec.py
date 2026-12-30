"""One hallucination program, many binder designers.

BindCraft, BoltzDesign1 and ef2inv are the same procedure. Each holds a continuous
per-position sequence as the only parameter, folds a target-plus-binder complex with a
differentiable predictor, reads a loss off that prediction's distogram and confidence
heads, and steps the parameter downhill. Read one and you have read the three: what
differs is data, and this module is that data.

Term for term, off each release's own source:

* **the parameter.** All three optimise ``[L, width]`` logits, initialised small and
  random, with cysteine pushed out by a large negative bias. BindCraft draws
  ``0.01 * normal`` (ColabDesign's ``set_seq``), ef2inv the same
  (``build_initial_soft_sequence_logits``), BoltzDesign1 ``0.1 * softmax(Gumbel)``
  (``boltzdesign_utils.boltz_hallucination``). :attr:`HallucinationSpec.init` and
  :attr:`init_scale`.
* **what the predictor sees.** BindCraft and BoltzDesign1 both compute
  ``pseudo = hard * onehot_STE + (1 - hard) * (soft * softmax(alpha * logits / temp)
  + (1 - soft) * params)`` -- the second is ColabDesign's formula transcribed, with
  the same ``alpha = 2``. ef2inv runs the ``soft = 1, hard = 0, alpha = 1`` corner of
  it, ``F.softmax(logits / temperature)``, which is why it needs no extra statement,
  only a one-stage schedule.
* **the schedule.** ``soft``, ``hard`` and ``step`` ramp linearly over a stage and
  ``temp`` decays; BindCraft and BoltzDesign1 decay it quadratically, ef2inv on a
  cosine (:attr:`Stage.temp_ramp`). All three scale the learning rate by
  ``step * ((1 - soft) + soft * temp)`` -- ef2inv writes it ``lr = 0.1 * temperature``,
  which is that expression at ``soft = step = 1``.
* **the optimiser.** Plain SGD at 0.1 in all three, with the gradient rescaled to
  ``sqrt(number of live positions)`` first: ColabDesign's ``norm_seq_grad``,
  BoltzDesign1's ``norm_seq_grad``, ef2inv's ``normalized_gradient_tensor``, the same
  four lines each time.
* **the losses.** The contact terms are the same two-level ``min_k`` over the same
  per-pair cross-entropy against the distogram renormalised below a cutoff, at the
  same intra cutoff of 14 A and the same ``seqsep`` of 9; the radius of gyration is
  the same ``elu(rg - 2.38 * n ** 0.365)`` hinge in all three. What differs is which
  terms are on, their weights and cutoffs, and -- for ``rg`` -- whether the radius is
  measured on CA coordinates or on the distogram's expectation
  (:attr:`HallucinationSpec.rg`).

What is NOT here: a predictor's own featurisation, a release's file formats, and the
helpers only one of them has (ef2inv's ESM-C pseudo-perplexity gradient, BindCraft's
``settings_advanced`` JSON, BoltzDesign1's apo warm-up). Those live in the model's own
module, as PXDesign's sample axis does.

:func:`spec_for` is the only way in, as :func:`foldjet.models.modules.dense.spec.spec_for` is
for the folding families.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from foldjet.models.design.shared.readout import (
    ALPHAFOLD_BINS,
    BOLTZ1_BINS,
    ESMFOLD2_BINS,
    MOSAIC_BOLTZ2_BINS,
    DistogramBins,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "BINDCRAFT",
    "BINDCRAFT2",
    "BOLTZDESIGN1",
    "EF2INV",
    "MODELS",
    "MOSAIC",
    "SPECS",
    "ContactSpec",
    "HallucinationSpec",
    "Stage",
    "StepValues",
    "spec_for",
]

#: AlphaFold's amino-acid order (``residue_constants.restypes``), which is the order of
#: the 20 columns a binder is designed over.
AA_ALPHABET = "ARNDCQEGHILKMFPSTWYV"

#: atom37 index of CA (``residue_constants.atom_order["CA"]``).
CA_INDEX = 1


# --------------------------------------------------------------------------------
# the loss blocks
# --------------------------------------------------------------------------------
@dataclass(frozen=True)
class ContactSpec:
    """One contact block: ColabDesign's ``con`` options, and the other two's.

    ``num`` is how many of the closest partners a row averages, ``num_pos`` how many
    rows the result averages over (every row, by default), ``cutoff`` the contact
    distance in angstrom, ``binary`` picks the ``-log`` of the probability mass below
    the cutoff rather than the categorical cross-entropy, and ``seqsep`` drops pairs
    closer than that along the chain.

    ``rows`` says which side the OUTER average runs over, which is the one thing the
    three releases spell differently for the cross-chain block: ``"binder"`` averages
    over the binder's rows (ColabDesign's default, BoltzDesign1's
    ``optimize_contact_per_binder_pos``), ``"target"`` over the target's
    (BoltzDesign1's default, ef2inv's ``inter_contact``), ``"hotspot"`` over the
    hotspot residues only (ColabDesign's hotspot branch, ef2inv's ``epitope``). It is
    ignored by the intramolecular block, which has only one side.
    """

    num: int
    cutoff: float
    binary: bool = False
    seqsep: int | None = None
    num_pos: float = float("inf")
    rows: str = "binder"


# --------------------------------------------------------------------------------
# the schedule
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
    """One stage of a schedule: how many steps, and what ramps over them.

    ``end_*`` default to the start value, which is ColabDesign's ``e_x is None``
    behaviour and BoltzDesign1's identical one. ``kind`` is ``"gradient"`` for a
    descent stage and ``"semigreedy"`` for a point-mutation search.

    ``temp_ramp`` is how the temperature falls across the stage. ``"quadratic"`` is
    ColabDesign's and BoltzDesign1's ``e + (s - e) * (1 - i / n) ** 2``; ``"cosine"``
    is ef2inv's ``e + (s - e) * (1 + cos(pi * i / n)) / 2``; ``"linear"`` is the same
    ramp the other three options take. The same stage object therefore says what all
    three programs do to their temperature, with no branch in the loop.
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
    #: BindCraft2 continues every gradient stage from the parameters of the stage's
    #: lowest-loss step (the ones that step was computed from), not from the last step's.
    resume_best: bool = False
    temp_ramp: str = "quadratic"
    #: ColabDesign's ``ramp_recycles``: the recycle count climbs from 0 to the run's over
    #: the stage (a captured step has one recycle count, so such a stage runs eagerly).
    ramp_recycles: bool = False
    #: How many parameter sets a step averages (``None``: the run's own, one).
    num_models: int | None = None
    #: A semigreedy stage's tries at its last step (``None``: ``tries`` throughout).
    end_tries: int | None = None
    #: ``design_pssm_semigreedy``: the mutations are drawn from the PSSM the logits
    #: stage ended on (kept by ``keep_logits``) plus the bias, not from the bias alone.
    pssm: bool = False
    keep_logits: bool = False

    def values(self, i: int) -> StepValues:
        """The options of step ``i`` (0-based) of this stage.

        ``soft``, ``hard`` and ``step`` ramp linearly, ``temp`` by ``temp_ramp``, and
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
        temp = end_temp + (self.temp - end_temp) * _remaining(self.temp_ramp, frac)
        return StepValues(
            soft=soft,
            temp=temp,
            hard=hard,
            step=step,
            lr_scale=step * ((1 - soft) + soft * temp),
        )


def _remaining(ramp: str, frac: float) -> float:
    """How much of a stage's temperature drop is still to come at ``frac``."""
    if ramp == "quadratic":
        return (1 - frac) ** 2
    if ramp == "linear":
        return 1 - frac
    if ramp == "cosine":
        import math

        return 0.5 * (1 + math.cos(math.pi * frac))
    msg = f"unknown temperature ramp {ramp!r}; expected quadratic, linear or cosine"
    raise ValueError(msg)


# --------------------------------------------------------------------------------
# the spec
# --------------------------------------------------------------------------------
@dataclass(frozen=True)
class HallucinationSpec:
    """Everything one binder-hallucination program is, besides its predictor's code.

    The base value is BindCraft (:data:`BINDCRAFT`); every other row is a
    :func:`dataclasses.replace` of it, so a field that is not named is a field the
    release really did keep.
    """

    model: str = "bindcraft"

    #: Which ColabDesign protocol the complex and the loss library are (``binder``
    #: is every other row; see :mod:`foldjet.models.design.hallucination.colabdesign`).
    protocol: str = "binder"

    # ---- the predictor ----------------------------------------------------------
    #: Which differentiable structure predictor the loop folds with. The adapter that
    #: builds a :class:`foldjet.models.design.shared.readout.Prediction` from it is the model
    #: module's; this names which one.
    predictor: str = "af2-multimer"
    #: The amino-acid order of the designed columns.
    alphabet: str = AA_ALPHABET
    #: How many columns the parameter has. 20 for a program that designs over
    #: AlphaFold's restypes; BoltzDesign1 optimises Boltz-1's whole 33-token vocabulary
    #: and masks the 13 it never wants.
    width: int = 20
    #: Amino acids no design may use, as letters of :attr:`alphabet`.
    omit: str = "C"
    #: Further columns a release masks that are not amino acids at all: BoltzDesign1's
    #: ``<pad>``, ``-``, ``UNK`` and the ten nucleic tokens.
    omit_columns: tuple[int, ...] = ()
    #: What an omitted column's bias is, subtracted from the logits. ColabDesign and
    #: ef2inv use 1e6, BoltzDesign1 1e10; it only has to swamp the logits.
    omit_bias: float = 1e6
    #: Where this predictor's distogram bins sit.
    bins: DistogramBins = ALPHAFOLD_BINS
    #: Which atom of a residue is CA in :attr:`Prediction.positions`, or ``None`` when
    #: the predictor hands no coordinates the loss can differentiate (BoltzDesign1
    #: detaches its structure module, ef2inv its diffusion sampler).
    ca_index: int | None = CA_INDEX
    #: The recycle count the release itself passes to its predictor -- AlphaFold's
    #: ``num_recycles``, ESMFold2's ``num_loops``, Boltz-1's ``recycling_steps``. Each
    #: of the three runs that many passes PLUS one, so it is the release's own number
    #: and not a pass count.
    num_recycles: int = 1
    #: Whether the predictor runs with dropout during the gradient stages.
    dropout: bool = True
    #: Predictor options that change **only the backward**, which a hallucination is
    #: entirely made of. They are not cosmetic: AlphaFold stops the gradient through
    #: the structure module's backbone rotations and ColabDesign deliberately does not
    #: (the call is commented out at ``folding_multimer.py:467``), and the two descend
    #: different directions -- against the JAX reference gradient the port measures a
    #: cosine of 0.248 with AlphaFold's stop-gradient on and 0.998 with ColabDesign's
    #: off, at nearly the same norm. BindCraft's verified trajectory is the second, so
    #: this is BindCraft's data and not a bug to be tidied towards AlphaFold.
    #: BoltzDesign1's equivalents are ``disconnect_pairformer`` (whether the
    #: confidence stack is in the graph) and ``disconnect_feats``; ef2inv exposes
    #: none, its one detach (``lm_hidden_states``) being fixed upstream. The keys are
    #: the predictor adapter's own, so a predictor that has no such option carries an
    #: empty map rather than a field nobody reads.
    predictor_gradient: Mapping[str, bool] = field(default_factory=dict)
    #: How many parameter sets the release ships, and how many a step runs. BindCraft
    #: draws 1 of AlphaFold-Multimer's 5, ef2inv 1 of its 2 ESMFold2 checkpoints,
    #: BoltzDesign1 has one.
    model_count: int = 5
    num_models: int = 1
    sample_models: bool = True

    # ---- the sequence parameterisation ------------------------------------------
    #: The logit gain in ``softmax(alpha * params / temp)``.
    alpha: float = 2.0
    #: How the parameter starts: ``"normal"`` is ``scale * randn``, ``"gumbel"`` is
    #: ``scale * softmax(Gumbel(0, 1) - omitted)``.
    init: str = "normal"
    init_scale: float = 0.01
    # (``init = "softmax_gumbel"`` is Mosaic's ``softmax(scale * Gumbel(0, 1))``.)

    # ---- the schedule -----------------------------------------------------------
    #: The release's own default schedule. A model module may build another from its
    #: own settings file (BindCraft's ``settings_advanced`` JSON).
    stages: tuple[Stage, ...] = ()
    #: The binder pLDDT a stage must reach to go on, or ``None`` for a program that
    #: never stops a trajectory early (neither BoltzDesign1 nor ef2inv does).
    stage_gate: float | None = 0.65
    #: ``stage name -> the failure this release counts`` when that gate is missed.
    gate_failures: Mapping[str, str] = field(default_factory=dict)
    #: ``stage name -> (min binder pLDDT, min ipTM)`` a stage's best step must reach
    #: (BindCraft2's ``min_plddt_<stage>`` / ``min_iptm_<stage>``; ``None`` = no check).
    #: Read with unrounded values and ``>=``, as upstream's filters do. When set it
    #: replaces :attr:`stage_gate` / :attr:`gate_failures`.
    stage_checks: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    #: How the point-mutation stage draws its position: ``"plddt"`` is ColabDesign's
    #: ``max(1 - pLDDT, 0)``, ``"interface_iptm"`` BindCraft2's ``(1 - pLDDT)`` times a
    #: per-residue interface weight built from the per-residue ipTM.
    mutation_weighting: str = "plddt"
    #: Whether the linear (logits) path hands the predictor ``0`` in an omitted column
    #: (BindCraft2, whose omitted logit is pinned at -10000 and read back as 0) rather
    #: than the raw parameter (ColabDesign's bias is added after the fact).
    linear_omit_zero: bool = False
    #: Which columns the intramolecular ``pae`` term averages over: ``"all"`` (every
    #: column, ColabDesign's) or ``"binder"`` (binder-binder only, BindCraft2's
    #: ``binder_pae``).
    pae_columns: str = "all"
    #: Which target columns ``i_pae`` averages over: ``"hotspot"`` (ColabDesign: the
    #: hotspot residues when there are any) or ``"target"`` (BindCraft2: the whole target).
    i_pae_columns: str = "hotspot"
    #: ColabDesign adds the contact loss's ``1e-8`` inside the per-bin sum (so 64e-8 in
    #: all); BindCraft2 adds it once outside it. And the two-level mean's denominator
    #: carries ``1e-8`` (ColabDesign) or ``1e-4`` (BindCraft2).
    binary_eps_inside: bool = True
    contact_eps: float = 1e-8
    #: Whether the AF2 trunk runs with dropout during a gradient stage that asks for it
    #: (:attr:`Stage.dropout`). BindCraft's verified trajectory ran with it off;
    #: BindCraft2 turns it on in ``screen``, ``refine`` and ``anneal`` (``design_dropout``).
    stage_dropout: bool = False
    #: Whether the MSA profile block of the predictor input is the straight-through
    #: one-hot of the softmax (BindCraft2's ``sequence_profile``) rather than the same
    #: sequence as the cluster block.
    profile_hard: bool = False

    # ---- the losses -------------------------------------------------------------
    #: ``term -> weight``. A term is computed if and only if it has an entry here,
    #: which is how the three switch terms on and off -- BindCraft's
    #: ``use_rg_loss`` / ``use_i_ptm_loss`` / ``use_termini_distance_loss`` are the
    #: presence of ``rg`` / ``i_ptm`` / ``NC``. A weight of 0 still computes the term
    #: (ColabDesign sums ``seq_ent`` and ``exp_res`` in at 0, and so do we).
    weights: Mapping[str, float] = field(default_factory=dict)
    #: The intramolecular contact block.
    con: ContactSpec = ContactSpec(num=2, cutoff=14.0, seqsep=9)
    #: The cross-chain contact block.
    i_con: ContactSpec = ContactSpec(num=2, cutoff=20.0)
    #: A second cross-chain block restricted to the hotspot, where a release carries
    #: one beside ``i_con`` (ef2inv's ``epitope``). ``None`` where it does not.
    epitope: ContactSpec | None = None
    #: Whether a hotspot moves ``i_con``'s outer average onto the hotspot residues.
    #: ColabDesign does this (and so BindCraft); ef2inv gives the hotspot its own
    #: ``epitope`` term and leaves ``i_con`` alone.
    hotspot_rows: bool = True
    #: Where the radius of gyration is measured: ``"ca"`` on the binder's CA
    #: coordinates (BindCraft), ``"distogram"`` on the binder block's expected squared
    #: distance (ef2inv, whose coordinates are detached). ``None`` where there is no
    #: such term.
    rg: str | None = "ca"
    #: The radius the hinge starts at, in angstrom, or ``None`` for the
    #: ``2.38 * n ** 0.365`` globular estimate every release shares (Mosaic's
    #: ``DistogramRadiusOfGyration(target_radius=...)``).
    rg_target: float | None = None
    #: The helix term's diagonal and cutoff (BindCraft's ``add_helix_loss``).
    helix_offset: int = 3
    helix_cutoff: float = 6.0
    #: ``"binary"`` is BindCraft's: the mean ``-log P(d < cutoff)`` over the diagonal.
    #: ``"log_elu"`` is Mosaic's ``HelixLoss``: ``elu(helix_target - mean log P(d <
    #: cutoff))``, i.e. the log of the probability itself, hinged at ``helix_target``.
    helix_mode: str = "binary"
    helix_target: float = -2.0
    #: What the predicted aligned error is divided by before averaging.
    pae_scale: float = 31.0
    #: The N-to-C terminus hinge's threshold, in angstrom.
    termini_threshold: float = 7.0

    # ---- the optimiser ----------------------------------------------------------
    #: ``"sgd"`` (ColabDesign's rescaled-gradient descent, every other row) or
    #: ``"simplex_apgm"`` (Mosaic's accelerated projected gradient on the simplex: the
    #: parameter is a probability vector per position, the predictor is handed the
    #: extrapolated point ``x + momentum * (x - x_prev)`` and the step is
    #: ``x <- project(v - learning_rate * clip(g))``; see
    #: :mod:`foldjet.models.design.hallucination.optimiser`).
    optimiser: str = "sgd"
    #: ``simplex_apgm`` only: the extrapolation factor.
    momentum: float = 0.0
    learning_rate: float = 0.1
    #: Rescale the sequence gradient to ``sqrt(live positions)`` before the step.
    normalise_gradient: bool = True
    #: Scale the learning rate by the step's ``lr_scale``.
    scale_learning_rate: bool = True

    @property
    def terms(self) -> tuple[str, ...]:
        """The loss terms this spec switches on, in the order the loss library sums."""
        return tuple(self.weights)


#: BindCraft's ``settings_advanced/default_4stage_multimer.json`` weights.
_BINDCRAFT_WEIGHTS = MappingProxyType(
    {
        "seq_ent": 0.0,
        "exp_res": 0.0,
        "plddt": 0.1,
        "pae": 0.4,
        "i_pae": 0.1,
        "con": 1.0,
        "i_con": 1.0,
        "helix": -0.3,
        "rg": 0.3,
        "i_ptm": 0.05,
    }
)

#: BindCraft's ``default_4stage_multimer`` schedule at a 1-try greedy stage; the real
#: ``tries`` scales with the binder length, which
#: :func:`foldjet.models.design.hallucination.bindcraft.schedule_from_settings` works out.
_BINDCRAFT_STAGES = (
    Stage("logits_test", 50, soft=0.0, end_soft=0.9),
    Stage("logits", 25, soft=0.0, end_soft=1.0, clear_best=True),
    Stage("soft", 45, soft=1.0, temp=1.0, end_temp=1e-2, clear_best=True),
    Stage("hard", 5, soft=1.0, hard=1.0, temp=1e-2, dropout=False, clear_best=True),
    Stage("greedy", 15, kind="semigreedy", dropout=False),
)

#: BindCraft (Pacesa et al.), the base value: ColabDesign's ``AfDesign`` binder
#: trajectory over AlphaFold2-Multimer plus the four terms BindCraft adds as
#: callbacks. Reproduced here loss for loss against a recorded JAX trajectory.
BINDCRAFT = HallucinationSpec(
    weights=_BINDCRAFT_WEIGHTS,
    stages=_BINDCRAFT_STAGES,
    predictor_gradient=MappingProxyType(
        {"stop_rot_gradient": False, "mask_template_interchain": False}
    ),
    gate_failures=MappingProxyType(
        {
            "logits_test": "Trajectory_logits_pLDDT",
            "soft": "Trajectory_softmax_pLDDT",
            "hard": "Trajectory_one-hot_pLDDT",
        }
    ),
)

#: BoltzDesign1 (Cho et al., MIT) over Boltz-1's trunk. Its loop is upstream's Python
#: and this row is what that loop does, read off ``boltzdesign_utils.py``: the same
#: ``pseudo`` formula and the same ``norm_seq_grad``, over Boltz-1's 33-token
#: vocabulary, with no gate and -- on its shipped ``distogram_only`` default -- only
#: the three distogram terms. Its ``plddt``/``pae``/``i_pae``/``rg`` weights exist in
#: its argparse but are never applied on that path, so they are not here; its
#: coordinates are detached by ``get_distogram_confidence``, which is why
#: :attr:`ca_index` is ``None``.
BOLTZDESIGN1 = replace(
    BINDCRAFT,
    model="boltzdesign1",
    predictor="boltz1",
    # Boltz-1's token vocabulary, whose first 23 entries are the ones a protein
    # design can land on; the ten after them are the nucleic acids, masked below.
    alphabet="XXARNDCQEGHILKMFPSTWYV-",
    width=33,
    # <pad>, the gap, CYS, UNK and the ten nucleic tokens: cysteine is column 6 of
    # THIS vocabulary, not of the 20 restypes, so it is masked here and not by `omit`
    omit_columns=(0, 1, 6, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32),
    omit="",
    omit_bias=1e10,
    bins=BOLTZ1_BINS,
    ca_index=None,
    num_recycles=0,
    model_count=1,
    num_models=1,
    sample_models=False,
    init="gumbel",
    init_scale=0.1,
    stages=(
        Stage("warmup", 30, soft=1.0, temp=1.0),
        Stage("logits", 75, soft=0.0, end_soft=0.8),
        Stage("soft", 45, soft=1.0, temp=1.0, end_temp=1e-2),
        Stage("hard", 5, soft=1.0, hard=1.0, temp=1e-2),
        Stage("greedy", 2, kind="semigreedy", tries=10, dropout=False),
    ),
    stage_gate=None,
    gate_failures=MappingProxyType({}),
    predictor_gradient=MappingProxyType(
        {"disconnect_pairformer": False, "disconnect_feats": True}
    ),
    weights=MappingProxyType({"con": 1.0, "i_con": 1.0, "helix": -0.3}),
    con=ContactSpec(num=2, cutoff=14.0, seqsep=9),
    i_con=ContactSpec(num=1, cutoff=20.0, rows="target"),
    rg=None,
)

#: ef2inv (the Biohub ESM cookbook's ``binder_design.py``, MIT) over
#: ESMFold2-Experimental. One 150-step stage on a cosine temperature, which is the
#: ``soft = 1, hard = 0`` corner of the same parameterisation, and the same two-level
#: contact losses. Its epitope term is a second cross-chain block on the hotspot
#: rather than a re-pointing of ``i_con``; its radius of gyration is measured on the
#: distogram because its coordinates come out of a no-grad diffusion sampler. The
#: ESM-C pseudo-perplexity gradient it adds beside the structure gradient is its own
#: and stays in :mod:`foldjet.models.design.hallucination.ef2inv`.
EF2INV = replace(
    BINDCRAFT,
    model="ef2inv",
    predictor="esmfold2",
    bins=ESMFOLD2_BINS,
    ca_index=None,
    num_recycles=1,
    model_count=2,
    num_models=1,
    sample_models=True,
    alpha=1.0,
    init="normal",
    init_scale=0.01,
    stages=(
        Stage(
            "anneal",
            150,
            soft=1.0,
            temp=1.0,
            end_temp=1e-2,
            temp_ramp="cosine",
        ),
    ),
    stage_gate=None,
    gate_failures=MappingProxyType({}),
    predictor_gradient=MappingProxyType({}),
    weights=MappingProxyType({"con": 0.5, "i_con": 0.5, "rg": 0.2, "epitope": 0.5}),
    con=ContactSpec(num=2, cutoff=14.0, seqsep=9),
    i_con=ContactSpec(num=1, cutoff=22.0, rows="target"),
    epitope=ContactSpec(num=5, cutoff=12.0, binary=True, rows="hotspot"),
    hotspot_rows=False,
    rg="distogram",
)

#: BindCraft2 (Pacesa lab, 2026), the base value's successor: the same AlphaFold2-Multimer
#: network and the same ColabDesign parameterisation, driven by a different protocol --
#: ``trajectory.py``'s four gradient stages (``screen`` / ``refine`` / ``anneal`` /
#: ``harden``, each continued from its lowest-loss step) and a 15-prediction point-mutation
#: polish -- and a different loss library (``loss.py``): the intramolecular ``pae`` is
#: binder-binder only, the compactness weight is 0.5, and the target template is masked to
#: intra-chain pairs. Every field not named here is BindCraft's own value, read off the
#: ``settings/core/default.json`` of BindCraft2 1.0.4 and checked against its source.
_BINDCRAFT2_STAGES = (
    Stage("screen", 50, soft=0.0, end_soft=0.9, clear_best=True, resume_best=True),
    Stage("refine", 25, soft=0.9, end_soft=1.0, clear_best=True, resume_best=True),
    Stage(
        "anneal",
        45,
        soft=1.0,
        temp=1.0,
        end_temp=1e-2,
        clear_best=True,
        resume_best=True,
    ),
    Stage(
        "harden",
        5,
        soft=1.0,
        hard=1.0,
        temp=1e-2,
        dropout=False,
        clear_best=True,
        resume_best=True,
    ),
    Stage("mutate", 15, kind="semigreedy", tries=1, dropout=False),
)
BINDCRAFT2 = replace(
    BINDCRAFT,
    model="bindcraft2",
    weights=MappingProxyType(
        {
            "plddt": 0.1,
            "pae": 0.4,
            "i_pae": 0.1,
            "con": 1.0,
            "i_con": 1.0,
            "helix": -0.3,
            "rg": 0.5,
            "i_ptm": 0.05,
        }
    ),
    stages=_BINDCRAFT2_STAGES,
    stage_gate=None,
    gate_failures=MappingProxyType({}),
    stage_checks=MappingProxyType(
        {
            "screen": (0.6, None),
            "refine": (0.6, None),
            "anneal": (0.65, 0.5),
            "harden": (0.65, 0.5),
            "mutate": (0.6, 0.5),
            "final": (0.7, 0.7),
        }
    ),
    mutation_weighting="interface_iptm",
    linear_omit_zero=True,
    pae_columns="binder",
    i_pae_columns="target",
    binary_eps_inside=False,
    contact_eps=1e-4,
    stage_dropout=True,
    profile_hard=True,
    predictor_gradient=MappingProxyType(
        {"stop_rot_gradient": False, "mask_template_interchain": True}
    ),
)

#: Mosaic (escalante-bio, MIT) over Boltz-2: gradient descent on a relaxed sequence that
#: lives on the probability simplex, with a sum of weighted loss terms and
#: ``simplex_APGM`` as the optimiser. The row is the README's complex objective with the
#: terms that read the distogram -- ``4 * BinderTargetContact + DistogramRadiusOfGyration
#: (target_radius=15) + WithinBinderContact + 0.3 * HelixLoss`` -- and ``simplex_APGM(
#: n_steps=150, stepsize=0.1, momentum=0.9)`` from ``softmax(0.5 * Gumbel)``. The
#: predictor is handed the extrapolated point itself (no softmax, no alpha), cysteine is
#: not masked (Mosaic's ``NoCys`` is an opt-in wrapper), and Boltz-2 runs one trunk pass
#: (``design_recycling_steps = 1``). The terms Mosaic computes from a sampled structure
#: (pLDDT, PAE, ipTM, ipSAE) and its non-structural ones (ESM2, ProteinMPNN, stability,
#: n-gram) are not in this row: see :mod:`foldjet.models.design.hallucination.mosaic`.
MOSAIC = replace(
    BINDCRAFT,
    model="mosaic",
    predictor="boltz2",
    bins=MOSAIC_BOLTZ2_BINS,
    ca_index=None,
    omit="",
    num_recycles=0,
    model_count=1,
    num_models=1,
    sample_models=False,
    dropout=False,
    alpha=1.0,
    init="softmax_gumbel",
    init_scale=0.5,
    optimiser="simplex_apgm",
    momentum=0.9,
    learning_rate=0.1,
    normalise_gradient=False,
    scale_learning_rate=False,
    stages=(Stage("apgm", 150, soft=0.0, dropout=False),),
    stage_gate=None,
    gate_failures=MappingProxyType({}),
    predictor_gradient=MappingProxyType({}),
    weights=MappingProxyType({"i_con": 4.0, "rg": 1.0, "con": 1.0, "helix": 0.3}),
    con=ContactSpec(num=25, cutoff=14.0, seqsep=9),
    i_con=ContactSpec(num=3, cutoff=20.0, rows="binder"),
    hotspot_rows=False,
    rg="distogram_mean",
    rg_target=15.0,
    helix_mode="log_elu",
)

#: Every hallucination program, by name.
SPECS = {
    spec.model: spec for spec in (BINDCRAFT, BOLTZDESIGN1, EF2INV, BINDCRAFT2, MOSAIC)
}

#: The names :func:`spec_for` takes, for a CLI's ``--help``.
MODELS = (*SPECS, "colabdesign")


def spec_for(model: str) -> HallucinationSpec:
    """The spec of ``model``, one of :data:`MODELS`."""
    if model == "colabdesign":
        from foldjet.models.design.hallucination.colabdesign import (
            COLABDESIGN,
        )

        return COLABDESIGN
    try:
        return SPECS[model]
    except KeyError:
        msg = f"unknown hallucination model {model!r}; known: {list(MODELS)}"
        raise KeyError(msg) from None
