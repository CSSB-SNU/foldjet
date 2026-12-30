"""ColabDesign's four AfDesign protocols as options of the one hallucination program.

``colabdesign.af`` (Ovchinnikov, Sokrypton, ...; MIT) is the code BindCraft is built on,
and BindCraft's binder trajectory is *one* of its four protocols run with four extra loss
terms. This module is the rest: the same loop, the same parameterisation, the same
optimiser -- what a protocol changes is **which complex is folded, which terms are summed
and what the sequence is allowed to be**, and that is all data here.

======================  =============================================================
``binder``              target template + hallucinated binder; ``plddt``, ``pae``, ``con``,
                        ``i_con``, ``i_pae`` (BindCraft's loss library, unchanged). With a
                        ``binder_chain`` it is a *redesign*: the binder's native structure
                        adds ``dgram_cce``, ``fape`` and ``rmsd`` (after the target is
                        superposed) over the binder.
``hallucination``       no target: one chain of ``length`` residues (or ``copies`` tied
                        copies, a homo-oligomer or a repeat); ``plddt``, ``pae``, ``con``,
                        ``helix`` and, for an oligomer, ``i_pae`` / ``i_con``.
``fixbb``               fixed backbone: the ``dgram_cce`` / ``fape`` / ``rmsd`` of a given
                        structure added to the unsupervised terms; ``fix_pos`` keeps chosen
                        positions at their native amino acid.
``partial``             as ``fixbb``, but the supervised terms read only ``pos`` of a
                        (possibly longer) hallucinated chain and the unsupervised ones the
                        rest.
======================  =============================================================

The schedules are ColabDesign's own entry points, written as stage lists
(:func:`schedule`): ``design_logits``, ``design_soft``, ``design_hard``,
``design_3stage``, ``design_semigreedy`` and ``design_pssm_semigreedy``. The optimiser is
``--optimizer`` (:mod:`foldjet.models.design.hallucination.optim`). What is *not* here, and why, is
listed in ``docs/`` next to the CLI and in :data:`NOT_PORTED`.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from foldjet.models.design.hallucination import supervised
from foldjet.models.design.hallucination.losses import (
    Layout,
    binder_losses,
    contact_loss,
    helix_loss,
    pae_loss,
    plddt_loss,
    sequence_entropy_loss,
)
from foldjet.models.design.hallucination.spec import (
    BINDCRAFT,
    ContactSpec,
    HallucinationSpec,
    Stage,
)
from foldjet.models.design.shared.readout import require

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from torch import Tensor

    from foldjet.models.design.shared.readout import Predicted

__all__ = [
    "COLABDESIGN",
    "NOT_PORTED",
    "PROTOCOLS",
    "SCHEDULES",
    "Protocol",
    "colabdesign_spec",
    "protocol_losses",
    "schedule",
]

PROTOCOLS = ("fixbb", "hallucination", "binder", "partial")
SCHEDULES = (
    "design_3stage",
    "design_logits",
    "design_soft",
    "design_hard",
    "design_semigreedy",
    "design_pssm_semigreedy",
)

#: Features of ``colabdesign.af`` that this port does not have, with the reason.
NOT_PORTED = MappingProxyType(
    {
        "monomer AlphaFold (use_multimer=False)": (
            "FoldJet's native AlphaFold2 is the multimer network (params_model_N_multimer_v3); "
            "the monomer *_ptm parameter files need a second feature pipeline and "
            "structure module"
        ),
        "partial: use_sidechains (sc_rmsd / sc_fape)": (
            "needs atom14 coordinates and renamed ground truth; upstream's own sc_fape "
            "is unimplemented for multimer"
        ),
        "exp_res loss with a non-zero weight": (
            "the experimentally-resolved head is not an output of the native AlphaFold2 "
            "(upstream weights it 0 in every protocol)"
        ),
        "mlm loss (use_mlm)": "masked-language-model head not exposed by the native AlphaFold2",
        "recycle_mode other than 'last'": "the native model backpropagates the last pass only",
        "use_initial_guess / use_initial_atom_pos / use_dgram": "not exposed by the native AlphaFold2",
        "design_mcmc": "marked experimental upstream (underscore method, not a public entry point)",
        "optax optimisers beyond sgd/adam/adagrad/rmsprop": "see optim.UNSUPPORTED",
    }
)


# --------------------------------------------------------------------------------
# the spec
# --------------------------------------------------------------------------------
#: ``_af_loss`` terms every protocol starts at weight 0 (``design.opt['weights']``).
_BASE_WEIGHTS = {"seq_ent": 0.0, "plddt": 0.0, "pae": 0.0, "exp_res": 0.0, "helix": 0.0}

#: ColabDesign's default design run: ``design_3stage`` at the README's iteration counts.
_DEFAULT_ITERS = (100, 100, 10)


def protocol_weights(
    protocol: str, *, copies: int = 1, redesign: bool = False, repeat: bool = False
) -> dict[str, float]:
    """The loss weights ``prep_<protocol>`` leaves on top of the defaults."""
    w = dict(_BASE_WEIGHTS)
    oligomer = copies > 1 and not repeat
    if protocol == "fixbb":
        w.update({"dgram_cce": 1.0, "rmsd": 0.0, "fape": 0.0, "con": 0.0})
        if oligomer:
            w.update({"i_pae": 0.0, "i_con": 0.0})
    elif protocol == "hallucination":
        w.update({"con": 1.0})
        if oligomer:
            w.update({"i_pae": 0.0, "i_con": 1.0})
    elif protocol == "partial":
        w.update({"dgram_cce": 1.0, "rmsd": 0.0, "fape": 0.0, "con": 1.0})
        if oligomer:
            w.update({"i_pae": 0.0, "i_con": 1.0})
    elif protocol == "binder":
        w.pop("helix")  # the binder protocol has no helix term (BindCraft adds its own)
        if redesign:
            w.update(
                {
                    "dgram_cce": 1.0,
                    "rmsd": 0.0,
                    "fape": 0.0,
                    "con": 0.0,
                    "i_con": 0.0,
                    "i_pae": 0.0,
                }
            )
        else:
            w.update({"plddt": 0.1, "con": 0.0, "i_con": 1.0, "i_pae": 0.0})
    else:
        msg = f"unknown ColabDesign protocol {protocol!r}; expected one of {PROTOCOLS}"
        raise ValueError(msg)
    return w


#: ColabDesign (``colabdesign.af.mk_afdesign_model(use_multimer=True)``) as a row of the
#: hallucination spec: BindCraft's parameterisation with ColabDesign's own options --
#: the contact blocks at ``opt['con']`` / ``opt['i_con']``, nothing omitted, dropout on
#: in the gradient stages, the MSA profile block the straight-through one-hot
#: (``pssm_hard``, which the multimer path always sets).
COLABDESIGN = replace(
    BINDCRAFT,
    model="colabdesign",
    protocol="binder",
    omit="",
    weights=MappingProxyType(protocol_weights("binder")),
    con=ContactSpec(num=2, cutoff=14.0, seqsep=9),
    i_con=ContactSpec(num=1, cutoff=21.6875),
    rg=None,
    stage_gate=None,
    gate_failures=MappingProxyType({}),
    stage_dropout=True,
    profile_hard=True,
    hotspot_rows=True,
    num_recycles=0,
    model_count=5,
    num_models=1,
    sample_models=True,
)


def colabdesign_spec(
    protocol: str = "binder",
    *,
    copies: int = 1,
    redesign: bool = False,
    repeat: bool = False,
    weights: Mapping[str, float] | None = None,
    **fields: object,
) -> HallucinationSpec:
    """ColabDesign's row for ``protocol``, with ``weights`` / spec fields overridden."""
    merged = protocol_weights(protocol, copies=copies, redesign=redesign, repeat=repeat)
    if weights:
        unknown = sorted(set(weights) - set(merged) - {"i_ptm", "NC", "rg", "epitope"})
        if unknown:
            msg = f"{protocol}: no loss term(s) {unknown}; it has {sorted(merged)}"
            raise ValueError(msg)
        merged.update(weights)
    if merged.get("exp_res", 0.0) != 0.0:
        msg = "exp_res: " + NOT_PORTED["exp_res loss with a non-zero weight"]
        raise ValueError(msg)
    return replace(
        COLABDESIGN,
        protocol=protocol,
        weights=MappingProxyType(merged),
        **fields,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------------
# the schedules
# --------------------------------------------------------------------------------
def schedule(
    name: str = "design_3stage",
    *,
    iters: Sequence[int] | int | None = None,
    tries: int = 10,
    end_tries: int | None = None,
    models: int = 5,
    dropout: bool = True,
    ramp_recycles: bool = True,
    ramp_models: bool = True,
) -> list[Stage]:
    """ColabDesign's ``design_*`` entry point ``name`` as a list of stages.

    ``iters`` is what the entry point takes positionally: one count for the single-stage
    ones, ``(soft_iters, temp_iters, hard_iters)`` for ``design_3stage`` and
    ``(soft_iters, hard_iters)`` for ``design_pssm_semigreedy``.
    """
    if name == "design_logits":
        n = _one(iters, 100)
        return [Stage("logits", n, dropout=dropout)]
    if name == "design_soft":
        n = _one(iters, 100)
        return [Stage("soft", n, soft=1.0, temp=1.0, dropout=dropout)]
    if name == "design_hard":
        n = _one(iters, 100)
        return [Stage("hard", n, soft=1.0, hard=1.0, dropout=dropout)]
    if name == "design_3stage":
        soft, temp, hard = _three(iters)
        stages: list[Stage] = []
        if soft > 0:
            stages.append(
                Stage(
                    "logits",
                    soft,
                    soft=0.0,
                    end_soft=1.0,
                    dropout=dropout,
                    ramp_recycles=ramp_recycles,
                )
            )
        if temp > 0:
            stages.append(
                Stage("soft", temp, soft=1.0, temp=1.0, end_temp=1e-2, dropout=dropout)
            )
        if hard > 0:
            stages.append(
                Stage(
                    "hard",
                    hard,
                    soft=1.0,
                    hard=1.0,
                    temp=1e-2,
                    dropout=False,
                    num_models=models,
                )
            )
        return stages
    if name == "design_semigreedy":
        n = _one(iters, 100)
        return [
            Stage(
                "semigreedy",
                n,
                kind="semigreedy",
                tries=tries,
                end_tries=end_tries,
                dropout=False,
            )
        ]
    if name == "design_pssm_semigreedy":
        soft, hard = _two(iters)
        stages = []
        if soft > 0:
            stages.append(
                Stage(
                    "logits",
                    soft,
                    soft=0.0,
                    end_soft=1.0,
                    dropout=dropout,
                    ramp_recycles=ramp_recycles,
                    keep_logits=True,
                )
            )
        if hard > 0:
            if not ramp_models:
                stages.append(
                    Stage(
                        "semigreedy",
                        hard,
                        kind="semigreedy",
                        tries=tries,
                        end_tries=end_tries,
                        dropout=False,
                        pssm=soft > 0,
                    )
                )
            else:
                left = hard
                for m in range(models):
                    stages.append(
                        Stage(
                            f"semigreedy{m + 1}",
                            left,
                            kind="semigreedy",
                            tries=tries,
                            end_tries=end_tries,
                            dropout=False,
                            num_models=m + 1,
                            pssm=soft > 0,
                        )
                    )
                    if m < 2:
                        left //= 2
        return stages
    msg = f"unknown schedule {name!r}; expected one of {SCHEDULES}"
    raise ValueError(msg)


def _one(iters: Sequence[int] | int | None, default: int) -> int:
    if iters is None:
        return default
    return int(iters if isinstance(iters, int) else iters[0])


def _three(iters: Sequence[int] | int | None) -> tuple[int, int, int]:
    if iters is None:
        return _DEFAULT_ITERS
    values = [int(iters)] if isinstance(iters, int) else [int(i) for i in iters]
    soft, temp, hard = (values + list(_DEFAULT_ITERS[len(values) :]))[:3]
    return soft, temp, hard


def _two(iters: Sequence[int] | int | None) -> tuple[int, int]:
    if iters is None:
        return 300, 32
    values = [int(iters)] if isinstance(iters, int) else [int(i) for i in iters]
    soft, hard = (values + [32][len(values) - 1 :])[:2]
    return soft, hard


# --------------------------------------------------------------------------------
# what one run of a protocol is
# --------------------------------------------------------------------------------
@dataclass
class Protocol:
    """The per-run data a protocol adds to the layout: chains, native structure, fixings.

    ``design_len`` is the number of sequence rows the optimiser owns; the complex has
    ``target_len + design_len * copies`` residues. ``pos`` are the complex rows the
    supervised terms of ``partial`` read (and the unsupervised ones skip); the
    ``true_*`` arrays are the native backbone, one row per supervised residue.
    """

    name: str
    design_len: int
    target_len: int = 0
    copies: int = 1
    repeat: bool = False
    homooligomer: bool = False
    asym_id: Tensor | None = None
    pos: Tensor | None = None
    true_positions: Tensor | None = None
    true_mask: Tensor | None = None
    #: native residue types of the designed rows (``-1`` unknown), for sequence recovery
    wt_aatype: Tensor | None = None
    #: designed rows held at a native amino acid, and the one-hot they are held at
    fix_rows: Tensor | None = None
    fix_onehot: Tensor | None = None
    redesign: bool = False
    fape_cutoff: float = 10.0
    chain_lengths: tuple[int, ...] = ()

    @property
    def supervised(self) -> bool:
        """Whether the native structure enters the loss."""
        return self.true_positions is not None

    @property
    def sup_copies(self) -> int:
        """The ``copies`` the supervised terms are given (a repeat is one chain)."""
        return self.copies if self.homooligomer else 1

    def fixed_mask(self, like: Tensor) -> Tensor | None:
        """``[design_len]`` 1 for free rows and 0 for fixed ones, or ``None``."""
        if self.fix_rows is None:
            return None
        mask = torch.ones(self.design_len, dtype=like.dtype, device=like.device)
        mask[self.fix_rows] = 0
        return mask


# --------------------------------------------------------------------------------
# the losses
# --------------------------------------------------------------------------------
def protocol_losses(
    prediction: Predicted,
    spec: HallucinationSpec,
    layout: Layout,
    protocol: Protocol,
    *,
    aatype: Tensor,
    seq_logits: Tensor | None = None,
    temp: float | Tensor = 1.0,
) -> dict[str, Tensor]:
    """Every term ``spec`` switches on for ``protocol``, under ColabDesign's names.

    ``aatype`` is the residue type of every residue of the complex as designed (the
    argmax of the sequence the predictor was given): the supervised terms read it to
    decide which residues are glycine.
    """
    dgram = require(prediction, "distogram_logits", term="con")
    n = dgram.shape[0]
    seq_mask = (
        layout.seq_mask
        if layout.seq_mask is not None
        else torch.ones(n, dtype=dgram.dtype, device=dgram.device)
    )
    want = spec.weights
    if protocol.name == "binder":
        losses = binder_losses(prediction, spec, layout, seq_logits=None, temp=temp)
        if protocol.redesign:
            losses.update(_redesign_losses(prediction, protocol, aatype, seq_mask))
    else:
        losses = {}
        if protocol.supervised:
            losses.update(_supervised(prediction, spec, protocol, aatype, seq_mask))
        losses.update(_unsupervised(prediction, spec, layout, protocol, seq_mask))
    if "seq_ent" in want and seq_logits is not None:
        losses["seq_ent"] = sequence_entropy_loss(
            seq_logits, temp, protocol.fixed_mask(seq_logits)
        )
    return losses


@contextlib.contextmanager
def _grad_if(weights: Mapping[str, float], name: str) -> Iterator[None]:
    """A term upstream computes only to log it (weight 0) needs no backward."""
    if weights.get(name, 1.0) == 0.0:
        with torch.no_grad():
            yield
    else:
        yield


def _unsupervised(
    prediction: Predicted,
    spec: HallucinationSpec,
    layout: Layout,
    protocol: Protocol,
    seq_mask: Tensor,
) -> dict[str, Tensor]:
    """``_loss_unsupervised``: ``plddt``, ``pae``, ``con``, ``helix`` and the interface."""
    dgram = prediction.distogram_logits
    bins = spec.bins.values(device=dgram.device, dtype=dgram.dtype)
    offset = layout.offset
    mask_1d = seq_mask
    if protocol.pos is not None:
        mask_1d = seq_mask.clone()
        mask_1d[protocol.pos] = 0
    pair = seq_mask[:, None] * seq_mask[None, :]
    asym = protocol.asym_id
    same = asym[:, None] == asym[None, :]
    same_2d = torch.where(pair.bool(), same, torch.zeros_like(same))
    out: dict[str, Tensor] = {}
    w = spec.weights
    w = spec.weights
    if "plddt" in w:
        with _grad_if(w, "plddt"):
            out["plddt"] = plddt_loss(
                require(prediction, "plddt", term="plddt"), mask_1d
            )
    if "pae" in w:
        with _grad_if(w, "pae"):
            out["pae"] = pae_loss(
                require(prediction, "pae", term="pae"),
                mask_1d=mask_1d,
                mask_2d=same_2d.to(dgram.dtype),
                scale=spec.pae_scale,
            )
    if "con" in w:
        with _grad_if(w, "con"):
            out["con"] = contact_loss(
                dgram, offset, spec.con, mask_1d=mask_1d, mask_2d=same_2d, bins=bins
            )
    if "helix" in w:
        with _grad_if(w, "helix"):
            out["helix"] = helix_loss(
                dgram,
                offset,
                pair,
                cutoff=spec.helix_cutoff,
                diagonal=spec.helix_offset,
                bins=bins,
            )
    if protocol.copies > 1 and not protocol.repeat:
        rows = mask_1d if protocol.homooligomer else seq_mask
        across = torch.where(pair.bool(), ~same, torch.zeros_like(same))
        if "i_pae" in w:
            with _grad_if(w, "i_pae"):
                out["i_pae"] = pae_loss(
                    prediction.pae,
                    mask_1d=rows,
                    mask_2d=across.to(dgram.dtype),
                    scale=spec.pae_scale,
                )
        if "i_con" in w:
            with _grad_if(w, "i_con"):
                out["i_con"] = contact_loss(
                    dgram, offset, spec.i_con, mask_1d=rows, mask_2d=across, bins=bins
                )
    return out


def _supervised(
    prediction: Predicted,
    spec: HallucinationSpec,
    protocol: Protocol,
    aatype: Tensor,
    seq_mask: Tensor,
) -> dict[str, Tensor]:
    """``_loss_fixbb`` / ``_loss_partial``: the native backbone's three terms."""
    dgram = prediction.distogram_logits
    positions = require(prediction, "positions", term="fape")
    copies = protocol.sup_copies
    pos = protocol.pos
    if pos is not None:  # partial: every term reads the supervised rows only
        dgram = dgram[pos][:, pos]
        positions = positions[pos]
        aatype = aatype[pos]
        seq_mask = seq_mask[pos]
    true_pos, true_mask = protocol.true_positions, protocol.true_mask
    w = spec.weights
    with _grad_if(w, "rmsd"):
        rmsd, _ = supervised.rmsd_loss(
            positions, true_pos, true_mask, seq_mask, copies=copies
        )
    with _grad_if(w, "fape"):
        fape = supervised.fape_loss(
            positions,
            true_pos,
            true_mask,
            seq_mask,
            clamp=protocol.fape_cutoff,
            copies=copies,
        )
    with _grad_if(w, "dgram_cce"):
        cce = supervised.dgram_loss(
            dgram, aatype, true_pos, true_mask, seq_mask, copies=copies
        )
    # upstream's insertion order (it only matters for the order the total is summed in)
    if protocol.name == "partial":
        return {"dgram_cce": cce, "fape": fape, "rmsd": rmsd}
    return {"fape": fape, "dgram_cce": cce, "rmsd": rmsd}


def _redesign_losses(
    prediction: Predicted, protocol: Protocol, aatype: Tensor, seq_mask: Tensor
) -> dict[str, Tensor]:
    """Binder redesign: native-binder terms, summed over the binder's rows.

    The RMSD is the binder's after the target is superposed. ``dgram_cce`` and ``fape``
    keep upstream's normalisation: the row sums of the pair matrix over the number of
    binder *residues*, not of binder pairs.
    """
    positions = require(prediction, "positions", term="fape")
    length = protocol.design_len
    true_pos, true_mask = protocol.true_positions, protocol.true_mask
    rmsd, _ = supervised.rmsd_loss(
        positions,
        true_pos,
        true_mask,
        seq_mask,
        first=protocol.target_len,
        include_first=False,
    )
    cce = supervised.dgram_loss(
        prediction.distogram_logits,
        aatype,
        true_pos,
        true_mask,
        seq_mask,
        return_mtx=True,
    )
    fape = supervised.fape_loss(
        positions,
        true_pos,
        true_mask,
        seq_mask,
        clamp=protocol.fape_cutoff,
        return_mtx=True,
    )
    count = seq_mask[-length:].sum() + 1e-8
    return {
        "rmsd": rmsd,
        "dgram_cce": cce[-length:].sum() / count,
        "fape": fape[-length:].sum() / count,
    }
