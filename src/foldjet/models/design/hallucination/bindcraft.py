"""BindCraft: its settings file, its schedule and its verdict on a trajectory.

The procedure BindCraft (Pacesa et al.) runs is
:mod:`foldjet.models.design.hallucination` -- it is the base value of
:class:`~foldjet.models.design.hallucination.spec.HallucinationSpec`, so a BindCraft
trajectory is that loop over :data:`~foldjet.models.design.hallucination.spec.BINDCRAFT`.
What is here is only what no other hallucination program has:

* **its settings file.** BindCraft is configured by a ``settings_advanced`` JSON --
  weights, contact numbers and cutoffs, iteration counts -- and
  :func:`spec_from_settings` and :func:`four_stage_schedule` are that file read into
  a spec and a schedule. The defaults in the JSON are the spec's own values, so a
  settings file that changes nothing produces :data:`BINDCRAFT` back.
* **its verdict.** BindCraft ends a trajectory with two structural checks a design has
  to pass -- no CA-CA clash, a final pLDDT over 0.7, at least three interface
  residues -- and counts the failure in ``failure_csv.csv``. Neither BoltzDesign1 nor
  ef2inv has anything of the kind (BoltzDesign1 filters after the whole run, on ipTM),
  so :func:`verdict` is BindCraft's and is not in the loop.

The network is :class:`foldjet.models.design.models.af2.AF2Multimer`, whose ``AF2Output`` satisfies
the prediction contract unchanged.

One piece of BindCraft is deliberately absent: ``optimise_beta``. Upstream writes the
trajectory out after the first 50 steps, runs DSSP on it, and if more than 15 % of the
binder is beta sheet it lengthens the soft and temperature stages and raises the
recycle count to 3. That needs a secondary-structure assignment, which belongs
somewhere else; the reference trajectory this was checked against ran with it off.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch

from foldjet.models.design.hallucination.spec import (
    AA_ALPHABET,
    BINDCRAFT,
    CA_INDEX,
    ContactSpec,
    Stage,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    from foldjet.models.design.hallucination.loop import Hallucination, Trajectory
    from foldjet.models.design.hallucination.spec import HallucinationSpec

__all__ = [
    "AA_ALPHABET",
    "BINDCRAFT",
    "SPEC",
    "ca_clash_count",
    "four_stage_schedule",
    "interface_residues",
    "spec_from_settings",
    "verdict",
]

#: BindCraft's row of the hallucination spec, under the name this module exposes it by.
SPEC = BINDCRAFT

#: BindCraft's gates: the final pLDDT below which a trajectory is "LowConfidence", how
#: many interface residues it needs, and the CA-CA distance that counts as a clash.
FINAL_PLDDT_GATE = 0.7
MIN_INTERFACE_RESIDUES = 3
CA_CLASH_DISTANCE = 2.5
INTERFACE_DISTANCE = 4.0

#: How many of ``soft_iterations`` BindCraft spends on its hard-coded prescreen stage,
#: whose ``e_soft`` is 0.9 rather than 1.
PRESCREEN_ITERS = 50


# --------------------------------------------------------------------------------
# the settings file
# --------------------------------------------------------------------------------
def spec_from_settings(settings: Mapping[str, Any]) -> HallucinationSpec:
    """The spec one of BindCraft's ``settings_advanced`` JSON files describes.

    ``seq_ent`` and ``exp_res`` keep ColabDesign's default weight of 0, and the
    helicity weight is the value BindCraft passes to ``add_helix_loss`` (its
    ``load_helicity``, which is ``weights_helicity`` unless ``random_helicity`` asks
    for a draw from ``U(-3, 1)``). ``use_rg_loss``, ``use_i_ptm_loss`` and
    ``use_termini_distance_loss`` decide whether those three terms get a weight at
    all, which is how the spec switches a term on.
    """
    weights = {
        "seq_ent": 0.0,
        "exp_res": 0.0,
        "plddt": float(settings["weights_plddt"]),
        "pae": float(settings["weights_pae_intra"]),
        "i_pae": float(settings["weights_pae_inter"]),
        "con": float(settings["weights_con_intra"]),
        "i_con": float(settings["weights_con_inter"]),
        "helix": float(settings["weights_helicity"]),
    }
    if bool(settings.get("use_rg_loss", False)):
        weights["rg"] = float(settings["weights_rg"])
    if bool(settings.get("use_i_ptm_loss", False)):
        weights["i_ptm"] = float(settings["weights_iptm"])
    if bool(settings.get("use_termini_distance_loss", False)):
        weights["NC"] = float(settings["weights_termini_loss"])
    return replace(
        BINDCRAFT,
        weights=weights,
        con=ContactSpec(
            num=int(settings["intra_contact_number"]),
            cutoff=float(settings["intra_contact_distance"]),
            binary=False,
            seqsep=9,
        ),
        i_con=ContactSpec(
            num=int(settings["inter_contact_number"]),
            cutoff=float(settings["inter_contact_distance"]),
            binary=False,
        ),
        num_recycles=int(settings.get("num_recycles_design", BINDCRAFT.num_recycles)),
    )


def four_stage_schedule(settings: Mapping[str, Any], binder_len: int) -> list[Stage]:
    """BindCraft's ``4stage`` schedule out of an advanced-settings mapping.

    The first 50 logit steps are BindCraft's prescreen (hard-coded upstream, with
    ``e_soft=0.9``); the rest of ``soft_iterations`` follows as a second logit stage
    that restarts ``soft`` at 0 and ramps it to 1.
    """
    soft_iters = int(settings["soft_iterations"])
    stages = [Stage("logits_test", PRESCREEN_ITERS, soft=0.0, end_soft=0.9)]
    if soft_iters - PRESCREEN_ITERS > 0:
        stages.append(
            Stage(
                "logits",
                soft_iters - PRESCREEN_ITERS,
                soft=0.0,
                end_soft=1.0,
                clear_best=True,
            )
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
# the structural checks the trajectory ends on
# --------------------------------------------------------------------------------
def ca_clash_count(
    positions: Tensor,
    *,
    target_len: int,
    threshold: float = CA_CLASH_DISTANCE,
    ca_index: int = CA_INDEX,
) -> int:
    """Count CA-CA clashes the way BindCraft's ``calculate_clash_score`` does.

    Pairs closer than ``threshold`` count unless they are neighbours in the same
    chain; everything is a CA, so the same-residue case cannot arise.
    """
    ca = positions[:, ca_index]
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


def verdict(trajectory: Trajectory, *, target_len: int) -> Trajectory:
    """Apply BindCraft's two end-of-trajectory checks, in place and returned.

    ``terminate`` becomes ``"Clashing"`` or ``"LowConfidence"`` and the failure name
    is appended, as BindCraft counts it. A trajectory whose predictor handed no
    coordinates (BoltzDesign1's and ef2inv's detach theirs) cannot be judged this way,
    which is why this is BindCraft's function and not the loop's.
    """
    if trajectory.positions is None or trajectory.atom_mask is None:
        msg = "a BindCraft verdict needs coordinates; this trajectory carries none"
        raise ValueError(msg)
    if ca_clash_count(trajectory.positions, target_len=target_len) > 0:
        trajectory.terminate = "Clashing"
        trajectory.failures.append("Trajectory_Clashes")
    elif trajectory.final_plddt < FINAL_PLDDT_GATE:
        trajectory.terminate = "LowConfidence"
        trajectory.failures.append("Trajectory_final_pLDDT")
    else:
        contacts = interface_residues(
            trajectory.positions, trajectory.atom_mask, target_len=target_len
        )
        if int(contacts.numel()) < MIN_INTERFACE_RESIDUES:
            trajectory.terminate = "LowConfidence"
            trajectory.failures.append("Trajectory_Contacts")
    return trajectory


def run(
    loop: Hallucination,
    stages: Sequence[Stage] | None = None,
    **options: Any,
) -> Trajectory:
    """Run a BindCraft trajectory and judge it: the loop, then :func:`verdict`."""
    trajectory = loop.run(stages, **options)
    return verdict(trajectory, target_len=loop.target_len)
