"""BindCraft2: its settings, its schedule, and what it reads off a prediction.

BindCraft2 (Pacesa lab, Zenodo 10.5281/zenodo.24438235) is BindCraft's successor, and
for the design step the *network* is the same one: AlphaFold2-Multimer v3 under
ColabDesign's sequence parameterisation (``bindcraft/af/alphafold`` differs from
ColabDesign's ``af/alphafold`` only in two ``jnp.clip`` keyword names and an optional
attention backend). What it changes is the protocol around it, so this module is, like
:mod:`foldjet.models.design.hallucination.bindcraft`, only what the shared loop does not
already do:

* **its settings.** ``settings/core/default.json`` of BindCraft2 (weights, stage
  lengths, the per-stage ``min_plddt_*`` / ``min_iptm_*`` gates, ``design_recycles``,
  ``design_dropout``), layered under a modality and a campaign file the way upstream
  layers them. :func:`spec_from_settings` and :func:`schedule_from_settings` read it
  into a spec and a schedule; the defaults are :data:`BINDCRAFT2`'s own values.
* **what differs from BindCraft** (each is a field of
  :class:`~foldjet.models.design.hallucination.spec.HallucinationSpec`, so BindCraft's row is
  untouched): the four stages ``screen`` (50: logits, softmax weight 0 to 0.9),
  ``refine`` (25: 0.9 to 1), ``anneal`` (45: softmax, temperature 1 to 0.01) and
  ``harden`` (5: straight-through one-hot), each continued from its **lowest-loss
  step**; dropout in all but ``harden``; the MSA profile block fed the straight-through
  one-hot; the intramolecular PAE over binder-binder only; the radius-of-gyration
  weight 0.5; the contact losses' epsilons; the target template masked to intra-chain
  pairs; per-stage pLDDT / ipTM gates; and a 15-prediction point-mutation polish whose
  position draw is weighted by the per-residue ipTM at the interface
  (:func:`interface_weights`).
* **its verdict.** A trajectory that misses a gate is a failure of that stage.

The ProteinMPNN redesign and the held-out refolds are :mod:`foldjet.models.design.hallucination.validate`.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from foldjet.models.design.hallucination.spec import (
    BINDCRAFT2,
    ContactSpec,
    Stage,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    from foldjet.models.design.hallucination.loop import Trajectory
    from foldjet.models.design.hallucination.spec import HallucinationSpec

__all__ = [
    "BINDCRAFT2",
    "DEFAULT_SETTINGS",
    "INTERFACE_CUTOFF",
    "interface_weights",
    "load_settings",
    "per_residue_iptm",
    "schedule_from_settings",
    "spec_from_settings",
    "verdict",
]

#: ``settings/core/default.json`` of BindCraft2 1.0.4, the keys the design step reads,
#: plus the ``binder`` modality's (``settings/modality/binder.json``).
DEFAULT_SETTINGS: dict[str, Any] = {
    "design_recycles": 1,
    "design_dropout": True,
    "min_plddt_screen": 0.6,
    "min_plddt_refine": 0.6,
    "min_plddt_anneal": 0.65,
    "min_plddt_harden": 0.65,
    "min_plddt_mutate": 0.6,
    "min_plddt_final": 0.7,
    "min_iptm_anneal": 0.5,
    "min_iptm_harden": 0.5,
    "min_iptm_mutate": 0.5,
    "min_iptm_final": 0.7,
    "weights_plddt_loss": 0.1,
    "weights_iptm_loss": 0.05,
    "weights_interface_contacts": 1.0,
    "weights_interface_pae": 0.1,
    "weights_binder_contacts": 1.0,
    "weights_binder_pae": 0.4,
    "weights_binder_helicity": -0.3,
    "weights_compactness": 0.5,
    "losses": {
        "interface_contacts": {"params": {"cutoff": 20.0, "contacts_per_residue": 2}},
    },
    "aa_bias": {"C": 0},
    "binder_lengths": [60, 180],
    # the validation stage (:mod:`foldjet.models.design.hallucination.validate`)
    "sequence_candidates": 10,
    "kept_sequences": 1,
    "enough_passing_sequences": 3,
    "validation_recycles": 3,
    "redesign_interface": False,
    "filters": {
        "Unbound_Binder_pLDDT": {"threshold": 0.8, "higher": True},
        "pTM": {"threshold": 0.55, "higher": True},
        "i_pTM": {"threshold": 0.7, "higher": True},
        "i_pAE": {"threshold": 0.35, "higher": False},
        "Backbone_Clashes": {"threshold": 0, "higher": False},
        "Interface_Residues": {"threshold": 7, "higher": True},
    },
}

#: Upstream's own defaults of the loss functions a settings file leaves unparameterised
#: (``bindcraft/loss.py``): ``binder_contacts_loss`` and ``binder_helicity_loss``.
_BINDER_CONTACTS = {"cutoff": 14.0, "contacts_per_residue": 2, "sequence_separation": 9}
_HELICITY_CUTOFF = 6.0

#: The stage names, in order, and each one's default length (``DESIGN_STAGE_DEFAULT_ROUNDS``).
STAGE_ROUNDS = {"screen": 50, "refine": 25, "anneal": 45, "harden": 5, "mutate": 15}

#: The distance (A) within which a binder residue counts as at the interface when the
#: point-mutation stage weights its positions (``INTERFACE_CUTOFF`` upstream).
INTERFACE_CUTOFF = 8.0


# --------------------------------------------------------------------------------
# the settings
# --------------------------------------------------------------------------------
def _merge(base: dict[str, Any], top: Mapping[str, Any]) -> dict[str, Any]:
    """Upstream's layering: nested objects merge by key, everything else replaces."""
    out = dict(base)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_settings(
    campaign: str | Path | Mapping[str, Any] | None = None,
    *,
    presets: str | Path | None = None,
) -> dict[str, Any]:
    """The resolved settings of a campaign file over :data:`DEFAULT_SETTINGS`.

    ``presets`` is the ``settings`` directory of a BindCraft2 checkout: when given, its
    ``core/default.json`` replaces the built-in defaults and the campaign's
    ``modality`` / ``target`` names are layered in from it (core < modality < target <
    campaign), as upstream does. Without it only the built-in defaults and the campaign
    apply, which is what the design step reads.
    """
    if isinstance(campaign, (str, Path)):
        campaign = json.loads(Path(campaign).read_text())
    campaign = dict(campaign or {})
    out = dict(DEFAULT_SETTINGS)
    if presets is not None:
        root = Path(presets)
        out = _merge(out, json.loads((root / "core" / "default.json").read_text()))
        modalities = campaign.get("modality", "binder")
        for name in [modalities] if isinstance(modalities, str) else modalities:
            path = root / "modality" / f"{name}.json"
            if path.is_file():
                out = _merge(out, json.loads(path.read_text()))
        targets = campaign.get("target", [])
        for name in [targets] if isinstance(targets, str) else targets:
            path = root / "target" / f"{name}.json"
            if path.is_file():
                out = _merge(out, json.loads(path.read_text()))
    return _merge(out, campaign)


def _params(settings: Mapping[str, Any], loss: str) -> dict[str, Any]:
    return dict(settings.get("losses", {}).get(loss, {}).get("params", {}))


def spec_from_settings(settings: Mapping[str, Any]) -> HallucinationSpec:
    """The spec a BindCraft2 settings mapping describes.

    A loss is computed if and only if its ``weights_<name>`` is non-zero, as upstream's
    ``build_losses`` does; the contact blocks take ``cutoff`` and
    ``contacts_per_residue`` from ``losses.<name>.params``, and the stage checks from
    ``min_plddt_<stage>`` / ``min_iptm_<stage>``.
    """
    merged = load_settings(settings)
    names = {
        "plddt": "weights_plddt_loss",
        "pae": "weights_binder_pae",
        "i_pae": "weights_interface_pae",
        "con": "weights_binder_contacts",
        "i_con": "weights_interface_contacts",
        "helix": "weights_binder_helicity",
        "rg": "weights_compactness",
        "i_ptm": "weights_iptm_loss",
    }
    weights = {
        term: float(merged[key]) for term, key in names.items() if merged.get(key)
    }
    interface = _params(merged, "interface_contacts")
    binder = {**_BINDER_CONTACTS, **_params(merged, "binder_contacts")}
    checks = {
        stage: (merged.get(f"min_plddt_{stage}"), merged.get(f"min_iptm_{stage}"))
        for stage in (*STAGE_ROUNDS, "final")
    }
    return replace(
        BINDCRAFT2,
        weights=weights,
        con=ContactSpec(
            num=int(binder["contacts_per_residue"]),
            cutoff=float(binder["cutoff"]),
            binary=False,
            seqsep=int(binder["sequence_separation"]),
        ),
        i_con=ContactSpec(
            num=int(interface.get("contacts_per_residue", 1)),
            cutoff=float(interface.get("cutoff", 21.6875)),
            binary=False,
        ),
        helix_cutoff=float(
            _params(merged, "binder_helicity").get("cutoff", _HELICITY_CUTOFF)
        ),
        num_recycles=int(merged["design_recycles"]),
        stage_dropout=bool(merged["design_dropout"]),
        stage_checks={k: v for k, v in checks.items() if v != (None, None)},
    )


def schedule_from_settings(settings: Mapping[str, Any]) -> list[Stage]:
    """The stages ``<stage>_steps`` ask for, in upstream's order; a stage of 0 is skipped."""
    merged = load_settings(settings)
    steps = {
        name: int(merged.get(f"{name}_steps", default))
        for name, default in STAGE_ROUNDS.items()
    }
    template = {stage.name: stage for stage in BINDCRAFT2.stages}
    return [
        replace(template[name], iters=iters) for name, iters in steps.items() if iters
    ]


# --------------------------------------------------------------------------------
# what the point-mutation stage reads off a prediction
# --------------------------------------------------------------------------------
def per_residue_iptm(
    aligned_error_logits: Tensor, asym_id: Tensor, *, max_bin: int = 31
) -> Tensor:
    """The (i)pTM obtained when aligning on each residue, ``[L]``.

    ``confidence.predicted_tm_score(..., return_per_alignment=True)`` of BindCraft2:
    the same expectation of the TM kernel over the aligned-error bins that the scalar
    ipTM is the maximum of, restricted to residue pairs of different chains.
    """
    from foldjet.models.design.models.af2._openfold.utils.loss import (
        _calculate_bin_centers,
    )

    bins = aligned_error_logits.shape[-1]
    boundaries = torch.linspace(
        0, max_bin, bins - 1, device=aligned_error_logits.device
    )
    centers = _calculate_bin_centers(boundaries)
    length = aligned_error_logits.shape[-2]
    d0 = 1.24 * (max(float(length), 19.0) - 15) ** (1.0 / 3) - 1.8
    tm_per_bin = 1.0 / (1 + centers**2 / d0**2)
    probs = torch.softmax(aligned_error_logits.float(), dim=-1)
    term = (probs * tm_per_bin).sum(-1)
    pair = (asym_id[:, None] != asym_id[None, :]).to(term.dtype)
    weights = pair / (1e-8 + pair.sum(-1, keepdim=True))
    return (term * pair * weights).sum(-1)


def interface_weights(output: Any, target_len: int, binder_len: int) -> np.ndarray:
    """The per-residue weights BindCraft2 multiplies ``1 - pLDDT`` by, ``[binder_len]``.

    ``interface_confidence_weights`` of upstream's ``SemigreedySequenceSampler``: the
    binder residues whose pseudo-beta atom (CB, CA for glycine) lies within
    :data:`INTERFACE_CUTOFF` of a target pseudo-beta get ``(1 - ipTM_i) / mean`` over
    the interface, everything else 1. ``output`` is a prediction with ``positions``,
    ``atom_mask`` and ``aligned_error_logits``.
    """
    positions = output.positions.detach().float()
    mask = output.atom_mask.detach().bool()
    cb, ca = 3, 1
    has_cb = mask[:, cb]
    beta = torch.where(has_cb[:, None], positions[:, cb], positions[:, ca])
    beta_mask = torch.where(has_cb, has_cb, mask[:, ca]).float()
    distance = torch.sqrt(
        ((beta[target_len:, None] - beta[None, :target_len]) ** 2).sum(-1) + 1e-4
    )
    touching = ((distance < INTERFACE_CUTOFF) * beta_mask[None, :target_len]).any(-1)
    asym = torch.arange(target_len + binder_len, device=positions.device) >= target_len
    per = per_residue_iptm(output.aligned_error_logits.detach(), asym)
    confidence = torch.where(
        touching, 1.0 - per[target_len:], torch.zeros_like(per[target_len:])
    )
    mean = confidence.sum() / touching.sum().clamp(min=1)
    weight = torch.where(
        touching & (mean > 0),
        confidence / mean.clamp(min=1e-8),
        torch.ones_like(confidence),
    )
    return weight.cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------------
# the verdict
# --------------------------------------------------------------------------------
def verdict(trajectory: Trajectory) -> Trajectory:
    """Name a trajectory that missed a gate: ``terminate`` becomes ``LowConfidence``.

    The loop has already stopped at the first stage whose best step missed its
    ``min_plddt_*`` / ``min_iptm_*`` and recorded ``<stage>:<what>`` in ``failures``;
    upstream counts the stage as the failure and moves on to the next trajectory.
    """
    if trajectory.failures:
        trajectory.terminate = "LowConfidence"
    return trajectory


def stage_names(stages: Sequence[Stage]) -> list[str]:
    """The names of a schedule's stages, for a log line."""
    return [stage.name for stage in stages]
