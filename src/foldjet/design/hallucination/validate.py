"""BindCraft2's validation stage, in this package: redesign, refold, filter, rank.

A finished trajectory is a backbone and a sequence the descent liked. BindCraft2 then asks
whether the *backbone* can be held by sequences nobody optimised against AlphaFold:
ProteinMPNN redesigns the binder on that backbone, every candidate is folded again by
AlphaFold-Multimer parameter sets the design never saw, and only candidates whose
refolds pass the campaign's filters are kept, ranked by ``i_pDAE``. This module is
that stage, ported from upstream's ``MPNN_stage.py`` and ``filters.py``:

* **redesign** (:func:`redesign`): the binder residues that touch the target are held
  (``redesign_interface`` false, the default), the rest are decoded by ProteinMPNN with
  the target as context -- :mod:`foldjet.design.mpnn`'s sampler, the same engine module
  that the ``design sample`` command runs. The MPNN family's own weights are BindCraft2's
  fine-tuned variants (``negative`` by default) which upstream ships as Haiku ``.npz``
  files; :func:`haiku_state_dict` renames them onto the released Dauparas layout the
  engine module loads, nothing else.
* **refold** (:class:`Validator`): each candidate is folded complexed and alone (three
  recycles, no dropout) by every held-out multimer parameter set, stopping at the first
  set whose confidence misses a threshold, or as soon as no later set could still pass
  (upstream's ``best_reachable_ensemble``); the metrics of the sets that ran are averaged.
* **filters** (:func:`evaluate_filters`, :data:`METRICS`): ``pLDDT``, ``Unbound_Binder_pLDDT``,
  ``pTM``, ``i_pTM``, ``i_pAE``, ``i_pDAE``, ``Interface_Residues``, ``Backbone_Clashes``
  and ``All_Atom_Clashes``. A campaign that names any other filter is refused at start,
  not silently run without it.
* **rank**: accepted candidates by ``i_pDAE``, ``kept_sequences`` of them.

Everything is torch on the complex's own layout (target first, binder last); there is no
structure library, and the PDB text is :func:`foldjet.design.hallucination.designs._pdb_text`.
Upstream decides the MPNN variant, the validation pool (its default is AlphaFold's monomer
pTM models, a network this package does not hold; ``validation_model: "multimer"`` is the
pool implemented here) and the recycle count, and the settings keys keep upstream's names.
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from foldjet.design.hallucination._nvtx import phase

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

__all__ = [
    "CONFIDENCE_METRICS",
    "METRICS",
    "Candidate",
    "Prediction",
    "Validator",
    "backbone_clashes",
    "ensemble",
    "evaluate_filters",
    "haiku_state_dict",
    "held_residues",
    "interface_pdae",
    "interface_residues",
    "load_mpnn",
    "redesign",
    "stage_filters",
]

AA = "ARNDCQEGHILKMFPSTWYV"  # AlphaFold's restype order (the design alphabet)
CA = 1
BACKBONE_CLASH_CUTOFF = 2.5
CONTACT_CUTOFF = 4.0
PDAE_CUTOFF = 8.0
PAE_SCALE = 31.0
_EPS = 1e-4  # upstream's pairwise_atom_distances floor

#: metrics that come straight out of the AlphaFold heads; a filter on one can be judged
#: after a single parameter set (upstream's ``AF2_CONFIDENCE_METRICS``)
CONFIDENCE_METRICS = frozenset({"pLDDT", "pTM", "i_pTM", "Unbound_Binder_pLDDT", "Target_pLDDT"})

#: the order of AlphaFold's restypes in MPNN's alphabet ``ACDEFGHIKLMNPQRSTVWYX``
_MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


# --------------------------------------------------------------------------------
# the weights
# --------------------------------------------------------------------------------
def haiku_state_dict(arrays: Mapping[str, np.ndarray]) -> tuple[dict[str, torch.Tensor], int]:
    """Rename BindCraft2's Haiku ProteinMPNN parameters onto the released Dauparas layout.

    Returns the ``model_state_dict`` the engine's ``load_dauparas_state_dict`` reads and
    the checkpoint's neighbour count. A Haiku linear holds ``w [in, out]``, a torch one
    ``weight [out, in]``; a layer norm's ``scale`` / ``offset`` are ``weight`` / ``bias``;
    the token embedding is ``W_s [21, 128]`` in both. Every Haiku leaf must land on a
    name, and every name must be a leaf.
    """
    out: dict[str, torch.Tensor] = {}
    used: set[str] = set()

    def take(key: str) -> torch.Tensor:
        used.add(key)
        return torch.as_tensor(np.asarray(arrays[key]), dtype=torch.float32)

    def linear(ours: str, theirs: str, *, bias: bool = True) -> None:
        out[f"{ours}.weight"] = take(f"{theirs}|w").T.contiguous()
        if bias:
            out[f"{ours}.bias"] = take(f"{theirs}|b")

    def norm(ours: str, theirs: str) -> None:
        out[f"{ours}.weight"] = take(f"{theirs}|scale")
        out[f"{ours}.bias"] = take(f"{theirs}|offset")

    base = "protein_mpnn/~/"
    linear("features.embeddings.linear", f"{base}protein_features/~/positional_encodings/~/embedding_linear")
    linear("features.edge_embedding", f"{base}protein_features/~/edge_embedding", bias=False)
    norm("features.norm_edges", f"{base}protein_features/~/norm_edges")
    linear("W_e", f"{base}W_e")
    out["W_s.weight"] = take(f"{base}embed_token|W_s")
    linear("W_out", f"{base}W_out")
    for stack, prefix, norms, linears in (
        ("encoder_layers", "enc", ("norm1", "norm2", "norm3"), ("W1", "W2", "W3", "W11", "W12", "W13")),
        ("decoder_layers", "dec", ("norm1", "norm2"), ("W1", "W2", "W3")),
    ):
        index = 0
        while True:
            scope = f"{base}{prefix}_layer" + (f"_{index}" if index else "")
            if f"{scope}/~/{prefix}{index}_norm1|scale" not in arrays:
                break
            ours = f"{stack}.{index}"
            for name in norms:
                norm(f"{ours}.{name}", f"{scope}/~/{prefix}{index}_{name}")
            for name in linears:
                linear(f"{ours}.{name}", f"{scope}/~/{prefix}{index}_{name}")
            ffn = f"{scope}/~/position_wise_feed_forward/~/{prefix}{index}_dense"
            linear(f"{ours}.dense.W_in", f"{ffn}_W_in")
            linear(f"{ours}.dense.W_out", f"{ffn}_W_out")
            index += 1
    leftover = sorted(k for k in arrays if "|" in k and k not in used)  # scalars (num_edges, noise_level) are not parameters
    if leftover:
        message = f"MPNN parameters not placed: {leftover[:4]}"
        raise ValueError(message)
    return out, int(np.asarray(arrays["num_edges"]))


def load_mpnn(path: str | Path, *, backend: str = "pytorch", device: str | torch.device = "cuda") -> torch.nn.Module:
    """Load one of BindCraft2's MPNN variants (``weights_negative/v_48_020.npz``) as an engine ProteinMPNN."""
    from foldjet_engine.modules.mpnn import ProteinMPNN, ProteinMPNNConfig  # noqa: PLC0415
    from foldjet_engine.modules.mpnn.dauparas import load_dauparas_state_dict  # noqa: PLC0415

    with np.load(path, allow_pickle=False) as checkpoint:
        arrays = {key: checkpoint[key] for key in checkpoint.files}
    state, neighbours = haiku_state_dict(arrays)
    model = ProteinMPNN(ProteinMPNNConfig(k_neighbors=neighbours, neighbor_scale=30), backend=backend)
    load_dauparas_state_dict(model, state)
    return model.to(device).eval()


# --------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------
def _distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise distances ``[A, B]`` with upstream's ``sqrt(d^2 + 1e-4)`` floor."""
    return torch.sqrt(((a.float()[:, None] - b.float()[None]) ** 2).sum(-1) + _EPS)


def _contact_rows(
    positions: torch.Tensor, atom_mask: torch.Tensor, rows: slice, other: slice, cutoff: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Which residues of ``rows`` and of ``other`` have an atom within ``cutoff`` of the other's."""
    a = positions[rows].reshape(-1, 3)
    b = positions[other].reshape(-1, 3)
    ma = atom_mask[rows].reshape(-1).bool()
    mb = atom_mask[other].reshape(-1).bool()
    contact = (_distances(a, b) <= cutoff) & ma[:, None] & mb[None]
    count_a, count_b = positions[rows].shape[0], positions[other].shape[0]
    return (
        contact.any(-1).reshape(count_a, -1).any(-1),
        contact.any(0).reshape(count_b, -1).any(-1),
    )


def held_residues(
    positions: torch.Tensor, atom_mask: torch.Tensor, target_len: int, *, cutoff: float = CONTACT_CUTOFF
) -> torch.Tensor:
    """The binder residues ProteinMPNN must keep: those with an atom within ``cutoff`` of the target."""
    total = positions.shape[0]
    return _contact_rows(positions, atom_mask, slice(target_len, total), slice(0, target_len), cutoff)[0]


def interface_residues(
    positions: torch.Tensor, atom_mask: torch.Tensor, target_len: int, *, cutoff: float = CONTACT_CUTOFF
) -> float:
    """``Interface_Residues``: binder residues within ``cutoff`` of the target (any atom pair)."""
    return float(held_residues(positions, atom_mask, target_len, cutoff=cutoff).sum())


def _clashes(positions: torch.Tensor, atom_mask: torch.Tensor, target_len: int, atoms: Sequence[int], cutoff: float) -> float:
    """Atom pairs of the chosen slots closer than ``cutoff`` between the two chains."""
    a = positions[target_len:][:, list(atoms)].reshape(-1, 3)
    b = positions[:target_len][:, list(atoms)].reshape(-1, 3)
    ma = atom_mask[target_len:][:, list(atoms)].reshape(-1).bool()
    mb = atom_mask[:target_len][:, list(atoms)].reshape(-1).bool()
    return float(((_distances(a, b) <= cutoff) & ma[:, None] & mb[None]).sum())


def backbone_clashes(positions: torch.Tensor, atom_mask: torch.Tensor, target_len: int, *, cutoff: float = BACKBONE_CLASH_CUTOFF) -> float:
    """``Backbone_Clashes``: CA pairs across the chains within 2.5 A."""
    return _clashes(positions, atom_mask, target_len, [CA], cutoff)


def all_atom_clashes(positions: torch.Tensor, atom_mask: torch.Tensor, target_len: int, *, cutoff: float = BACKBONE_CLASH_CUTOFF) -> float:
    """``All_Atom_Clashes``: any atom pair across the chains within 2.5 A."""
    return _clashes(positions, atom_mask, target_len, range(positions.shape[1]), cutoff)


def _anchored(pae: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
    partners = contact.sum(-1).float()
    scale = (1.24 * (partners.clamp(min=19.0) - 15.0) ** (1 / 3) - 1.8).clamp(min=1.0)
    score = 1.0 / (1.0 + (pae / scale[:, None]) ** 2)
    return torch.where(contact, score, torch.zeros_like(score)).sum(-1) / partners.clamp(min=1.0)


def interface_pdae(
    positions: torch.Tensor, atom_mask: torch.Tensor, pae: torch.Tensor, target_len: int, *, cutoff: float = PDAE_CUTOFF
) -> float | None:
    """``i_pDAE``: the best interface TM-like score, anchored on CA contacts within ``cutoff``.

    For every residue that has a partner across the interface, the PAE to its partners is
    turned into the TM score with the partner count's ``d0``; the metric is the largest
    over the residues of either chain (the rows and the columns of the interface block).
    """
    total = positions.shape[0]
    binder = slice(target_len, total)
    resolved = atom_mask[:, CA].bool()
    contact = (
        (_distances(positions[binder, CA], positions[:target_len, CA]) <= cutoff)
        & resolved[binder, None]
        & resolved[None, :target_len]
    )
    if not bool(contact.any()):
        return None
    block = pae[binder, :target_len]
    return float(max(_anchored(block, contact).max(), _anchored(block.T, contact.T).max()))


# --------------------------------------------------------------------------------
# predictions and their ensemble
# --------------------------------------------------------------------------------
@dataclass
class Prediction:
    """One parameter set's refold of one candidate: the complex and the binder alone."""

    positions: torch.Tensor
    atom_mask: torch.Tensor
    plddt: torch.Tensor  # [L] 0..1, complex
    pae: torch.Tensor  # [L, L] angstrom, symmetrised
    ptm: float
    iptm: float
    binder_plddt_alone: torch.Tensor | None = None
    target_len: int = 0

    def scalars(self) -> dict[str, torch.Tensor | float]:
        """The averaged quantities, by upstream's metric names."""
        return {"plddt": self.plddt, "pae": self.pae, "ptm": self.ptm, "iptm": self.iptm, "alone": self.binder_plddt_alone}


def ensemble(models: Sequence[Prediction], *, count: int | None = None, higher: bool | None = None) -> Prediction:
    """Average the metrics of the sets that ran; the structure is the first set's.

    With ``count`` (the number of sets the validation would run) and ``higher`` the
    sets that did not run are credited with the best value a confidence metric can take --
    1 for pLDDT / pTM / i_pTM and 0 for the PAE, the other way round when ``higher`` is
    false -- which is upstream's ``best_reachable_ensemble``: a candidate for which even
    that cannot pass is dropped without running the rest.
    """
    count = len(models) if count is None else count
    first = models[0]

    def mean(values: list[Any], best_high: float, best_low: float) -> Any:
        best = best_high if higher else best_low
        return (sum(values) + (count - len(values)) * best) / count

    alone = (
        None
        if first.binder_plddt_alone is None
        else mean([m.binder_plddt_alone for m in models], 1.0, 0.0)
    )
    return Prediction(
        first.positions,
        first.atom_mask,
        mean([m.plddt for m in models], 1.0, 0.0),
        mean([m.pae for m in models], 0.0, 0.0),
        mean([m.ptm for m in models], 1.0, 0.0),
        mean([m.iptm for m in models], 1.0, 0.0),
        alone,
        first.target_len,
    )


# --------------------------------------------------------------------------------
# the filters
# --------------------------------------------------------------------------------
def _binder_plddt(p: Prediction) -> float:
    return float(p.plddt[p.target_len :].mean())


def _unbound(p: Prediction) -> float | None:
    return None if p.binder_plddt_alone is None else float(p.binder_plddt_alone.mean())


def _ipae(p: Prediction) -> float:
    return float(p.pae[p.target_len :, : p.target_len].mean() / PAE_SCALE)


#: every filter this stage evaluates: name -> (function of a :class:`Prediction`, higher is better)
METRICS: dict[str, tuple[Callable[[Prediction], float | None], bool]] = {
    "pLDDT": (_binder_plddt, True),
    "Target_pLDDT": (lambda p: float(p.plddt[: p.target_len].mean()), True),
    "Unbound_Binder_pLDDT": (_unbound, True),
    "pTM": (lambda p: float(p.ptm), True),
    "i_pTM": (lambda p: float(p.iptm), True),
    "i_pAE": (_ipae, False),
    "i_pDAE": (lambda p: interface_pdae(p.positions, p.atom_mask, p.pae, p.target_len), True),
    "Interface_Residues": (lambda p: interface_residues(p.positions, p.atom_mask, p.target_len), True),
    "Backbone_Clashes": (lambda p: backbone_clashes(p.positions, p.atom_mask, p.target_len), False),
    "All_Atom_Clashes": (lambda p: all_atom_clashes(p.positions, p.atom_mask, p.target_len), False),
}


@dataclass(frozen=True)
class Filter:
    """One threshold: ``name`` of :data:`METRICS`, its ``threshold`` and which side passes."""

    name: str
    threshold: float
    higher: bool
    mandatory: bool = True


def stage_filters(settings: Mapping[str, Any], stage: str = "final") -> list[Filter]:
    """The filters of a stage: ``i_pTM`` and ``pLDDT`` at ``min_*_{stage}``, then the campaign's own.

    Raises ``ValueError`` for a campaign filter this module does not compute, so a run
    never reports a pass it did not check.
    """
    filters: list[Filter] = []
    if settings.get(f"min_iptm_{stage}") is not None:
        filters.append(Filter("i_pTM", float(settings[f"min_iptm_{stage}"]), True))
    if settings.get(f"min_plddt_{stage}") is not None:
        filters.append(Filter("pLDDT", float(settings[f"min_plddt_{stage}"]), True))
    for name, entry in (settings.get("filters") or {}).items():
        if not entry or entry.get("threshold") is None:
            continue
        if name not in METRICS:
            message = (
                f"filter {name!r} is not computed by the native validation stage; "
                f"supported: {', '.join(sorted(METRICS))}"
            )
            raise ValueError(message)
        if any(f.name == name for f in filters):  # the stage's own threshold stands (upstream's setdefault)
            continue
        filters.append(
            Filter(name, float(entry["threshold"]), bool(entry.get("higher", True)), entry.get("mandatory", True) is not False)
        )
    return filters


def evaluate_filters(
    filters: Sequence[Filter], prediction: Prediction
) -> tuple[list[str], dict[str, float]]:
    """Run the filters: the names that failed (``"x (not measured)"`` for a missing value) and every value."""
    failed: list[str] = []
    values: dict[str, float] = {}
    for item in filters:
        value = METRICS[item.name][0](prediction)
        if value is None:
            if item.mandatory:
                failed.append(f"{item.name} (not measured)")
            continue
        values[item.name] = float(value)
        if not (value >= item.threshold if item.higher else value <= item.threshold):
            failed.append(item.name)
    return failed, values


# --------------------------------------------------------------------------------
# redesign
# --------------------------------------------------------------------------------
def structure_of(positions: torch.Tensor, atom_mask: torch.Tensor, aatype: str, target_len: int, residue_index: torch.Tensor) -> Any:
    """The complex as an MPNN backbone: N, CA, C, O of each residue, the target chain ``A`` then the binder ``B``."""
    from foldjet.design.structure import Structure  # noqa: PLC0415

    pos = positions.float().cpu().numpy()
    mask = atom_mask.float().cpu().numpy() > 0.5
    backbone = pos[:, [0, 1, 2, 4], :]
    resolved = mask[:, [0, 1, 2, 4]].all(-1)
    chain = np.array([0] * target_len + [1] * (len(aatype) - target_len))
    return Structure(
        backbone=np.where(resolved[:, None, None], backbone, 0.0).astype(np.float32),
        residue_mask=resolved,
        residue_index=residue_index.cpu().numpy().astype(np.int64),
        chain_index=chain,
        chain_id=np.where(chain == 0, "A", "B"),
        sequence=aatype,
        ligand_coordinates=np.zeros((0, 3), np.float32),
        ligand_types=np.zeros((0,), np.int64),
    )


def redesign(
    mpnn: torch.nn.Module,
    positions: torch.Tensor,
    atom_mask: torch.Tensor,
    target_sequence: str,
    binder_sequence: str,
    residue_index: torch.Tensor,
    *,
    candidates: int,
    seed: int,
    held: torch.Tensor,
    temperature: float = 0.1,
    omit: str = "",
    redraws: int = 3,
    seen: set[str] | None = None,
) -> list[str]:
    """Sample ``candidates`` distinct binder sequences on this backbone, the held residues unchanged.

    Duplicates (of each other and of ``seen``) are redrawn, up to ``redraws`` empty
    rounds in a row, as upstream's ``distinct_sequence_candidates`` does.
    """
    from foldjet.design.mpnn.generate import generate  # noqa: PLC0415

    target_len = len(target_sequence)
    structure = structure_of(positions, atom_mask, target_sequence + binder_sequence, target_len, residue_index)
    fixed = np.zeros(len(structure.sequence), dtype=bool)
    fixed[target_len:] = held.cpu().numpy()
    drawn: dict[str, None] = {}
    taken = set(seen or ())
    empty, round_ = 0, 0
    while len(drawn) < candidates and empty <= redraws:
        designs = generate(
            mpnn, structure, sequences=candidates - len(drawn), temperature=temperature,
            designed_chains=("B",), fixed=fixed, omit=omit, seed=seed + 1000 * round_,
        )
        fresh = 0
        for design in designs:
            sequence = design.sequence[target_len:]
            if sequence in drawn or sequence in taken:
                continue
            drawn[sequence] = None
            fresh += 1
        empty = 0 if fresh else empty + 1
        round_ += 1
    return list(drawn)


# --------------------------------------------------------------------------------
# the stage
# --------------------------------------------------------------------------------
@dataclass
class Candidate:
    """One redesigned sequence and what its refolds said."""

    number: int
    sequence: str
    failed: list[str]
    metrics: dict[str, float]
    models_run: int
    prediction: Prediction | None = field(default=None, repr=False)

    @property
    def passed(self) -> bool:
        return not self.failed


class Validator:
    """Redesigns, refolds, filters and ranks the candidates of finished trajectories.

    Args:
        mpnn: a loaded ProteinMPNN (:func:`load_mpnn`).
        fold: ``fold(sequence_complex, alone, model_index, recycles) -> Prediction`` -- one
            held-out parameter set's refold of the complex (``alone`` false) or of the
            binder by itself. The design connector builds it from the AlphaFold port
            (:func:`foldjet.design.hallucination.targets.validation_fold`).
        models: how many held-out parameter sets there are.
        settings: the campaign settings (``sequence_candidates``, ``kept_sequences``,
            ``enough_passing_sequences``, ``validation_recycles``, ``redesign_interface``,
            ``min_*_final``, ``filters``).
        out: directory for ``candidates.csv`` and the accepted structures.
    """

    def __init__(
        self,
        mpnn: torch.nn.Module,
        fold: Callable[[str, bool, int, int], Prediction],
        models: int,
        settings: Mapping[str, Any],
        out: str | Path | None = None,
        *,
        omit: str = "",
    ) -> None:
        """Resolve the stage's filters now, so an unsupported one fails before any design runs."""
        self.mpnn = mpnn
        self.fold = fold
        self.models = int(models)
        self.settings = dict(settings)
        self.filters = stage_filters(self.settings, "final")
        self.out = None if out is None else Path(out)
        self.omit = omit
        self.unbound = any(f.name == "Unbound_Binder_pLDDT" for f in self.filters)
        self.rows: list[dict[str, Any]] = []
        #: seconds spent in each part of the stage, summed over the designs validated:
        #: ``redesign`` (ProteinMPNN), ``refold`` (the held-out AlphaFold passes),
        #: ``filters`` (the metrics and the ranking) and ``write``. Nothing here is
        #: captured as a CUDA graph, so this is where a campaign's idle time is.
        self.seconds: dict[str, float] = {}
        self._target = ""

    def _took(self, key: str, since: float) -> float:
        """Add the time since ``since`` to ``key`` and return the new mark."""
        now = time.perf_counter()
        self.seconds[key] = self.seconds.get(key, 0.0) + (now - since)
        return now

    def _judge(self, sequence: str, target_sequence: str) -> tuple[list[str], Prediction, int]:
        """Refold on each held-out set until a confidence check fails or none could pass; the ensemble.

        A candidate fails at once if a set's own confidence misses a threshold. After a
        set that passes, the sets still to run are credited with the best value a
        confidence metric can take (:func:`ensemble`); if the candidate still could not
        pass, the rest are not run and the filters judge what did run.
        """
        confidence = [f for f in self.filters if f.name in CONFIDENCE_METRICS]
        recycles = int(self.settings.get("validation_recycles", 3))
        ran: list[Prediction] = []
        for index in range(self.models):
            mark = time.perf_counter()
            with phase("validate.refold"):
                folded = self.fold(target_sequence + sequence, False, index, recycles)
                if self.unbound:
                    folded.binder_plddt_alone = self.fold(
                        sequence, True, index, recycles
                    ).plddt
            mark = self._took("refold", mark)
            folded.target_len = len(target_sequence)
            ran.append(folded)
            with phase("validate.filters"):
                failed, _ = evaluate_filters(confidence, folded)
                if failed:
                    self._took("filters", mark)
                    return failed, ensemble(ran), len(ran)
                enough = len(ran) < self.models and any(
                    evaluate_filters(
                        [f for f in self.filters if f.higher == higher],
                        ensemble(ran, count=self.models, higher=higher),
                    )[0]
                    for higher in (True, False)
                )
            self._took("filters", mark)
            if enough:
                break
        return [], ensemble(ran), len(ran)

    def run(
        self,
        name: str,
        positions: torch.Tensor,
        atom_mask: torch.Tensor,
        target_sequence: str,
        binder_sequence: str,
        residue_index: torch.Tensor,
        *,
        seed: int,
    ) -> list[Candidate]:
        """Validate one design: the kept candidates, best ``i_pDAE`` first."""
        self._target = target_sequence
        settings = self.settings
        count = int(settings.get("sequence_candidates", 10))
        enough = int(settings.get("enough_passing_sequences", 3)) or count
        keep = int(settings.get("kept_sequences", 1))
        held = (
            torch.zeros(len(binder_sequence), dtype=torch.bool, device=positions.device)
            if settings.get("redesign_interface", False)
            else held_residues(positions, atom_mask, len(target_sequence))
        )
        mark = time.perf_counter()
        with phase("validate.redesign"):
            sequences = redesign(
                self.mpnn, positions, atom_mask, target_sequence, binder_sequence, residue_index,
                candidates=count, seed=seed, held=held, omit=self.omit,
            )
        mark = self._took("redesign", mark)
        accepted: list[Candidate] = []
        total = 0
        for number, sequence in enumerate(sequences, start=1):
            total = number
            failed, prediction, ran = self._judge(sequence, target_sequence)
            mark = time.perf_counter()
            with phase("validate.filters"):
                more, values = evaluate_filters(self.filters, prediction)
                failed = failed + [f for f in more if f not in failed]
                values["i_pDAE"] = METRICS["i_pDAE"][0](prediction) or 0.0
            mark = self._took("filters", mark)
            candidate = Candidate(number, sequence, failed, values, ran, prediction)
            self.rows.append({"design": f"{name}_candidate{number}", "sequence": sequence,
                              "outcome": "rejected" if failed else "passed",
                              "failed_filters": ",".join(failed), "models_run": ran, **values})
            if not failed:
                accepted.append(candidate)
                if len(accepted) >= enough:
                    break
        kept = sorted(accepted, key=lambda c: -c.metrics.get("i_pDAE", -math.inf))[:keep]
        mark = time.perf_counter()
        with phase("validate.write"):
            self._write(name, kept, total)
        self._took("write", mark)
        return kept

    def _write(self, name: str, kept: Sequence[Candidate], total: int) -> None:
        if self.out is None:
            return
        from foldjet.design.hallucination.designs import _pdb_text  # noqa: PLC0415

        self.out.mkdir(parents=True, exist_ok=True)
        columns: list[str] = []
        for row in self.rows:
            columns += [k for k in row if k not in columns]
        with (self.out / "candidates.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.rows)
        for candidate in kept:
            prediction = candidate.prediction
            payload = {
                "positions": prediction.positions.float().cpu().numpy(),
                "atom_mask": prediction.atom_mask.float().cpu().numpy(),
                "aatype": self._target + candidate.sequence,
                "target_len": prediction.target_len,
            }
            (self.out / f"{name}_candidate{candidate.number}.pdb").write_text(_pdb_text(payload))

