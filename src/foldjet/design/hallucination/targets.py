"""The model-specific half of ``foldjet design hallucinate TARGET``: build the loop once.

Every function here returns a :class:`Setup` -- a :class:`Hallucination` over one target,
the stages to run, the connector to open inside a capture, the model's own verdict on a
trajectory, and what its structure files need -- and does it **once** per command: the
designs after the first reuse all of it (:func:`foldjet.design.hallucination.designs.run_designs`).

Three rows, and what each needs on the machine:

* ``bindcraft``: a target structure (PDB or mmCIF) and AlphaFold-Multimer's released
  ``params_model_*_multimer_v3.npz``. Everything else is in this repository.
* ``boltzdesign1``: a Boltz yaml for the target, Boltz-1's checkpoint and CCD pickle,
  and the ``boltz`` package (BoltzDesign1's own featuriser is used as it is).
* ``ef2inv``: ESMFold2's release. It is not on this machine and its feature builder is the
  ESM cookbook's, so the row stops with a message naming what is missing instead of
  folding something else.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from foldjet.design import bindcraft as bc
from foldjet.design.hallucination import Hallucination, spec_for

if TYPE_CHECKING:
    from collections.abc import Callable

    from foldjet.design.hallucination.loop import Trajectory
    from foldjet.design.hallucination.spec import Stage

__all__ = ["Setup", "bindcraft_setup", "boltzdesign1_setup", "ef2inv_setup", "read_chain"]


@dataclass
class Setup:
    """One target, ready to run designs against."""

    loop: Hallucination
    stages: list[Stage]
    connect: Callable[[], Any] | None
    judge: Callable[[Trajectory], Trajectory] | None
    target_sequence: str | None
    graph_ok: bool = True
    notes: list[str] = dataclasses.field(default_factory=list)
    keep: list[Any] = dataclasses.field(default_factory=list)


def read_chain(path: str | Path, chain: str) -> dict[str, np.ndarray | str]:
    """One protein chain of a structure file as AlphaFold atom37 arrays."""
    from foldjet.design.af2._openfold.np import residue_constants as rc  # noqa: PLC0415
    from foldjet.design.structure import read_atoms  # noqa: PLC0415

    atoms = read_atoms(path)
    atoms = atoms[(atoms.chain_id == chain) & ~atoms.hetero]
    if len(atoms) == 0:
        message = f"{path}: no protein atoms in chain {chain!r}"
        raise ValueError(message)
    keys = list(zip(atoms.res_id.tolist(), atoms.ins_code.tolist(), strict=True))
    starts = [0] + [i for i in range(1, len(keys)) if keys[i] != keys[i - 1]]
    ends = [*starts[1:], len(keys)]
    letters, positions, masks, numbers = [], [], [], []
    for lo, hi in zip(starts, ends, strict=True):
        letter = rc.restype_3to1.get(str(atoms.res_name[lo]), "X")
        if letter == "X":
            continue
        xyz = np.zeros((37, 3), np.float32)
        have = np.zeros(37, np.float32)
        for k in range(lo, hi):
            slot = rc.atom_order.get(str(atoms.atom_name[k]))
            if slot is not None:
                xyz[slot] = atoms.coord[k]
                have[slot] = 1.0
        letters.append(letter)
        positions.append(xyz)
        masks.append(have)
        numbers.append(int(atoms.res_id[lo]))
    return {
        "sequence": "".join(letters),
        "aatype": np.array([rc.restype_order[c] for c in letters], np.int64),
        "positions": np.stack(positions),
        "mask": np.stack(masks),
        "residue_index": np.array(numbers, np.int64),
    }


def bindcraft_setup(
    *,
    target: Path,
    chain: str,
    binder_length: int,
    params: Path,
    settings: Path | None,
    seed: int,
    device: torch.device,
    graph: bool,
) -> Setup:
    """BindCraft over AlphaFold-Multimer on the engine, one parameter set."""
    from foldjet.design.af2 import AF2Multimer, binder_features  # noqa: PLC0415
    from foldjet.design.af2 import connect as af2_connect  # noqa: PLC0415

    notes: list[str] = []
    if settings is not None:
        loaded = json.loads(settings.read_text())
        spec = bc.spec_from_settings(loaded)
        stages = bc.four_stage_schedule(loaded, binder_length)
    else:
        spec = spec_for("bindcraft")
        stages = list(spec.stages)
    # a captured step folds the parameter set it was captured with: one set, no sampling
    spec = dataclasses.replace(spec, model_count=1, num_models=1, sample_models=False)
    notes.append("one AlphaFold parameter set (a captured step cannot draw one per step)")

    chain_data = read_chain(target, chain)
    model = AF2Multimer.from_released_params(params).to(device)
    feats = binder_features(
        target_aatype=torch.as_tensor(chain_data["aatype"]),
        target_all_atom_positions=torch.as_tensor(chain_data["positions"]),
        target_all_atom_mask=torch.as_tensor(chain_data["mask"]),
        binder_length=binder_length,
        target_residue_index=torch.as_tensor(chain_data["residue_index"]),
        device=device,
    )
    loop = Hallucination(
        model,
        feats,
        spec=spec,
        target_aatype=torch.as_tensor(chain_data["aatype"], device=device),
        binder_len=binder_length,
        residue_index=feats["residue_index"],
        seed=seed,
        device=device,
        dtype=torch.float32,
    )
    model.set_activation_checkpointing(1)  # the backward's memory plan the engine path uses

    if graph:
        def connect() -> Any:
            return af2_connect(model, backend="auto")

        return Setup(
            loop, stages, connect,
            lambda t: bc.verdict(t, target_len=loop.target_len),
            str(chain_data["sequence"]), True, notes,
        )
    ctx = af2_connect(model, backend="auto")
    ctx.__enter__()
    return Setup(
        loop, stages, None,
        lambda t: bc.verdict(t, target_len=loop.target_len),
        str(chain_data["sequence"]), False, notes, keep=[ctx],
    )


def boltzdesign1_setup(
    *,
    target: Path,
    binder_length: int,
    checkpoint: Path,
    ccd: Path,
    seed: int,
    device: torch.device,
    graph: bool,
    recycles: int = 3,
) -> Setup:
    """BoltzDesign1 on the engine: a Boltz yaml for the target, a binder chain appended."""
    import yaml  # noqa: PLC0415
    from boltz.data.feature.featurizer import BoltzFeaturizer  # noqa: PLC0415
    from boltz.data.parse.schema import parse_boltz_schema  # noqa: PLC0415
    from boltz.data.tokenize.boltz import BoltzTokenizer  # noqa: PLC0415
    from boltz.data.types import MSA as BoltzMSA  # noqa: PLC0415
    from boltz.data.types import Connection, Input, Structure  # noqa: PLC0415

    from foldjet.design import boltzdesign  # noqa: PLC0415

    notes = [f"distogram-only step, {recycles} recycles, engine trunk"]
    data = yaml.safe_load(target.read_text())
    chains = [
        letter
        for entry in data["sequences"]
        for letter in _ids(entry["protein"]["id"] if "protein" in entry else entry[next(iter(entry))]["id"])
    ]
    binder_id = _free_chain_id(chains)
    data["sequences"].append(
        {"protein": {"id": binder_id, "sequence": "X" * binder_length, "msa": "empty"}}
    )
    import pickle  # noqa: PLC0415

    with ccd.open("rb") as handle:
        ccd_library = pickle.load(handle)  # noqa: S301 - Boltz's own CCD cache
    parsed = parse_boltz_schema(target.stem, data, ccd_library)
    structure = parsed.structure
    structure = Structure(
        atoms=structure.atoms,
        bonds=structure.bonds,
        residues=structure.residues,
        chains=structure.chains,
        connections=structure.connections.astype(Connection),
        interfaces=structure.interfaces,
        mask=structure.mask,
    )
    msas = {}
    for entry in parsed.record.chains:
        if entry.msa_id != -1:
            msas[entry.chain_id] = BoltzMSA(**np.load(entry.msa_id))
    tokenized = BoltzTokenizer().tokenize(Input(structure, msas))
    batch = BoltzFeaturizer().process(
        tokenized,
        training=False,
        max_atoms=None,
        max_tokens=None,
        max_seqs=4096,
        pad_to_max_seqs=False,
        symmetries={},
        compute_symmetries=False,
        inference_binder=None,
        inference_pocket=None,
    )
    feats = {k: v.unsqueeze(0).to(device) for k, v in batch.items()}
    entity = feats["entity_id"][0]
    binder_rows = entity == entity.max()
    target_len = int((~binder_rows).sum())
    res_type = feats["res_type"][0]
    target_aatype = res_type[~binder_rows].argmax(-1)

    from boltz.model.model import Boltz1  # noqa: PLC0415

    import os  # noqa: PLC0415

    # the release's own checkpoint (trusted): Lightning pickles an omegaconf config in it
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    with boltzdesign.without_random_init():
        model = Boltz1.load_from_checkpoint(
            str(checkpoint), strict=False, map_location=device, ema=False,
            activation_checkpointing=False,  # torch.autograd.grad refuses fairscale's checkpoint
            structure_prediction_training=True, no_msa=False, no_atom_encoder=False,
            predict_args={"recycling_steps": recycles, "sampling_steps": 200,
                          "diffusion_samples": 1},
        )
    removed = _unwrap_checkpoints(model)
    notes.append(f"fairscale checkpointing removed from {removed} modules")
    model.eval()
    spec = dataclasses.replace(spec_for("boltzdesign1"), num_recycles=recycles)
    # the 155 gradient iterations: the greedy stage reads a pLDDT, which a distogram-only
    # prediction does not have
    stages = [s for s in spec.stages if s.kind != "semigreedy"]
    notes.append("greedy stage left out: a distogram-only step has no pLDDT")
    predict = boltzdesign.predictor(model, binder_rows=binder_rows)
    loop = Hallucination(
        predict, feats, spec=spec, target_aatype=target_aatype,
        binder_len=binder_length, seed=seed, device=device, dtype=torch.float32,
    )
    assert loop.target_len == target_len
    connect = lambda: boltzdesign.connect(model)  # noqa: E731
    if graph:
        return Setup(loop, stages, connect, None, None, True, notes, keep=[model])
    ctx = connect()
    ctx.__enter__()
    return Setup(loop, stages, None, None, None, False, notes, keep=[model, ctx])


def _ids(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def _free_chain_id(taken: list[str]) -> str:
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if letter not in taken:
            return letter
    message = "no free chain id for the binder"
    raise ValueError(message)


def ef2inv_setup(**_: Any) -> Setup:
    """ef2inv needs ESMFold2's release and the ESM cookbook's feature builder."""
    message = (
        "ef2inv needs the ESMFold2 release (biohub/ESMFold2 weights) and the ESM "
        "cookbook's feature builder, neither of which is installed here; the engine "
        "trunk is measured by the benchmark harness instead (docs/guides/DESIGN.md)"
    )
    raise RuntimeError(message)


def _unwrap_checkpoints(model: torch.nn.Module) -> int:
    """Take fairscale's activation checkpointing off a model; return how many modules.

    Boltz-1's checkpoint stores ``activation_checkpointing=True`` in its trunk's
    arguments, and fairscale's ``checkpoint_wrapper`` then replaces such a module's
    ``forward`` with ``functools.partial(_checkpointed_forward, ...)``. The loop's step is
    ``torch.autograd.grad``, which a fairscale-checkpointed block refuses outright, and
    at design lengths the memory it saves is not needed here: the instance attribute is
    deleted and the class's own ``forward`` runs.
    """
    import functools  # noqa: PLC0415

    removed = 0
    for module in model.modules():
        forward = module.__dict__.get("forward")
        if (
            isinstance(forward, functools.partial)
            and getattr(forward.func, "__name__", "") == "_checkpointed_forward"
        ):
            del module.__dict__["forward"]
            removed += 1
    return removed
