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
* ``ef2inv``: ESMFold2-Experimental directories, the ESM-C 6B directory and the CCD pickle,
  and the Biohub `esm` package (its feature builder is the one used).
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from foldjet.design.hallucination import bindcraft as bc
from foldjet.design.hallucination import Hallucination, spec_for
from foldjet.design.hallucination._nvtx import phase

if TYPE_CHECKING:
    from collections.abc import Callable

    from foldjet.design.hallucination.loop import Trajectory
    from foldjet.design.hallucination.spec import Stage

#: Wall-clock marks (epoch s) the setups leave for ``FOLDJET_DESIGN_TIMINGS``.
MARKS: dict[str, float] = {}


def _mark(name: str) -> None:
    MARKS[name] = time.time()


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
    params: list[Path],
    settings: Path | None,
    seed: int,
    device: torch.device,
    graph: bool,
) -> Setup:
    """BindCraft over AlphaFold-Multimer on the engine, one or more parameter sets.

    With several ``params`` one is drawn per step (ColabDesign's ``sample_models``); the
    model is built once, the sets are held on the device and copied into its live
    storage, so a captured step replays under whichever was drawn.
    """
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
    many = len(params) > 1
    spec = dataclasses.replace(
        spec, model_count=len(params), num_models=1, sample_models=many
    )
    notes.append(
        f"{len(params)} AlphaFold parameter set(s)"
        + (", one drawn per step and swapped into the captured step's storage" if many else "")
    )

    chain_data = read_chain(target, chain)
    _mark("bc.target_read")
    model = AF2Multimer.from_released_params(params[0], _model_name(params[0])).to(device)
    sets = [model.af.state_dict()]
    sets = [{k: v.detach().clone() for k, v in sets[0].items()}]
    for extra in params[1:]:
        other = AF2Multimer.from_released_params(extra, _model_name(extra))
        sets.append({k: v.detach().clone().to(device) for k, v in other.af.state_dict().items()})
        del other
    _mark("bc.params_loaded")
    live = {"index": 0}

    def select(models: list[int]) -> None:
        index = models[0]
        if index != live["index"]:
            model.load_params(sets[index], model_name=_model_name(params[index]))
            live["index"] = index

    feats = binder_features(
        target_aatype=torch.as_tensor(chain_data["aatype"]),
        target_all_atom_positions=torch.as_tensor(chain_data["positions"]),
        target_all_atom_mask=torch.as_tensor(chain_data["mask"]),
        binder_length=binder_length,
        target_residue_index=torch.as_tensor(chain_data["residue_index"]),
        device=device,
    )
    _mark("bc.features")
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
        select_models=select if many else None,
        swap_models=many,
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


def _model_name(path: Path) -> str:
    """``params_model_3_multimer_v3.npz`` -> ``model_3_multimer_v3``."""
    stem = Path(path).stem
    return stem.removeprefix("params_")


def _boltz_ccd(ccd: Path, data: dict[str, Any]) -> dict[str, Any]:
    """Boltz's CCD components for the codes this input can name, from a cached subset.

    ``parse_boltz_schema`` looks components up by key: the polymer tokens (``const.tokens``,
    the unknown tokens included) and the ``ccd`` codes of ligands and modifications. The
    full pickle is 417 MB and costs seconds to unpickle every command; the subset for
    this input's codes is written once under the user's cache (RDKit atom properties
    kept) and is the same lookups' answer. An input naming a ligand by SMILES needs no
    component.
    """
    import hashlib  # noqa: PLC0415
    import os  # noqa: PLC0415
    import pickle  # noqa: PLC0415

    from boltz.data import const  # noqa: PLC0415

    codes = set(const.tokens)
    for entry in data["sequences"]:
        for kind in entry.values():
            if not isinstance(kind, dict):
                continue
            named = kind.get("ccd")
            codes.update([named] if isinstance(named, str) else (named or []))
            codes.update(m["ccd"] for m in kind.get("modifications", []))
    key = hashlib.sha1(",".join(sorted(codes)).encode()).hexdigest()[:12]  # noqa: S324
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "foldjet"
    small = root / f"boltz-ccd-{ccd.stat().st_size}-{key}.pkl"
    if small.is_file():
        with small.open("rb") as handle:
            return pickle.load(handle)  # noqa: S301 - written by this function
    with ccd.open("rb") as handle:
        full = pickle.load(handle)  # noqa: S301 - Boltz's own CCD cache
    from rdkit import Chem  # noqa: PLC0415

    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    keep = {code: full[code] for code in codes if code in full}
    root.mkdir(parents=True, exist_ok=True)
    part = small.with_suffix(f".{os.getpid()}.part")
    with part.open("wb") as handle:
        pickle.dump(keep, handle)
    part.replace(small)
    return full


def boltzdesign1_setup(
    *,
    target: Path,
    binder_length: int,
    checkpoint: Path,
    ccd: Path,
    seed: int,
    device: torch.device,
    graph: bool,
    recycles: int = 0,
) -> Setup:
    """BoltzDesign1 on the engine: a Boltz yaml for the target, a binder chain appended."""
    import yaml  # noqa: PLC0415
    from boltz.data.feature.featurizer import BoltzFeaturizer  # noqa: PLC0415
    from boltz.data.parse.schema import parse_boltz_schema  # noqa: PLC0415
    from boltz.data.tokenize.boltz import BoltzTokenizer  # noqa: PLC0415
    from boltz.data.types import MSA as BoltzMSA  # noqa: PLC0415
    from boltz.data.types import Connection, Input, Structure  # noqa: PLC0415

    from foldjet.design.hallucination import boltzdesign  # noqa: PLC0415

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
    _mark("bd1.yaml")

    ccd_library = _boltz_ccd(ccd, data)
    _mark("bd1.ccd_unpickled")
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
    _mark("bd1.parsed")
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
    _mark("bd1.featurised")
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
    _mark("bd1.model_loaded")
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


def _protein_ccd(ccd: Path) -> Path:
    """The CCD pickle restricted to the codes of the protein residue types, cached.

    A protein-only design looks up the 20 amino acids (and UNK) and nothing else; the
    full pickle is 417 MB, 43 677 molecules, and costs 10 s to unpickle. The subset is
    written once under the user's cache (never beside the release) and every lookup the
    featuriser makes is by key, so its features are those of the full file.
    """
    import os  # noqa: PLC0415
    import pickle  # noqa: PLC0415

    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "foldjet"
    small = root / f"esmfold2-protein-ccd-{ccd.stat().st_size}.pkl"
    if small.is_file():
        return small
    os.environ["ESMCFOLD_CCD_PATH"] = str(ccd)
    from esm.models.esmfold2.constants import RES_TYPE_TO_CCD  # noqa: PLC0415

    with ccd.open("rb") as handle:
        full = pickle.load(handle)  # noqa: S301 - the release's own CCD file
    keep = {code: full[code] for code in set(RES_TYPE_TO_CCD.values()) if code in full}
    from rdkit import Chem  # noqa: PLC0415

    # a Mol pickles without its atom names unless told to keep every property
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    root.mkdir(parents=True, exist_ok=True)
    part = small.with_suffix(f".{os.getpid()}.part")
    with part.open("wb") as handle:
        pickle.dump(keep, handle)
    part.replace(small)
    return ccd  # this process has the full file in hand and esm reads it


def ef2inv_setup(
    *,
    target: Path,
    chain: str,
    binder_length: int,
    models: list[Path],
    esmc: Path | None,
    ccd: Path,
    seed: int,
    device: torch.device,
    graph: bool = True,
) -> Setup:
    """ef2inv over the Biohub ``esm`` package's ESMFold2-Experimental, the engine trunk.

    ``models`` are ESMFold2-Experimental directories (``config.json`` +
    ``model.safetensors``; the cookbook uses two, ``Fast`` and ``Fast-Cutoff2025``, and
    draws one per step). The ESM-C 6B backbone is loaded once and shared by every
    replicate and by the pseudo-perplexity term, as the cookbook's ``REUSE_ESMC``.

    The cookbook re-featurises the argmax of the binder every step
    (``fold_and_get_distogram``): the atom features change with the residue types, so the
    step cannot be one CUDA graph -- the argmax is a host read and the feature tensors
    change shape. The trunk, which is nine tenths of the step, is the engine's and
    recomputed per block as upstream does; the featuriser's result is cached by sequence.
    """
    import os  # noqa: PLC0415

    # read when esm.models.esmfold2 is first imported: nothing of it may be imported before
    os.environ.setdefault("ESMCFOLD_CCD_PATH", str(_protein_ccd(ccd)))
    from esm.models.esmc import EsmcForMaskedLM  # noqa: PLC0415
    from esm.models.esmfold2 import (  # noqa: PLC0415
        ProteinInput,
        StructurePredictionInput,
        load_ccd,
        prepare_esmfold2_input,
    )
    from esm.models.esmfold2.experimental import EsmFold2ExperimentalModel  # noqa: PLC0415

    from foldjet.design.hallucination import ef2inv  # noqa: PLC0415
    from foldjet.design.hallucination.spec import AA_ALPHABET  # noqa: PLC0415

    notes = [f"{len(models)} ESMFold2 replicate(s), engine trunk, features per step"]
    chain_data = read_chain(target, chain)
    target_sequence = str(chain_data["sequence"])
    load_ccd()
    _mark("ef2.ccd_loaded")

    folds = []
    nets = []
    lm = None
    for path in models:
        net = EsmFold2ExperimentalModel.from_pretrained(str(path), load_esmc=False)
        if lm is None:
            lm_source = esmc if esmc is not None else net.config.esmc_id
            lm = EsmcForMaskedLM.from_pretrained(str(lm_source), dtype=torch.bfloat16)
            lm = lm.to(device).eval().requires_grad_(False)
            _mark("ef2.esmc_loaded")
        net.esmc = lm.esmc
        net.configure_lm_dropout(0.5, force_lm_dropout_during_inference=True)
        net = net.to(device=device).eval().requires_grad_(False)
        net.esmc = lm.esmc
        net.finalize_esmc()
        net.set_chunk_size(None)
        nets.append(net)
        folds.append(ef2inv.predictor(net, num_sampling_steps=1, seed=seed))
        _mark(f"ef2.model{len(nets)}_loaded")

    target_len = len(target_sequence)
    state = {"model": 0}
    cache: dict[str, dict[str, torch.Tensor]] = {}

    def raw_features(target_part: str, binder: str) -> dict[str, torch.Tensor]:
        """Upstream's featuriser on the host: ``[target, binder]`` (an empty one is left out)."""
        parts = [s for s in (target_part, binder) if s]
        request = StructurePredictionInput(
            sequences=[
                ProteinInput(id=str(i), sequence=s, msa=None) for i, s in enumerate(parts)
            ]
        )
        raw, _ = prepare_esmfold2_input(request, seed=None)
        raw.pop("disto_cond", None)
        raw.pop("disto_cond_mask", None)
        return raw

    def features(binder: str) -> dict[str, torch.Tensor]:
        got = cache.get(binder)
        if got is None:
            raw = raw_features(target_sequence, binder)
            got = {k: v.unsqueeze(0).to(device) for k, v in raw.items()}
            if len(cache) > 4096:
                cache.clear()
            cache[binder] = got
        return got

    letters = np.array(list(AA_ALPHABET))

    if graph:
        return _ef2inv_graph_setup(
            nets=nets, lm=lm, target_sequence=target_sequence, chain_data=chain_data,
            binder_length=binder_length, seed=seed, device=device, notes=notes,
            raw_features=raw_features, features=features,
        )

    def fold(feats: Any, *, soft_sequence: torch.Tensor, num_recycles: int = 1) -> Any:
        del feats  # the features follow the sequence
        indices = soft_sequence[target_len:].argmax(-1).cpu().numpy()  # the host read
        binder = "".join(letters[indices])
        return folds[state["model"]](
            features(binder), soft_sequence=soft_sequence, num_recycles=num_recycles
        )

    def select(chosen: list[int]) -> None:
        state["model"] = chosen[0]

    spec = dataclasses.replace(
        spec_for("ef2inv"), model_count=len(models), num_models=1,
        sample_models=len(models) > 1,
    )
    loop = Hallucination(
        fold, {}, spec=spec,
        target_aatype=torch.as_tensor(chain_data["aatype"], device=device),
        binder_len=binder_length, seed=seed, device=device, dtype=torch.float32,
        extra_gradients=ef2inv.pseudo_perplexity_gradient(lm),
        select_models=select,
    )
    contexts = [ef2inv.connect(net, backend="auto") for net in nets]
    for context in contexts:
        context.__enter__()
    _mark("ef2.connected")
    notes.append("whole-step graph off: the argmax is read on the host each step")
    return Setup(
        loop, list(spec.stages), None, None, target_sequence, False, notes,
        keep=[nets, lm, contexts],
    )


def _ef2inv_graph_setup(
    *,
    nets: list[torch.nn.Module],
    lm: torch.nn.Module,
    target_sequence: str,
    chain_data: dict[str, Any],
    binder_length: int,
    seed: int,
    device: torch.device,
    notes: list[str],
    raw_features: Callable[[str, str], dict[str, torch.Tensor]],
    features: Callable[[str], dict[str, torch.Tensor]],
) -> Setup:
    """ef2inv's whole step as one CUDA graph: features built on the device, distogram only.

    See :mod:`foldjet.design.hallucination.ef2inv_static`. The replicates share one live model: the
    drawn replicate's weights are copied into the first one's storage before the replay
    (``swap_models``), and the structure + confidences of the best step are produced once
    per design, by upstream's whole forward, in ``judge``.
    """
    from foldjet.design.hallucination import ef2inv  # noqa: PLC0415
    from foldjet.design.hallucination.ef2inv_static import (  # noqa: PLC0415
        StaticComplex,
        deterministic_scatter,
    )
    from foldjet.design.hallucination.spec import AA_ALPHABET, StepValues  # noqa: PLC0415
    from foldjet.design.readout import Prediction  # noqa: PLC0415

    live_net = nets[0]
    complex_ = StaticComplex(
        live_net,
        target_sequence=target_sequence,
        binder_length=binder_length,
        letters=AA_ALPHABET,
        featurize=raw_features,
        device=device,
    )
    _mark("ef2.static_tables")

    # the replicates' weights, held next to the live model and copied into it
    live_params = _own_tensors(live_net)
    stash = [[tensors[name] for name in live_params] for tensors in map(_own_tensors, nets)]
    live_list = [live_params[name] for name in live_params]
    held = {"index": 0}

    def select(chosen: list[int]) -> None:
        index = chosen[0]
        if index != held["index"]:
            with torch.no_grad():
                torch._foreach_copy_(live_list, stash[index])  # noqa: SLF001
            held["index"] = index

    def fold(feats: Any, *, soft_sequence: torch.Tensor, num_recycles: int = 1) -> Any:
        del feats
        logits = complex_.distogram(soft_sequence, num_recycles)
        return Prediction(distogram_logits=logits[0].float())

    spec = dataclasses.replace(
        spec_for("ef2inv"), model_count=len(nets), num_models=1,
        sample_models=len(nets) > 1,
    )
    loop = Hallucination(
        fold, {}, spec=spec,
        target_aatype=torch.as_tensor(chain_data["aatype"], device=device),
        binder_len=binder_length, seed=seed, device=device, dtype=torch.float32,
        extra_gradients=ef2inv.pseudo_perplexity_gradient(lm),
        select_models=select if len(nets) > 1 else None,
        swap_models=len(nets) > 1,
    )
    predictor = ef2inv.predictor(live_net, num_sampling_steps=1, seed=seed)

    def judge(trajectory: Trajectory) -> Trajectory:
        """The best step's structure and confidences: upstream's whole forward, once."""
        best = loop.best or loop.last
        step = int(best["step"])
        row = trajectory.log[step]
        select(row.models)
        values = StepValues(step=float(step), soft=row.soft, temp=row.temp,
                            hard=row.hard, lr_scale=1.0)
        with torch.no_grad():
            seq = loop.sequence(best["params"], values)
            index = seq["pseudo"].argmax(-1)
            binder = "".join(np.array(list(AA_ALPHABET))[index.cpu().numpy()])
            with deterministic_scatter():
                out = predictor(
                    features(binder),
                    soft_sequence=loop.full_sequence(seq["pseudo"]),
                    num_recycles=loop.num_recycles,
                )
        trajectory.positions = out.positions
        if out.plddt is not None:
            trajectory.plddt = out.plddt
            trajectory.final_plddt = round(float(out.plddt[-binder_length:].mean()), 2)
        return trajectory

    def connect() -> Any:
        return ef2inv.connect(live_net, backend="auto")

    notes.append(
        "whole step is one CUDA graph: binder atoms and ESM-C input built on the device, "
        "distogram only; structure + confidences of the best step once per design"
    )
    _mark("ef2.graph_ready")
    return Setup(
        loop, list(spec.stages), connect, judge, target_sequence, True, notes,
        keep=[nets, lm, complex_],
    )


def _own_tensors(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    """A replicate's own parameters and buffers (the shared ESM-C is not one of them)."""
    return {
        name: tensor
        for name, tensor in (*net.named_parameters(), *net.named_buffers())
        if not name.startswith("esmc.")
    }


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
