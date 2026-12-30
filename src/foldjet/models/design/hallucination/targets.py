"""The model-specific half of ``foldjet design hallucinate TARGET``: build the loop once.

Every function here returns a :class:`Setup` -- a :class:`Hallucination` over one target,
the stages to run, the connector to open inside a capture, the model's own verdict on a
trajectory, and what its structure files need -- and does it **once** per command: the
designs after the first reuse all of it (:func:`foldjet.models.design.hallucination.designs.run_designs`).

Three rows, and what each needs on the machine:

* ``bindcraft``: a target structure (PDB or mmCIF) and AlphaFold-Multimer's released
  ``params_model_*_multimer_v3.npz``. Everything else is in this repository.
* ``boltzdesign1``: a Boltz yaml for the target, Boltz-1's checkpoint and CCD pickle,
  and the ``boltz`` package (BoltzDesign1's own featuriser is used as it is).
* ``ef2inv``: ESMFold2-Experimental directories, the ESM-C 6B directory and the CCD pickle,
  and the Biohub `esm` package (its feature builder is the one used).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from foldjet.config import get_config
from foldjet.models.design.hallucination import Hallucination, spec_for
from foldjet.models.design.hallucination import bindcraft as bc
from foldjet.models.design.hallucination import bindcraft2 as bc2
from foldjet.models.design.hallucination._nvtx import phase
from foldjet.models.design.shared.mpnn_backend import mpnn_backend
from foldjet.models.design.shared.residues import AA_ONE, ATOM37_ORDER, THREE_TO_ONE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from foldjet.models.design.hallucination.loop import Trajectory
    from foldjet.models.design.hallucination.spec import Stage

#: Wall-clock marks (epoch s) the setups leave for ``design.hallucination.timings``.
MARKS: dict[str, float] = {}


def _mark(name: str) -> None:
    MARKS[name] = time.time()


#: Complexes whose *padded* length is at most this run without activation
#: checkpointing (one lane, 80 GB). An un-checkpointed backward lives in the captured
#: step's private graph pool, and that pool grows with the padded length, not the real
#: one: 192 padded tokens fit beside everything else on an H100 80 GB and 215 fit, 256
#: do not (38.3 GiB of pools, `torch.OutOfMemoryError`, measured 2026-12-20 on the
#: PD-L1 campaign with 3 and with 5 parameter sets). 224 is the largest multiple of 32
#: inside what was measured to fit; above it the backward is recomputed instead (about
#: 11 % of a step) and the run fits at every length the eager path handles.
_NO_CHECKPOINT_RESIDUES = 224


def checkpoint_blocks(padded: int) -> int | None:
    """The :meth:`AF2Multimer.set_activation_checkpointing` argument for ``padded`` rows.

    ``padded`` is the length the model will really run at (the complex rounded up to the
    length bucket), not the number of real residues.
    """
    return 1 if padded > _NO_CHECKPOINT_RESIDUES else None


__all__ = [
    "Setup",
    "ValidationFold",
    "bindcraft2_setup",
    "bindcraft_setup",
    "boltzdesign1_setup",
    "checkpoint_blocks",
    "ef2inv_setup",
    "finish_af2",
    "load_af2",
    "mosaic_setup",
    "read_chain",
]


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
    from foldjet.models.design.shared.structure import read_atoms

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
        letter = THREE_TO_ONE.get(str(atoms.res_name[lo]), "X")
        if letter == "X":
            continue
        xyz = np.zeros((37, 3), np.float32)
        have = np.zeros(37, np.float32)
        for k in range(lo, hi):
            slot = ATOM37_ORDER.get(str(atoms.atom_name[k]))
            if slot is not None:
                xyz[slot] = atoms.coord[k]
                have[slot] = 1.0
        letters.append(letter)
        positions.append(xyz)
        masks.append(have)
        numbers.append(int(atoms.res_id[lo]))
    return {
        "sequence": "".join(letters),
        "aatype": np.array([AA_ONE.index(c) for c in letters], np.int64),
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
    version: int = 1,
    hotspots: str | None = None,
    length_bucket: int = 0,
    force_checkpointing: bool = False,
) -> Setup:
    """BindCraft over AlphaFold-Multimer on the engine, one or more parameter sets.

    With several ``params`` one is drawn per step (ColabDesign's ``sample_models``); the
    model is built once, the sets are held on the device and copied into its live
    storage, so a captured step replays under whichever was drawn.

    ``force_checkpointing``: activation checkpointing on whatever the length (several lanes: one backward per lane must
    fit next to the others).
    """
    from foldjet.models.design.models.af2 import binder_features

    notes: list[str] = []
    if version == 2:
        loaded = bc2.load_settings(settings)
        spec = bc2.spec_from_settings(loaded)
        stages = bc2.schedule_from_settings(loaded)
    elif settings is not None:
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
        + (
            ", one drawn per step and swapped into the captured step's storage"
            if many
            else ""
        )
    )

    chain_data = read_chain(target, chain)
    _mark("bc.target_read")
    model, select = load_af2(params, spec, device)
    _mark("bc.params_loaded")

    feats = binder_features(
        target_aatype=torch.as_tensor(chain_data["aatype"]),
        target_all_atom_positions=torch.as_tensor(chain_data["positions"]),
        target_all_atom_mask=torch.as_tensor(chain_data["mask"]),
        binder_length=binder_length,
        target_residue_index=torch.as_tensor(chain_data["residue_index"]),
        device=device,
    )
    _mark("bc.features")
    hotspot = _hotspot_mask(hotspots, chain_data["residue_index"], device)
    if hotspot is not None:
        notes.append(f"hotspot: {int(hotspot.numel())} target residue(s)")
    loop = Hallucination(
        model,
        feats,
        spec=spec,
        target_aatype=torch.as_tensor(chain_data["aatype"], device=device),
        binder_len=binder_length,
        hotspot=hotspot,
        residue_index=feats["residue_index"],
        seed=seed,
        device=device,
        dtype=torch.float32,
        select_models=select if many else None,
        swap_models=many,
    )
    judge = (
        bc2.verdict
        if version == 2
        else (lambda t: bc.verdict(t, target_len=loop.target_len))
    )
    return finish_af2(
        "bindcraft2" if version == 2 else "bindcraft",
        model,
        loop,
        stages,
        judge,
        str(chain_data["sequence"]),
        total_len=len(chain_data["aatype"]) + binder_length,
        graph=graph,
        length_bucket=length_bucket,
        force_checkpointing=force_checkpointing,
        notes=notes,
    )


def load_af2(
    params: list[Path], spec: Any, device: torch.device
) -> tuple[Any, Callable[[list[int]], None] | None]:
    """The AlphaFold2-Multimer network of one or more parameter sets, on ``device``.

    With several sets one is drawn per step: they are held on the device and one flat
    buffer each, and ``select`` copies the drawn set into the module's live storage
    (:class:`~foldjet.models.design.models.af2.model.AF2FlatBank`), so a captured step replays under
    whichever was drawn. Built here, before ``connect`` takes its row views of the fused
    projections. ``select`` is ``None`` with a single set.
    """
    from concurrent.futures import ThreadPoolExecutor

    from foldjet.models.design.models.af2 import (
        AF2FlatBank,
        AF2Multimer,
        read_released_arrays,
    )

    # BindCraft2 hands the template embedder intra-chain pairs only (its features carry
    # ``mask_template_interchain = True``); BindCraft runs ColabDesign's unrestricted one
    options = {
        "mask_template_interchain": bool(
            spec.predictor_gradient.get("mask_template_interchain", False)
        ),
        "stop_rot_gradient": bool(
            spec.predictor_gradient.get("stop_rot_gradient", False)
        ),
    }
    # the files are read side by side on threads (zip read and CRC release the GIL) while
    # this thread builds the network
    with ThreadPoolExecutor(max_workers=len(params)) as pool:
        reads = [pool.submit(read_released_arrays, p) for p in params]
        model = AF2Multimer.from_released_params(
            params[0], _model_name(params[0]), arrays=reads[0], **options
        ).to(device)
        sets = [{k: v.detach().clone() for k, v in model.af.state_dict().items()}]
        # the other released sets are read into the one network (all five share its
        # architecture) and copied out, not built as four more networks to have their state read
        for extra, read in zip(params[1:], reads[1:], strict=True):
            model.load_params(extra, _model_name(extra), arrays=read)
            sets.append(
                {k: v.detach().clone() for k, v in model.af.state_dict().items()}
            )
    if len(params) > 1:
        model.load_params(sets[0], _model_name(params[0]))
    # One contiguous buffer per set, the module's parameters views into one more: the
    # draw of a parameter set is then a single copy rather than a thousand of them.
    many = len(params) > 1
    bank = AF2FlatBank(model, sets, [_model_name(p) for p in params]) if many else None
    del sets
    if bank is None:
        return model, None

    def select(models: list[int]) -> None:
        bank.activate(models[0])

    return model, select


def finish_af2(
    label: str,
    model: Any,
    loop: Hallucination,
    stages: list[Stage],
    judge: Callable[[Trajectory], Trajectory] | None,
    target_sequence: str | None,
    *,
    total_len: int,
    graph: bool,
    length_bucket: int,
    force_checkpointing: bool,
    notes: list[str],
) -> Setup:
    """Everything after the loop exists, for any AlphaFold2-Multimer design program.

    Activation checkpointing, the engine connector (``graph``: connected inside the
    capture) and the backend line -- one place for BindCraft, BindCraft2 and ColabDesign.
    """
    from foldjet.models.design.models.af2 import connect as af2_connect
    from foldjet.models.design.models.af2.connect import (
        backend_modules as af2_connect_modules,
    )
    from foldjet.models.design.models.af2.features import padded_length
    from foldjet.models.design.shared import report
    from foldjet.models.design.shared.connector import af2_extent

    # activation checkpointing recomputes the trunk in the backward (about 11 % of a
    # step); a short enough complex fits one lane's whole backward in memory, so it is
    # off there. The size that decides is the PADDED one: a length bucket makes the
    # captured step run -- and allocate -- at the padded length.
    model.length_bucket = int(length_bucket)  # pad to a multiple of this (0 = exact)
    padded = padded_length(
        total_len, af2_extent(model.length_bucket)
    )  # the extent the step really runs at (16 rows on an H100), which also decides the checkpointing
    blocks = checkpoint_blocks(padded)
    if force_checkpointing:
        blocks = 1
    model.set_activation_checkpointing(blocks)
    notes.append(
        f"{padded} padded residues: activation checkpointing "
        f"{'on' if blocks else 'off'} (threshold {_NO_CHECKPOINT_RESIDUES})"
    )

    taken: dict[str, str] = {}
    said = False

    def say_backends() -> None:
        # once per run, before anything is timed: what each engine module connected to
        nonlocal said
        if said:
            return
        said = True
        report.say_backends(
            label,
            af2_connect_modules(taken),
            detail=(
                "AlphaFold 2 pair stack, outer product mean and MSA row attention "
                "on engine kernels (the shallow-MSA routes); MSA column attention "
                "upstream by design"
            ),
        )

    if graph:

        def connect() -> Any:
            ctx = af2_connect(model, backend="auto", report=taken)
            return _Announce(ctx, say_backends)

        return Setup(loop, stages, connect, judge, target_sequence, True, notes)
    ctx = af2_connect(model, backend="auto", report=taken)
    ctx.__enter__()
    say_backends()
    return Setup(loop, stages, None, judge, target_sequence, False, notes, keep=[ctx])


def bindcraft2_setup(**options: Any) -> Setup:
    """BindCraft2 over AlphaFold-Multimer on the engine: :func:`bindcraft_setup` at version 2.

    ``settings`` is a BindCraft2 campaign JSON (or ``None`` for its defaults), the
    stages are the four gradient stages and the point-mutation polish of
    :data:`~foldjet.models.design.hallucination.spec.BINDCRAFT2`, and ``hotspots`` names target
    residues by the structure's own numbering (``54,56,66-70``).
    """
    return bindcraft_setup(version=2, **options)


def _hotspot_mask(
    hotspots: str | None, residue_index: Any, device: torch.device
) -> torch.Tensor | None:
    """The target positions named by ``54,56,66-70`` (the structure's numbering), or ``None``."""
    if not hotspots:
        return None
    wanted: set[int] = set()
    for part in hotspots.split(","):
        part = part.strip()
        if not part:
            continue
        low, _, high = part.partition("-")
        wanted.update(range(int(low), int(high or low) + 1))
    index = torch.as_tensor(residue_index)
    mask = torch.isin(index, torch.as_tensor(sorted(wanted), dtype=index.dtype))
    if not bool(mask.any()):
        message = f"hotspots {hotspots!r} match no residue of the target chain"
        raise ValueError(message)
    return torch.nonzero(mask).flatten().to(device)


def _model_name(path: Path) -> str:
    """``params_model_3_multimer_v3.npz`` -> ``model_3_multimer_v3``."""
    stem = Path(path).stem
    return stem.removeprefix("params_")


_STANDARD_CCD_CODES = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
    "A",
    "C",
    "G",
    "U",
    "DA",
    "DC",
    "DG",
    "DT",
    "N",
    "DN",
)


def _load_native_ccd() -> Any:
    """Open FoldJet's local BioMol LMDB CCD database."""
    from foldjet.data.ccd.database import CCDDatabase

    for cand in (
        Path.home() / ".cache" / "foldjet" / "ccd",
        Path.home() / ".cache" / "foldjet" / "ccd" / "preprocessed_CCD.lmdb",
        Path.home() / ".cache" / "foldforge" / "ccd",
        Path.home() / ".cache" / "foldforge" / "ccd" / "preprocessed_CCD.lmdb",
    ):
        if (cand / "manifest.json").is_file():
            return CCDDatabase(cand).chem_comps()
    msg = "FoldJet CCD database not found in ~/.cache/foldjet/ccd or ~/.cache/foldforge/ccd"
    raise FileNotFoundError(msg)


def _native_featurise_chains(
    sequences: list[tuple[str, str]],
    *,
    device: torch.device,
    seed: int = 0,
    atom_keys_subset: int = 128,
    spec: Any = None,
    bucket: int | None = None,
) -> dict[str, torch.Tensor]:
    """Featurise protein chains natively via ``foldjet.data.featurise`` (no boltz/esm)."""
    from foldjet.data.featurise.pipeline import featurise
    from foldjet.data.featurise.query import FoldInput, ProteinChain

    chains = tuple(
        ProteinChain(
            id=cid,
            raw_sequence=seq,
            ptms=(),
            unpaired_msa="",
            paired_msa="",
            templates=(),
        )
        for cid, seq in sequences
    )
    query = FoldInput(name="hallucination", chains=chains, rng_seeds=(seed,))
    ccd = _load_native_ccd()
    from foldjet.models.bucketing import design_token_bucket
    from foldjet.models.design.shared.connector import BUCKET, fine_bucket

    total_toks = sum(len(s) for _, s in sequences)
    if (
        bucket is None and fine_bucket() != BUCKET
    ):  # FJE_TRIATTN_FINE=1: the engine's granule-16 triangle attention takes the extent
        bucket = fine_bucket()
    padded = (
        design_token_bucket(total_toks)
        if bucket is None
        else -(-total_toks // bucket) * bucket
    )
    example = featurise(query, ccd, buckets=(padded,))[0].example
    if spec is not None:
        # the family's own input conventions, as a prediction applies them (``models/io/dense_atoms.py``): the release's reference
        # conformers, no terminal OXT, the self-MSA once, the atom key window
        from foldjet.data.features import dense_conventions

        example = dense_conventions.apply(example, spec)
        example = dense_conventions.apply_after_bucketing(example, spec)
    elif atom_keys_subset != 128:
        from foldjet.data.features.dense_conventions import (
            widen_key_subset,
        )

        widen_key_subset(example, atom_keys_subset)
    return {
        k: torch.as_tensor(v, device=device)
        for k, v in example.items()
        if isinstance(v, np.ndarray) and v.dtype != object
    }


def _ssm_state(
    model: torch.nn.Module, num_res: int, device: torch.device
) -> torch.Tensor:
    return model._ssm_state(num_res, device)


def _ssm_state_in_graph(
    model: torch.nn.Module, num_res: int, device: torch.device
) -> torch.Tensor:
    """``AlphaFold3._ssm_state`` as a CUDA graph can run it: the same truncated normal, drawn by inverse CDF.

    ``torch.nn.init.trunc_normal_`` resamples out-of-range entries in a loop that reads the device on the host
    (``mask.any()``), which a capture refuses. One uniform draw through ``erfinv`` is the same distribution (what the
    initialiser's first pass is); the replay draws fresh noise from the graph's Philox offset, as the eager step does.
    """
    spec = model.spec
    shape = [num_res, num_res, model.evoformer_pair_channel]
    if not (spec.ssm_random_init and not spec.trunk_single_track):
        return torch.zeros(shape, device=device, dtype=torch.float32)
    std = (2.0 / (5.0 * model.evoformer_pair_channel)) ** 0.5
    low = 0.5 * (1.0 + torch.erf(torch.tensor(-3.0 / 2**0.5)).item())
    high = 0.5 * (1.0 + torch.erf(torch.tensor(3.0 / 2**0.5)).item())
    out = torch.empty(shape, device=device, dtype=torch.float32).uniform_(
        2 * low - 1, 2 * high - 1
    )
    return out.erfinv_().mul_(std * 2**0.5).clamp_(-3 * std, 3 * std)


#: The distogram folds' trunk plan (one for every Boltz-family design model).  config ``design.hallucination.trunk_ckpt``: ``always`` checkpoints every
#: Pairformer block (the step runs each block's forward twice), ``never`` keeps every block's activations, ``auto`` (default) keeps
#: as many blocks' as fit ``activation_share`` of the free device memory (``trunk_kept_blocks``) and checkpoints the rest.
#: ``pair_only = false`` runs the single track too (a distogram reads the pair, which the single track never feeds).
#: ``saved_bytes_per_pair_entry`` (default 6000) is the saved activation bytes of one un-checkpointed pair-track block per pair entry
#: (L * L), measured on the Boltz-2 trunk (d_pair 128: 12.9 GiB for 64 blocks at L 192); ``activation_share`` (default 0.5) is the
#: share of the free device memory the kept activations may take.


def trunk_kept_blocks(
    num_res: int, blocks: int, free_bytes: int, passes: int = 1
) -> int:
    """How many of ``blocks`` pair-track blocks of a ``num_res``-token fold keep their activations for the backward (the others are
    checkpointed: their forward runs again in the backward) within ``activation_share`` of ``free_bytes``.
    """
    hallucination = get_config().design.hallucination
    per_block = (
        hallucination.saved_bytes_per_pair_entry * num_res * num_res * passes
    )  # a recycle pass keeps its own copy
    return int(
        max(0, min(blocks, hallucination.activation_share * free_bytes // per_block))
    )


def trunk_plan(
    model: torch.nn.Module, num_res: int, blocks: int, passes: int = 1
) -> tuple[int, bool]:
    """(the first this-many blocks keep their activations, the rest are checkpointed; run the pair track alone) of a distogram fold."""
    hallucination = get_config().design.hallucination
    pair_only = (
        hallucination.pair_only and not model.evoformer.spec.msa_single_from_recycle
    )
    if hallucination.trunk_ckpt in ("always", "never"):
        return (0 if hallucination.trunk_ckpt == "always" else blocks), pair_only
    return trunk_kept_blocks(
        num_res, blocks, torch.cuda.mem_get_info()[0], passes
    ), pair_only


def _native_af3_distogram_fold(
    model: torch.nn.Module,
    *,
    target_len: int,
    binder_len: int,
    fresh_batches: bool = False,
    sequence_inputs: bool = False,
    ragged_rows: int = 0,
) -> Callable[..., Any]:
    """Differentiable distogram predictor over FoldJet's native ``AlphaFold3``.

    ``sequence_inputs`` hands the designed sequence to the places the family reads a residue
    from -- the input embedder's residue type and MSA profile, and the MSA query row --
    **by value**, as Mosaic's ``set_binder_sequence`` does (Boltz-2's ``summed`` embedder
    has no target-feature slice to blend into, which is what the default branch writes).

    ``ragged_rows`` (a multiple; 0 = off): the trunk's pair blocks run on the real tokens rounded up to this multiple instead of the
    64-bucket the features are padded to (the pair is cut before the first block, zero-padded after the last; the padded tokens are
    masked either way, so the real block is the same). The engine TriMul's row-padded plane and the transition serve those rows.
    """
    from foldjet.data.features import dense_batch as feat_batch
    from foldjet.models.design.shared.readout import Prediction

    total_len = target_len + binder_len
    cached_batch: dict[int, Any] = {}

    @contextlib.contextmanager
    def sequence_hooks(soft_sequence: torch.Tensor) -> Iterator[None]:
        """Replace the binder's residue inputs by ``soft_sequence``'s rows, in the family's own layout."""
        import torch.nn.functional as F

        from foldjet.data.constants import residue_names

        classes = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
        first, last = target_len, total_len
        binder = soft_sequence[first:last]

        def put(rows: torch.Tensor, columns: int) -> torch.Tensor:
            """``rows`` with the binder's first ``columns`` replaced (rest of the binder's columns zeroed)."""
            new = F.pad(binder, (0, columns - binder.shape[-1])).to(rows.dtype)
            return torch.cat([rows[:first], new, rows[last:]], dim=0)

        def embedder(
            res_type: torch.Tensor, profile: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # profile = [31 classes | mean deletion]: the profile classes follow the residue type,
            # the deletion column is the featuriser's
            keep = profile[first:last, classes:]
            mixed = torch.cat(
                [
                    F.pad(binder, (0, classes - binder.shape[-1])).to(profile.dtype),
                    keep,
                ],
                dim=-1,
            )
            return put(res_type, classes), torch.cat(
                [profile[:first], mixed, profile[last:]], dim=0
            )

        def msa_rows(rows: torch.Tensor) -> torch.Tensor:
            width = (
                classes + 1
            )  # the residue classes of ``create_msa_feat`` and the mask class
            query = F.pad(binder, (0, width - binder.shape[-1])).to(rows.dtype)
            head = torch.cat(
                [rows[0, :first, :width], query, rows[0, last:, :width]], dim=0
            )
            row0 = torch.cat([head, rows[0, :, width:]], dim=-1)
            return torch.cat([row0[None], rows[1:]], dim=0)

        net = model
        net.input_embedder.foldjet_sequence = embedder
        net.evoformer.foldjet_msa_rows = msa_rows
        try:
            yield
        finally:
            net.input_embedder.foldjet_sequence = None
            net.evoformer.foldjet_msa_rows = None

    def fold(
        feats: dict[str, torch.Tensor],
        *,
        soft_sequence: torch.Tensor,
        num_recycles: int = 0,
    ) -> Prediction:
        if fresh_batches:
            # features built inside the step (a new dictionary per call): the batch is a view of them, not a cache entry
            batch_data = feat_batch.Batch.from_data_dict(feats)
        else:
            fid = id(feats)
            batch_data = cached_batch.get(fid)
            if batch_data is None:
                batch_data = feat_batch.Batch.from_data_dict(feats)
                if len(cached_batch) > 64:
                    cached_batch.clear()
                cached_batch[fid] = batch_data
        # Inject differentiable soft_sequence into token target_feat via straight-through
        model.num_recycles = num_recycles + 1
        hooks = (
            sequence_hooks(soft_sequence)
            if sequence_inputs
            else contextlib.nullcontext()
        )
        with (
            torch.set_grad_enabled(True),
            torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=model.activation_dtype == torch.bfloat16,
            ),
            hooks,
        ):
            target_feat, structure_feat = model.create_target_feat_embedding(batch_data)
            if sequence_inputs:
                seq_pad = target_feat
            else:
                # Blend differentiable sequence gradient onto the restype slice of target_feat
                width = min(soft_sequence.shape[-1], target_feat.shape[-1])
                seq_pad = target_feat.clone()
                seq_pad[:total_len, :width] = soft_sequence[:total_len, :width].to(
                    target_feat.dtype
                ) + (
                    target_feat[:total_len, :width]
                    - soft_sequence[:total_len, :width].detach().to(target_feat.dtype)
                )
            embeddings = {
                "pair": (_ssm_state_in_graph if fresh_batches else _ssm_state)(
                    model, batch_data.num_res, seq_pad.device
                ),
                "single": torch.zeros(
                    [batch_data.num_res, model.evoformer_seq_channel],
                    dtype=torch.float32,
                    device=seq_pad.device,
                ),
                "target_feat": seq_pad,
                "structure_target_feat": structure_feat,
            }
            passes = num_recycles + 1
            from torch.utils.checkpoint import checkpoint as _ckpt

            orig_blocks = list(model.evoformer.trunk_pairformer)
            try:
                kept, pair_only = trunk_plan(
                    model, batch_data.num_res, len(orig_blocks), passes
                )
                rows = -(-total_len // ragged_rows) * ragged_rows if ragged_rows else 0
                for index, blk in enumerate(orig_blocks):
                    orig_fwd = blk.forward

                    def _make_block(
                        fn: Any,
                        blk: Any = blk,
                        checkpointed: bool = index >= kept,
                        last: bool = index == len(orig_blocks) - 1,
                    ) -> Any:
                        def _wrapped(*a: Any, **kw: Any) -> Any:
                            ragged = (
                                bool(ragged_rows)
                                and len(a) >= 2
                                and not kw
                                and a[0].ndim == 4
                            )
                            if (
                                ragged and a[0].shape[1] > rows
                            ):  # the first block: the pair is cut to the real tokens
                                a = (a[0][:, :rows, :rows], *a[1:])
                            if (
                                ragged and a[1].shape[-1] > rows
                            ):  # every block is handed the full key mask
                                a = (a[0], a[1][..., :rows], *a[2:])
                            out = _run(*a, **kw)
                            if (
                                ragged
                                and last
                                and out.ndim == 4
                                and out.shape[1] == rows
                            ):
                                import torch.nn.functional as F

                                pad = batch_data.num_res - rows
                                out = F.pad(out, (0, 0, 0, pad, 0, pad))
                            return out

                        def _run(*a: Any, **kw: Any) -> Any:
                            if (
                                pair_only
                                and hasattr(blk, "pair_track")
                                and len(a) >= 2
                                and not kw
                            ):
                                # the distogram reads the pair, which the single track never feeds: run the pair track alone
                                # (the single stays what it was; nothing reads it)
                                pair = (
                                    _ckpt(blk.pair_track, *a[:2], use_reentrant=False)
                                    if checkpointed
                                    else blk.pair_track(*a[:2])
                                )
                                return (pair, *a[2:3]) if len(a) > 2 else pair
                            if not checkpointed:
                                return fn(*a, **kw)
                            if kw:
                                return _ckpt(
                                    lambda *x: fn(*x, **kw), *a, use_reentrant=False
                                )
                            return _ckpt(fn, *a, use_reentrant=False)

                        return _wrapped

                    blk.__dict__["_fj_orig_fwd"] = orig_fwd
                    blk.forward = _make_block(orig_fwd)
                for pass_idx in range(passes):
                    embeddings = model.evoformer(
                        batch=batch_data,
                        prev=embeddings,
                        target_feat=seq_pad,
                        first_pass=pass_idx == 0,
                        last_pass=pass_idx == passes - 1,
                        recycle_dropout=0.0,
                    )
            finally:
                for blk in orig_blocks:
                    orig = blk.__dict__.pop("_fj_orig_fwd", None)
                    if orig is not None:
                        blk.forward = orig
            half = model.distogram_head.half_logits(embeddings["pair"])
            logits = half + half.transpose(-2, -3)
            if logits.ndim == 4:
                logits = logits[0]
            return Prediction(distogram_logits=logits[:total_len, :total_len].float())

    return fold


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
    tight: bool = True,
) -> Setup:
    """BoltzDesign1 on FoldJet's native ``AlphaFold3`` + ``foldjet-engine`` (no boltz pkg)."""
    del ccd
    seq_entries, chains = _boltz_yaml_chains(target)
    return _boltz_distogram_setup(
        "boltzdesign1",
        seq_entries,
        chains,
        binder_length=binder_length,
        checkpoint=checkpoint,
        seed=seed,
        device=device,
        graph=graph,
        recycles=recycles,
        tight=tight,
    )


def _boltz_yaml_chains(target: Path) -> tuple[list[tuple[str, str]], list[str]]:
    """The protein chains of a Boltz yaml as ``(id, sequence)`` and every chain id it names."""
    import yaml

    data = yaml.safe_load(target.read_text())
    seq_entries: list[tuple[str, str]] = []
    chains: list[str] = []
    for entry in data["sequences"]:
        if "protein" in entry:
            p = entry["protein"]
            for cid in _ids(p["id"]):
                chains.append(cid)
                seq_entries.append((cid, str(p["sequence"])))
        else:
            kind = entry[next(iter(entry))]
            chains.extend(_ids(kind["id"]))
    return seq_entries, chains


def _boltz_distogram_setup(
    model_name: str,
    seq_entries: list[tuple[str, str]],
    chains: list[str],
    *,
    binder_length: int,
    checkpoint: Path,
    seed: int,
    device: torch.device,
    graph: bool,
    recycles: int,
    placeholder: str = "G",
    hotspot: torch.Tensor | None = None,
    residue_index: torch.Tensor | None = None,
    sequence_inputs: bool = False,
    bucket: int | None = None,
    activation: torch.dtype = torch.bfloat16,
    tight: bool = False,
) -> Setup:
    """A distogram hallucination over FoldJet's native Boltz-family ``AlphaFold3``.

    The one setup BoltzDesign1 and Mosaic share: the binder is the last chain, the model is
    the engine-connected dense network, and the predictor reads its distogram. What each
    model adds is its spec row (``model_name``), the residue its placeholder binder is
    featurised as, and whether the designed sequence reaches the family's residue inputs by
    value (``sequence_inputs``: see :func:`_native_af3_distogram_fold`).
    ``tight``: run the 16-row extent of an H100 (:func:`foldjet.models.design.shared.connector.boltz_extent`) instead of the 64 bucket, the granule-16 triangle attention and the D128
    row-padded triangle multiplication on for the capture (:func:`~foldjet.models.design.shared.connector.boltz_fine_kernels`; a graph run only); Mosaic and BoltzDesign1 (a multiple of 64 keeps the bucket: no rows to save).
    """
    from foldjet.models.design.hallucination.spec import AA_ALPHABET
    from foldjet.models.loading import load_checkpoint

    tag = {"boltzdesign1": "bd1"}.get(model_name, model_name)
    notes = [f"native FoldJet Boltz distogram, {recycles} recycles, engine trunk"]
    binder_id = _free_chain_id(chains)
    target_seq = "".join(s for _, s in seq_entries)
    seq_entries = [*seq_entries, (binder_id, placeholder * binder_length)]
    _mark(f"{tag}.yaml")

    from foldjet.models.design.shared import connector

    extent = (
        connector.boltz_extent(connector.BUCKET)
        if tight and graph and bucket is None
        else connector.BUCKET
    )
    n_tokens = len(target_seq) + binder_length
    if (
        extent != connector.BUCKET
        and -(-n_tokens // extent) * extent
        >= -(-n_tokens // connector.BUCKET) * connector.BUCKET
    ):
        extent = connector.BUCKET  # no rows saved (a multiple of 64): the 64-bucket kernels are the faster route there (the same extent: nothing to gain, and no second kernel set to capture)
    if extent != connector.BUCKET:
        bucket = extent
    feats = _native_featurise_chains(
        seq_entries, device=device, seed=seed, bucket=bucket
    )
    _mark(f"{tag}.featurised")
    aa_to_idx = {c: i for i, c in enumerate(AA_ALPHABET)}
    target_aatype = torch.tensor(
        [aa_to_idx.get(ch, 0) for ch in target_seq], dtype=torch.long, device=device
    )
    target_len = len(target_seq)

    model = load_checkpoint(
        "boltz2",
        checkpoint,
        backend="miniworld",
        device=device,
        dtype=activation,
        recycles=recycles + 1,
    )
    model.eval()
    _mark(f"{tag}.model_loaded")
    _say_engine_backends(
        model_name,
        "Boltz trunk on engine modules via FoldJet AlphaFold3; no Triton kernel is connected",
        model,
    )
    spec = dataclasses.replace(spec_for(model_name), num_recycles=recycles)
    stages = [s for s in spec.stages if s.kind != "semigreedy"]
    notes.append("native FoldJet model (zero boltz package dependency)")
    predict = _native_af3_distogram_fold(
        model,
        target_len=target_len,
        binder_len=binder_length,
        sequence_inputs=sequence_inputs,
    )
    loop = Hallucination(
        predict,
        feats,
        spec=spec,
        target_aatype=target_aatype,
        binder_len=binder_length,
        hotspot=hotspot,
        residue_index=residue_index,
        seed=seed,
        device=device,
        dtype=torch.float32,
    )
    scope = (
        (lambda: connector.boltz_fine_kernels(connector.BUCKET))
        if extent != connector.BUCKET
        else None
    )  # entered inside the capture
    return Setup(loop, stages, scope, None, None, graph, notes, keep=[model])


def mosaic_setup(
    *,
    target: Path,
    chain: str,
    binder_length: int,
    checkpoint: Path,
    seed: int,
    device: torch.device,
    graph: bool,
    hotspots: str | None = None,
    recycles: int = 0,
    activation: torch.dtype = torch.bfloat16,
    placeholder: str = "G",
) -> Setup:
    """Mosaic (escalante-bio) on FoldJet's native Boltz-2: the distogram objective, native APGM.

    ``target`` is a structure (PDB / mmCIF, chain ``chain``) or a Boltz yaml; the binder is
    featurised as ``G`` placeholders and takes the last chain. Mosaic's ``binder_features`` uses ``X``; through
    FoldJet's featuriser that gives a Boltz-2 trunk whose distogram is one constant for every binder pair
    (measured on PD-L1 + 60: E[d] = 9.619 A for all of them, logits of range 535, so the contact terms sit
    at 1e-11 and the sequence has no effect), which is why the placeholder is a real residue here.
    ``recycles`` is 0 for one trunk pass, ``design_recycling_steps = 1`` upstream.
    ``hotspots`` restricts the cross-chain contact term's target columns to those residues,
    as Mosaic's ``BinderTargetContact(epitope_idx=...)`` does.
    """
    if target.suffix.lower() in {".yaml", ".yml"}:
        seq_entries, chains = _boltz_yaml_chains(target)
        numbering = None
    else:
        atoms = read_chain(target, chain)
        seq_entries, chains = [(chain, str(atoms["sequence"]))], [chain]
        numbering = torch.as_tensor(atoms["residue_index"])
    mask = None
    if hotspots:
        if numbering is None:
            message = "--hotspots names residues by the structure's numbering; give a PDB/mmCIF target"
            raise ValueError(message)
        mask = _hotspot_mask(hotspots, numbering, device)
    return _boltz_distogram_setup(
        "mosaic",
        seq_entries,
        chains,
        binder_length=binder_length,
        checkpoint=checkpoint,
        seed=seed,
        device=device,
        graph=graph,
        recycles=recycles,
        placeholder=placeholder,
        hotspot=mask,
        sequence_inputs=True,
        activation=activation,
        tight=True,
    )


def _ids(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def _free_chain_id(taken: list[str]) -> str:
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if letter not in taken:
            return letter
    message = "no free chain id for the binder"
    raise ValueError(message)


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
    """ef2inv on FoldJet's native ESMFold2 + vendored ESM-C (zero ``esm`` package)."""
    from foldjet.models.design.hallucination import ef2inv
    from foldjet.models.design.hallucination.spec import AA_ALPHABET
    from foldjet.models.loading import load_checkpoint

    del ccd
    notes = [
        f"{len(models)} native FoldJet ESMFold2 replicate(s), engine trunk (zero esm pkg)"
    ]
    chain_data = read_chain(target, chain)
    target_sequence = str(chain_data["sequence"])
    target_len = len(target_sequence)
    on_device = (
        graph and len(models) == 1 and esmc is not None
    )  # one CUDA graph over the whole step (ef2inv_device)
    complex_ = None

    nets = []
    folds = []
    lm = None
    if esmc is not None:
        # the released weights through the native loader (`from_pretrained(path)` leaves every `esmc.*` key at random init)
        from foldjet.models.modules.language_model import load_esmc_masked_lm

        lm = load_esmc_masked_lm(str(esmc), device=device, dtype=torch.bfloat16)
        _mark("ef2.esmc_loaded")

    for path in models:
        net = load_checkpoint(
            "esmfold2-fast",
            path,
            backend="miniworld",
            device=device,
            dtype=torch.bfloat16,
            recycles=2,
        )
        net.eval().requires_grad_(False)
        nets.append(net)
        folds.append(
            _native_af3_distogram_fold(
                net,
                target_len=target_len,
                binder_len=binder_length,
                fresh_batches=on_device,
                ragged_rows=int(get_config().design.hallucination.ragged_rows),
            )
        )
        _mark(f"ef2.model{len(nets)}_loaded")

    state = {"model": 0}
    cache: dict[str, dict[str, torch.Tensor]] = {}
    lm_cache: dict[str, Any] = {}  # the ESM-C tower and the shim, loaded once
    if lm is not None:
        # the folding tower and the masked LM are the same release: build the tower on
        # the LM's storage instead of reading 12.7 GB twice
        from foldjet.models import checkpoints
        from foldjet.models.design.generation.driver import switched_off
        from foldjet.models.io.language import _install_plan
        from foldjet.models.modules import language_model as _lm_mod

        try:
            same = _lm_mod.same_esmc_weights(esmc, checkpoints.resolve("esmc-6b"))
        except (OSError, FileNotFoundError, ValueError):
            same = False
        if same and not switched_off("esmcshare"):
            lm_cache["tower"] = _install_plan(
                _lm_mod.load_esmc_sharing(lm, esmc, device, torch.bfloat16),
                getattr(nets[0], "foldjet_backend_plan", None),
                device,
            )
            notes.append(
                "ESM-C tower shares the masked LM's weights (one read, one copy)"
            )
        _mark("ef2.esmc_shared")
    letters = np.array(list(AA_ALPHABET))

    def features(binder: str) -> dict[str, torch.Tensor]:
        got = cache.get(binder)
        if got is None:
            family = getattr(nets[0], "spec", None)
            got = _native_featurise_chains(
                [("A", target_sequence), ("B", binder)],
                device=device,
                seed=seed,
                spec=family,
            )
            # ESMFold2 folds from ESM-C's pair read through the release's shim (`<model>.lm.npz` beside the blob); a fold
            # without it is refused by the model. The pair is the one of the current (argmax) binder sequence.
            language_model = getattr(
                getattr(nets[0], "spec", None), "language_model", None
            )
            if language_model is not None:
                from foldjet.models.io.dense_atoms import (
                    _language_features,
                )

                got.update(
                    _language_features(
                        language_model,
                        models[0],
                        got,
                        torch.bfloat16,
                        lm_cache,
                        getattr(nets[0], "foldjet_backend_plan", None),
                    )
                )
            if len(cache) > 4096:
                cache.clear()
            cache[binder] = got
        return got

    def fold(feats: Any, *, soft_sequence: torch.Tensor, num_recycles: int = 1) -> Any:
        del feats
        indices = soft_sequence[target_len:].argmax(-1).cpu().numpy()
        binder = "".join(letters[indices])
        return folds[state["model"]](
            features(binder), soft_sequence=soft_sequence, num_recycles=num_recycles
        )

    if on_device:
        # the binder's features and ESM-C pair from the device argmax: no host read, no host featurisation, one CUDA graph
        from foldjet.models.design.hallucination.ef2inv_device import (
            DeviceComplex,
        )
        from foldjet.models.io import language

        complex_ = DeviceComplex(
            target_sequence=target_sequence,
            binder_length=binder_length,
            letters=AA_ALPHABET,
            featurise=lambda chains: _native_featurise_chains(
                chains,
                device=device,
                seed=seed,
                spec=getattr(nets[0], "spec", None),
            ),
            device=device,
        )
        shim, tower = language.pair_components(
            "esmc",
            models[0],
            device=device,
            dtype=torch.bfloat16,
            cache=lm_cache,
            plan=getattr(nets[0], "foldjet_backend_plan", None),
        )
        _mark("ef2.device_features")

        def fold(
            feats: Any, *, soft_sequence: torch.Tensor, num_recycles: int = 1
        ) -> Any:
            del feats
            index = soft_sequence[target_len:].detach().argmax(-1)
            on_device_feats = complex_.features(index)
            pair = (
                extra_grad.take_pair(torch.bfloat16) if extra_grad is not None else None
            )
            on_device_feats["lm_pair"] = (
                pair
                if pair is not None
                else complex_.lm_pair(
                    index, tower=tower, shim=shim, dtype=torch.bfloat16
                )
            )
            return folds[0](
                on_device_feats, soft_sequence=soft_sequence, num_recycles=num_recycles
            )

        notes.append(
            "whole step is one CUDA graph: binder features and ESM-C pair built on the device from the argmax (ef2inv_device)"
        )
    _say_engine_backends(
        "ef2inv",
        "ESMFold2 trunk and ESM-C tower on engine modules; no Triton kernel is connected",
        nets[0],
        lm_cache.get("tower"),
    )

    def select(chosen: list[int]) -> None:
        state["model"] = chosen[0]

    # the release carries its own distogram edges (`distogram_head.breaks`: bins - 1 of them); the registry's esmfold2-fast has 64
    # bins, not the 128 of the experimental release the spec's ESMFOLD2_BINS describe, so the bins are read off the head
    head = nets[0].distogram_head
    breaks = head.breaks.detach().float().cpu()
    bins = spec_for("ef2inv").bins
    if int(breaks.numel()) + 1 != bins.bins:
        first, last = float(breaks[0]), float(breaks[-1])
        if not torch.allclose(
            breaks, torch.linspace(first, last, int(breaks.numel())), atol=1e-3
        ):
            msg = "the distogram head's edges are not evenly spaced; ef2inv's bin ladder does not describe them"
            raise ValueError(msg)
        bins = dataclasses.replace(
            bins, bins=int(breaks.numel()) + 1, first=first, last=last, above=last + 5.0
        )
        notes.append(
            f"distogram head: {bins.bins} bins {first:.2f}-{last:.2f} A (read off the checkpoint)"
        )
    spec = dataclasses.replace(
        spec_for("ef2inv"),
        bins=bins,
        model_count=len(models),
        num_models=1,
        sample_models=len(models) > 1,
    )
    extra_grad = ef2inv.pseudo_perplexity_gradient(lm) if lm is not None else None
    if (
        extra_grad is not None
        and complex_ is not None
        and not switched_off("ef2jointlm")
    ):
        extra_grad.attach(tower, complex_, shim)
    loop = Hallucination(
        fold,
        {},
        spec=spec,
        target_aatype=torch.as_tensor(chain_data["aatype"], device=device),
        binder_len=binder_length,
        seed=seed,
        device=device,
        dtype=torch.float32,
        extra_gradients=extra_grad,
        select_models=select,
        frozen_weights=on_device
        and len(models) == 1
        and not switched_off("ef2staticw"),
    )
    return Setup(
        loop,
        list(spec.stages),
        None,
        None,
        target_sequence,
        on_device,  # the host-featurised step (--no-graph) builds features and the binder's ESM-C pair on the host: eager only
        notes,
        keep=[nets, lm, complex_] if on_device else [nets, lm],
    )


def _say_engine_backends(
    model: str, detail: str, net: torch.nn.Module, tower: torch.nn.Module | None = None
) -> None:
    """Print the unified backend line (design/report.py): the engine module classes of the folding network (and ESM-C tower), by backend."""
    from foldjet.models.design.shared import report

    counts: dict[str, dict[str, int]] = {}

    def add(modules: Any) -> None:
        for entry in modules.values():
            per = counts.setdefault(str(entry["op"]), {})
            per[str(entry["backend"])] = per.get(str(entry["backend"]), 0) + 1

    add(
        getattr(net, "foldjet_load_report", {})
        .get("engine_backends", {})
        .get("modules", {})
    )
    if tower is not None:
        add(getattr(tower, "foldjet_engine_report", {}))
    modules = {
        op: ", ".join(f"{b} x{n}" for b, n in sorted(per.items()))
        for op, per in sorted(counts.items())
    }
    report.say_backends(model, modules, detail=detail)


def _unwrap_checkpoints(model: torch.nn.Module) -> int:
    """Take fairscale's activation checkpointing off a model; return how many modules.

    Boltz-1's checkpoint stores ``activation_checkpointing=True`` in its trunk's
    arguments, and fairscale's ``checkpoint_wrapper`` then replaces such a module's
    ``forward`` with ``functools.partial(_checkpointed_forward, ...)``. The loop's step is
    ``torch.autograd.grad``, which a fairscale-checkpointed block refuses outright, and
    at design lengths the memory it saves is not needed here: the instance attribute is
    deleted and the class's own ``forward`` runs.
    """
    import functools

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


class ValidationFold:
    """The held-out refolds as CUDA graphs: one per shape, replayed per set.

    The validation stage folds every redesigned candidate on every held-out
    parameter set (and, when ``Unbound_Binder_pLDDT`` is asked for, the binder by
    itself as well). Eagerly that is the whole trunk launched from the host each
    time, at a shape the design step's own capture does not serve: measured on an
    H100 (hPDL1, binder 60, two held-out sets) **24.7 s of a 24.9 s stage at 25 %
    utilisation**, against 99 % in the design loop.

    Within one campaign both shapes are fixed -- the complex is the design's own
    features and the binder's length does not change -- so each is captured once
    and replayed. The only input that varies is the candidate's one-hot sequence,
    which lives in a static buffer the caller copies into; the parameter set is
    drawn by one flat-bank copy into the module's live storage *before* the replay,
    exactly as the design step draws its own
    (:class:`~foldjet.models.design.models.af2.model.AF2FlatBank`), and the capture is taken
    under the engine's ``mutable_weights`` so a replay rebuilds its weight packs.

    The outputs are the graph's own memory, so every replay's values are cloned
    before they are handed over: the stage keeps one
    :class:`~foldjet.models.design.hallucination.validate.Prediction` per set and compares
    them after the last one. A capture that is refused falls back to the eager fold
    for that shape, so the stage always runs.
    """

    def __init__(
        self,
        model: Any,
        bank: Any,
        *,
        feats: Mapping[str, torch.Tensor],
        target_onehot: torch.Tensor,
        letters: str,
        width: int,
        device: torch.device,
        graph: bool = True,
        blank: Callable[[int], Mapping[str, torch.Tensor]] | None = None,
    ) -> None:
        """Hold what a refold needs; the graphs themselves are captured on first use."""
        self.model = model
        self.bank = bank
        self.feats = feats
        self.target_onehot = target_onehot
        self.letters = letters
        self.width = width
        self.device = device
        self.graph = graph and device.type == "cuda"
        self.binder_len = int(feats["seq_mask"].shape[0]) - int(target_onehot.shape[0])
        #: ``alone -> (graph, outputs, input buffer)``; ``None`` = refused capture.
        self.captured: dict[bool, Any] = {}
        #: seconds spent capturing (once per shape) and replaying, so a run can say
        #: which of the two a validation stage's wall is
        self.seconds: dict[str, float] = {}
        self._build_blank = blank
        self._blank: dict[int, Mapping[str, torch.Tensor]] = {}

    def one_hot(self, sequence: str) -> torch.Tensor:
        """Turn ``sequence`` into ``[L, width]`` one-hot rows in the spec's alphabet."""
        index = torch.tensor(
            [self.letters.index(a) for a in sequence], device=self.device
        )
        return torch.nn.functional.one_hot(index, self.width).float()

    def blank(self, length: int) -> Mapping[str, torch.Tensor]:
        """Build the all-blank features of one chain of ``length`` (once per length)."""
        if length not in self._blank:
            build = self._build_blank
            if build is None:
                from foldjet.models.design.models.af2 import blank_features

                def build(size: int) -> Mapping[str, torch.Tensor]:
                    return blank_features([size], device=self.device)

            self._blank[length] = build(length)
        return self._blank[length]

    def _forward(
        self, binder: torch.Tensor, *, alone: bool, recycles: int
    ) -> dict[str, Any]:
        """One refold of ``binder``; the tensors are the model's own, not copies."""
        with torch.no_grad():
            if alone:
                out = self.model(
                    self.blank(int(binder.shape[0])),
                    soft_sequence=binder,
                    hard_sequence=binder,
                    num_recycles=recycles,
                )
                pae = out.pae
            else:
                full = torch.cat([self.target_onehot, binder])
                out = self.model(
                    self.feats,
                    soft_sequence=full,
                    hard_sequence=full,
                    num_recycles=recycles,
                )
                # upstream's metrics['pae'] is the symmetrised one
                pae = (out.pae + out.pae.T) / 2
        return {
            "positions": out.positions,
            "atom_mask": out.atom_mask.float(),
            "plddt": out.plddt,
            "pae": pae,
            # pTM and i-pTM stay tensors here: reading them as Python floats is a
            # device-to-host copy, which a capture refuses
            "ptm": out.ptm,
            "iptm": out.iptm,
        }

    def prewarm(self, *, recycles: int, unbound: bool) -> None:
        """Capture the shapes the stage will replay, before the designs start.

        A capture is warm-up plus the capture itself, and on an H100 the two refold
        shapes cost about 6 s of mostly host work. Taken on the first candidate that
        is 6 s of a validation stage that otherwise runs at the design loop's own
        utilisation, and it lands inside the measured window; taken here it sits with
        the weight loading and the design step's own capture, before the run proper.
        ``unbound``: whether the stage will ask for the binder by itself (the
        ``Unbound_Binder_pLDDT`` filter).
        """
        for alone in (False, True) if unbound else (False,):
            if self.graph and alone not in self.captured:
                self._capture(alone=alone, recycles=recycles)

    def _capture(self, *, alone: bool, recycles: int) -> Any:
        """Capture this shape, or remember that it was refused."""
        from foldjet.models.design.shared.graphs import capture_step

        started = time.perf_counter()
        buffer = torch.zeros(self.binder_len, self.width, device=self.device)
        around = None
        if len(getattr(self.bank, "banks", ())) > 1:
            from foldjet_engine.capture import mutable_weights

            around = mutable_weights()
        try:
            graph, out = capture_step(
                lambda: self._forward(buffer, alone=alone, recycles=recycles),
                warmup=1,
                around=around,
                static=None,  # the binder buffer changes between replays
            )
        except Exception:  # noqa: BLE001 - any refusal leaves the eager fold in place
            self.captured[alone] = None
            self.seconds["capture"] = self.seconds.get("capture", 0.0) + (
                time.perf_counter() - started
            )
            return None
        self.captured[alone] = (graph, out, buffer)
        self.seconds["capture"] = self.seconds.get("capture", 0.0) + (
            time.perf_counter() - started
        )
        return self.captured[alone]

    def __call__(
        self,
        sequence: str,
        alone: bool,
        index: int,
        recycles: int,
    ) -> Any:
        """Fold ``sequence`` on held-out set ``index``, into its own tensors."""
        from foldjet.models.design.hallucination import validate

        with phase("validate.swap"):
            self.bank.activate(index)
        binder = self.one_hot(
            sequence if alone else sequence[self.target_onehot.shape[0] :]
        )
        held = self.captured.get(alone, False)
        if held is False and self.graph:
            with phase("validate.capture"):
                held = self._capture(alone=alone, recycles=recycles)
        if held:
            graph, out, buffer = held
            with phase("validate.replay"):
                buffer.copy_(binder)
                graph.replay()
            values = {
                key: (value.clone() if torch.is_tensor(value) else value)
                for key, value in out.items()
            }
        else:
            values = self._forward(binder, alone=alone, recycles=recycles)
        return validate.Prediction(
            values["positions"],
            values["atom_mask"],
            values["plddt"],
            values["pae"],
            float(values["ptm"]),
            float(values["iptm"]),
        )


def bindcraft2_validator(
    setup: Setup,
    *,
    mpnn: Path,
    validation: list[Path],
    settings: Path | None,
    out: Path | None,
    device: torch.device,
    mpnn_backend: str | None = None,
) -> Any:
    """BindCraft2's validation stage for ``setup``'s target: ProteinMPNN redesign, held-out refolds, filters.

    ``mpnn`` is one of BindCraft2's MPNN variants (``weights_negative/v_48_020.npz``),
    ``validation`` the AlphaFold-Multimer parameter sets the design did not use. The
    refolds run on a model of their own (the design's parameters live in the captured
    step's storage and are not to be swapped), connected to the engine like the design's.
    """
    from foldjet.models.design.hallucination import validate
    from foldjet.models.design.models.af2 import AF2FlatBank, AF2Multimer
    from foldjet.models.design.models.af2 import connect as af2_connect

    loaded = bc2.load_settings(settings)
    loop = setup.loop
    backend = mpnn_backend or _mpnn_backend(device)
    net = validate.load_mpnn(mpnn, backend=backend, device=device)
    model = AF2Multimer.from_released_params(
        validation[0],
        _model_name(validation[0]),
        mask_template_interchain=True,
        stop_rot_gradient=False,
    ).to(device)
    sets = [{k: v.detach().clone() for k, v in model.af.state_dict().items()}]
    for extra in validation[1:]:
        other = AF2Multimer.from_released_params(extra, _model_name(extra))
        sets.append(
            {k: v.detach().clone().to(device) for k, v in other.af.state_dict().items()}
        )
        del other
    model.set_activation_checkpointing(None)
    # the held-out sets live in one flat bank, so drawing one is a single copy into the
    # module's live storage and a captured refold can replay under whichever was drawn;
    # as in `bindcraft_setup`, the bank is built BEFORE `connect` takes its views
    bank = AF2FlatBank(model, sets, [_model_name(p) for p in validation])
    del sets
    ctx = af2_connect(model, backend="auto")
    ctx.__enter__()
    setup.keep.append(ctx)
    fold = ValidationFold(
        model,
        bank,
        feats=loop.feats,
        target_onehot=loop.target_onehot,
        letters=loop.spec.alphabet,
        width=loop.spec.width,
        device=device,
        graph=setup.graph_ok,
    )

    omit = "".join(a for a, w in (loaded.get("aa_bias") or {}).items() if float(w) <= 0)
    return validate.Validator(net, fold, len(validation), loaded, out, omit="X" + omit)


def _mpnn_backend(device: torch.device) -> str:
    """See :func:`foldjet.models.design.shared.mpnn_backend.mpnn_backend`."""
    return mpnn_backend(device)


class _Announce:
    """A connector context that says what was connected once it has been entered."""

    def __init__(self, ctx: Any, announce: Callable[[], None]) -> None:
        self._ctx = ctx
        self._announce = announce

    def __enter__(self) -> Any:
        parts = self._ctx.__enter__()
        self._announce()
        return parts

    def __exit__(self, *exc: object) -> Any:
        return self._ctx.__exit__(*exc)
