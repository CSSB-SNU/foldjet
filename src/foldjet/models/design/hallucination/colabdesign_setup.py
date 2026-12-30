"""ColabDesign's four protocols over the native AlphaFold2-Multimer: structure in, ``Setup`` out.

This is ``prep_fixbb`` / ``prep_hallucination`` / ``prep_binder`` / ``prep_partial``
(``colabdesign/af/prep.py``) for the one loop the other hallucination models run: it reads
the structure, builds the multimer feature dictionary, the :class:`Protocol` (chains, native
backbone, fixed positions) and the spec/schedule of :mod:`foldjet.models.design.hallucination.colabdesign`,
and hands the AlphaFold2 network the BindCraft setup already loads
(:func:`foldjet.models.design.hallucination.targets.load_af2`, ``finish_af2``).

Everything the structure reader has to reproduce is upstream's, including its quirks: a
residue is kept only if its N atom has coordinates (``ignore_missing``), a missing CB is
rebuilt from N, CA and C, the chains of a structure are numbered by their own residue
numbers with a gap of 50 after each, and the copies of an oligomer start 50 after the last
residue index of the one before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from foldjet.models.design.hallucination import colabdesign as cd
from foldjet.models.design.hallucination.loop import Hallucination
from foldjet.models.design.hallucination.targets import finish_af2, load_af2, read_chain

if TYPE_CHECKING:
    from pathlib import Path

    from foldjet.models.design.hallucination.targets import Setup

__all__ = ["colabdesign_setup", "prep_pdb", "prep_pos"]

#: atom37 columns of N, CA, C and CB.
_N, _CA, _C, _CB = 0, 1, 2, 3
#: ColabDesign's gap between chains and between the copies of an oligomer.
_GAP = 50


def _cb_from_backbone(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``_np_get_cb``: the ideal CB position from N, CA and C."""
    b = ca - n
    c_ = c - ca
    a = np.cross(b, c_)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c_ + ca


def prep_pdb(path: Path, chains: list[str]) -> dict[str, Any]:
    """``prep_pdb(ignore_missing=True)``: atom37 arrays of the chains, concatenated.

    Returns ``aatype``, ``positions``, ``mask``, ``residue_index`` (the chain's own numbers
    plus ``last``, where ``last`` is 50 past the previous chain's last index), and
    ``idx`` = ``{"residue", "chain"}`` -- the *original* numbers and chain ids
    :func:`prep_pos` resolves positions against.
    """
    aatype, positions, masks, residue, chain_of, lengths, numbering = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    last = 0
    for chain in chains:
        data = read_chain(path, chain)
        keep = np.asarray(data["mask"])[:, _N] == 1
        p = np.asarray(data["positions"], np.float32)[keep]
        m = np.asarray(data["mask"], np.float32)[keep]
        # add_cb: a missing CB (glycine) is rebuilt from the backbone
        cb = _cb_from_backbone(p[:, _N], p[:, _CA], p[:, _C])
        have = m[:, _CB] > 0
        p[:, _CB] = np.where(have[:, None], p[:, _CB], cb)
        m[:, _CB] = ((m[:, _CB] + np.prod(m[:, [_N, _CA, _C]], axis=1)) > 0).astype(
            np.float32
        )
        number = np.asarray(data["residue_index"], np.int64)[keep]
        aatype.append(np.asarray(data["aatype"], np.int64)[keep])
        positions.append(p)
        masks.append(m)
        residue.append(number)
        chain_of.extend([chain] * len(number))
        numbering.append(number + last)
        lengths.append(len(number))
        last = int(numbering[-1][-1]) + _GAP
    return {
        "aatype": np.concatenate(aatype),
        "positions": np.concatenate(positions),
        "mask": np.concatenate(masks),
        "residue_index": np.concatenate(numbering),
        "lengths": lengths,
        "idx": {"residue": np.concatenate(residue), "chain": np.asarray(chain_of)},
    }


def prep_pos(spec: str, idx: dict[str, np.ndarray]) -> np.ndarray:
    """``prep_pos``: ``"1,3-4,A10-15,B"`` -> row numbers of those residues.

    A bare number belongs to the first chain; a letter alone is the whole chain.
    """
    residue, chain = idx["residue"], idx["chain"]
    out: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        if lo.isalpha() and not hi:
            found = np.where(chain == lo)[0]
            if not len(found):
                msg = f"chain {lo} not found"
                raise ValueError(msg)
            out.extend(int(i) for i in found)
            continue
        if lo[0].isalpha():
            c, first = lo[0], int(lo[1:])
        else:
            c, first = str(chain[0]), int(lo)
        last = first if not hi else int(hi[1:] if hi[0].isalpha() else hi)
        for number in range(first, last + 1):
            found = np.where((residue == number) & (chain == c))[0]
            if len(found) != 1:
                msg = f"position {number} of chain {c} not found"
                raise ValueError(msg)
            out.append(int(found[0]))
    return np.asarray(out, np.int64)


def _repeat_idx(idx: np.ndarray, copies: int, offset: int = _GAP) -> np.ndarray:
    shift = np.repeat(np.cumsum([0] + [int(idx[-1]) + offset] * (copies - 1)), len(idx))
    return np.tile(idx, copies) + shift


def _repeat_pos(pos: np.ndarray, copies: int, length: int) -> np.ndarray:
    return (
        np.repeat(pos, copies).reshape(-1, copies) + np.arange(copies) * length
    ).T.flatten()


def _complex(
    lengths: list[int], entities: list[int], residue_index: np.ndarray, device: Any
) -> dict[str, Any]:
    from foldjet.models.design.models.af2.features import blank_features

    feats = blank_features(lengths, entity_ids=entities, device=device)
    feats["residue_index"] = torch.as_tensor(
        residue_index, dtype=torch.long, device=device
    )
    return feats


def _templates(
    feats: dict[str, Any],
    rows: np.ndarray,
    batch: dict[str, np.ndarray],
    *,
    rm_seq: bool,
    rm_sc: bool,
    device: Any,
) -> None:
    """Hand the native backbone to the template embedder at ``rows`` (``use_templates``)."""
    pos = torch.as_tensor(batch["positions"], device=device)
    mask = torch.as_tensor(batch["mask"], device=device)
    aatype = torch.as_tensor(batch["aatype"], dtype=torch.long, device=device)
    index = torch.as_tensor(rows, dtype=torch.long, device=device)
    if rm_sc:
        mask = mask.clone()
        mask[:, 5:] = 0
    feats["template_all_atom_positions"][0, index] = pos
    feats["template_all_atom_mask"][0, index] = mask
    feats["template_aatype"][0, index] = (
        torch.full_like(aatype, 21) if rm_seq else aatype
    )


def colabdesign_setup(
    *,
    protocol: str,
    target: Path | None,
    chain: str | None,
    length: int,
    params: list[Path],
    seed: int,
    device: torch.device,
    graph: bool,
    schedule: str = "design_3stage",
    iters: tuple[int, ...] | None = None,
    tries: int = 10,
    copies: int = 1,
    repeat: bool = False,
    homooligomer: bool = False,
    binder_chain: str | None = None,
    hotspots: str | None = None,
    pos: str | None = None,
    fix_pos: str | None = None,
    fix_seq: bool = False,
    use_templates: bool = False,
    rm_template_seq: bool = True,
    rm_template_sc: bool = True,
    omit: str = "",
    optimizer: str = "sgd",
    learning_rate: float = 0.1,
    recycles: int = 0,
    num_models: int = 1,
    dropout: bool = True,
    weights: dict[str, float] | None = None,
    length_bucket: int = 0,
    force_checkpointing: bool = False,
) -> Setup:
    """One ColabDesign protocol over AlphaFold2-Multimer on the engine.

    ``length`` is the hallucinated length (``hallucination``/``partial`` total, ``binder``
    binder). ``chain`` is the structure's chain (``"A"``, or ``"A,B"``) -- the target
    for ``binder``. ``pos`` / ``fix_pos`` / ``hotspots`` are ColabDesign's position
    strings. ``weights`` overrides the protocol's loss weights; ``omit`` is ``rm_aa``.
    """
    from foldjet.models.design.models.af2 import binder_features

    if protocol not in cd.PROTOCOLS:
        msg = f"unknown protocol {protocol!r}; expected one of {cd.PROTOCOLS}"
        raise ValueError(msg)
    if protocol in {"fixbb", "partial", "binder"} and target is None:
        msg = f"the {protocol} protocol needs --target (a structure)"
        raise ValueError(msg)
    many = len(params) > 1
    notes = [
        f"{len(params)} AlphaFold parameter set(s)"
        + (
            ", one drawn per step and swapped into the captured step's storage"
            if many
            else ""
        )
    ]
    redesign = protocol == "binder" and binder_chain is not None
    chains = [c for c in (chain or "A").split(",") if c]
    if protocol == "binder":
        chains = chains + ([binder_chain] if redesign else [])
    pdb = prep_pdb(target, chains) if target is not None else None

    batch: dict[str, Any] | None = None
    sup_rows: np.ndarray | None = None
    fix_rows = fix_one = wt = None
    entities: list[int]
    target_aatype = torch.zeros(0, dtype=torch.long)
    target_sequence = ""
    hotspot = None
    design_len = length
    lengths: list[int]

    if protocol == "binder":
        n_target = sum(pdb["lengths"][: len(chains) - (1 if redesign else 0)])
        target_aatype = torch.as_tensor(pdb["aatype"][:n_target])
        design_len = pdb["lengths"][-1] if redesign else length
        lengths = [n_target, design_len]
        entities = [0, 1]
        residue_index = pdb["residue_index"]
        if not redesign:
            residue_index = np.append(
                residue_index, residue_index[-1] + np.arange(design_len) + _GAP
            )
        else:
            batch = {k: pdb[k] for k in ("aatype", "positions", "mask")}
            wt = torch.as_tensor(pdb["aatype"][n_target:], device=device)
        if hotspots:
            hotspot = torch.as_tensor(prep_pos(hotspots, pdb["idx"]), device=device)
        from foldjet.models.design.hallucination.spec import AA_ALPHABET

        target_sequence = "".join(AA_ALPHABET[i] for i in pdb["aatype"][:n_target])
        feats = binder_features(
            target_aatype=target_aatype,
            target_all_atom_positions=torch.as_tensor(pdb["positions"][:n_target]),
            target_all_atom_mask=torch.as_tensor(pdb["mask"][:n_target]),
            binder_length=design_len,
            target_residue_index=torch.as_tensor(pdb["residue_index"][:n_target]),
            device=device,
        )
        feats["residue_index"] = torch.as_tensor(residue_index, device=device)
        total = n_target + design_len
        asym = np.concatenate([np.zeros(n_target), np.ones(design_len)])
    else:
        if copies == 1 and homooligomer and pdb is not None:
            copies = len(chains)
        if (
            copies > 1
            and protocol in {"fixbb", "partial"}
            and not (repeat or homooligomer)
        ):
            msg = f"{protocol} with copies > 1 needs --homooligomer or --repeat"
            raise ValueError(msg)
        oligomer = copies > 1 and not repeat
        if protocol == "hallucination":
            homooligomer = oligomer
        if protocol == "fixbb":
            design_len = int(sum(pdb["lengths"]))
            residue_index = pdb["residue_index"]
            batch = {k: pdb[k] for k in ("aatype", "positions", "mask")}
            fixed = prep_pos(fix_pos, pdb["idx"]) if fix_pos else None
            if copies > 1:
                if repeat or homooligomer:
                    design_len //= copies
                    if fixed is not None:
                        fixed = fixed[fixed < design_len]
                if oligomer:
                    residue_index = _repeat_idx(residue_index[:design_len], copies)
                    lengths = [design_len] * copies
                else:
                    lengths = [design_len * copies]
            else:
                lengths = list(pdb["lengths"])
            wt_all = torch.as_tensor(pdb["aatype"][:design_len], device=device)
            wt = wt_all
            if fixed is not None and len(fixed):
                fix_rows = torch.as_tensor(fixed, device=device)
                fix_one = torch.nn.functional.one_hot(wt_all[fix_rows], 20).float()
            target_sequence = ""
        elif protocol == "hallucination":
            lengths = [length * copies] if repeat else [length] * copies
            residue_index = (
                _repeat_idx(np.arange(length), copies, 1 if repeat else _GAP)
                if copies > 1
                else np.arange(length)
            )
        else:  # partial
            pdb_len = int(sum(pdb["lengths"]))
            design_len = length or pdb_len
            positions = (
                prep_pos(pos, pdb["idx"]) if pos else np.arange(pdb_len, dtype=np.int64)
            )
            residue_index = np.arange(design_len)
            lengths = [design_len]
            full_pos = positions
            if copies > 1 and (repeat or homooligomer):
                design_len //= copies
                pdb_len //= copies
                positions = positions[positions < pdb_len]
                full_pos = _repeat_pos(positions, copies, pdb_len)
                residue_index = np.arange(design_len)
            if copies > 1:
                if repeat:
                    lengths = [design_len * copies]
                else:
                    lengths = [design_len] * copies
                    residue_index = _repeat_idx(np.arange(design_len), copies)
            batch = {k: pdb[k][full_pos] for k in ("aatype", "positions", "mask")}
            wt = torch.as_tensor(pdb["aatype"][positions], device=device)
            sub_fix: list[int] = []
            if fix_seq:
                sub_fix = list(range(len(positions)))
            elif fix_pos:
                listed = positions.tolist()
                for i in prep_pos(fix_pos, pdb["idx"]):
                    if int(i) in listed:
                        sub_fix.append(listed.index(int(i)))
            if sub_fix:
                fix_rows = torch.as_tensor(positions[sub_fix], device=device)
                fix_one = torch.nn.functional.one_hot(wt[sub_fix], 20).float()
            sup_rows = full_pos
        entities = (
            [0] * len(lengths)
            if (homooligomer or protocol == "hallucination")
            else list(range(len(lengths)))
        )
        feats = _complex(lengths, entities, residue_index, device)
        total = int(sum(lengths))
        asym = np.concatenate([np.full(n, i) for i, n in enumerate(lengths)])
        if use_templates and batch is not None:
            rows = sup_rows if sup_rows is not None else np.arange(total)
            _templates(
                feats,
                rows,
                batch,
                rm_seq=rm_template_seq,
                rm_sc=rm_template_sc,
                device=device,
            )

    spec = cd.colabdesign_spec(
        protocol,
        copies=copies,
        redesign=redesign,
        repeat=repeat,
        weights=weights,
        omit=omit,
        optimiser=optimizer,
        learning_rate=learning_rate,
        num_recycles=recycles,
        model_count=len(params),
        num_models=min(num_models, len(params)),
        sample_models=many and num_models < len(params),
        stage_dropout=dropout,
    )
    stages = cd.schedule(
        schedule, iters=iters, tries=tries, models=len(params), dropout=dropout
    )
    model, select = load_af2(params, spec, device)
    proto = cd.Protocol(
        name=protocol,
        design_len=design_len,
        target_len=int(target_aatype.shape[0]),
        copies=copies,
        repeat=repeat,
        homooligomer=homooligomer if protocol != "binder" else False,
        asym_id=torch.as_tensor(asym, device=device),
        pos=None if sup_rows is None else torch.as_tensor(sup_rows, device=device),
        true_positions=None
        if batch is None
        else torch.as_tensor(batch["positions"], device=device),
        true_mask=None
        if batch is None
        else torch.as_tensor(batch["mask"], device=device),
        wt_aatype=wt,
        fix_rows=fix_rows,
        fix_onehot=None if fix_one is None else fix_one.to(device),
        redesign=redesign,
        chain_lengths=tuple(int(n) for n in lengths),
    )
    loop = Hallucination(
        model,
        feats,
        spec=spec,
        target_aatype=target_aatype.to(device),
        binder_len=design_len,
        hotspot=hotspot,
        residue_index=feats["residue_index"],
        seed=seed,
        device=device,
        dtype=torch.float32,
        select_models=select if many else None,
        swap_models=many,
        protocol=proto,
    )
    notes.append(
        f"colabdesign {protocol}: {design_len} designed residues x {max(copies, 1)} "
        f"cop{'y' if copies <= 1 else 'ies'}, {total} residues folded, schedule {schedule}"
    )
    return finish_af2(
        "colabdesign",
        model,
        loop,
        stages,
        None,
        target_sequence,
        total_len=total,
        graph=graph,
        length_bucket=length_bucket,
        force_checkpointing=force_checkpointing,
        notes=notes,
    )
