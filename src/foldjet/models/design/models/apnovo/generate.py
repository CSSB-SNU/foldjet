"""``foldjet design generate apnovo``: the manifest, the checkpoint, the batched sampler, the designs on disk."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import torch
from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser, load_flax_params

from foldjet.models.design.generation.sampler_base import timed
from foldjet.models.design.models.apnovo import features, ligand, postprocess
from foldjet.models.design.models.apnovo.checkpoint import read_checkpoint
from foldjet.models.design.models.apnovo.fourier import FOURIER_BIAS, FOURIER_WEIGHT
from foldjet.models.design.models.apnovo.runner import Run
from foldjet.models.design.models.apnovo.sampler import SamplingConfig
from foldjet.models.design.shared import report, terms


def load_model(
    weights: str | Path,
    *,
    device: torch.device,
    backend: str = "cuda",
    compile_: bool = False,
) -> APNovoDenoiser:
    """The user's own ``generator.bin.zst`` (a directory holding it, or the file's directory) read without JAX/Flax. ``backend`` ``cuda``: the engine's step
    kernels (``kernels/apnovo_step``, prebuilt per arch; cuBLASLt GEMMs), never a compiled Inductor-Triton region; ``pytorch``: the reference ops (``compile_``: the
    old ``torch.compile`` path, an experiment).
    """
    root = Path(weights)
    flat = read_checkpoint(root if root.is_dir() else root.parent)
    model = (
        APNovoDenoiser(
            APNovoConfig(fourier_weight=FOURIER_WEIGHT, fourier_bias=FOURIER_BIAS)
        )
        .to(device)
        .eval()
    )
    unused = load_flax_params(model, flat)
    if unused:
        report.say(
            "apnovo",
            f"{len(unused)} checkpoint tensors are not used by the denoiser (e.g. {unused[:3]})",
        )
    for p in model.parameters():
        p.requires_grad_(False)
    if backend == "cuda" and (
        device.type != "cuda"
        or torch.cuda.get_device_capability(device)[0] not in (8, 9, 10)
    ):
        report.say(
            "apnovo",
            "the cuda step kernels need an sm80 / sm90 / sm100 card; running the pytorch backend",
        )
        backend = "pytorch"
    model.prepare(compile=compile_ and backend == "pytorch", backend=backend)
    report.say_backends(
        "apnovo",
        {"APNovoDenoiser": model.backend_name},
        detail="engine apnovo_step kernels + cuBLASLt GEMMs"
        if backend == "cuda"
        else "torch ops",
        triton="torch.compile" if compile_ and backend == "pytorch" else "none",
    )
    return model


def mpnn_input(
    world: np.ndarray, atom_mask: np.ndarray, residues: np.ndarray, raw: object
) -> tuple[object, np.ndarray]:
    """One design as the sequence stage reads it: the protein residues and fixed ligand atoms of what :func:`postprocess.write_complex` writes.

    Returns ``(Structure, fixed [L])``: ``fixed`` marks the protein residues the manifest fixes (the motif), which upstream's
    ``run_ligandmpnn.py`` keeps (``--fixed_residues``). Chain letters and numbers are the file's (``chain_index`` 1 -> A, 2 -> B, ...).
    """
    from foldjet.models.design.models.apnovo.constants import AA_ONE
    from foldjet.models.design.models.apnovo.ligand import (
        INCLUDED_ELEMENTS,
        NUM_PROTEIN_TYPES,
    )
    from foldjet.models.design.shared.fused import structure_from_atom37

    lig = raw.is_ligand.astype(bool)
    protein = ~lig
    letters = np.array(
        [chr(ord("A") + (int(c) - 1) % 26) for c in raw.chain_index[protein]]
    )
    kept = atom_mask[lig, 0].astype(bool)
    tokens = residues[lig][kept]
    elements = [
        INCLUDED_ELEMENTS[int(t) - NUM_PROTEIN_TYPES] if t >= NUM_PROTEIN_TYPES else "X"
        for t in tokens
    ]
    structure = structure_from_atom37(
        world[protein], atom_mask[protein],
        chain_id=letters, residue_number=raw.residue_index[protein],
        sequence="".join(AA_ONE[int(a)] if 0 <= int(a) < len(AA_ONE) else "X" for a in residues[protein]),
        ligand_coordinates=world[lig][kept, 0], ligand_elements=elements,
    )  # fmt: skip
    return structure, raw.fixed_seq_mask[protein][atom_mask[protein][:, 1] > 0] > 0


def run(
    *,
    manifest: Path,
    weights: Path,
    out: Path,
    accepted: bool,
    seed: int = 0,
    batch: int = 8,
    steps: int | None = None,
    backend: str = "cuda",
    compile_: bool = False,
    ccd: Path | None = None,
    stage: dict | None = None,
    noise: str = "auto",
) -> int:
    """Design every job of the manifest, ``batch`` designs at a time (each batch is one padded shape, one captured graph).

    ``ccd``: the wwPDB ``components.cif[.gz]`` for fixed ligands that are wwPDB components (a ligand the input file describes by SMILES needs nothing).
    ``stage``: the keywords of a :class:`foldjet.models.design.shared.fused.SequenceStage` (``--mpnn``): the sequence stage then runs in this process on the designs'
    coordinates as they come out, and the design files are written by a pool beside the card (as they are without it).
    ``noise``: ``auto`` stages the next batch's noise beside the running batch while the card keeps `runner.RESERVE` free after it, else (``single``) draws it into the run's own
    buffers once the previous batch is enqueued (a third of the memory, no lookahead; same bytes out); ``ahead`` / ``single`` force one.
    """
    import threading

    from foldjet.models.design.models.apnovo import runner
    from foldjet.models.design.shared.fused import (
        Ahead,
        BoundedWriter,
        Download,
        fixed_entries,
        stage_class,
    )
    from foldjet.models.design.shared.inputs import Options

    terms.require("apnovo", accepted=accepted, weights=weights)
    jobs, _ = features.read_manifest(manifest)
    device = torch.device("cuda")
    model = load_model(weights, device=device, backend=backend, compile_=compile_)
    out.mkdir(parents=True, exist_ok=True)
    components = ligand.ComponentSource({}, components=ccd) if ccd else None
    stage = dict(stage) if stage else None
    writer = BoundedWriter(
        (stage or {}).pop("writer_threads", 2),
        (stage or {}).pop("writer_pending", 32),
        "foldjet-pdb",
    )  # the generator's own pool (--mpnn-writer-threads, --mpnn-queue)
    fix_motif = (
        stage.pop("fix_motif", True) if stage else False
    )  # upstream's run_ligandmpnn.py keeps the motif residues
    sequence = (
        stage_class(stage)(
            writer=writer, source=lambda name: out / f"{name}.pdb", **stage
        )
        if stage
        else None
    )

    def write_files(
        name: str,
        world: np.ndarray,
        atom_mask: np.ndarray,
        residues: np.ndarray,
        raw: object,
        names: dict,
        meta: dict,
    ) -> None:
        postprocess.write_complex(
            out / f"{name}.pdb",
            positions=world,
            atom_mask=atom_mask,
            aatype=residues,
            residue_index=raw.residue_index,
            chain_index=raw.chain_index,
            is_ligand=raw.is_ligand,
            ligand_atom=raw.ligand_atom,
            ligand_name=names,
        )
        (out / f"{name}.json").write_text(json.dumps(meta))

    previous: list[threading.Event | None] = [
        None
    ]  # the last batch's "its replays are all enqueued" event (set by the loop below)
    modes: list[str] = []

    def batches():
        for job in jobs:
            structure = features.read_structure(job.input_file, components)
            partial = (
                features.read_structure(job.partial_diffusion_input_file, components)
                if job.partial_diffusion_input_file
                else None
            )
            cfg = SamplingConfig(
                num_timesteps=steps or job.num_sampling_steps,
                num_partial_diffusion_steps=job.partial_diffusion_num_steps
                if partial is not None
                else None,
            )
            done = 0
            last = None
            while done < job.design_count:
                idx = list(range(done, min(done + batch, job.design_count)))
                seeds = [job.seed_for(i) for i in idx]
                prepared = [
                    features.prepare(job, i, structure, seed, partial) for i in idx
                ]
                static, init, init_aatype, _ = features.batch(
                    prepared, device, pinned=True
                )
                run = last = Run(model, cfg, static, reuse=last)
                lookahead = runner.use_lookahead(noise, run)
                if not lookahead and previous[0] is not None:
                    previous[
                        0
                    ].wait()  # one noise buffer: this draw goes into the memory the previous batch replays from, so it waits until those replays are enqueued (stream order does the rest)
                modes.append("ahead" if lookahead else "single")
                enqueued = previous[0] = threading.Event()
                yield (
                    job,
                    structure,
                    idx,
                    seeds,
                    prepared,
                    run,
                    run.stage(seed, seeds, init, init_aatype, in_place=not lookahead),
                    enqueued,
                )
                done += len(idx)

    def finish(
        job: object,
        structure: object,
        idx: list[int],
        seeds: list[int],
        prepared: list,
        down: Download,
        run: Run,
    ) -> None:
        """One batch's designs on the host: the postprocessing, the files, the hand-off to the sequence stage (the finishing thread; no CUDA but the wait for the copy)."""
        coords, aatype = down.arrays()
        del run  # the card is done with the batch
        for j, i in enumerate(idx):
            d, raw = prepared[j], prepared[j].raw
            n = d.length
            lig = raw.is_ligand.astype(bool)
            p = postprocess.parse(
                coords[j, :n][~lig],
                d.atom_mask[~lig],
                aatype[j, :n][~lig],
                np.ones(int((~lig).sum())),
                raw.fixed_seq_mask[~lig],
                d.crop_aatype[~lig],
            )
            positions, atom_mask, residues = (
                coords[j, :n].copy(),
                d.atom_mask.copy(),
                raw.aatype.copy(),
            )
            positions[~lig], atom_mask[~lig], residues[~lig] = (
                p["positions"],
                p["atom_mask"],
                p["aatype"],
            )
            atom_mask[lig] = raw.atom_mask[lig]
            world = (positions @ d.rotation.T + d.center) * atom_mask[
                ..., None
            ]  # back to the input frame
            names = {
                int(raw.chain_index[k]): structure.chain_residues(t.source[0])[0].name
                for k, t in enumerate(raw.tokens)
                if t.ligand_atom is not None
            }
            name = f"{job.name}_{seeds[j]:04d}"
            designed = ~lig & (raw.chain_index == 1)
            meta = {
                "job": job.name,
                "design": i,
                "seed": seed,
                "design_seed": seeds[j],
                "sequence": postprocess.sequence(
                    residues[designed], np.ones(int(designed.sum()))
                ),
                "length": int(designed.sum()),
                "ligand_atoms": int(lig.sum()),
                "motif": d.sampled_motif,
                "unsupported_atoms": int(p["unsupported"].sum()),
            }
            writer.submit(
                write_files, name, world, atom_mask, residues, raw, names, meta
            )
            if sequence is not None:
                backbone, fixed = mpnn_input(world, atom_mask, residues, raw)
                sequence.offer(
                    name,
                    backbone,
                    Options(fixed=fixed_entries(backbone, fixed) if fix_motif else ()),
                )

    finishing = BoundedWriter(
        1, 2, "foldjet-finish"
    )  # one thread, in order: the designs reach the sequence stage in the order they were sampled
    try:
        if sequence is not None:
            sequence.start()
        with Ahead(batches(), 1, "foldjet-batches") as ahead:
            for job, structure, idx, seeds, prepared, run, staged, enqueued in ahead:
                try:
                    with timed("apnovo", f"{job.name} designs {idx[0]}-{idx[-1]}"):
                        res = run.replay(staged)
                        enqueued.set()  # every replay of the batch is enqueued: a single-buffer batch may now draw into its memory
                        down = Download(
                            res.coords, res.aatype
                        )  # enqueued behind the sampler: the card is never waited for here
                finally:
                    enqueued.set()
                del staged, res
                finishing.submit(
                    finish, job, structure, idx, seeds, prepared, down, run
                )  # the run (its graph and buffers) lives until the copy is done
        finishing.wait()
        report_stage = sequence.finish() if sequence is not None else None
        writer.wait()
    except BaseException:
        if sequence is not None and sequence._thread is not None:
            with contextlib.suppress(Exception):
                sequence.finish()
        raise
    finally:
        finishing.close()
        writer.close()
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    report.say(
        "apnovo",
        f"noise: {', '.join(f'{m} x{modes.count(m)}' for m in sorted(set(modes)))} (--noise); peak memory {peak:.2f} GiB allocated, {torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB reserved",
    )
    if sequence is not None:
        report.say("apnovo", f"sequence stage: {report_stage}")
    return 0
