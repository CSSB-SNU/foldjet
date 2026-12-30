"""``foldjet design esm3``: prompts in, designs out."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from foldjet.models.design.generation.sequence_base import fasta_text
from foldjet.models.design.models.esm3 import constants as C
from foldjet.models.design.models.esm3 import tokens as T
from foldjet.models.design.models.esm3.generate import (
    TRACKS,
    Design,
    Esm3,
    GenerationConfig,
)
from foldjet.models.design.models.esm3.io import BREAK, cif_text, pdb_text, read_complex
from foldjet.models.design.shared import report, terms


@dataclass
class Request:
    """One ``foldjet design esm3`` command."""

    weights: Path
    out: Path
    #: tracks to decode, in order (the release's chain of thought is ``sequence`` then ``structure``)
    generate: tuple[str, ...] = ("sequence",)
    num: int = 1
    structure: Path | None = None
    #: chains of ``structure``: None = the first, ``A``, ``A,B`` or ``all`` (a complex)
    chain: str | None = None
    sequence: str | None = None
    length: int | None = None
    secondary_structure: str | None = None
    sasa: list[float | None] | None = None
    #: function / residue annotations of the prompt (``functions.Annotation``: InterPro id, keyword or residue annotation)
    annotations: list = field(default_factory=list)
    config: dict = field(default_factory=dict)
    seed: int = 0
    graph: bool = True
    batch_size: int = 16
    acknowledged: bool = False
    #: output formats of the structures: ``pdb``, ``cif`` or ``both``
    format: str = "pdb"
    #: free-form notes for a log (not read)
    log: object = None


def prompts(request: Request, model: Esm3) -> list[Design]:
    """``request.num`` copies of the prompt: the backbone's coordinates (and tokens) and whichever tracks were given."""
    if request.structure is not None:
        backbone, native, chain_ids = read_complex(request.structure, request.chain)
        base = model.tokenize_backbone(backbone)
        length = base.length
        if request.sequence is not None and len(request.sequence) != length:
            message = f"--sequence has {len(request.sequence)} characters, the structure {length} residues (chain breaks `|` count)"
            raise ValueError(message)
        if request.sequence is None and BREAK in native:
            # a complex: the model has to be told where the chains end, whatever else is decoded
            base.sequence = T.encode_sequence(
                "".join(BREAK if c == BREAK else C.MASK_STR for c in native)
            )
        request.log = {"structure_sequence": native, "chains": chain_ids}
    else:
        length = (
            request.length
            if request.length is not None
            else (len(request.sequence) if request.sequence else None)
        )
        if length is None:
            message = "give --structure, --sequence or --length"
            raise ValueError(message)
        base = Design(length=length)
    if request.sequence is not None:
        base.sequence = T.encode_sequence(request.sequence)
        if base.length != len(base.sequence) - 2:
            message = "the sequence prompt and the structure disagree in length"
            raise ValueError(message)
    if request.secondary_structure is not None:
        if len(request.secondary_structure) != length:
            message = f"--secondary-structure has {len(request.secondary_structure)} characters, expected {length}"
            raise ValueError(message)
        base.secondary_structure = T.encode_ss8(request.secondary_structure)
    if request.sasa is not None:
        if len(request.sasa) != length:
            message = f"--sasa has {len(request.sasa)} values, expected {length}"
            raise ValueError(message)
        base.sasa = T.encode_sasa(request.sasa)
    if request.annotations:
        function, residue = model.function_tables().encode(
            length, list(request.annotations)
        )
        base.function = function if (function != 0).any() else None
        base.residue = residue if (residue != 0).any() else None
    return [Design(**base.__dict__) for _ in range(request.num)]


def run(request: Request) -> list[Design]:
    """Show the terms, load the model, decode the requested tracks and write the designs."""
    terms.require("esm3", accepted=request.acknowledged, weights=request.weights)
    for track in request.generate:
        if track not in TRACKS:
            message = (
                f"cannot generate {track!r}; the tracks of this release are {list(TRACKS)} "
                "(residue annotations can be prompted but, as in the release, not iterated)"
            )
            raise ValueError(message)
    t0 = time.perf_counter()
    # the structure tokenizer and decoder (about 1 s of loading) only when a structure is read or decoded
    need_structure = request.structure is not None or "structure" in request.generate
    model = Esm3.from_directory(
        request.weights, graph=request.graph, structure=need_structure
    )
    report.say("esm3", f"model loaded in {time.perf_counter() - t0:.1f} s")
    report.say_backends(
        "esm3",
        report.summarise(model.backends),
        detail="engine LayerNorm + esm3_trunk ops",
    )
    designs = prompts(request, model)
    t0 = time.perf_counter()
    if "function" not in request.generate:
        model.prepare(
            designs,
            request.generate,
            batch_size=request.batch_size,
            tight=request.config.get("tight_extent", True),
        )  # every track's graph before the first decodes: no capture between two tracks
    reader = None
    if "function" in request.generate:
        # the function tables and the decoder checkpoint are read (CPU only) while the card decodes the track
        import concurrent.futures

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        reader = pool.submit(model.preload_function)
    for track in request.generate:
        config = GenerationConfig(track=track, **request.config)
        designs = model.generate(
            designs, config, seed=request.seed, batch_size=request.batch_size
        )
    if reader is not None:
        model.graph_ready.set()  # eager runs never capture
        model.adopt_function(reader.result())
    if "structure" in request.generate:
        model.decode_structure(designs)
    if "function" in request.generate:
        model.decode_function(list(designs))
    import torch

    torch.cuda.synchronize()
    report.say(
        "esm3",
        f"{len(designs)} design(s), tracks {list(request.generate)}, in {time.perf_counter() - t0:.2f} s",
    )
    write(request, designs)
    return designs


def _annotation_text(annotations: list | None) -> str:
    """``START-END=LABEL;...`` (the syntax of ``--function``)."""
    if not annotations:
        return ""
    return ";".join(
        f"{a.start}-{a.end}={a.label}" if a.start != a.end else f"{a.start}={a.label}"
        for a in annotations
    )


def write(request: Request, designs: list[Design]) -> None:
    out = request.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    fasta = []  # (header, sequence)
    chain_ids = (
        (request.log or {}).get("chains") if isinstance(request.log, dict) else None
    )
    for index, design in enumerate(designs):
        sequence = (
            T.decode_sequence(design.sequence) if design.sequence is not None else ""
        )
        name = f"esm3_{index:03d}"
        if sequence:
            fasta.append((name, sequence))
        if design.backbone is not None:
            letters = sequence or "X" * design.length
            ids = (
                chain_ids
                if chain_ids and len(chain_ids) == letters.count(BREAK) + 1
                else None
            )
            if request.format in ("pdb", "both"):
                (out / f"{name}.pdb").write_text(
                    pdb_text(design.backbone, letters, design.plddt, chain_ids=ids)
                )
            if request.format in ("cif", "both"):
                (out / f"{name}.cif").write_text(
                    cif_text(
                        design.backbone, letters, design.plddt, name=name, chain_ids=ids
                    )
                )
        rows.append(
            {
                "name": name,
                "length": design.length,
                "sequence": sequence,
                "secondary_structure": T.decode_ss8(design.secondary_structure)
                if design.secondary_structure is not None
                else "",
                "mean_plddt": f"{100 * float(np.mean(design.plddt)):.2f}"
                if design.plddt is not None
                else "",
                "ptm": f"{design.ptm:.4f}" if design.ptm is not None else "",
                "function": _annotation_text(design.annotations)
                if "function" in request.generate
                else "",
            }
        )
    (out / "designs.fasta").write_text(fasta_text(fasta))
    with (out / "designs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report.say("esm3", f"wrote {len(rows)} design(s) to {out}")


def parse_sasa(text: str) -> list[float | None]:
    """``"12.5,_,40"``: SASA values in A^2, ``_`` masked."""
    return [
        None if part.strip() in ("_", "") else float(part) for part in text.split(",")
    ]


__all__ = ["C", "Request", "parse_sasa", "prompts", "run", "write"]
