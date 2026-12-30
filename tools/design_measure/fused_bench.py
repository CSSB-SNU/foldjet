"""The MPNN stage after a generator: the two-command route against the in-process one,
on identical saved backbones.

usage: fused_bench.py SETDIR CHECKPOINT OUT [--n N] [--reps R] [--num K] [--temperature
T] [--process-reps P] [--write-reps W]

SETDIR holds the structure files a generator wrote (``*.pdb`` / ``*.cif``), CHECKPOINT
is a released ProteinMPNN / LigandMPNN file.
One process, one warm card; per repetition the variants alternate (same-process A/B),
the first repetition is dropped:

* ``file``   -- ``run_sample`` over the files: checkpoint, read-ahead reader (read +
parse + featurise), sampler, FASTA, summary;
* ``fused``  -- :class:`foldjet.models.design.shared.fused.SequenceStage` over the structures *held in
memory* (parsed before the clock: what a generator
  has when it hands over): checkpoint, sampler, FASTA, summary -- no file read;
* ``serial`` / ``overlap`` (``--write-reps``) -- the same stage plus the generator's own
file writing of every design (FoldJet's PDB writer):
  ``serial`` writes on the calling thread before each hand-off, ``overlap`` hands the
write to a :class:`BoundedWriter` pool;
* ``process`` (``--process-reps``) -- the real second command, ``foldjet design sample
...`` in a fresh interpreter (imports, CUDA context,
  checkpoint, ... all counted): the whole cost of the two-command route's second half.

Each variant's wall, the card's utilisation inside it (``nvidia-smi`` at 100 ms: whole =
mean over the variant, steady = ``window.py``'s
window) and, for the writing variants, the card's utilisation during the writer threads'
busy intervals are printed as ``RESULT`` lines.
The outputs of ``file`` and ``fused`` are compared byte for byte (``EQUAL``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import util
import window


class Smi:
    """``nvidia-smi`` at 100 ms for the whole run; :meth:`between` gives a slice."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=path.open("w"),
        )
        time.sleep(0.5)

    def stop(self) -> None:
        self.proc.terminate()
        self.proc.wait()

    def between(self, t0: float, t1: float) -> list[float]:
        return [u for s, u in util.read(str(self.path)) if t0 <= s <= t1]

    def inside(self, intervals: list[tuple[float, float]]) -> float:
        rows = util.read(str(self.path))
        hits = [u for s, u in rows if any(a <= s <= b for a, b in intervals)]
        return sum(hits) / len(hits) if hits else float("nan")


def summarise(samples: list[float]) -> tuple[float, float, float, float]:
    """``(whole, steady, min1s, window_s)`` of a variant's samples (``window.py``'s
    definition)."""
    whole = sum(samples) / len(samples) if samples else float("nan")
    span = window.window(samples)
    if span is None:
        return whole, float("nan"), float("nan"), 0.0
    lo, hi = span
    win = samples[lo:hi]
    bins = [win[i : i + 10] for i in range(0, len(win) - 9, 10)]
    return (
        whole,
        sum(win) / len(win),
        min(sum(b) / len(b) for b in bins) if bins else float("nan"),
        len(win) * window.BIN,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("set")
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--n", type=int, default=64)
    p.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="each saved backbone R times under distinct names (a longer run on the "
        "same backbones)",
    )
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--num", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--process-reps", type=int, default=3)
    p.add_argument("--write-reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch

    from foldjet.data.structure import write_pdb
    from foldjet.models.design.models.mpnn import run as mpnn_run
    from foldjet.models.design.shared import fused
    from foldjet.models.design.shared.inputs import Backbone
    from foldjet.models.design.shared.mpnn_backend import mpnn_backend
    from foldjet.models.design.shared.structure import read_structure

    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    base = sorted([*Path(args.set).glob("*.pdb"), *Path(args.set).glob("*.cif")])[
        : args.n
    ]
    links = out / "links"
    links.mkdir()
    files = []
    for k in range(args.repeat):
        for f in base:
            link = links / f"{f.stem}_r{k}{f.suffix}"
            link.symlink_to(f.resolve())
            files.append(link)
    names = [f.stem for f in files]
    device = torch.device("cuda")
    backend = mpnn_backend(device)
    torch.empty(1, device=device)  # the context: a generator's process has it already
    print(
        f"CARD {torch.cuda.get_device_name()} backend={backend} files={len(files)} "
        f"num={args.num}",
        flush=True,
    )

    # what the generator holds: the parsed backbones (outside every clock)
    parsed = {f.name: read_structure(f) for f in base}
    held = [parsed[f.name.rsplit("_r", 1)[0] + f.suffix] for f in files]
    handed = [
        fused.structure_from_backbone(
            s.backbone,
            chain_id=s.chain_id,
            residue_number=s.residue_index,
            sequence=s.sequence,
            residue_mask=s.residue_mask,
            ligand_coordinates=s.ligand_coordinates,
            ligand_types=s.ligand_types,
        )
        for s in held
    ]
    on_card = [
        fused.structure_from_backbone(
            torch.as_tensor(s.backbone).cuda(),
            chain_id=s.chain_id,
            residue_number=s.residue_index,
            sequence=s.sequence,
            residue_mask=s.residue_mask,
            ligand_coordinates=s.ligand_coordinates,
            ligand_types=s.ligand_types,
            resident=True,
        )
        for s in held
        # (the generator's coordinates already on the card, rounded there:
        # outside every clock)
    ]
    torch.cuda.synchronize()
    from foldjet.models.design.shared.structure import read_atoms

    full = {
        f.name: read_atoms(f) for f in base
    }  # the generator's own all-atom table, written through FoldJet's writer
    tables = [full[f.name.rsplit("_r", 1)[0] + f.suffix] for f in files]

    smi = Smi(out / "smi.csv")
    marks: dict[str, list[dict]] = {}
    common = {
        "seed": args.seed,
        "num": args.num,
        "temperature": args.temperature,
        "graph": True,
        "backend": backend,
        "device": "cuda",
    }

    def clocked(label: str, work) -> None:
        t0 = time.time()
        started = time.perf_counter()
        extra = work()
        wall = time.perf_counter() - started
        t1 = time.time()
        marks.setdefault(label, []).append(
            {"wall": wall, "t0": t0, "t1": t1, **(extra or {})}
        )

    def run_file(tag: str):
        directory = out / f"file_{tag}"
        shutil.rmtree(directory, ignore_errors=True)
        report = mpnn_run.run_sample(
            [Backbone(f, f.stem) for f in files],
            checkpoint=Path(args.checkpoint),
            out_dir=directory,
            tables_dir=None,
            summary=None,
            skip_existing=False,
            read_workers=0,
            items=0,
            chains=(),
            fixed=(),
            omit="X",
            amino_acids={},
            batch=0,
            argmax=False,
            precision="bf16",
            **{k: v for k, v in common.items() if k not in {"graph"}},
            graph=True,
        )
        return {"load": report["model_load_seconds"]}

    def run_fused(
        tag: str, *, writer_mode: str = "none", structures=None, label: str = ""
    ):
        directory = (
            out
            / f"{label or (writer_mode if writer_mode != 'none' else 'fused')}_{tag}"
        )
        shutil.rmtree(directory, ignore_errors=True)
        busy: list[tuple[float, float]] = []
        lock = threading.Lock()

        def write(index: int) -> None:
            begin = time.time()
            write_pdb(directory / "generator" / f"{names[index]}.pdb", tables[index])
            with lock:
                busy.append((begin, time.time()))

        (directory / "generator").mkdir(parents=True)
        pool = (
            fused.BoundedWriter(2, 16, "foldjet-bench")
            if writer_mode == "overlap"
            else None
        )

        def designs():
            for index, structure in enumerate(structures or handed):
                if writer_mode == "serial":
                    write(index)
                elif pool is not None:
                    pool.submit(write, index)
                yield names[index], structure

        stage = fused.SequenceStage(
            Path(args.checkpoint),
            directory,
            **{k: v for k, v in common.items() if k not in {"seed"}},
            seed=args.seed,
        )
        report = stage.run(designs())
        if pool is not None:
            pool.wait()
            pool.close()
        return {
            "load": report["model_load_seconds"],
            "busy": busy,
            "blocked": report["writer_blocked_seconds"],
        }

    # alternation: file, fused, (serial, overlap)
    total = args.reps
    for rep in range(total):
        clocked("file", lambda rep=rep: run_file(str(rep)))
        clocked("fused", lambda rep=rep: run_fused(str(rep)))
        clocked(
            "card",
            lambda rep=rep: run_fused(str(rep), structures=on_card, label="card"),
        )
        if rep < args.write_reps + 1:
            clocked("serial", lambda rep=rep: run_fused(str(rep), writer_mode="serial"))
            clocked(
                "overlap", lambda rep=rep: run_fused(str(rep), writer_mode="overlap")
            )

    # byte equality of the two routes' files
    equal = all(
        (out / "file_0" / f"{n}.fa").read_bytes()
        == (out / "fused_0" / f"{n}.fa").read_bytes()
        for n in names
        if (out / "file_0" / f"{n}.fa").exists()
    ) and sorted(x.name for x in (out / "file_0").glob("*.fa")) == sorted(
        x.name for x in (out / "fused_0").glob("*.fa")
    )
    card_equal = all(
        (out / "fused_0" / f"{n}.fa").read_bytes()
        == (out / "card_0" / f"{n}.fa").read_bytes()
        for n in names
    )
    print(f"EQUAL fasta_bytes_fused_vs_card={card_equal}", flush=True)
    print(
        f"EQUAL fasta_bytes_file_vs_fused={equal} "
        f"files={len(list((out / 'file_0').glob('*.fa')))}",
        flush=True,
    )

    # the real second command
    list_file = out / "list.txt"
    list_file.write_text("\n".join(map(str, files)) + "\n")
    for rep in range(args.process_reps):
        directory = out / f"process_{rep}"

        def command(directory=directory):
            cmd = [
                sys.executable,
                "-c",
                "import sys; from foldjet.cli import console; sys.exit(console())",
                "design",
                "sample",
                "--list",
                str(list_file),
                "--out-dir",
                str(directory),
                "--checkpoint",
                args.checkpoint,
                "--seed",
                str(args.seed),
                "--num",
                str(args.num),
                "--temperature",
                str(args.temperature),
                "--backend",
                backend,
            ]
            subprocess.run(
                cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            return {}

        clocked("process", command)
    smi.stop()

    result = {}
    for label, runs in marks.items():
        kept = (
            runs[1:] if len(runs) > 1 and label != "process" else runs
        )  # the first repetition is cold
        walls = [r["wall"] for r in kept]
        stats = [summarise(smi.between(r["t0"], r["t1"])) for r in kept]
        line = {
            "label": label,
            "n": len(kept),
            "wall_median": round(statistics.median(walls), 3),
            "wall_min": round(min(walls), 3),
            "wall_max": round(max(walls), 3),
            "whole_util": round(statistics.median(s[0] for s in stats), 1),
            "steady_util": round(statistics.median(s[1] for s in stats), 1),
            "min1s": round(statistics.median(s[2] for s in stats), 1),
            "load_s": round(
                statistics.median(r.get("load", float("nan")) for r in kept), 3
            ),
        }
        if label in {"serial", "overlap"}:
            line["util_during_writes"] = round(
                statistics.median(smi.inside(r["busy"]) for r in kept), 1
            )
            line["write_busy_s"] = round(
                statistics.median(sum(b - a for a, b in r["busy"]) for r in kept), 3
            )
            line["writer_blocked_s"] = round(
                statistics.median(r.get("blocked", 0.0) for r in kept), 3
            )
        result[label] = line
        print("RESULT", json.dumps(line), flush=True)
    (out / "result.json").write_text(
        json.dumps(
            {
                "marks": {
                    k: [{kk: vv for kk, vv in r.items() if kk != "busy"} for r in v]
                    for k, v in marks.items()
                },
                "summary": result,
            },
            indent=1,
        )
    )
    with contextlib.suppress(Exception):
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
