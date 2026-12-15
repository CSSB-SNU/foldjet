"""Build a set of real single-chain backbones (80-250 residues) from the local PDB mirror.

    python make_set.py OUT_DIR COUNT [--ligand] [--seed 0] [--workers 4]

One .pdb per entry: the first protein chain of the first model with 80-250 residues, every
residue with N, CA, C, O (so file length = design length); with --ligand also the
non-water hetero atoms of the same model (LigandMPNN's context). Entries are drawn at
random from ~/data/cif_raw/*/*.cif.gz, one chain per entry, until COUNT files exist.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import random
from multiprocessing import Pool
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
import numpy as np

LOW, HIGH = 80, 250  # overridden by --low / --high


def convert(job: tuple[str, str, bool, int, int]) -> str | None:
    source, target, ligand, low, high = job
    try:
        with gzip.open(source, "rt") as handle:
            atoms = pdbx.get_structure(pdbx.CIFFile.read(handle), model=1)
    except Exception:  # noqa: BLE001
        return None
    atoms = atoms[atoms.occupancy > 0] if "occupancy" in atoms.get_annotation_categories() else atoms
    protein = atoms[struc.filter_amino_acids(atoms) & ~atoms.hetero]
    for chain in struc.get_chains(protein):
        part = protein[protein.chain_id == chain]
        part = part[np.isin(part.atom_name, ["N", "CA", "C", "O"])]
        starts = struc.get_residue_starts(part)
        if not low <= len(starts) <= high:
            continue
        counts = np.diff(np.append(starts, len(part)))
        if not (counts == 4).all():
            continue
        part = part.copy()
        part.chain_id[:] = "A"
        out = part
        if ligand:
            hetero = atoms[atoms.hetero & ~struc.filter_solvent(atoms) & (atoms.res_name != "HOH")]
            hetero = hetero[hetero.element != "H"]
            hetero = hetero[np.char.str_len(hetero.res_name.astype(str)) <= 3].copy()
            if len(hetero) == 0:
                continue
            hetero.chain_id[:] = "B"
            out = part + hetero
        try:
            file = pdb.PDBFile()
            pdb.set_structure(file, out)
            file.write(target)
        except Exception:  # noqa: BLE001
            continue
        return target
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("count", type=int)
    parser.add_argument("--ligand", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--low", type=int, default=LOW)
    parser.add_argument("--high", type=int, default=HIGH)
    arguments = parser.parse_args()
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    sources = sorted(glob.glob(str(Path.home() / "data/cif_raw/*/*.cif.gz")))
    random.Random(arguments.seed).shuffle(sources)
    done = 0
    with Pool(arguments.workers) as pool:
        for start in range(0, len(sources), 256):
            batch = sources[start : start + 256]
            jobs = [
                (s, str(out / f"{Path(s).name.split('.')[0]}.pdb"), arguments.ligand, arguments.low, arguments.high)
                for s in batch
            ]
            for result in pool.imap_unordered(convert, jobs):
                if result:
                    done += 1
            if done >= arguments.count:
                break
    files = sorted(out.glob("*.pdb"))
    for extra in files[arguments.count :]:
        extra.unlink()
    print(f"{min(done, arguments.count)} files in {out}")


if __name__ == "__main__":
    main()
