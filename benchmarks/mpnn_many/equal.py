"""Compare a batched run's FASTA files with the single-structure path at the same seeds.

    python equal.py SET_DIR BATCH_OUT_DIR CHECKPOINT K SEED NUM

For the first K backbones of SET_DIR: the one-structure ``generate`` at
``backbone_seed(SEED, name)`` (all NUM sequences in one batch, as the command does) against
BATCH_OUT_DIR/<name>.fa, and, as the yardstick for what batch shape alone does, the same
single-structure path decoded with a different row count (``batch=3``). Reports, for both
comparisons: sequences identical / residues identical / max and mean |dNLL|.
A bf16 near-tie in one step flips a residue and the autoregressive chain after it moves too,
so the identity of whole sequences is not the standard; the NLL and the residue agreement are.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from foldjet.models.design import inputs, mpnn, mpnn_generate
from foldjet.models.design._prefetch import read_backbone


def fasta(path: Path) -> tuple[list[str], list[float]]:
    sequences, scores = [], []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if "score=" in line:
                scores.append(float(line.split("score=")[1].split(",")[0]))
        else:
            sequences.append(line.replace("/", ""))
    return sequences[1:], scores  # the first is the native one


class Agreement:
    def __init__(self) -> None:
        self.sequences = self.same_sequences = self.residues = self.same_residues = 0
        self.nll: list[float] = []

    def add(self, left: list[str], right: list[str], a: list[float], b: list[float]) -> None:
        for x, y in zip(left, right, strict=True):
            self.sequences += 1
            self.same_sequences += x == y
            self.residues += len(x)
            self.same_residues += sum(p == q for p, q in zip(x, y, strict=True))
        self.nll += [abs(p - q) for p, q in zip(a, b, strict=True)]

    def line(self, label: str) -> str:
        n = np.array(self.nll)
        return (
            f"{label:<34} sequences identical {self.same_sequences}/{self.sequences}  "
            f"residues identical {100 * self.same_residues / self.residues:.2f} %  "
            f"|dNLL| mean {n.mean():.4f} max {n.max():.4f}"
        )


def main() -> None:
    root, out, checkpoint, count, seed, num = sys.argv[1:7]
    paths = inputs.expand([root])
    produced = sorted(Path(out).glob("*.fa"))
    print(
        f"backbones {len(paths)}  fasta files {len(produced)}  complete {len(paths) == len(produced)}"
    )
    model = mpnn.load_model(checkpoint, backend="triton", device="cuda")
    batched_vs_single, shape_only = Agreement(), Agreement()
    for path in paths[: int(count)]:
        structure = read_backbone(path)
        item_seed = inputs.backbone_seed(int(seed), path.stem)

        def run(batch: int) -> tuple[list[str], list[float]]:
            designs = mpnn_generate.generate(
                model, structure, sequences=int(num), seed=item_seed,
                temperature=0.1, batch=batch,
            )  # fmt: skip
            return [d.sequence for d in designs], [
                d.negative_log_likelihood for d in designs
            ]

        whole, whole_nll = run(0)
        thirds, thirds_nll = run(3)
        theirs, theirs_nll = fasta(Path(out) / f"{path.stem}.fa")
        # the FASTA prints 4 decimals; compare on the file's own rounding
        batched_vs_single.add(
            theirs, [s for s in whole], theirs_nll, [round(v, 4) for v in whole_nll]
        )
        shape_only.add(
            thirds, [s for s in whole], [round(v, 4) for v in thirds_nll],
            [round(v, 4) for v in whole_nll],
        )  # fmt: skip
    print(batched_vs_single.line("batched vs single (same shape rule)"))
    print(shape_only.line("single batch=3 vs single batch=all"))


if __name__ == "__main__":
    main()
