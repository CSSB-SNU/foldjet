"""``foldjet design ...``. Torch and the engine load only when a command runs."""
# ruff: noqa: PLC0415 - optional commands remain lazy

from __future__ import annotations

import json
from pathlib import Path

import rich_click as click


@click.group("design")
def design() -> None:
    """Design models (currently ProteinMPNN / LigandMPNN scoring)."""


@design.command("score")
@click.argument(
    "structure", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--checkpoint",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Released ProteinMPNN or LigandMPNN .pt file.",
)
@click.option(
    "--sequence",
    "sequences",
    multiple=True,
    help="One letter per residue of STRUCTURE; repeatable. Default: its own.",
)
@click.option(
    "--chain",
    "chains",
    multiple=True,
    help="Score only this chain; the others are context. Repeatable.",
)
@click.option(
    "--orders",
    default=1,
    show_default=True,
    type=click.IntRange(min=1),
    help="Random decoding orders to average.",
)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option(
    "--backend",
    default="triton",
    show_default=True,
    type=click.Choice(["triton", "cuda", "pytorch"]),
)
@click.option("--device", default="cuda", show_default=True)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also write per-residue log-probabilities (.npz).",
)
def score_command(
    *,
    structure: Path,
    checkpoint: Path,
    sequences: tuple[str, ...],
    chains: tuple[str, ...],
    orders: int,
    seed: int,
    backend: str,
    device: str,
    out: Path | None,
) -> int:
    """Score sequences on the backbone (and ligand) of STRUCTURE (.pdb / .cif).

    Prints the negative log-likelihoods as JSON.
    """
    try:
        import numpy as np

        from foldjet.design import mpnn
        from foldjet.design.structure import ALPHABET, read_structure

        model = mpnn.load_model(checkpoint, backend=backend, device=device)
        parsed = read_structure(structure)
        results = mpnn.score(
            model,
            parsed,
            list(sequences) or None,
            scored_chains=chains,
            orders=orders,
            seed=seed,
        )
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(
        json.dumps(
            {
                "model": type(model).__name__,
                "backend": backend,
                "residues": len(parsed.sequence),
                "scored_residues": int(results[0].scored.sum()),
                "ligand_atoms": len(parsed.ligand_types),
                "scores": [
                    {
                        "sequence": r.sequence,
                        "negative_log_likelihood": r.negative_log_likelihood,
                    }
                    for r in results
                ],
            },
            indent=2,
        )
    )
    if out:
        np.savez(
            out,
            log_probabilities=np.stack([r.log_probabilities for r in results]),
            scored=results[0].scored,
            alphabet=np.array(list(ALPHABET)),
            chain_id=parsed.chain_id,
            residue_index=parsed.residue_index,
        )
    return 0
