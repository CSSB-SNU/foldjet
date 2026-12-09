"""``foldjet design ...``. Torch and the engine load only when a command runs."""
# ruff: noqa: PLC0415 - optional commands remain lazy

from __future__ import annotations

import json
from pathlib import Path

import rich_click as click


@click.group("design")
def design() -> None:
    """Design models: MPNN sequence scoring, RFD4-Proteina generation."""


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


@design.command("generate")
@click.argument("spec", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--weights",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Downloaded nvidia/RFD4-Proteina directory.",
)
@click.option(
    "--out",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Output directory. Designs already there are not generated again.",
)
@click.option(
    "--num",
    default=1,
    show_default=True,
    type=click.IntRange(min=1),
    help="Designs per entry of SPEC.",
)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option(
    "--engine",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "off"]),
    help="auto: trunk on foldjet-engine (H100, RTX 5090). off: plain upstream.",
)
@click.option(
    "--graph/--no-graph",
    default=True,
    show_default=True,
    help="Replay the engine trunk from CUDA graphs.",
)
@click.option(
    "--compile/--no-compile",
    "compile_",
    default=True,
    show_default=True,
    help="torch.compile the engine trunk's blocks.",
)
@click.option(
    "--set",
    "overrides",
    multiple=True,
    metavar="KEY=VALUE",
    help="Further rfd4-generate override; repeatable.",
)
def generate_command(
    *,
    spec: Path,
    weights: Path,
    out: Path,
    num: int,
    seed: int,
    engine: str,
    graph: bool,
    compile_: bool,
    overrides: tuple[str, ...],
) -> int:
    """Generate RFD4-Proteina designs from SPEC (an rfd4-proteina input YAML)."""
    try:
        from foldjet.design import rfd4

        use_engine = engine == "auto"
        argv = rfd4.arguments(
            spec,
            weights,
            out,
            num=num,
            seed=seed,
            lengths=rfd4.lengths_for_this_gpu() if use_engine else None,
            overrides=overrides,
        )
        runners = rfd4.generate(
            argv, weights=weights, engine=use_engine, graph=graph, compile=compile_
        )
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    if use_engine:
        click.echo(
            f"engine trunk: {sum(r.calls for r in runners)} calls, "
            f"{sum(len(r.graphs) for r in runners)} CUDA graphs",
            err=True,
        )
    return 0
