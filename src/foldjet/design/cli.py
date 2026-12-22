"""``foldjet design ...``. Torch and the engine load only when a command runs."""
# ruff: noqa: PLC0415 - optional commands remain lazy

from __future__ import annotations

import dataclasses
import json
import threading
from pathlib import Path
from typing import Any

import rich_click as click

from foldjet.design.colabdesign_cli import colabdesign_options


#: The whole-step graphs are on for every run size. They used to start at 64 designs (12 captures of
#: ~1 s break even near 32), but the trunk-only path rounds some designs differently from the whole-step
#: path, so a design of a 32-design run and the same design of a 128-design run were not the same
#: (measured: 7 of the first 32 differ in shape); sample i is a function of (seed, i) only.

#: The model ``design binder`` runs when the line names none: the older command, whose
#: MODEL is optional in front of a release's own ``-- ...`` arguments.
BINDER_MODEL = "pxdesign"


def _warm_the_card(device: str) -> threading.Thread | None:
    """Start the first decoding step's one-off work behind the host's, or None.

    A captured decoding step pays about 0.26 s the first time in a process, and
    almost none of it is the sampler: modules Triton and torch import on demand
    inside the capture (0.094 s), cuBLAS choosing an algorithm for each of the
    step's GEMM shapes (0.048 s), and the process's first ``embedding``
    (0.027 s), ``multinomial`` (0.024 s) and ``softmax``. The host meanwhile has
    to load the checkpoint and read the structure whatever happens, so the two
    are run together: measured 0.712 -> 0.615 s from the first call to the end of
    a 32-sequence ``generate`` at 68 residues, and 3.556 -> 3.454 s at 3576
    (RTX 5090), about 0.1 s either way.

    What does NOT transfer is said rather than hidden: a cuBLAS handle is per
    thread in torch, so the ``linear`` here warms this thread's and not the
    caller's; it is kept because the module load and the algorithm cache behind
    it are per context. Python imports hold the GIL, so the overlap is only as
    good as the host work's own GIL-releasing (``read_structure`` is numpy,
    ``torch.load`` is I/O).

    Nothing here draws from the default CUDA generator -- ``multinomial`` is
    given its own -- so no sampling stream moves, and a failure is swallowed: a
    warm-up must never be the reason a command fails.

    What is deliberately NOT warmed here is the engine's launch tables. The first
    launch of each kernel family JSON-decodes one file: 2 ms on a local disk, but
    **139 ms** on the A5000 box, whose home is NFS. Reading them from this thread
    moved the median 68-residue command by 22 ms there and by nothing on the 5090,
    because a JSON decode is Python holding the GIL and the host work it would hide
    behind needs the same GIL. Measured and dropped, rather than carried.
    """
    import torch

    from foldjet.utils import seed as seeding

    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return None

    def warm() -> None:
        try:
            with torch.no_grad():
                torch.zeros(1, device=device)
                width, rows, vocabulary = 128, 8, 21
                nodes = torch.zeros((rows, width), device=device)
                torch.nn.functional.linear(
                    nodes, torch.zeros((width, width), device=device)
                )
                torch.embedding(
                    torch.zeros((vocabulary, width), device=device),
                    torch.zeros(rows, dtype=torch.long, device=device),
                )
                drawn = torch.full((rows, vocabulary), 1.0 / vocabulary, device=device)
                torch.softmax(drawn, dim=-1)
                torch.multinomial(
                    drawn, 1, generator=seeding.sample_generator(0, 0, device)
                )
            torch.cuda.synchronize()
        except RuntimeError:  # pragma: no cover - a warm-up never fails a command
            return

    thread = threading.Thread(target=warm, name="foldjet-warm", daemon=True)
    thread.start()
    return thread


#: Per model: is `--deterministic` on without being asked (docs/guides/DESIGN_SEED.md section 7.1).
_DETERMINISTIC_BY_DEFAULT: dict[str, bool] = {
    # pxdesign: run-to-run identical only with it (0 of 4 repeats without, 4 of 4 with), but +17 %
    # whole-command at N=64; rfd4, bindcraft, boltzdesign1, boltzgen: identical without it,
    # +10 to +17 % with it (boltzgen: 0 %); ef2inv: see DESIGN_SEED.md section 7.1.
    "pxdesign": False,
    "boltzgen": False,
    "rfd4": False,
    "bindcraft": False,
    "bindcraft2": False,
    "boltzdesign1": False,
    "ef2inv": False,
}


@click.group("design")
def design() -> None:
    """Design, by capability, with the model as the first word after it.

    ``score``/``sample`` MODEL: sequence design on a fixed backbone (ProteinMPNN,
    LigandMPNN, esmif1).
    ``generate`` MODEL: design by generation (pxdesign, boltzgen, rfd4, genie3, apnovo, esm3).
    ``hallucinate`` MODEL: design by gradient descent on a sequence (BindCraft,
    BoltzDesign1, ef2inv).

    Every model whose weights carry terms prints them on every run and takes
    ``--accept-terms`` (foldjet.design.terms); the older per-model spellings of that flag
    and of these command names keep working.
    """


#: verb -> the models whose own command line that verb dispatches to (filled where the commands are defined,
#: read when a command line runs).
_GENERATE_MODELS: dict[str, click.Command] = {}
_SAMPLE_MODELS: dict[str, click.Command] = {}
_SCORE_MODELS: dict[str, click.Command] = {}


def _dispatching(delegates: dict[str, click.Command]) -> type[click.Command]:
    """Build a command class whose first word may name a model that has its own command line.

    ``design generate esm3 --weights ...`` and ``design sample esmif1 --checkpoint ...`` are then the model's own command,
    parsed by the model's own options, while the verb keeps the command line it had for the models it already ran
    (``generate rfd4 --spec ...``). The one way a model with its own options joins a capability verb.
    """
    base: type[click.Command] = getattr(click, "RichCommand", click.Command)

    class Dispatching(base):  # type: ignore[valid-type, misc]
        @property
        def delegate_models(self) -> tuple[str, ...]:
            """The model words this command dispatches (read by ``cli_v2``, which must not eat them)."""
            return tuple(delegates)

        def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
            if args and args[0] in delegates:
                ctx.meta["foldjet.design.delegate"] = (delegates[args[0]], args[1:])
                ctx.params = {}
                return []
            return super().parse_args(ctx, args)

        def invoke(self, ctx: click.Context) -> object:
            target = ctx.meta.pop("foldjet.design.delegate", None)
            if target is None:
                return super().invoke(ctx)
            command, rest = target
            sub = command.make_context(f"{self.name} {command.name}", list(rest), parent=ctx)
            with sub:
                return command.invoke(sub)

        def get_help(self, ctx: click.Context) -> str:
            text = super().get_help(ctx)
            if not delegates:
                return text
            own = ", ".join(f"{self.name} {name}" for name in sorted(delegates))
            return f"{text}\nModels with their own command line (--help each): {own}\n"

    return Dispatching


def _many_options(function):  # noqa: ANN001, ANN202
    """The options both commands take for a run over many backbones."""
    for option in reversed(
        (
            click.option(
                "--input",
                "inputs",
                multiple=True,
                help="A structure, directory or glob; repeatable. "
                "Adds to the STRUCTURE arguments.",
            ),
            click.option(
                "--list",
                "listings",
                multiple=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path),
                help="Text file, one structure path per line ('#' starts a comment).",
            ),
            click.option(
                "--manifest",
                "manifests",
                multiple=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path),
                help="JSON / JSONL with one record per backbone (path, name, chains, "
                "fixed, redesigned, omit, bias, num, temperature, orders, seed, ligand; "
                "the official ProteinMPNN / LigandMPNN spellings are accepted).",
            ),
            click.option(
                "--exact",
                is_flag=True,
                help="One backbone per batch: bit-for-bit the single-structure call at "
                "the backbone's seed (slower; the default batches backbones and may "
                "differ by bf16 near-tie flips).",
            ),
            click.option(
                "--out-dir",
                type=click.Path(file_okay=False, path_type=Path),
                help="Write every backbone's files here (<name>.fa, summary.tsv). "
                "Required for more than one structure.",
            ),
            click.option(
                "--tables-dir",
                type=click.Path(file_okay=False, path_type=Path),
                help="Also write each backbone's per-position tables (<name>.npz) here.",
            ),
            click.option(
                "--summary",
                type=click.Path(dir_okay=False, path_type=Path),
                help="The summary table (default OUT_DIR/summary.tsv).",
            ),
            click.option(
                "--batch-size",
                default=0,
                show_default=True,
                type=click.IntRange(min=0),
                help="Backbones of one 64-residue length bucket run together "
                "(0: about 256 sequences' worth).",
            ),
            click.option(
                "--read-workers",
                default=0,
                show_default="half the usable cores, 2 to 8",
                type=click.IntRange(min=0),
                help="Forked helpers reading structures ahead of the card.",
            ),
            click.option(
                "--skip-existing/--no-skip-existing",
                default=False,
                show_default=True,
                help="Resume: leave out the backbones whose output already exists.",
            ),
        )
    ):
        function = option(function)
    return function


def _backbones(
    structures: tuple[Path, ...],
    inputs: tuple[str, ...],
    listings: tuple[Path, ...],
    out_dir: Path | None,
    manifests: tuple[Path, ...] = (),
) -> list | None:
    """The backbones of a run over many (``inputs.Backbone``), or None for the single-structure call."""
    from foldjet.design import inputs as selection

    single = (
        len(structures) == 1
        and not inputs
        and not listings
        and not manifests
        and structures[0].is_file()
    )
    if single and out_dir is None:
        return None
    if (
        out_dir is None
        and len(structures) == 1
        and not inputs
        and not listings
        and not manifests
        and not structures[0].exists()
        and not set("*?[") & set(str(structures[0]))
    ):
        message = f"{structures[0]}: no such file"
        raise click.ClickException(message)
    if not structures and not inputs and not listings and not manifests:
        message = "give a structure, or --input / --list / --manifest"
        raise click.UsageError(message)
    if out_dir is None:
        message = "more than one structure (or a directory / glob / list / manifest): give --out-dir"
        raise click.UsageError(message)
    try:
        backbones = [b for m in manifests for b in selection.read_manifest(m)]
        if structures or inputs or listings:
            backbones += selection.plain(
                selection.expand([*map(str, structures), *inputs], listings)
            )
        return selection.check_names(backbones)
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error


@design.command("score", cls=_dispatching(_SCORE_MODELS))
@click.argument("structures", nargs=-1, type=click.Path(path_type=Path))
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
@_many_options
def score_command(
    *,
    structures: tuple[Path, ...],
    checkpoint: Path,
    sequences: tuple[str, ...],
    chains: tuple[str, ...],
    orders: int,
    seed: int,
    backend: str,
    device: str,
    out: Path | None,
    inputs: tuple[str, ...],
    listings: tuple[Path, ...],
    manifests: tuple[Path, ...],
    exact: bool,
    out_dir: Path | None,
    tables_dir: Path | None,
    summary: Path | None,
    batch_size: int,
    read_workers: int,
    skip_existing: bool,
) -> int:
    """Score sequences on the backbone (and ligand) of STRUCTURE (.pdb / .cif).

    Prints the negative log-likelihoods as JSON.

    With several structures (a directory, a glob, --list or repeated --input) and
    --out-dir, one process scores every backbone's own sequence: backbones of one
    64-residue length bucket run together, one model load for all, a summary table at
    OUT_DIR/summary.tsv, and each backbone seeded from --seed and its file name
    (`foldjet.design.inputs.backbone_seed`).
    """
    paths = _backbones(structures, inputs, listings, out_dir, manifests)
    if paths is not None:
        if sequences or out:
            message = "--sequence and --out are for one structure; use --tables-dir"
            raise click.UsageError(message)
        from foldjet.design.mpnn import run as mpnn_run

        try:
            report = mpnn_run.run_score(
                paths,
                checkpoint=checkpoint,
                out_dir=out_dir,
                tables_dir=tables_dir,
                summary=summary,
                skip_existing=skip_existing,
                read_workers=read_workers,
                items=1 if exact else batch_size,
                backend=backend,
                device=device,
                seed=seed,
                chains=chains,
                orders=orders,
            )
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            raise click.ClickException(str(error)) from error
        click.echo(mpnn_run.dumps(report))
        return 0
    structure = structures[0]
    try:
        import numpy as np

        from foldjet.design import mpnn
        from foldjet.design.prefetch import start
        from foldjet.design.structure import ALPHABET

        reading = start(structure)
        model = mpnn.load_model(checkpoint, backend=backend, device=device)
        parsed = reading()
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


def _caliby_sample(  # noqa: PLR0913
    resolved: Any,  # noqa: ANN401
    *,
    structures: tuple[Path, ...],
    inputs: tuple[str, ...],
    listings: tuple[Path, ...],
    manifests: tuple[Path, ...],
    out: Path | None,
    probs: Path | None,
    read_workers: int,
    skip_existing: bool,
) -> int:
    """`design sample` for Caliby (Potts sampling): the same files as the MPNN route, :mod:`foldjet.design.caliby.run`."""
    from foldjet.design.caliby import generate as caliby_generate
    from foldjet.design.caliby import run as caliby_run
    from foldjet.design.inputs import Options

    if probs:
        message = "--probs: Caliby has no per-position probability table (it samples a Potts model); the energy of each sequence is in the FASTA header and summary.tsv"
        raise click.UsageError(message)
    ensemble = tuple(Path(p) for p in resolved.ensemble)
    plan = caliby_run.Plan(
        seed=resolved.seed or 0, per_backbone_seed=True, num=resolved.num, temperature=resolved.temperature,
        sweeps=resolved.sweeps or caliby_generate.DEFAULT_SWEEPS, regularize=resolved.regularize or "lcp", chains=resolved.chains,
        fixed=resolved.fix, redesign=resolved.redesign, fix_interface=resolved.fix_interface, omit=resolved.omit, bias=dict(resolved.bias),
        graph=resolved.graph,
    )
    backend = "auto" if resolved.sources.get("backend") == "default" else resolved.backend
    paths = _backbones(structures, inputs, listings, resolved.out, manifests)
    try:
        if paths is not None:
            if ensemble:
                message = "--ensemble holds the conformations of ONE structure; give that structure alone"
                raise click.UsageError(message)  # noqa: TRY301
            report = caliby_run.run_sample(
                paths, checkpoint=resolved.checkpoint, out_dir=resolved.out, summary=resolved.summary, skip_existing=skip_existing,
                read_workers=read_workers, device=resolved.device, precision=resolved.precision, backend=backend, plan=plan,
                warm=None, record=resolved.record(),
            )  # fmt: skip
            click.echo(json.dumps(report, indent=2, default=str))
            return 0
        from foldjet.design.structure import read_structure

        structure = read_structure(structures[0])
        members = tuple(read_structure(p) for p in ensemble)
        model = caliby_generate.load_model(resolved.checkpoint, backend=backend, device=resolved.device, precision=resolved.precision)
        name = structures[0].stem
        designs, heat, _ = caliby_run.design_one(model, structure, name, Options(), dataclasses.replace(plan, per_backbone_seed=False), members)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    if out is not None:
        out.write_text(caliby_generate.fasta(structure, designs, name=name, temperature=heat))
    click.echo(
        json.dumps(
            {
                "model": "caliby", "backend": model.backend, "residues": len(structure.sequence),
                "designed_residues": int(designs[0].designed.sum()), "ensemble": len(members) + 1, "temperature": heat, "sweeps": plan.sweeps,
                "designs": [{"sequence": d.sequence, "energy": d.energy, "sequence_recovery": d.recovery} for d in designs],
            },
            indent=2,
        )
    )
    return 0

def _sample_settings(function):  # noqa: ANN001, ANN202
    """Add the MPNN settings as options of `design sample`.

    The table is that of :mod:`foldjet.design.mpnn.settings`, shared with
    `generate --mpnn`.
    """
    from foldjet.design.mpnn import settings as mpnn_settings

    return mpnn_settings.click_options(function, fused=False)


@design.command("sample", cls=_dispatching(_SAMPLE_MODELS))
@click.argument("structures", nargs=-1, type=click.Path(path_type=Path))
@_sample_settings
@click.option(
    "--config",
    "config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A settings file (.yaml / .toml / .json) with the keys of the options above "
    "(same names, `-` or `_`); the command line wins over it.",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write the sequences as FASTA.",
)
@click.option(
    "--probs",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also write the per-position probabilities (.npz).",
)
@_many_options
def sample_command(
    *,
    structures: tuple[Path, ...],
    inputs: tuple[str, ...],
    listings: tuple[Path, ...],
    manifests: tuple[Path, ...],
    exact: bool,
    out_dir: Path | None,
    tables_dir: Path | None,
    summary: Path | None,
    batch_size: int,
    read_workers: int,
    skip_existing: bool,
    config: Path | None,
    out: Path | None,
    probs: Path | None,
    **_settings: object,
) -> int:
    """Generate sequences for the backbone (and ligand) of STRUCTURE (.pdb / .cif).

    This is the original's autoregressive sampling: a random decoding order per
    sequence, the positions that are not designed first and kept at the structure's own
    residue. Prints the sequences and their scores as JSON. The settings (model,
    checkpoint,
    number, temperature, chains, residues, bias, backend, ...) are the table `foldjet
    design
    generate MODEL --mpnn` shares (there with the prefix --mpnn-); --config FILE holds
    them.
    """
    from foldjet.design.mpnn import settings as mpnn_settings

    try:
        resolved = mpnn_settings.locate(
            mpnn_settings.resolve(
                mpnn_settings.given(fused=False), file=config, fused=False
            )
        )
    except mpnn_settings.SettingsError as error:
        raise click.UsageError(str(error)) from error
    checkpoint, num, temperature, chains, fixed = (
        resolved.checkpoint,
        resolved.num,
        resolved.temperature,
        resolved.chains,
        resolved.fix,
    )
    omit, seed, batch, argmax, graph = (
        resolved.omit,
        resolved.seed,
        resolved.batch,
        resolved.argmax,
        resolved.graph,
    )
    backend, precision, device, amino_acids = (
        resolved.backend,
        resolved.precision,
        resolved.device,
        resolved.bias,
    )
    out_dir, tables_dir, summary, batch_size = (
        resolved.out,
        resolved.tables,
        resolved.summary,
        resolved.items,
    )
    if resolved.model == "caliby":
        return _caliby_sample(
            resolved, structures=structures, inputs=inputs, listings=listings, manifests=manifests, out=out, probs=probs,
            read_workers=read_workers, skip_existing=skip_existing,
        )
    paths = _backbones(structures, inputs, listings, out_dir, manifests)
    if paths is not None:
        if out or probs:
            message = "--out and --probs are for one structure; use --out-dir / --tables-dir"
            raise click.UsageError(message)
        from foldjet.design.mpnn import run as mpnn_run

        try:
            report = mpnn_run.run_sample(
                paths,
                checkpoint=checkpoint,
                out_dir=out_dir,
                tables_dir=tables_dir,
                summary=summary,
                skip_existing=skip_existing,
                read_workers=read_workers,
                items=1 if exact else batch_size,
                backend=backend,
                device=device,
                seed=seed,
                num=num,
                temperature=temperature,
                chains=chains,
                fixed=fixed,
                omit=omit,
                amino_acids=amino_acids,
                batch=batch,
                argmax=argmax,
                graph=graph,
                precision=precision,
                warm=_warm_the_card,
                redesign=resolved.redesign,
                ligand=resolved.ligand,
                fix_interface=resolved.fix_interface,
                interface=resolved.interface,
                record=resolved.record(),
            )
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            raise click.ClickException(str(error)) from error
        click.echo(mpnn_run.dumps(report))
        return 0
    if resolved.redesign or not resolved.ligand or resolved.fix_interface > 0:
        message = (
            "--redesign, --no-ligand and --fix-interface act per backbone: give "
            "--out-dir (the many-backbone route writes <name>.fa there)"
        )
        raise click.UsageError(message)
    structure = structures[0]
    try:
        import numpy as np

        from foldjet.design.mpnn import core as mpnn
        from foldjet.design.mpnn import generate as mpnn_generate
        from foldjet.design.mpnn_backend import sample_backend
        from foldjet.design.prefetch import start
        from foldjet.design.structure import ALPHABET

        backend = sample_backend(backend, device)
        reading = start(structure)  # before any thread or CUDA context: it forks
        warming = _warm_the_card(device)
        model = mpnn.load_model(checkpoint, backend=backend, device=device)
        parsed = reading()
        keep = mpnn_generate.fixed_positions(parsed, fixed) if fixed else None
        if warming is not None:
            warming.join(timeout=60)
        designs = mpnn_generate.generate(
            model,
            parsed,
            sequences=num,
            temperature=temperature,
            designed_chains=chains,
            fixed=keep,
            omit=omit,
            bias=mpnn_generate.logit_bias(len(parsed.sequence), amino_acids=amino_acids)
            if amino_acids
            else None,
            seed=seed,
            batch=batch,
            argmax=argmax,
            graph=graph,
            precision=precision,
        )
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(
        json.dumps(
            {
                "model": type(model).__name__,
                "backend": backend,
                "residues": len(parsed.sequence),
                "designed_residues": int(designs[0].designed.sum()),
                "ligand_atoms": len(parsed.ligand_types),
                "temperature": temperature,
                "designs": [
                    {
                        "sequence": d.sequence,
                        "negative_log_likelihood": d.negative_log_likelihood,
                        "sequence_recovery": d.recovery,
                    }
                    for d in designs
                ],
            },
            indent=2,
        )
    )
    if out:
        out.write_text(
            mpnn_generate.fasta(
                parsed, designs, name=structure.stem, temperature=temperature
            )
        )
    if probs:
        np.savez(
            probs,
            probabilities=np.stack([d.probabilities for d in designs]),
            log_probabilities=np.stack([d.log_probabilities for d in designs]),
            decoding_order=np.stack([d.decoding_order for d in designs]),
            designed=designs[0].designed,
            alphabet=np.array(list(ALPHABET)),
            chain_id=parsed.chain_id,
            residue_index=parsed.residue_index,
        )
    return 0


def _esmif1_options(function):  # noqa: ANN001, ANN202
    """Add the options of every ``esmif1`` spelling (``design sample esmif1``, ``design score esmif1``, ``design esmif1``)."""
    for option in reversed(
        (
            click.argument("structure", type=click.Path(exists=True, dir_okay=False, path_type=Path)),
            click.option(
                "--checkpoint",
                required=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path),
                help="Released esm_if1_gvp4_t16_142M_UR50.pt (Meta; download it yourself, its licence notice is shown on load).",
            ),
            click.option(
                "--chain",
                "chains",
                required=True,
                multiple=True,
                help="The chain to design / score; the other chains of the file are context. Repeat it to design several chains of the file in one run "
                "(sampling only; the batches of all chains are pipelined on the card).",
            ),
            click.option("--num", default=1, show_default=True, type=click.IntRange(min=1), help="Sequences to sample (per chain)."),
            click.option(
                "--batch",
                default=256,
                show_default=True,
                type=click.IntRange(min=1),
                help="Samples of one chain per decoding batch: --num above it runs as several batches, each enqueued behind the one before "
                "(a sample is a function of the seed and its index, whatever the batching).",
            ),
            click.option("--temperature", default=1.0, show_default=True, type=click.FloatRange(min=0, min_open=True)),
            click.option(
                "--sequence",
                "sequences",
                multiple=True,
                help="Score this sequence (one letter per residue of CHAIN); repeatable. Required by `score`, refused by `sample`.",
            ),
            click.option("--seed", default=0, show_default=True, type=int),
            click.option("--precision", type=click.Choice(["bf16", "fp32"]), default="bf16", show_default=True),
            click.option("--device", default="cuda", show_default=True),
        )
    ):
        function = option(function)
    return function


def _esmif1(
    *,
    mode: str,
    structure: Path,
    checkpoint: Path,
    chains: tuple[str, ...],
    num: int,
    batch: int,
    temperature: float,
    sequences: tuple[str, ...],
    seed: int,
    precision: str,
    device: str,
) -> int:
    """``mode``: ``sample``, ``score`` or ``auto`` (the old ``design esmif1``: score when --sequence is given)."""
    if mode == "score" and not sequences:
        message = "score esmif1 needs at least one --sequence; to design new ones use: foldjet design sample esmif1"
        raise click.UsageError(message)
    if mode == "sample" and sequences:
        message = "sample esmif1 designs sequences and takes no --sequence; to score given ones use: foldjet design score esmif1"
        raise click.UsageError(message)
    scoring = mode == "score" or (mode == "auto" and bool(sequences))
    if scoring and len(chains) != 1:
        message = "scoring takes exactly one --chain"
        raise click.UsageError(message)

    import threading

    def _warm_file() -> None:  # the checkpoint is read into the page cache while torch / CUDA start up (the load then maps warm pages)
        with checkpoint.open("rb") as handle:
            buffer = bytearray(16 << 20)
            while handle.readinto(buffer):
                pass

    threading.Thread(target=_warm_file, daemon=True).start()

    from foldjet.design import esmif1

    try:
        model = esmif1.load_model(checkpoint, device=device)
        every = esmif1.read_chains(structure)
        backbones = [esmif1.backbone_of(every, chain, structure.stem) for chain in chains]
        if scoring:
            rows = [
                [
                    {"sequence": s, "ll_fullseq": r.ll_fullseq, "ll_withcoord": r.ll_withcoord}
                    for s, r in zip(sequences, esmif1.score(model, backbones[0], list(sequences), precision=precision), strict=True)
                ]
            ]
        else:
            sampler = esmif1.Sampler(model, precision=precision)
            # every batch of every chain is one call, enqueued behind the one before while its designs are built; sample index = position in the chain's run
            calls = [
                {"backbones": [backbone], "num": min(batch, num - first), "first": first, "temperature": temperature, "seed": seed}
                for backbone in backbones
                for first in range(0, num, batch)
            ]
            results = iter(sampler.sample_stream(calls))
            rows = []
            for _ in backbones:
                designs = [d for _ in range(0, num, batch) for d in next(results)[0]]
                rows.append(
                    [{"sequence": d.sequence, "negative_log_likelihood": d.negative_log_likelihood, "sequence_recovery": d.recovery} for d in designs]
                )
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as error:
        raise click.ClickException(str(error)) from error
    chain_rows = [{"chain": c, "residues": b.target_length, "results": r} for c, b, r in zip(chains, backbones, rows, strict=True)]
    document = {"model": "esm_if1_gvp4_t16_142M_UR50", **chain_rows[0]} if len(chains) == 1 else {"model": "esm_if1_gvp4_t16_142M_UR50", "chains": chain_rows}
    click.echo(json.dumps(document, indent=2))
    return 0


@click.command("esmif1", short_help="ESM-IF1 inverse folding: sequences for a chain's backbone.")
@_esmif1_options
def esmif1_sample_command(**options: Any) -> int:
    """``design sample esmif1 STRUCTURE --checkpoint W --chain A [--num N]``: design sequences for a backbone.

    Prints JSON: per sequence its negative log-likelihood and its recovery against the native one. Multi-chain files:
    the other chains are encoded as context, as in the original's ``multichain_util``.
    """
    return _esmif1(mode="sample", **options)


@click.command("esmif1", short_help="ESM-IF1 likelihoods of given sequences on a backbone.")
@_esmif1_options
def esmif1_score_command(**options: Any) -> int:
    """``design score esmif1 STRUCTURE --checkpoint W --chain A --sequence S``: the likelihood of sequences on a backbone.

    Prints JSON: per sequence ``ll_fullseq`` and ``ll_withcoord``, the original's two averages.
    """
    return _esmif1(mode="score", **options)


@design.command("esmif1", hidden=True)
@_esmif1_options
def esmif1_command(**options: Any) -> int:
    """Run the older spelling of ``design sample esmif1`` / ``design score esmif1`` (scores when --sequence is given)."""
    return _esmif1(mode="auto", **options)


@design.command("train")
@click.option(
    "--model",
    default="flow",
    show_default=True,
    type=click.Choice(["flow", "autoencoder", "boltzgen", "pxdesign", "apnovo", "proteinmpnn", "ligandmpnn"]),
    help="Which model to train: RFD4-Proteina's flow model or autoencoder, BoltzGen, ProteinMPNN / LigandMPNN "
    "(--data: the cache of `mpnn-prepare`; --init: a released .pt or a checkpoint; hyper-parameters through --set), or PXDesign-d "
    "(--data: a set built by `foldjet design pxdesign-smoke-data`), or AlphaProtein Novo "
    "(--data: .npz structures from `foldjet design apnovo-train-data`; none or --smoke-data: "
    "the synthetic set; hyper-parameters through --set KEY=VALUE, e.g. --set batch=16).",
)
@click.option(
    "--weights",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Downloaded nvidia/RFD4-Proteina directory (training starts from it); apnovo: the "
    "directory of your own generator.bin.zst to start from (needs --accept-terms).",
)
@click.option(
    "--accept-terms",
    "accept_terms",
    is_flag=True,
    help="apnovo with --weights: you have read the weights terms printed on every run and accept them yourself; never implied.",
)
@click.option(
    "--data",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Upstream's DATA_PATH (the RFD4 tutorial reads DATA/test_dataset); for "
    "BoltzGen upstream's training_data directory (targets/, msa/, mols/).",
)
@click.option(
    "--boltzgen-config",
    default="small",
    show_default=True,
    help="BoltzGen: upstream's training configuration (small, large, inverse_folding) "
    "or the path of a YAML.",
)
@click.option(
    "--steps",
    default=None,
    type=click.IntRange(min=1),
    help="BoltzGen: stop after this many optimiser updates (default: upstream's own).",
)
@click.option(
    "--seed",
    default=0,
    show_default=True,
    type=int,
    help="The run's seed (docs/guides/DESIGN_SEED.md).",
)
@click.option(
    "--dtype",
    default="tf32",
    show_default=True,
    type=click.Choice(["tf32", "bf16"]),
    help="BoltzGen: precision of the engine's diffusion blocks: upstream's fp32 on "
    "TF32 tensor cores, or bf16 operands.",
)
@click.option(
    "--smoke-data",
    is_flag=True,
    help="BoltzGen: --data is a few-structure smoke set (no filters, no validation "
    "loop); build one with `foldjet design train-smoke-data`.",
)
@click.option(
    "--out",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Run directory: logs and checkpoints.",
)
@click.option(
    "--experiment",
    default=None,
    show_default=True,
    help="Upstream experiment (experiment_ae for the autoencoder). Default: test_dataset.",
)
@click.option(
    "--recipe",
    default=None,
    type=click.Choice(["pretrain", "finetune"]),
    help="The paper's flow-training stage (Table S12) instead of --experiment: "
    "pretrain from scratch (512 examples per update, crop 256) or LoRA finetune "
    "from --init (256 per update, crop 384); the batch is kept over the GPUs given. "
    "The training data are upstream's release datasets under --data.",
)
@click.option(
    "--init",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Pretrained flow checkpoint the finetune recipe starts from (Lightning .ckpt).",
)
@click.option(
    "--nodes",
    default=1,
    show_default=True,
    type=click.IntRange(min=1),
    help="Nodes of --gpus GPUs each (one SLURM task per GPU on every node). Flow only.",
)
@click.option(
    "--engine",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "off"]),
    help="auto: trunk on foldjet-engine (H100, RTX 5090). off: upstream's trunk. Flow only.",
)
@click.option(
    "--graph/--no-graph",
    default=True,
    show_default=True,
    help="Run the forward and backward of a step as a CUDA graph.",
)
@click.option(
    "--gpus",
    default=1,
    show_default=True,
    type=click.IntRange(min=1),
    help="GPUs on this node, one process each: launch under `srun --ntasks-per-node=N` "
    "(gradients averaged once per optimizer update). Flow only.",
)
@click.option(
    "--set",
    "overrides",
    multiple=True,
    metavar="KEY=VALUE",
    help="Further rfd4-train override; repeatable.",
)
def train_command(  # noqa: PLR0913
    *,
    gpus: int,
    nodes: int,
    weights: Path | None,
    boltzgen_config: str,
    steps: int | None,
    seed: int,
    dtype: str,
    smoke_data: bool,
    data: Path | None,
    accept_terms: bool,
    out: Path,
    experiment: str | None,
    recipe: str | None,
    init: Path | None,
    model: str,
    engine: str,
    graph: bool,
    overrides: tuple[str, ...],
) -> int:
    """Train a design model (``--model``): the one dispatch of ``foldjet.design.training.cli``."""
    from foldjet.design.training import cli as training_cli

    request = training_cli.Request(
        model=model, out=out, seed=seed, graph=graph, overrides=overrides, data=data, weights=weights, init=init,
        steps=steps, gpus=gpus, nodes=nodes, engine=engine, dtype=dtype, smoke_data=smoke_data,
        accept_terms=accept_terms, boltzgen_config=boltzgen_config, experiment=experiment, recipe=recipe,
    )
    try:
        return training_cli.run(request)
    except (ImportError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error


@design.command(
    "apnovo-train-data",
    help="Write protein structures (.cif / .cif.gz) as atom37 .npz shards for `design train --model apnovo --data DIR`.",
)
@click.argument("cif", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", required=True, type=click.Path(file_okay=False, path_type=Path))
def apnovo_train_data_command(cif: tuple[Path, ...], out: Path) -> int:
    """``foldjet design apnovo-train-data a.cif b.cif --out DIR``."""
    try:
        from foldjet.design.apnovo import train_data

        written = train_data.prepare(list(cif), out)
    except (ImportError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{written} structures under {out}")
    return 0


@design.command(
    "pxdesign-build-data",
    help="Featurize PDB complexes (a directory of .cif / .cif.gz) into PXDesign training shards.",
)
@click.argument("cif_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--out", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--count", default=200, show_default=True, type=int, help="Entries to try (first by name).")
@click.option("--crop", default=640, show_default=True, type=int)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option("--workers", default=12, show_default=True, type=int)
def pxdesign_build_data_command(cif_dir: Path, out: Path, count: int, crop: int, seed: int, workers: int) -> int:
    """``foldjet design pxdesign-build-data ~/data/cif_raw --out SHARDS --count 200``."""
    try:
        from foldjet.design.pxdesign import data as pxdesign_data

        names = pxdesign_data.build_real(pxdesign_data.plain_cifs(cif_dir, count, out, seed), out, seed=seed, crop=crop, workers=workers)
    except (ImportError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{len(names)} shards under {out}")
    return 0

@design.command(
    "pxdesign-smoke-data",
    help="Build a few-complex PXDesign training set (upstream's featurizer) for smoke runs and timing.",
)
@click.argument("cif", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--pair", "pairs", multiple=True, required=True, help="TARGET:BINDER[:CROP] chains of CIF; repeatable.")
@click.option("--out", required=True, type=click.Path(file_okay=False, path_type=Path))
def pxdesign_smoke_data_command(cif: Path, pairs: tuple[str, ...], out: Path) -> int:
    """``foldjet design pxdesign-smoke-data 5o45.cif --pair A:B:1-116 --out DIR``."""
    try:
        from foldjet.design.pxdesign import data as pxdesign_data

        entries = [(cif, *pxdesign_data.parse_entry(p)) for p in pairs]
        names = pxdesign_data.build(entries, out)
    except (ImportError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{len(names)} records under {out}: {', '.join(names)}")
    return 0


@design.command(
    "train-smoke-data",
    help="Build a few-structure BoltzGen training set (upstream's parser) for smoke runs and timing.",
)
@click.argument("cif", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--mols-zip",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Upstream's mols.zip (the CCD dictionary).",
)
def train_smoke_data_command(cif: tuple[Path, ...], out: Path, mols_zip: Path) -> int:
    """``foldjet design train-smoke-data a.cif b.cif --out DIR --mols-zip mols.zip``."""
    try:
        from foldjet.design.boltzgen import data as boltzgen_data

        ids = boltzgen_data.build(cif, out, mols_zip)
    except (ImportError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{len(ids)} records under {out}: {', '.join(ids)}")
    return 0


def _read_rfd4_checkpoint_ahead(model: str, weights: Path | None, arguments: tuple[str, ...]) -> None:
    """Start reading the native RFD4 checkpoint: it needs neither Python nor the GPU, so it runs behind the imports that follow."""
    if model == "rfd4" and weights is not None and not arguments:
        from foldjet.design.prefetch import prefetch

        prefetch(weights / "model.safetensors" if weights.is_dir() else weights)


#: generators whose designs reach the sequence stage in this process (``--mpnn``); the
#: others write files for ``design sample``.
_MPNN_CONNECTED = ("apnovo", "bindcraft", "bindcraft2", "genie3")
#: generators run through the program driver whose sampled coordinates FoldJet holds
#: (``GenerationSpec.handoff``).
_HANDOFF_MODELS = ("pxdesign", "rfd4")
#: native generators with no sequence stage to hand designs to, and why (none now: Genie 3 and the native RFD4 hand their C-alpha traces to the
#: C-alpha-only MPNN checkpoint)
_NO_MPNN: dict[str, str] = {}


def _calpha_stage(model: str, settings: dict) -> bool:
    """Whether the sequence stage reads a C-alpha trace: the native generators (Genie 3, RFD4's native path) hold nothing else.

    Genie 3 has no other route; RFD4 has its upstream program (full atoms) and takes the native path only when the settings name a C-alpha-only
    checkpoint (``--mpnn-variant ca_v_48_020``).
    """
    if model == "genie3":
        return True
    return Path(str(settings.get("checkpoint", ""))).name.startswith("ca_")


def _output_of(arguments: tuple[str, ...]) -> Path | None:
    """Return the ``-o``/``--out``/``--dump_dir`` directory of a command, if any."""
    for position, word in enumerate(arguments[:-1]):
        if word in ("-o", "--out", "--out_dir", "--dump_dir"):
            return Path(arguments[position + 1])
    return None


def _sequence_stage(settings: dict | None) -> object | None:
    """Return the stage (:class:`~foldjet.design.fused.SequenceStage`) of ``--mpnn``.

    ``fix_motif`` is apnovo's.
    """
    if settings is None:
        return None
    from foldjet.design.fused import stage_class

    return stage_class(settings).from_keywords(settings)


def _mpnn_stage(
    model: str,
    wanted: bool,  # noqa: FBT001
    config: Path | None,
    out: Path | None,
    seed: int,
    arguments: tuple[str, ...] = (),
) -> dict | None:
    """Return the keywords of the generator's sequence stage.

    These are the keywords for ``--mpnn``, or ``None`` without it.

    One settings table with `design sample` (:mod:`foldjet.design.mpnn.settings`):
    built-in defaults < the generator's upstream pipeline
    (``fused.UPSTREAM_DEFAULTS``) < ``--mpnn-config`` < the ``--mpnn-*`` options. Every
    problem is reported at once; the effective settings
    (checkpoint resolved, sources named) are printed once and recorded next to the
    sequences (``mpnn_settings.json``) and in the stage's report.
    """
    from foldjet.design.mpnn import settings as mpnn_settings

    given = mpnn_settings.given(fused=True)
    if not wanted:
        if given or config is not None:
            message = "--mpnn-* options need --mpnn (--mpnn-config too)"
            raise click.UsageError(message)
        return None
    if model not in _MPNN_CONNECTED:
        from foldjet.design import generation

        try:
            row = generation.spec_for(model)
        except KeyError:
            row = None
        if row is None or row.handoff is None:
            why = (
                row.no_handoff if row is not None else _NO_MPNN.get(model, "")
            ) or f"{model} writes structure files that `foldjet design sample` reads"
            wired = f"{', '.join(_MPNN_CONNECTED)} and {', '.join(_HANDOFF_MODELS)}"
            message = f"--mpnn is wired for {wired}; {why}"
            raise click.UsageError(message)
        if out is None:
            out = _output_of(arguments)
    from foldjet.design.fused import UPSTREAM_DEFAULTS

    try:
        resolved = mpnn_settings.resolve(
            given, file=config, upstream=UPSTREAM_DEFAULTS[model]
        )
        if resolved.out is None:
            if out is None:
                raise mpnn_settings.SettingsError(  # noqa: TRY301
                    ["--mpnn needs --out (or --mpnn-out DIR) for the sequences"]
                )
            resolved = dataclasses.replace(resolved, out=out / "sequences")
        resolved = mpnn_settings.locate(resolved)
    except mpnn_settings.SettingsError as error:
        raise click.UsageError(str(error)) from error
    keywords = resolved.stage_keywords(seed)
    click.echo(f"mpnn settings: {json.dumps(keywords['record'])}", err=True)
    return keywords


def _mpnn_given() -> bool:
    """Whether any --mpnn-* setting was typed (so ``_mpnn_stage`` can refuse it without --mpnn)."""
    from foldjet.design.mpnn import settings as mpnn_settings

    return bool(mpnn_settings.given(fused=True))


def _mpnn_settings(function):  # noqa: ANN001, ANN202
    """Add the MPNN settings as ``--mpnn-*`` options of `design generate`.

    The table is the one `design sample` shares.
    """
    from foldjet.design.mpnn import settings as mpnn_settings

    return mpnn_settings.click_options(function, fused=True)


@design.command(
    "generate",
    cls=_dispatching(_GENERATE_MODELS),
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
)
@click.argument("model", required=False, default="rfd4")
@click.option(
    "--spec",
    "spec_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="rfd4: an rfd4-proteina input YAML.",
)
@click.option(
    "--weights",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="rfd4: downloaded nvidia/RFD4-Proteina directory.",
)
@click.option(
    "--out",
    type=click.Path(file_okay=False, path_type=Path),
    help="rfd4: output directory. Designs already there are not generated again.",
)
@click.option(
    "--num",
    default=1,
    show_default=True,
    type=click.IntRange(min=1),
    help="rfd4: designs per entry of --spec.",
)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option(
    "--deterministic/--no-deterministic",
    default=None,
    show_default=True,
    envvar="FOLDJET_DETERMINISTIC",
    help=(
        "torch deterministic algorithms + the cuBLAS workspace setting: the same "
        "--seed gives the same designs bit for bit in bf16 too (see docs/guides/DESIGN_SEED.md for the cost)."
    ),
)
@click.option(
    "--engine",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "off"]),
    help="auto: the network on foldjet-engine. off: plain upstream.",
)
@click.option(
    "--backend",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "cuda", "triton", "pytorch"]),
    help="pxdesign, boltzgen: engine backend of the blocks (auto: this card's).",
)
@click.option(
    "--graph/--no-graph",
    default=True,
    show_default=True,
    help="Replay the engine trunk from CUDA graphs.",
)
@click.option(
    "--network-graph/--no-network-graph",
    "network",
    default=None,
    help=(
        "With --graph: replay the whole network call of a sampling step as one graph "
        "(default: on; a capture costs ~1 s, 12 of them in a run; off rounds some designs "
        "differently, so a design then depends on the run size)."
    ),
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
    help="rfd4: a further rfd4-generate override; repeatable.",
)
@click.option(
    "--accept-terms",
    "--accept-apn-terms",
    "accept_terms",
    is_flag=True,
    help="apnovo: you have read the weights terms printed on every run and accept them yourself; never implied "
    "(--accept-apn-terms is the older spelling of the same flag).",
)
@click.option(
    "--mpnn",
    "mpnn",
    is_flag=True,
    help="Run ProteinMPNN / LigandMPNN on each design in THIS process, on the "
    "generator's card, from the coordinates the generator holds "
    "(no structure file written and read back between them); writes what "
    "`design sample` writes into --mpnn-out. The settings are `design sample`'s, "
    "with the prefix --mpnn- (or --mpnn-config FILE); the generator's own pipeline "
    "gives the defaults. "
    "Wired for apnovo, pxdesign and rfd4.",
)
@_mpnn_settings
@click.option(
    "--mpnn-config",
    "mpnn_config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A settings file (.yaml / .toml / .json) holding the --mpnn-* settings under "
    "the same names without the prefix (model, variant, checkpoint, num, temperature, "
    "chains, fix, redesign, fix_interface, omit, bias, ligand, seed, batch, items, "
    "argmax, graph, backend, precision, device, out, tables, summary, fix_motif, "
    "writer_threads, queue); the command line wins over it; unknown keys are refused.",
)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def generate_command(
    *,
    model: str,
    spec_file: Path | None,
    weights: Path | None,
    out: Path | None,
    num: int,
    seed: int,
    deterministic: bool | None,
    engine: str,
    backend: str,
    graph: bool,
    network: bool | None,
    compile_: bool,
    overrides: tuple[str, ...],
    accept_terms: bool,
    mpnn: bool,
    mpnn_config: Path | None,
    arguments: tuple[str, ...],
    **_mpnn: object,
) -> int:
    """Design by generation with MODEL: pxdesign, boltzgen, rfd4 (the default), apnovo or esm3.

    pxdesign, boltzgen and rfd4 sample coordinates with a diffusion module whose transformers FoldJet
    puts on the engine; what differs is what a run conditions on and what comes out
    (foldjet.design.generation.spec). PXDesign and BoltzGen take their OWN command
    line, after a ``--``, which FoldJet neither reads nor rewrites:

        foldjet design generate pxdesign -- infer -i target.yaml -o out --N_sample 16
        foldjet design generate boltzgen -- run --output out --num_designs 8

    RFD4-Proteina's is spelled here, because FoldJet also has to tell it which token
    lengths the engine compiled for:

        foldjet design generate rfd4 --spec in.yaml --weights W --out out --num 8

    apnovo (AlphaProtein Novo) runs here too, with --spec/--weights/--out and --accept-terms;
    esm3 (masked decoding) has its own options: ``foldjet design generate esm3 --help``.

    Each release and its weights must be installed; see docs/guides/DESIGN.md.
    """
    stage = _mpnn_stage(model, mpnn, mpnn_config, out, seed, arguments)
    _read_rfd4_checkpoint_ahead(model, weights, arguments)

    if model == "apnovo":
        return _apnovo_generate(
            spec_file, weights, out, seed, accept_terms, arguments, stage
        )

    from foldjet.design import generation

    if deterministic is None:
        deterministic = _DETERMINISTIC_BY_DEFAULT.get(model, False)

    # Native generation path (--spec/--weights/--out, no passthrough arguments)
    native = model in generation.NATIVE_MODELS and not arguments and (stage is None or _calpha_stage(model, stage))
    if model in generation.NOT_NATIVE and not arguments and (spec_file is not None or weights is not None):
        msg = (
            f"{model} has no native generation path: {generation.NOT_NATIVE[model]}. "
            f"Use: foldjet design generate {model} -- <its own command line>"
        )
        raise click.UsageError(msg)
    if native and spec_file is not None and weights is not None and out is not None:
        try:
            task = generation.parse_design_spec(
                spec_file,
                model=model,
                weights=weights,
                out_dir=out,
                num_designs=num,
                seed=seed,
            )
            native_stage = _sequence_stage(stage)
            paths = generation.run_native_generation(task, device="cuda", stage=native_stage)
            if native_stage is not None:
                click.echo(f"sequences: {json.dumps(native_stage.report())}", err=True)
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            raise click.ClickException(str(error)) from error
        click.echo(f"native {model}: wrote {len(paths)} CIF(s) to {out}", err=True)
        return generation.leave(0)

    try:
        row = generation.spec_for(model)
    except KeyError as error:
        raise click.ClickException(str(error)) from error

    live = _sequence_stage(stage)
    use_engine = engine == "auto"
    # a release FoldJet does not translate takes its own command line; one it does
    # (rfd4) takes the typed options, and the two option sets do not mix
    through = row.arguments is generation.passthrough
    if through and (spec_file or weights or out or overrides):
        message = (
            f"{model} takes its own arguments after `--`; "
            "--spec/--weights/--out/--set are rfd4's"
        )
        raise click.UsageError(message)
    if not through and not (spec_file and weights and out):
        message = f"{model} needs --spec, --weights and --out"
        raise click.UsageError(message)

    if through:
        try:
            moved = generation.generate(
                row,
                arguments,
                backend=backend,
                seed=seed,
                deterministic=deterministic,
                stage=live,
            )
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            raise click.ClickException(str(error)) from error
        if live is not None:
            click.echo(f"sequences: {json.dumps(live.report())}", err=True)
        for one in moved:
            click.echo(f"engine: {json.dumps(one)}", err=True)
        return generation.leave(0)

    try:
        from foldjet.design import rfd4

        runners = generation.generate(
            row,
            (spec_file, weights, out),
            arguments={
                "num": num,
                "seed": seed,
                "lengths": rfd4.lengths_for_this_gpu() if use_engine else None,
                "overrides": overrides,
            },
            weights=weights,
            seed=seed,
            deterministic=deterministic,
            stage=live,
            engine=use_engine,
            graph=graph,
            compile=compile_,
            network=True if network is None else network,
        )
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    if live is not None:
        click.echo(f"sequences: {json.dumps(live.report())}", err=True)
    if use_engine:
        click.echo(
            f"engine trunk: {sum(r.calls for r in runners if hasattr(r, 'module'))} "
            f"direct calls, {sum(r.calls for r in runners if hasattr(r, 'model'))} "
            f"network calls, "
            f"{sum(len(r.graphs) for r in runners)} CUDA graphs",
            err=True,
        )
    # the designs are written and the engine is reported: the seconds the interpreter
    # would spend freeing a model and a CUDA context are the user's, not the run's
    return generation.leave(0)


@design.command("esm3", hidden=True, short_help="ESM3-open masked decoding (sequence, structure, SS8, SASA, function).")
@click.option(
    "--weights",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="The directory you downloaded biohub/esm3-sm-open-v1 into (data/weights/*.pth). FoldJet ships no weights.",
)
@click.option("--out", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--generate",
    "generate_tracks",
    multiple=True,
    type=click.Choice(["sequence", "structure", "secondary_structure", "sasa", "function"]),
    help="Track to decode, in order; repeatable. Default: sequence when --structure is given, else sequence then structure.",
)
@click.option("--structure", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="A PDB / mmCIF backbone to condition on (first chain, or --chain).")
@click.option("--chain", help="Chain(s) of --structure: A, A,B (a complex, in that order) or all. Default: the first chain.")
@click.option("--sequence", help="Sequence prompt, `_` for a position to decode (e.g. MK____LL).")
@click.option("--length", type=click.IntRange(min=1), help="Residues, when neither --structure nor --sequence says.")
@click.option("--secondary-structure", "secondary_structure", help="Secondary-structure prompt, 8-class GHITEBSC, `_` free.")
@click.option("--sasa", help="SASA prompt, comma-separated A^2 values, `_` free.")
@click.option(
    "--annotation",
    "annotations",
    multiple=True,
    help="Function / residue annotation of the prompt, START-END=LABEL (1-based, inclusive): an InterPro id (12-60=IPR000719), "
    "a function keyword (5-20=kinase) or a residue annotation (7=active site). Repeatable.",
)
@click.option("--format", "structure_format", default="pdb", show_default=True, type=click.Choice(["pdb", "cif", "both"]), help="Structure files to write.")
@click.option("--num", default=1, show_default=True, type=click.IntRange(min=1), help="Designs.")
@click.option("--steps", default=20, show_default=True, type=click.IntRange(min=1), help="Decoding steps per track.")
@click.option("--strategy", default="random", show_default=True, type=click.Choice(["random", "entropy"]))
@click.option("--schedule", default="cosine", show_default=True, type=click.Choice(["cosine", "linear"]))
@click.option("--temperature", default=1.0, show_default=True, type=float, help="0: greedy.")
@click.option("--anneal/--no-anneal", default=True, show_default=True, help="Temperature annealing over the steps.")
@click.option("--top-p", default=1.0, show_default=True, type=float)
@click.option(
    "--condition-on",
    default="coordinates",
    show_default=True,
    type=click.Choice(["coordinates", "tokens"]),
    help="coordinates: the geometric attention only (the release's default); tokens: the structure tokens as well.",
)
@click.option("--batch-size", default=16, show_default=True, type=click.IntRange(min=1))
@click.option("--seed", default=0, show_default=True, type=int)
@click.option("--graph/--no-graph", default=True, show_default=True, help="Replay the forward from a CUDA graph.")
@click.option(
    "--accept-terms",
    "--i-have-read-the-esm3-terms",
    "acknowledged",
    is_flag=True,
    help="Required in every command: you have read the terms of the weights that are printed first. FoldJet accepts nothing for you "
    "(--i-have-read-the-esm3-terms is the older spelling of the same flag).",
)
def esm3_command(
    *,
    weights: Path,
    out: Path,
    generate_tracks: tuple[str, ...],
    structure: Path | None,
    chain: str | None,
    sequence: str | None,
    length: int | None,
    secondary_structure: str | None,
    sasa: str | None,
    annotations: tuple[str, ...],
    structure_format: str,
    num: int,
    steps: int,
    strategy: str,
    schedule: str,
    temperature: float,
    anneal: bool,
    top_p: float,
    condition_on: str,
    batch_size: int,
    seed: int,
    graph: bool,
    acknowledged: bool,
) -> int:
    """Generate sequence / structure / secondary-structure / SASA tracks with ESM3 (open small).

    \b
    Structure-conditioned sequence design:
      foldjet design generate esm3 --weights W --structure bb.pdb --generate sequence --num 8 --out o
    Sequence, then the structure of that sequence (the release's chain of thought):
      foldjet design generate esm3 --weights W --length 120 --generate sequence --generate structure --out o
    A complex, both chains of the file (a `|` marks the break), written as mmCIF:
      foldjet design generate esm3 --weights W --structure cplx.pdb --chain A,B --generate sequence --format cif --out o
    Function: a sequence for a described function, and the function of a sequence:
      foldjet design generate esm3 --weights W --length 150 --annotation 10-90=IPR000719 --generate sequence --out o
      foldjet design generate esm3 --weights W --sequence MKT... --generate function --out o

    The terms of the weights are printed on every run and the command runs only with --accept-terms.
    ``foldjet design esm3 ...`` is the older spelling of this command.
    """
    from foldjet.design.esm3 import run as esm3_run
    from foldjet.design.esm3.functions import parse_annotation

    tracks = generate_tracks or (("sequence",) if structure is not None else ("sequence", "structure"))
    request = esm3_run.Request(
        weights=weights,
        out=out,
        generate=tuple(tracks),
        num=num,
        structure=structure,
        chain=chain,
        sequence=sequence,
        length=length,
        secondary_structure=secondary_structure,
        sasa=esm3_run.parse_sasa(sasa) if sasa else None,
        annotations=[parse_annotation(a) for a in annotations],
        format=structure_format,
        config={
            "steps": steps,
            "strategy": strategy,
            "schedule": schedule,
            "temperature": temperature,
            "temperature_annealing": anneal,
            "top_p": top_p,
            "condition_on_coordinates_only": condition_on == "coordinates",
        },
        seed=seed,
        graph=graph,
        batch_size=batch_size,
        acknowledged=acknowledged,
    )
    try:
        esm3_run.run(request)
    except (PermissionError, ImportError, OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    return 0


@design.command("mpnn-prepare")
@click.argument(
    "database", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.argument("cache", type=click.Path(file_okay=False, path_type=Path))
@click.option("--resolution", default=3.5, show_default=True, type=float)
@click.option("--workers", default=16, show_default=True, type=click.IntRange(min=1))
@click.option("--limit", type=click.IntRange(min=1), help="Units per split (a trial).")
@click.option(
    "--ligands/--no-ligands",
    default=False,
    show_default=True,
    help="Also store non-protein heavy atoms within 30 A (LigandMPNN).",
)
def mpnn_prepare_command(
    *,
    database: Path,
    cache: Path,
    resolution: float,
    workers: int,
    limit: int | None,
    ligands: bool,
) -> int:
    """Build the ProteinMPNN training cache from the unit DB's lmdb directory."""
    try:
        from foldjet.design.mpnn import data as mpnn_data

        written = mpnn_data.prepare(
            database,
            cache,
            resolution=resolution,
            workers=workers,
            limit=limit,
            ligands=ligands,
        )
    except (ImportError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps(written))
    return 0


@design.command("mpnn-train")
@click.argument("cache", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output", type=click.Path(file_okay=False, path_type=Path))
@click.option("--hours", default=2.0, show_default=True, type=float)
@click.option("--max-steps", default=1_000_000, show_default=True, type=int)
@click.option("--tokens", default=10_000, show_default=True, type=int)
@click.option("--max-length", default=4096, show_default=True, type=int)
@click.option(
    "--length-step",
    default=128,
    show_default=True,
    type=click.IntRange(min=1),
    help="Padding multiple of a training batch (the bucket; one CUDA graph per shape).",
)
@click.option(
    "--model",
    "model",
    type=click.Choice(["protein", "ligand"]),
    default="protein",
    show_default=True,
    help="ligand: LigandMPNN (needs a cache from mpnn-prepare --ligands).",
)
@click.option("--atoms", default=25, show_default=True, type=click.IntRange(min=1))
@click.option(
    "--neighbors",
    type=click.IntRange(min=1),
    help="Neighbours per residue [default: 48; ligand 32].",
)
@click.option(
    "--noise", type=float, help="Backbone noise in A [default: 0.2; ligand 0.1]."
)
@click.option("--dropout", default=0.1, show_default=True, type=float)
@click.option("--compile/--no-compile", "compile_", default=False, show_default=True)
@click.option("--graph/--no-graph", default=True, show_default=True)
@click.option(
    "--precapture/--no-precapture",
    default=True,
    show_default=True,
    help="Capture the graph of every padded shape before the first step.",
)
@click.option("--workers", default=6, show_default=True, type=int)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option("--log-every", default=500, show_default=True, type=int)
@click.option("--validate-every", default=5000, show_default=True, type=int)
@click.option("--validation-clusters", default=3000, show_default=True, type=int)
@click.option(
    "--init-from",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Start from a released .pt or a checkpoint of this command.",
)
@click.option(
    "--eval-only",
    is_flag=True,
    help="Only validate --init-from; train nothing.",
)
def mpnn_train_command(
    *,
    cache: Path,
    output: Path,
    compile_: bool,
    init_from: Path | None,
    eval_only: bool,
    **options: float | str | None,
) -> int:
    """Train ProteinMPNN or LigandMPNN on CACHE (from mpnn-prepare) into OUTPUT."""
    try:
        from foldjet.design.mpnn import train as mpnn_train

        neighbors, noise = mpnn_train.model_defaults(str(options["model"]))
        options["neighbors"] = neighbors if options["neighbors"] is None else options["neighbors"]
        options["noise"] = noise if options["noise"] is None else options["noise"]

        config = mpnn_train.TrainConfig(
            cache=str(cache),
            output=str(output),
            compile=compile_,
            init_from=str(init_from) if init_from else None,
            **options,
        )
        if eval_only:
            click.echo(json.dumps(mpnn_train.evaluate(config)))
        else:
            mpnn_train.train(config)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    return 0


@design.command(
    "binder",
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option(
    "--backend",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "cuda", "triton", "pytorch"]),
    help="Engine backend of the diffusion transformers (auto: this card's).",
)
@click.argument("model", required=False, default=BINDER_MODEL)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def binder_command(
    *, backend: str, model: str, arguments: tuple[str, ...], seed: int
) -> int:
    """Design binders with MODEL: pxdesign (the default) or boltzgen.

    The older name of ``foldjet design generate``, kept working. ARGUMENTS are the
    release's own, passed through untouched:

        foldjet design binder -- infer -i target.yaml -o out --N_sample 16
        foldjet design binder boltzgen -- run --output out --num_designs 8

    The release must be installed; the engine runs the transformers inside it and
    upstream does the rest, including the output files.

    The engine saves per call of the diffusion module, so PXDesign's
    ``--sample_diffusion_chunk_size`` (10 designs a call by default) is worth raising:
    at 64 designs a call the sampling of the quick-start target was 7.7 times upstream's
    instead of 3.9 (docs/guides/DESIGN.md).
    """
    from foldjet.design import generation

    # `binder -- infer ...`, the line this help gives, reaches click as one list of
    # positionals and MODEL takes the first: put a word that is not a model back
    model, arguments = generation.model_and_arguments(
        model, arguments, default=BINDER_MODEL
    )
    try:
        row = generation.spec_for(model)
    except KeyError as error:
        raise click.ClickException(str(error)) from error
    if row.arguments is not generation.passthrough:
        message = f"{model} is not a passthrough release; use `foldjet design generate`"
        raise click.UsageError(message)
    try:
        moved = generation.generate(row, arguments, backend=backend, seed=seed)
    except ImportError as error:
        raise click.ClickException(str(error)) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    for one in moved:
        click.echo(f"engine: {json.dumps(one)}", err=True)
    return generation.leave(0)


@design.command("hallucinate")
@click.argument("model", required=False, default="bindcraft")
@click.option(
    "--settings",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="bindcraft: settings_advanced JSON; bindcraft2: a campaign JSON. Its weights and "
    "schedule replace the row's",
)
@click.option(
    "--hotspots",
    help="bindcraft2: target residues the binder should contact, by the structure's own "
    "numbering (54,56,66-70).",
)
@click.option(
    "--mpnn-weights",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="bindcraft2: one of BindCraft2's ProteinMPNN variants (weights_negative/v_48_020.npz). With --validation-weights it switches on the validation stage: redesign each passing design, refold the candidates, filter and rank (written to OUT/validation).",
)
@click.option(
    "--validation-weights",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="bindcraft2: AlphaFold-Multimer parameter sets the design did not use (repeatable), for the validation refolds.",
)
@click.option(
    "--length-bucket",
    default=64,
    show_default=True,
    type=click.IntRange(0, 512),
    help="bindcraft2: pad the complex (target + binder) to a multiple of this many residues, so one captured shape serves several binder lengths; padding is masked and results match the unpadded run (0 = run at the exact length).",
)
@click.option(
    "--lanes",
    default=1,
    show_default=True,
    type=click.IntRange(1, 8),
    help="bindcraft2: designs run side by side on one card, each with its own model copy and "
    "captured graphs; their replays fill each other's idle gaps. A run is reproducible for a "
    "given lane count.",
)
@click.option(
    "--binder-length",
    default=100,
    show_default=True,
    help="Residues to hallucinate (the greedy stage's tries scale with it).",
)
@click.option("--seed", default=0, show_default=True, help="Trajectory seed.")
@click.option(
    "--target",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The target: a PDB/mmCIF (bindcraft, ef2inv) or a Boltz yaml (boltzdesign1). "
    "Given, the command RUNS designs; without it the procedure is printed.",
)
@click.option("--chain", default="A", show_default=True, help="Target chain (bindcraft, ef2inv).")
@click.option(
    "--weights",
    multiple=True,
    type=click.Path(exists=True, path_type=Path),
    help="bindcraft: params_model_*_multimer_v3.npz (repeat for more parameter sets; "
    "one is drawn per step); boltzdesign1: Boltz-1's .ckpt; ef2inv: an ESMFold2 "
    "directory (config.json + model.safetensors), repeated for the replicates.",
)
@click.option(
    "--esmc",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="ef2inv: the ESM-C 6B directory (config.json + safetensors); default is the "
    "Hugging Face id in the ESMFold2 config.",
)
@click.option(
    "--ccd",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="boltzdesign1: Boltz's ccd.pkl; ef2inv: ESMFold2's ccd.pkl.",
)
@click.option(
    "--out", type=click.Path(file_okay=False, path_type=Path), help="Output directory."
)
@click.option(
    "--num-designs",
    default=1,
    show_default=True,
    type=click.IntRange(min=1),
    help="Designs run back to back in this one process; design i uses "
    "derive(seed, 'trajectory', i).",
)
@click.option(
    "--graph/--no-graph",
    default=True,
    show_default=True,
    help="Capture the gradient step once and replay it for every design.",
)
@click.option(
    "--recycles",
    default=0,
    show_default=True,
    help="boltzdesign1 recycling rounds (upstream default 0; the final structure prediction uses 3). The gradient flows "
    "through every round, as upstream's; each round is checkpointed to fit 80 GB.",
)
@click.option(
    "--dry-run", is_flag=True, help="Print the procedure even when --target is given."
)
@click.option("--json", "as_json", is_flag=True, help="Print the procedure as JSON.")
@colabdesign_options
@click.option(
    "--mpnn",
    "mpnn",
    is_flag=True,
    help="Run ProteinMPNN on each ACCEPTED design in THIS process, on the loop's card, from the coordinates the loop holds (the same hand-off `design generate MODEL --mpnn` uses); "
    "writes what `design sample` writes into OUT/sequences. Settings: --mpnn-* (the table of `design sample`) or --mpnn-config FILE; the model's own pipeline gives the defaults "
    "(bindcraft: soluble v_48_020, T 0.1, 20 sequences, interface fixed; bindcraft2: negative v_48_020, T 0.1, 10 sequences). Wired for bindcraft and bindcraft2.",
)
@_mpnn_settings
@click.option(
    "--mpnn-config",
    "mpnn_config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A settings file (.yaml / .toml / .json) with the --mpnn-* settings under the names without the prefix; the command line wins.",
)
@click.option(
    "--mpnn-rejected",
    "mpnn_rejected",
    is_flag=True,
    hidden=True,
    help="With --mpnn: also hand over the trajectories the filters rejected (upstream does not); for smoke tests of a model whose filters pass nothing at a small budget.",
)
@click.option(
    "--deterministic/--no-deterministic",
    default=None,
    show_default=True,
    envvar="FOLDJET_DETERMINISTIC",
    help="torch deterministic algorithms + the cuBLAS workspace setting for the run.",
)
def hallucinate_command(
    *,
    deterministic: bool | None,
    model: str,
    settings: Path | None,
    hotspots: str | None,
    lanes: int,
    length_bucket: int,
    mpnn_weights: Path | None,
    validation_weights: tuple[Path, ...],
    binder_length: int,
    seed: int,
    as_json: bool,
    target: Path | None,
    chain: str,
    weights: tuple[Path, ...],
    esmc: Path | None,
    ccd: Path | None,
    out: Path | None,
    num_designs: int,
    graph: bool,
    recycles: int,
    dry_run: bool,
    mpnn: bool,
    mpnn_config: Path | None,
    mpnn_rejected: bool = False,
    **_mpnn: object,
) -> int:
    """Binder design by gradient descent on a sequence, with MODEL as a parameter.

    MODEL is bindcraft (the default), bindcraft2, boltzdesign1, ef2inv, mosaic or colabdesign. They are one
    procedure over rows of data (``foldjet.design.hallucination.spec``), and this
    prints the procedure the chosen row describes: every stage with the options that
    ramp over it, the loss terms and their weights, and the sequence parameterisation.

        foldjet design hallucinate ef2inv
        foldjet design hallucinate bindcraft --settings default_4stage_multimer.json

    With ``--target`` the command RUNS ``--num-designs`` designs of that target in one
    process (the model, the features and the captured step are built once), writing
    ``design_NNNNN.npz`` (+ ``.pdb``), ``summary.csv`` and ``summary.json`` to ``--out``:

        foldjet design hallucinate bindcraft --target t.cif --weights params_model_1_multimer_v3.npz --out o
        foldjet design hallucinate ef2inv --target t.cif --weights ESMFold2-Experimental-Fast \
            --weights ESMFold2-Experimental-Fast-Cutoff2025 --esmc ESMC-6B --ccd ccd.pkl --out o

    Each model's own release must be installed; see docs/guides/DESIGN.md. From Python the
    same loop is :class:`foldjet.design.hallucination.Hallucination` over
    :func:`foldjet.design.hallucination.ef2inv.predictor`, :func:`foldjet.design.hallucination.boltzdesign.predictor`
    or :class:`foldjet.design.af2.AF2Multimer`.
    """
    from foldjet.design.colabdesign_cli import extras, runs_without_target
    from foldjet.design.hallucination import handoff, runner

    stage = None
    if mpnn or mpnn_config is not None or _mpnn_given():
        if mpnn and model not in handoff.CONNECTED:
            message = f"--mpnn is wired for {', '.join(handoff.CONNECTED)}; {handoff.NOT_CONNECTED.get(model, 'this model holds no atom37 coordinates')}"
            raise click.UsageError(message)
        stage = _mpnn_stage(model, mpnn, mpnn_config, out, seed)

    if deterministic is None:
        deterministic = _DETERMINISTIC_BY_DEFAULT.get(model, False)
    options = runner.Options(
        model=model, binder_length=binder_length, seed=seed, target=target, chain=chain,
        weights=weights, esmc=esmc, ccd=ccd, out=out, settings=settings, hotspots=hotspots,
        lanes=lanes, length_bucket=length_bucket, mpnn_weights=mpnn_weights,
        validation_weights=validation_weights, num_designs=num_designs, graph=graph,
        recycles=recycles, deterministic=deterministic, mpnn=stage, mpnn_rejected=mpnn_rejected,
        extra=extras(**_mpnn),
    )
    if (target is not None or runs_without_target(model, options.extra, out)) and not dry_run:
        return runner.run(options)
    return runner.describe(options, as_json=as_json)


def _apnovo_generate(
    manifest: Path | None,
    weights: Path | None,
    out: Path | None,
    seed: int,
    accepted: bool,  # noqa: FBT001
    arguments: tuple[str, ...],
    stage: dict | None = None,
) -> int:
    """``generate apnovo --spec MANIFEST --weights DIR --out DIR --accept-terms`` [-- --batch N --steps N --ccd components.cif.gz --noise auto|ahead|single]: AlphaProtein Novo natively (terms shown, flag required)."""
    from foldjet.design import terms  # noqa: PLC0415
    from foldjet.design.apnovo import features, generate  # noqa: PLC0415

    if manifest is None or weights is None or out is None:
        message = "apnovo needs --spec (the manifest), --weights (the directory holding your generator.bin.zst) and --out"
        raise click.UsageError(message)
    options = {"--batch": 8, "--steps": None, "--ccd": None, "--noise": "auto"}
    it = iter(arguments)
    for key in it:
        if key not in options:
            raise click.UsageError(f"apnovo: unknown argument {key} (known: --batch N, --steps N, --ccd components.cif[.gz], --noise auto|ahead|single)")
        options[key] = next(it) if key in ("--ccd", "--noise") else int(next(it))
    if options["--noise"] not in ("auto", "ahead", "single"):
        raise click.UsageError("apnovo: --noise is auto, ahead or single")
    try:
        return generate.run(
            manifest=manifest,
            weights=weights,
            out=out,
            accepted=accepted,
            seed=seed,
            batch=options["--batch"],
            steps=options["--steps"],
            ccd=Path(options["--ccd"]) if options["--ccd"] else None,
            stage=stage,
            noise=options["--noise"],
        )
    except (
        terms.TermsNotAccepted,
        features.NotPorted,
        FileNotFoundError,
        ValueError,
    ) as error:
        raise click.ClickException(str(error)) from error


# The models whose own command line a capability verb dispatches to (`design generate esm3 ...`,
# `design sample esmif1 ...`, `design score esmif1 ...`); their older top-level spellings stay, hidden.
_GENERATE_MODELS["esm3"] = esm3_command
_SAMPLE_MODELS["esmif1"] = esmif1_sample_command
_SCORE_MODELS["esmif1"] = esmif1_score_command
