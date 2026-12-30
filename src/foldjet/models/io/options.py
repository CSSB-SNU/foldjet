"""One lightweight fold parser; input preparation and GPU imports live elsewhere."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import rich_click as click

from foldjet.models import known_models
from foldjet.models.config.runtime import IMAGE_KINDS
from foldjet.models.modules.engine.backends import BACKENDS

#: Structures sampled when neither the caller nor the input asks for a count. A YAML
#: spec states its own (``n_diffusion_samples``); a FASTA, a bare command-line sequence
#: and an AF3 JSON input have no such field and get this many, in every entry point
#: (``foldjet fold``, ``foldjet fold-batch``, ``foldjet scaling``, `foldjet.predict`,
#: ``Predictor.__call__`` and ``Predictor.sample_diffusion``, where no count is
#: passed). It lives here, not in `foldjet.api`, because the parsers read it while
#: building ``--samples`` and must not import torch to do it; `foldjet.api` re-exports
#: it as :data:`foldjet.api.DEFAULT_SAMPLES`, which is the documented name.
DEFAULT_SAMPLES = 5


class ModelChoice(click.Choice):
    """A model name; a typo gets the closest names instead of the whole list."""

    def __init__(self) -> None:
        """Accept the registered model names."""
        super().__init__(known_models())

    def convert(self, value: Any, param: Any, ctx: Any) -> Any:
        """Return ``value`` if it names a model, else fail with suggestions."""
        if value in self.choices:
            return value
        close = difflib.get_close_matches(str(value), list(self.choices), n=3)
        hint = f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
        self.fail(
            f"Unknown model {value!r}.{hint} `foldjet models` lists all.", param, ctx
        )
        return None  # unreachable: fail() raises


@dataclass(frozen=True)
class FoldArguments:
    """Explicit CLI overrides; None means preserve the YAML/default value."""

    model: str
    query: str | None = None
    name: str | None = None
    msa_server: bool = False
    download: bool = True
    spec: Path | None = None
    input: Path | None = None
    config: Path | None = None
    checkpoint: Path | None = None
    out: Path | None = None
    ccd_db: Path | None = None
    engine_cache_dir: Path | None = None
    device: str | None = None
    backend: str | None = None
    precision: str | None = None
    mode: str | None = None
    ref_conformers: str | None = None
    seed: int | None = None
    trunk_seed: int | None = None
    diffusion_seed: int | None = None
    recycles: int | None = None
    steps: int | None = None
    samples: int | None = None
    msa_depth: int | None = None
    compile: bool | None = None
    cuda_graph: bool | None = None
    bucketing: bool | None = None
    tf32: bool | None = None
    execution_scope: str | None = None
    max_graphs: int | None = None
    benchmark_repeats: int | None = None
    save_images: tuple[str, ...] = ()


def normalize_image_arguments(arguments: list[str]) -> list[str]:
    """Accept the old space-separated image list as repeated Click options."""
    result = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--":
            result.extend(arguments[index:])
            break
        if argument == "--save-images":
            end = index + 1
            while end < len(arguments) and not arguments[end].startswith("-"):
                end += 1
            values = arguments[index + 1 : end]
            if values:
                result.extend(f"--save-images={value}" for value in values)
            else:
                result.append(argument)
            index = end
        else:
            result.append(argument)
            index += 1
    return result


class FoldCommand(click.RichCommand):
    """Local compatibility translation before the single fold parser."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        """Normalize legacy image flags before Click validation."""
        return super().parse_args(ctx, normalize_image_arguments(args))


@click.command(
    "fold", cls=FoldCommand, context_settings={"help_option_names": ["-h", "--help"]}
)
@click.rich_config(
    help_config={
        "option_groups": {
            "*": [
                {
                    "name": "Input and output",
                    "options": [
                        "model",
                        "input",
                        "--out",
                        "--name",
                        "--msa-server",
                        "--download",
                        "--samples",
                        "--seed",
                        "--device",
                        "--cuda-graph",
                    ],
                },
                {
                    "name": "Model",
                    "options": [
                        "--recycles",
                        "--steps",
                        "--msa-depth",
                        "--precision",
                        "--mode",
                        "--backend",
                        "--ref-conformers",
                        "--trunk-seed",
                        "--diffusion-seed",
                    ],
                },
                {
                    "name": "Advanced",
                    "options": [
                        "--config",
                        "--checkpoint",
                        "--ccd-db",
                        "--compile",
                        "--bucketing",
                        "--tf32",
                        "--execution-scope",
                        "--max-graphs",
                        "--benchmark-repeats",
                        "--save-images",
                        "--help",
                    ],
                },
            ]
        }
    }
)
@click.argument("model", type=ModelChoice(), metavar="MODEL")
@click.argument("input", required=False, metavar="INPUT")
@click.option(
    "--msa-server",
    is_flag=True,
    default=False,
    help="Fetch MSAs for protein chains that have none from the ColabFold "
    "MMseqs2 server (sends the sequences to that external service).",
)
@click.option(
    "--download/--no-download",
    default=True,
    help="Fetch the missing weights and chemical component database (CCD) on "
    "first use (default: on).",
)
@click.option(
    "--name",
    help="Name of the outputs and of the default output directory "
    "(default: the file name; a bare sequence: query).",
)
@click.option(
    "--spec",
    type=click.Path(path_type=Path, dir_okay=False),
    hidden=True,
    help="FoldJet YAML input (same as giving it as INPUT).",
)
@click.option(
    "--input",
    "input_json",
    type=click.Path(path_type=Path, dir_okay=False),
    hidden=True,
    help="AlphaFold 3 JSON input (same as giving it as INPUT).",
)
@click.option(
    "--config",
    type=click.Path(path_type=Path, dir_okay=False),
    help="YAML configuration; explicit CLI options override it.",
)
@click.option(
    "--checkpoint",
    type=click.Path(path_type=Path),
    help="Checkpoint override; otherwise use the model registry.",
)
@click.option(
    "--ccd-db",
    type=click.Path(path_type=Path),
    help="CCD database for adapter input; YAML inputs declare their own.",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    help="Output directory (default: ./foldjet_out/<input name>).",
)
@click.option(
    "--backend",
    type=click.Choice(BACKENDS),
    help="Kernel backend (default: miniworld).",
)
@click.option(
    "--precision",
    type=click.Choice(("bf16", "fp32", "af3_default", "model_default")),
    help="Parameter precision (default: bf16).",
)
@click.option(
    "--mode",
    type=click.Choice(("fast", "exact")),
    help="Model conventions (default: fast).",
)
@click.option(
    "--ref-conformers",
    type=click.Choice(("ccd", "rdkit")),
    help="Reference conformers: CCD coordinates, or the RDKit ones a release "
    "ships (OpenDDE) (default: ccd).",
)
@click.option(
    "--recycles",
    type=click.IntRange(min=1),
    help="Total trunk passes, including the first (default: 10).",
)
@click.option(
    "--steps", type=click.IntRange(min=1), help="Diffusion steps (default: 200)."
)
@click.option(
    "--samples",
    type=click.IntRange(min=1),
    help="Structures to sample (default: 5; a YAML input keeps its own).",
)
@click.option(
    "--msa-depth", type=click.IntRange(min=1), help="Maximum prepared MSA depth."
)
@click.option(
    "--trunk-seed",
    type=click.IntRange(0, 2**32 - 1),
    help="Input, MSA, conformer and trunk randomness.",
)
@click.option(
    "--diffusion-seed",
    type=click.IntRange(0, 2**32 - 1),
    help="Diffusion noise and rigid augmentation.",
)
@click.option(
    "--seed",
    type=click.IntRange(0, 2**32 - 1),
    help="Random seed (default: an AF3 JSON input's modelSeeds, else 0).",
)
@click.option(
    "--compile/--no-compile",
    default=None,
    help="Compile the configured execution boundary.",
)
@click.option(
    "--cuda-graph/--no-cuda-graph",
    default=None,
    help="Sample with CUDA graphs: faster, same outputs "
    "(default: on, except with --compile or another --execution-scope).",
)
@click.option(
    "--bucketing/--no-bucketing",
    default=None,
    help="Pad inputs to supported buckets (default: enabled).",
)
@click.option(
    "--tf32/--no-tf32",
    default=None,
    help="Allow TF32 tensor-core kernels (default: disabled).",
)
@click.option(
    "--execution-scope",
    type=click.Choice(("denoiser", "trunk", "model")),
    help="Compile/graph scope (default: denoiser).",
)
@click.option(
    "--max-graphs",
    type=click.IntRange(1, 32),
    help="Maximum cached graphs (default: 4).",
)
@click.option(
    "--benchmark-repeats",
    type=click.IntRange(0, 20),
    help="Warm timing repetitions (default: 0).",
)
@click.option("--device", help="CUDA device fixed for this model, e.g. cuda:1.")
@click.option(
    "--engine-cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    hidden=True,
    help="Deprecated and ignored: the engine has no autotune cache.",
)
@click.option(
    "--save-images",
    type=click.Choice((*IMAGE_KINDS, "all")),
    multiple=True,
    help="Save diagnostic images; repeat for multiple kinds.",
)
def fold_command(model: str, **options: Any) -> FoldArguments:
    """Predict the structure of INPUT with MODEL.

    INPUT is a FASTA file, an AlphaFold 3 JSON file, a FoldJet YAML file, or a
    sequence (chains separated by ':'). Weights and the chemical component
    database are downloaded on first use.

    \b
    Examples:
      foldjet fold boltz2 complex.fasta
      foldjet fold openfold3 complex.fasta --msa-server --out results/complex
      foldjet fold af3 input.json --samples 5 --seed 1
      foldjet fold protenix1 MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQ

    \b
    FASTA headers (optional): >ID|TYPE or >ID|TYPE|MSA (an .a3m path), TYPE:
    protein, dna, rna, ccd (a CCD code such as ATP), smiles.
    """  # noqa: D301 - "\b" is click's keep-line-breaks marker
    options["query"] = options.pop("input")
    options["input"] = options.pop("input_json")
    arguments = FoldArguments(model=model, **options)
    given = [
        a for a in (arguments.query, arguments.spec, arguments.input) if a is not None
    ]
    if len(given) != 1:
        message = (
            "Give one input: foldjet fold MODEL INPUT (a FASTA, JSON or YAML file, "
            "or a sequence)."
        )
        raise click.UsageError(message)
    if arguments.seed is not None and (
        arguments.trunk_seed is not None or arguments.diffusion_seed is not None
    ):
        message = "Use either --seed or --trunk-seed/--diffusion-seed."
        raise click.UsageError(message)
    return arguments


def parse(model: str, argv: list[str]) -> FoldArguments:
    """Use the same parser for old Python entry points and the public CLI."""
    try:
        result = fold_command.main(
            args=[model, *argv], prog_name="foldjet fold", standalone_mode=False
        )
        if not isinstance(result, FoldArguments):
            raise SystemExit(result if isinstance(result, int) else 0)
    except click.ClickException as error:
        error.show()
        raise SystemExit(error.exit_code) from error
    else:
        return result
