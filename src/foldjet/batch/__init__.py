"""Many inputs on one or more GPUs: `predict_batch` / ``foldjet fold-batch``.

One worker process per GPU loads the model once and runs the targets the parent assigns it: inputs sorted by size bucket (CUDA graphs stay
warm), the largest work first, idle GPUs take queued work from busy ones, the next targets' inputs and featurisations prepared on the CPU
while the GPU runs, each seed's decoding and file writing off the GPU thread, failed targets retried (out of memory with CUDA graphs:
without graphs), dead workers respawned, finished targets skipped on a re-run. Optional: trunk seeds of a small target sampled together
(``group_seeds``), several workers per GPU for small targets under CUDA MPS (``small_concurrency``).

Outputs: ``<out>/<target>/seed-<s>/`` holds exactly the files of ``foldjet fold MODEL --spec INPUT --seed s --out ...`` (the same
predictions, byte for byte, with the same configuration; see docs/guides/BATCH.md), and ``<out>/<target>/`` adds ``ranking.csv`` (every
sample of every seed, best first), ``batch.json`` and ``done``.
"""
# ruff: noqa: PLC0415 - the GPU-free parent imports the input stack lazily

from __future__ import annotations

import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "BatchResult",
    "add_msa_server_msas",
    "collect_inputs",
    "plan_batch",
    "predict_batch",
]

_SUFFIXES = (".yaml", ".yml", ".json", ".fasta", ".fa", ".faa", ".fas")


@dataclass(frozen=True)
class BatchResult:
    """What a batch run did: its directory, the targets done / failed, the scheduler summary."""

    out: Path
    done: tuple[str, ...]
    failed: tuple[str, ...]
    skipped: tuple[str, ...]
    summary: dict[str, Any] = field(repr=False)

    def target_dir(self, name: str) -> Path:
        """``<out>/<name>``: its ``seed-*/`` runs, ``ranking.csv``, ``batch.json``."""
        return self.out / name


def collect_inputs(inputs: str | Path | Iterable[str | Path]) -> list[Path]:
    """Input files of a batch: a directory (its ``*.yaml`` / ``*.yml`` / ``*.json`` / FASTA files, sorted), a list file (``.txt``: one path per line,
    relative to the list), one input file, or an iterable of any of these.
    """
    if isinstance(inputs, (str, Path)):
        path = Path(inputs).expanduser()
        if path.is_dir():
            return sorted(
                p.resolve()
                for p in path.iterdir()
                if p.suffix.lower() in _SUFFIXES and p.is_file()
            )
        if path.suffix.lower() == ".txt":
            lines = [line.strip() for line in path.read_text().splitlines()]
            return [
                (path.parent / line).expanduser().resolve()
                for line in lines
                if line and not line.startswith("#")
            ]
        if not path.exists():
            raise FileNotFoundError(path)
        return [path.resolve()]
    files: list[Path] = []
    for entry in inputs:
        files.extend(collect_inputs(entry))
    return files


def sanitised_name(name: str | None, path: Path) -> str:
    """The directory a target gets under ``--out``: its own name, else the file's."""
    chosen = name if name and name != "prediction" else path.stem
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in chosen)


def spec_name(path: Path) -> str:
    """The name `plan_batch` will give a YAML spec (before the spec is loaded).

    `plan_batch` names a target from the spec's own ``name`` as written, so the name
    is taken from the file here too: ``Query.name`` is not it (`foldjet.query` puts
    that through ``target_name``, which folds runs of odd characters and trims to 64
    characters, and a check against it would refuse names that do not collide).
    """
    import yaml

    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        data = None  # read_query reports a spec it cannot read
    name = data.get("name") if isinstance(data, dict) else None
    return sanitised_name(name, path)


def _name_of(inputs: Any, path: Path) -> str:
    return sanitised_name(inputs.name, path)


def _target_name(source: Any, path: Path) -> str:
    """The name `plan_batch` will give a FASTA / JSON input (before it is loaded)."""
    name = source.get("name") if isinstance(source, dict) else None
    if name is None and isinstance(source, Path):
        try:
            name = json.loads(source.read_text()).get("name")
        except (OSError, ValueError, AttributeError):
            name = None
    return sanitised_name(name, path)


def add_msa_server_msas(files: list[Path], out: Path, log: Any = print) -> list[Path]:
    """Fetch MSAs (``foldjet fold --msa-server``) for every FASTA / JSON input without one.

    Returns the files to fold: for each input that gained an alignment, a JSON copy
    under ``<out>/inputs_msa/``; targets already finished in ``out`` are left alone
    (a re-run does not search again). Inputs are searched one after the other (the
    server is shared); the A3M files are cached in ``<out>/msa/`` by sequence. A
    rate limit (HTTP 429), an outage or a timeout stops the batch before any GPU
    work, with no retries.
    """
    from foldjet.errors import InputError
    from foldjet.msa_server import add_msas
    from foldjet.query import read_query

    folder = out / "inputs_msa"
    prepared = []
    for number, path in enumerate(files, start=1):
        if path.suffix.lower() in {".yaml", ".yml"}:
            message = (
                f"{path}: --msa-server works with FASTA / AF3 JSON inputs, not YAML "
                "specs (a YAML input names its MSA files itself)"
            )
            raise InputError(message)
        query = read_query(path)
        name = _target_name(query.source, path)
        if (out / name / "done").exists():
            prepared.append(path)
            continue
        log(f"[{number}/{len(files)}] {path.name}: MSAs")
        data = add_msas(query.source, cache=out / "msa", log=log)
        data["name"] = data.get("name") or name
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{name}.json"
        target.write_text(json.dumps(data))
        prepared.append(target)
    return prepared


def plan_batch(
    files: list[Path],
    *,
    runs: int = 1,
    model: str | None = None,
    ccd_db: str | Path | None = None,
    cost_tsv: str | Path | None = None,
    threads: int = 16,
) -> list[dict]:
    """Load every input (validating it), name it, size it and bucket it -> the scheduler items (dicts t, path, tokens, atoms, bucket, cost,
    idx). Names come from the inputs (``name`` of a YAML spec / AF3 JSON), else the file name; two inputs of one name are an error.
    """
    import foldjet as ff
    from foldjet.batch import schedule
    from foldjet.batch.sizes import HeavyAtoms, estimate_size
    from foldjet.models.bucketing import BucketShape

    heavy: dict[str, HeavyAtoms] = {}

    def one(path: Path) -> tuple[str, int, int]:
        inputs = ff.load_inputs(path)
        db = (
            str(inputs.target.spec.ccd_db)
            if inputs.target is not None
            else str(ccd_db or "")
        )
        if db not in heavy:
            if inputs.target is not None:
                heavy[db] = HeavyAtoms(db)
            else:
                from foldjet.data.ccd import default_path

                heavy[db] = HeavyAtoms(ccd_db or default_path())
        tokens, atoms = estimate_size(inputs, heavy=heavy[db])
        return _name_of(inputs, path), tokens, atoms

    with ThreadPoolExecutor(max(1, threads)) as pool:
        sized = list(pool.map(one, files))
    seen: dict[str, Path] = {}
    for (name, _, _), path in zip(sized, files, strict=True):
        if name in seen:
            message = f"two inputs are named {name!r}: {seen[name]} and {path} (give them distinct names)"
            raise ValueError(message)
        seen[name] = path
    if cost_tsv is not None:
        est, _ = schedule.cost_model(Path(cost_tsv))
    else:

        def est(_name: str, tokens: int) -> float:
            return schedule.default_cost(tokens, runs, model)

    items = []
    for idx, ((name, tokens, atoms), path) in enumerate(zip(sized, files, strict=True)):
        shape = BucketShape.select(max(tokens, 1), max(atoms, 1), 1)
        items.append(
            {
                "t": name,
                "path": str(path),
                "tokens": tokens,
                "atoms": atoms,
                "bucket": (int(shape.token_bucket), int(shape.atom_bucket)),
                "cost": round(est(name, tokens), 2),
                "idx": idx,
            }
        )
    items.sort(key=lambda it: (it["bucket"], it["tokens"], it["atoms"], it["t"]))
    return items


def _seeds_arg(seeds: Iterable[int | tuple[int, int]] | None) -> tuple[list[str], int]:
    if seeds is None:
        return [], 1
    parts = [f"{s[0]}:{s[1]}" if isinstance(s, tuple) else str(int(s)) for s in seeds]
    if not parts:
        message = "seeds must not be empty"
        raise ValueError(message)
    return ["--seeds", ",".join(parts)], len(parts)


def _provision_for_workers(
    model: str,
    checkpoint: str | Path | None,
    ccd_db: str | Path | None,
    *,
    download: bool,
) -> None:
    """Fetch what the workers load without: they run with the download off.

    Without this a first batch lost every worker to a missing weight or CCD
    database, with the one actionable line in each worker's own log and
    ``no worker left (respawn limit)`` as the only thing the caller saw.
    """
    from foldjet.models.inference import provision, require_weights

    if download:
        provision(model, weights=checkpoint is None, ccd=ccd_db is None)
    elif checkpoint is None:
        require_weights(model)


def predict_batch(
    inputs: str | Path | Iterable[str | Path],
    out: str | Path,
    *,
    model: str = "af3",
    config: Any = None,
    checkpoint: str | Path | None = None,
    seeds: Iterable[int | tuple[int, int]] | None = None,
    samples: int | None = None,
    gpus: Iterable[int | str] | None = None,
    group_seeds: int = 1,
    group_max_tokens: int = 512,
    small_concurrency: int = 1,
    small_max_tokens: int = 512,
    mps: str = "auto",
    lookahead: int = 2,
    max_fails: int = 2,
    overlap: bool = True,
    feature_workers: int = 3,
    cost_tsv: str | Path | None = None,
    ccd_db: str | Path | None = None,
    worker_args: Iterable[str] = (),
    msa_server: bool = False,
    download: bool = True,
    quiet: bool = False,
) -> BatchResult:
    """Predict every input with one model on one or more GPUs; resumable (finished targets are skipped).

    ``inputs``: a directory, a ``.txt`` list, input files (YAML specs, AF3 JSON or FASTA). ``seeds``: trunk seeds, each run as ``--seed s``
    (trunk seed = diffusion seed), or (trunk, diffusion) pairs; default: the configuration's two seeds, once. ``samples``: diffusion
    samples per seed (default: a YAML spec's own count, else :data:`foldjet.api.DEFAULT_SAMPLES`). ``config``: what ``load_model`` takes (a Config, mapping or YAML path); for speed on many
    inputs use CUDA graphs, e.g. docs/examples/inference/graph-buckets-bf16.yaml. ``gpus``: device indices (default:
    CUDA_VISIBLE_DEVICES, else 0). ``group_seeds`` > 1 samples that many trunk seeds of a target (<= ``group_max_tokens`` tokens) in one
    sampler run: faster on small targets, but other (equally valid) samples than one by one. ``small_concurrency`` > 1 runs that many workers
    per GPU on targets <= ``small_max_tokens`` tokens, under CUDA MPS (``mps``). ``overlap=False`` waits for every seed on the GPU thread.
    ``msa_server=True`` fetches MSAs from the ColabFold server for FASTA / JSON inputs without one (as ``foldjet fold --msa-server``; the
    sequences leave the machine; see `add_msa_server_msas`). The weights and the CCD database are fetched once here, for every worker
    (``download=False``: missing weights stop the batch instead, as ``foldjet fold-batch --no-download`` does).
    """
    from foldjet.api import resolve_config
    from foldjet.batch import runner, schedule

    out = Path(out).expanduser().resolve()
    seed_args, runs = _seeds_arg(seeds)  # a seed that is no seed: before any search
    files = collect_inputs(inputs)
    if not files:
        message = f"no input files in {inputs!r} (YAML specs, AF3 JSON or FASTA)"
        raise ValueError(message)
    if msa_server:
        files = add_msa_server_msas(files, out)
    resolved = resolve_config(config)
    if resolved.execution.scope == "model":
        message = "a batch runs the trunk and the sampler as stages: execution.scope must be denoiser or trunk"
        raise ValueError(message)
    if resolved.execution.benchmark_repeats:
        # timing repeats re-run every forward (same outputs): pointless in a batch
        execution = resolved.execution.model_copy(update={"benchmark_repeats": 0})
        resolved = resolved.model_copy(update={"execution": execution})
    items = plan_batch(files, runs=runs, model=model, ccd_db=ccd_db, cost_tsv=cost_tsv)
    _provision_for_workers(model, checkpoint, ccd_db, download=download)
    names = [it["t"] for it in items]
    todo = set(runner.pending(names, out))
    skipped = tuple(n for n in names if n not in todo)
    items = [it for it in items if it["t"] in todo]
    args = [
        "--config-json",
        json.dumps(resolved.model_dump(mode="json")),
        *seed_args,
        "--group",
        str(int(group_seeds)),
        "--group-max-tokens",
        str(int(group_max_tokens)),
        "--feature-workers",
        str(int(feature_workers)),
    ]
    if samples is not None:
        args += ["--samples", str(int(samples))]
    if checkpoint is not None:
        args += ["--checkpoint", str(Path(checkpoint).expanduser().resolve())]
    if ccd_db is not None:  # AF3 JSON inputs fold against it too, not only the sizing
        args += ["--ccd-db", str(Path(ccd_db).expanduser().resolve())]
    if not overlap:
        args += ["--no-overlap"]
    args += list(worker_args)
    summary = runner.run(
        items,
        out,
        model=model,
        worker_args=args,
        gpus=None if gpus is None else [str(g) for g in gpus],
        lookahead=lookahead,
        max_fails=max_fails,
        small_concurrency=small_concurrency,
        small_max_tokens=small_max_tokens,
        mps=mps,
        listed=len(names),
        cost_desc="measured"
        if cost_tsv
        else f"tokens (foldjet.batch.schedule.default_cost, {model if model in schedule.MODEL_COST else 'AF3 fit'})",
        quiet=quiet,
    )
    failed = tuple(summary.get("failed", ()))
    done = tuple(n for n in names if (out / n / "done").exists() and n not in skipped)
    _write_index(out, names)
    return BatchResult(out, done, failed, skipped, summary)


def _write_index(out: Path, names: list[str]) -> None:
    """``<out>/batch_index.tsv``: every target of the list, its state and best sample (from its batch.json)."""
    lines = ["target\tstate\tbest_seed\tbest_sample\tbest_score\tbest_cif"]
    for name in names:
        d = out / name
        if (d / "done").exists():
            try:
                best = json.loads((d / "batch.json").read_text()).get("best") or {}
            except (OSError, ValueError):
                best = {}
            lines.append(
                f"{name}\tdone\t{best.get('seed', '')}\t{best.get('sample', '')}\t{best.get('score', '')}\t{best.get('cif', '')}"
            )
        elif (d / "failed" / "marker").exists():
            lines.append(f"{name}\tfailed\t\t\t\t")
        else:
            lines.append(f"{name}\tpending\t\t\t\t")
    (out / "batch_index.tsv").write_text("\n".join(lines) + "\n")
