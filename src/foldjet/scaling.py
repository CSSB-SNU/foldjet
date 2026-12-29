"""``foldjet scaling``: one input folded at many seeds (AlphaFold 3's ``modelSeeds``).

Inference scaling on one target: N trunk seeds x K diffusion samples, every (seed,
sample) ranked by AlphaFold 3's ranking score. Each seed runs its own trunk (its MSA
rows drawn by that seed) and its own featurisation (its reference conformers), as
AlphaFold 3 does; diffusion seed = trunk seed, as ``foldjet fold --seed``.

It is ``foldjet fold-batch`` reduced to one input on one GPU, without what only many
inputs need (the parent / worker split, the scheduler, MPS, per-bucket graph release,
resume markers, per-seed input records):

- the input is read and validated once; forked feature processes featurise the next
  seeds while the GPU folds (one AF3 payload per process, only the seed changes);
- the GPU thread runs trunk then sampler per seed; a decode thread waits for each
  seed, ranks its samples (a forked pool) and writes, while the GPU thread goes on;
- outputs: ``ranking_scores.csv`` (every seed x sample), ``timings.json``,
  ``best.json``, and the structures of the best seed (``--save best``, default), of
  every seed (``all``) or none (``none``).
"""
# ruff: noqa: PLC0415 - torch and the model stack load only when a run starts

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

SAVE = ("best", "all", "none")

#: per feature process: the input's FoldInput, its ChemComps, the CCD database, flags
_FEATURES: dict[str, Any] = {}


@dataclass
class _Plan:
    """What the feature processes inherit at fork: the input `_prepare` will see."""

    model: str
    target: Any  # the MSA-capped Input
    ccd_db: str
    bucketing: bool


_PLAN: _Plan | None = None


def _feature_job(seed: int) -> tuple[int, str, Any, float]:
    """Return (seed, signature, features, seconds): what `_prepare` builds for ``seed``.

    One AF3 payload per process, parsed once: its ``modelSeeds`` is the only
    seed-dependent field.
    """
    import torch

    from foldjet.models.io import dense_atoms

    torch.set_num_threads(1)
    plan = _PLAN
    if plan is None:  # pragma: no cover - the pool forks after the plan is set
        message = "feature process forked before the plan"
        raise RuntimeError(message)
    t0 = time.perf_counter()
    if not _FEATURES:
        from foldjet.data.ccd import CCDDatabase
        from foldjet.data.featurise.ccd import ChemComps
        from foldjet.data.featurise.query import FoldInput
        from foldjet.models import entry
        from foldjet.modules.dense.spec import SPECS

        payload = plan.target.af3(seed)
        fold_input = FoldInput.from_json(json.dumps(payload), json_path=None)
        database = CCDDatabase(plan.ccd_db)
        spec = SPECS[entry(plan.model).family or "alphafold3"]
        _FEATURES.update(
            fold_input=fold_input,
            database=database,
            ccd=ChemComps.from_database(database, fold_input.user_ccd),
            structural=spec.structural_tokens,
            glycan=spec.glycan_leaving_atoms,
        )
    f = _FEATURES
    result = dense_atoms._featurise(  # noqa: SLF001 - the batch worker's hand-over
        replace(f["fold_input"], rng_seeds=(int(seed),)),
        f["ccd"],
        f["database"],
        plan.bucketing,
        f["structural"],
        False,  # noqa: FBT003 - verbose, positional like the other callers
        f["glycan"],
    )
    signature = dense_atoms._spec_signature(  # noqa: SLF001
        plan.target, int(seed), plan.bucketing
    )
    return int(seed), signature, result, time.perf_counter() - t0


@dataclass
class ScalingResult:
    """What a run wrote and how long it took."""

    out: Path
    rows: list[dict[str, Any]]
    best: dict[str, Any] | None
    timings: dict[str, Any] = field(default_factory=dict)


def _default_config() -> dict[str, Any]:
    """Return the FoldBench runner's configuration (``fold-batch``, no ``--config``)."""
    return {
        "backend": "miniworld",
        "precision": "bf16",
        "execution": {
            "compile": False,
            "cuda_graph": True,
            "bucketing": True,
            "scope": "trunk",
            "max_graphs": 32,
        },
    }


def run_scaling(  # noqa: C901, PLR0915 - one run's lifecycle, kept in one place
    model: str,
    spec: str | Path,
    *,
    seeds: list[int],
    samples: int | None = None,
    out: str | Path,
    config: Any = None,
    checkpoint: str | Path | None = None,
    save: str = "best",
    feature_workers: int = 3,
    rank_workers: int | None = None,
    quiet: bool = False,
) -> ScalingResult:
    """Fold ``spec`` once per seed, ``samples`` samples a seed.

    Without ``samples`` the spec keeps its own ``n_diffusion_samples``, as
    ``foldjet fold`` leaves it; see the module doc.
    """
    global _PLAN  # noqa: PLW0603 - inherited by the forked feature processes

    import torch

    from foldjet.api import load_model, plan_prediction, resolve_config
    from foldjet.data.inputs.build import limit_msa
    from foldjet.eval import ranking
    from foldjet.inputs import load_inputs
    from foldjet.models.io import dense_atoms
    from foldjet.result import DeferredFinish

    if save not in SAVE:
        message = f"save must be one of {SAVE}: {save!r}"
        raise ValueError(message)
    if not seeds or len(set(seeds)) != len(seeds):
        message = f"seeds must be distinct and at least one: {seeds}"
        raise ValueError(message)
    t_start = time.perf_counter()

    def log(msg: str) -> None:
        if not quiet:
            elapsed = time.perf_counter() - t_start
            print(f"scaling {elapsed:8.2f}s {msg}", flush=True)  # noqa: T201 - progress

    data = resolve_config(
        config if config is not None else _default_config()
    ).model_dump()
    data["execution"].update(deferred_finish=True, benchmark_repeats=0)
    if data["execution"]["scope"] == "model":
        message = (
            "scaling runs the trunk and the sampler as stages: "
            "execution.scope must be denoiser or trunk"
        )
        raise ValueError(message)
    resolved = resolve_config(data)
    # no samples= here: the per-seed plan inside run_trunk sees the spec as written,
    # and the features' signature covers the spec; sample_diffusion takes the count
    plan = plan_prediction(
        load_inputs(spec),
        resolved,
        model=model,
        checkpoint=checkpoint,
        seed_given=True,  # the seeds are --seeds; an input's modelSeeds is not read
    )
    request = plan.request
    if request.resolved_input is None:
        message = (
            "scaling takes a FoldJet YAML spec "
            "(an AF3 JSON input has no resolved input to featurise ahead)"
        )
        raise ValueError(message)
    if samples is None:  # no --samples: the spec's own count, as fold leaves it
        samples = request.samples
    # every seed's trunk gets the read, validated, MSA-capped Input itself: no file
    # is read again per seed
    inputs = limit_msa(request.resolved_input, request.msa_depth)
    out = Path(out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    config_json = resolved.model_dump_json(indent=2)
    (out / "model.config.json").write_text(config_json + "\n")

    # ---- forked helpers, before CUDA: the feature processes inherit the plan
    _PLAN = _Plan(
        model=model,
        # what run_trunk's own prepare_prediction makes of `inputs`
        target=limit_msa(inputs, request.msa_depth),
        ccd_db=str(request.ccd_db),
        bucketing=bool(resolved.execution.bucketing),
    )
    dense_atoms.install_msa_feature_cache()
    fork = mp.get_context("fork")
    features = ProcessPoolExecutor(max_workers=max(1, feature_workers), mp_context=fork)
    pending: dict[int, Future] = {}
    order = list(seeds)
    ahead = max(1, feature_workers) * 2

    def queue_features() -> None:
        while order and len(pending) < ahead:
            s = order.pop(0)
            pending[s] = features.submit(_feature_job, s)

    queue_features()
    rank_pool = (
        fork.Pool(rank_workers or min(samples, os.cpu_count() or 1))
        if samples > 1
        else None
    )
    ranking.set_executor(rank_pool)
    decoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scaling-decode")
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] = {"score": None}
    best_result: list[Any] = [None]
    lock = threading.Lock()
    per_seed: list[dict[str, Any]] = []
    stream: list[torch.cuda.Stream] = []

    def finish(s: int, deferred: Any, timing: dict[str, Any]) -> None:
        """On the decode thread: wait for seed ``s``'s GPU work, decode, rank, write."""
        t0 = time.perf_counter()
        if not stream:
            stream.append(torch.cuda.Stream())
        # the decode's own copies stay off the GPU thread's stream
        with torch.cuda.stream(stream[0]):
            res = (
                deferred.result() if isinstance(deferred, DeferredFinish) else deferred
            )
        t1 = time.perf_counter()
        pred = res.prediction
        ptm = None if pred.ptm is None else pred.ptm.reshape(-1).tolist()
        iptm = None if pred.iptm is None else pred.iptm.reshape(-1).tolist()
        plddt = (
            None
            if pred.plddt is None
            else pred.plddt.float().mean(-1).reshape(-1).tolist()
        )
        if ptm is not None:
            terms, _ = ranking.rank_samples(res.cifs, ptm, iptm)
        else:
            terms = [{} for _ in res.cifs]
        t2 = time.perf_counter()
        seed_rows = []
        for k, term in enumerate(terms):
            score = term.get("ranking_score", None if plddt is None else plddt[k])
            seed_rows.append(
                {
                    "seed": s,
                    "sample": k,
                    "ranking_score": score,
                    "ptm": None if ptm is None else ptm[k],
                    "iptm": None if iptm is None else iptm[k],
                    "fraction_disordered": term.get("fraction_disordered"),
                    "has_clash": term.get("has_clash"),
                    "mean_plddt": None if plddt is None else plddt[k],
                }
            )
        if save == "all":
            res.save(out / f"seed-{s}")
        with lock:
            rows.extend(seed_rows)
            for row in seed_rows:
                if row["ranking_score"] is not None and (
                    best["score"] is None or row["ranking_score"] > best["score"]
                ):
                    best.update(
                        score=row["ranking_score"], seed=s, sample=row["sample"]
                    )
                    if save == "best":
                        best_result[0] = res
        timing.update(
            decode_s=t1 - t0, rank_s=t2 - t1, write_s=time.perf_counter() - t2
        )

    futures = []
    events: list[list[Any]] = []
    try:
        t_load = time.perf_counter()
        with load_model(
            model, resolved, checkpoint=checkpoint, download=False
        ) as predictor:
            load_s = time.perf_counter() - t_load
            log(f"model {model} loaded in {load_s:.1f} s")
            log(f"{len(seeds)} seeds x {samples} samples")
            t_loop = time.perf_counter()
            for i, s in enumerate(seeds):
                t0 = time.perf_counter()
                seed_, signature, feats, feat_s = pending.pop(s).result()
                wait_s = time.perf_counter() - t0
                queue_features()
                dense_atoms.provide_features_by_signature(signature, feats)
                t1 = time.perf_counter()
                marks = [_mark(torch)]
                with predictor.run_trunk(inputs, seed=s) as trunk:
                    t2 = time.perf_counter()
                    marks.append(_mark(torch))
                    unused = dense_atoms._PROVIDED.pop(signature, None)  # noqa: SLF001
                    if unused is not None:
                        message = (
                            f"seed {s}: the trunk featurised again "
                            "instead of taking the features made ahead"
                        )
                        raise RuntimeError(message)
                    deferred = predictor.sample_diffusion(
                        trunk, samples=samples, seed=s
                    )
                t3 = time.perf_counter()
                marks.append(_mark(torch))
                events.append(marks)
                timing = {
                    "seed": seed_,
                    "feature_wait_s": wait_s,
                    "featurise_s": feat_s,
                    "trunk_call_s": t2 - t1,
                    "sample_call_s": t3 - t2,
                    "gpu_thread_s": t3 - t0,
                }
                per_seed.append(timing)
                futures.append(decoder.submit(finish, s, deferred, timing))
                if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(seeds):
                    log(f"seed {i + 1}/{len(seeds)} queued (wait {wait_s:.2f} s)")
            for f in futures:
                f.result()
            torch.cuda.synchronize()
            loop_s = time.perf_counter() - t_loop
            _gpu_times(events, per_seed)
            if save == "best" and best_result[0] is not None:
                best_result[0].save(out / f"best-seed-{best['seed']}")
    finally:
        decoder.shutdown(wait=True)
        features.shutdown(cancel_futures=True)
        ranking.set_executor(None)
        if rank_pool is not None:
            rank_pool.terminate()
            rank_pool.join()
        _PLAN = None

    rows.sort(key=lambda r: (seeds.index(r["seed"]), r["sample"]))
    with (out / "ranking_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]) if rows else ["seed", "sample", "ranking_score"],
        )
        writer.writeheader()
        writer.writerows(rows)
    total_s = time.perf_counter() - t_start
    timings = {
        "seeds": len(seeds),
        "samples": samples,
        "total_s": total_s,
        "model_load_s": load_s,
        "seed_loop_s": loop_s,
        "per_seed_s": loop_s / len(seeds),
        "feature_wait_total_s": sum(t["feature_wait_s"] for t in per_seed),
        "per_seed": per_seed,
    }
    (out / "timings.json").write_text(json.dumps(timings, indent=1) + "\n")
    best_row = (
        None
        if best["score"] is None
        else {k: best[k] for k in ("seed", "sample", "score")}
    )
    (out / "best.json").write_text(json.dumps(best_row, indent=1) + "\n")
    log(
        f"done: {len(seeds)} seeds in {loop_s:.1f} s "
        f"({loop_s / len(seeds):.3f} s a seed), total {total_s:.1f} s; best {best_row}"
    )
    return ScalingResult(out, rows, best_row, timings)


def _mark(torch: Any) -> Any:
    """Record a CUDA event on the GPU thread's stream (timing only)."""
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _gpu_times(events: list[list[Any]], per_seed: list[dict[str, Any]]) -> None:
    """Add each seed's GPU-side spans, in seconds, to its timing row.

    ``gpu_trunk_s`` / ``gpu_sample_s``: from the trunk call's start to the sampler
    call's start / end as the GPU executed them; ``gpu_gap_s``: from the previous
    seed's end to this seed's start, the time the GPU had nothing queued.
    """
    for i, (start, trunk, end) in enumerate(events):
        row = per_seed[i]
        row["gpu_trunk_s"] = start.elapsed_time(trunk) / 1e3
        row["gpu_sample_s"] = trunk.elapsed_time(end) / 1e3
        row["gpu_gap_s"] = events[i - 1][2].elapsed_time(start) / 1e3 if i else 0.0


_MAX_SEEDS = 100_000
"""Most seeds one `foldjet scaling` run will hold in memory (`parse_seed_list`)."""


def _one_seed(value: str, whole: str) -> int:
    """Check one seed of ``--seeds``, as ``--seed`` and `fold-batch` check theirs."""
    from foldjet.data.inputs.validation import validate_inference_seed

    value = value.strip()
    if not value.isdigit():  # a minus sign included: seeds are not negative
        message = f"--seeds {whole!r}: seed must be a whole number; got {value!r}"
        raise ValueError(message)
    try:
        return validate_inference_seed(int(value))
    except (TypeError, ValueError) as error:
        message = f"--seeds {whole!r}: {error}"
        raise ValueError(message) from error


def _seed_span(part: str, whole: str) -> list[int]:
    """Return the seeds of one comma-separated part: a seed, or a ``low-high`` range."""
    first, dash, last = part.partition("-")
    if not dash:
        return [_one_seed(first, whole)]
    low, high = _one_seed(first, whole), _one_seed(last, whole)
    if high < low:
        message = f"--seeds {whole!r}: the range {part!r} counts down"
        raise ValueError(message)
    if high - low >= _MAX_SEEDS:
        message = (
            f"--seeds {whole!r}: the range {part!r} holds {high - low + 1} seeds, "
            f"more than the {_MAX_SEEDS} this command holds in memory."
        )
        raise ValueError(message)
    return list(range(low, high + 1))


def _repeated(seeds: list[int]) -> list[int]:
    """Return the seeds named more than once, in order."""
    seen: set[int] = set()
    repeated: dict[int, None] = {}
    for seed in seeds:
        if seed in seen:
            repeated[seed] = None
        seen.add(seed)
    return list(repeated)


def parse_seed_list(text: str) -> list[int]:
    """Parse seeds: ``"100"`` / ``"1-100"`` -> 1..100; ``"42,66,1-3"`` -> a list.

    Every seed is checked here, as ``--seed`` and ``fold-batch --seeds`` check theirs
    (`foldjet.data.inputs.validation.validate_inference_seed`): a typo would otherwise
    arrive as a traceback, or as a range too large to hold in memory, and an
    out-of-range seed only after the weights were loaded.
    """
    text = text.strip()
    if not text:
        message = "--seeds is empty: give a count, a range or a list of seeds"
        raise ValueError(message)
    if text.isdigit():
        count = _one_seed(text, text)
        if count == 0:
            message = "--seeds '0' asks for no seeds; '1' folds seed 1, '0-0' seed 0"
            raise ValueError(message)
        if count > _MAX_SEEDS:
            message = (
                f"--seeds {text!r} asks for {count} seeds, more than the {_MAX_SEEDS} "
                "this command holds in memory: give a range or a list."
            )
            raise ValueError(message)
        return list(range(1, count + 1))
    seeds: list[int] = []
    for part in text.split(","):
        seeds.extend(_seed_span(part.strip(), text))
    if not seeds:
        message = f"--seeds {text!r} names no seeds"
        raise ValueError(message)
    if len(seeds) > _MAX_SEEDS:  # the whole list, not one range of it
        message = (
            f"--seeds {text!r} names {len(seeds)} seeds, more than the {_MAX_SEEDS} "
            "this command holds in memory."
        )
        raise ValueError(message)
    twice = _repeated(seeds)
    if twice:
        listed = ", ".join(str(s) for s in twice[:5])
        message = (
            f"--seeds {text!r}: every seed is ranked once, and {listed} appears twice"
        )
        raise ValueError(message)
    return seeds


def _command() -> Any:
    import rich_click as click

    from foldjet.models.io.options import ModelChoice  # torch-free, for --help

    @click.command("scaling")
    @click.argument("model", type=ModelChoice(), metavar="MODEL")
    @click.argument("spec", type=click.Path(exists=True, dir_okay=False))
    @click.option(
        "--seeds",
        required=True,
        help='Trunk seeds: a count ("100" = 1..100), a range ("1-100") or a list.',
    )
    @click.option(
        "--samples",
        type=click.IntRange(min=1),
        default=None,
        help="Samples a seed (default: the spec's own n_diffusion_samples).",
    )
    @click.option(
        "--out",
        required=True,
        type=click.Path(file_okay=False),
        help="Output directory.",
    )
    @click.option(
        "--config",
        "config",
        type=click.Path(exists=True, dir_okay=False),
        help="Model config YAML.",
    )
    @click.option(
        "--checkpoint",
        type=click.Path(exists=True, dir_okay=False),
        help="Checkpoint instead of the released weights.",
    )
    @click.option(
        "--save",
        type=click.Choice(SAVE),
        default="best",
        show_default=True,
        help="Structures to write.",
    )
    @click.option(
        "--feature-workers", type=click.IntRange(min=1), default=3, show_default=True
    )
    @click.option(
        "--rank-workers",
        type=click.IntRange(min=1),
        default=None,
        help="Default: one a sample.",
    )
    def scaling(**kw: Any) -> None:
        """Fold one input at many seeds and rank every seed x sample.

        AlphaFold 3's modelSeeds, e.g.
        foldjet scaling openfold3 input.yaml --seeds 100 --samples 5 --out run-1
        """
        try:
            seeds = parse_seed_list(kw["seeds"])
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        try:
            run_scaling(
                kw["model"],
                kw["spec"],
                seeds=seeds,
                samples=kw["samples"],
                out=kw["out"],
                config=kw["config"],
                checkpoint=kw["checkpoint"],
                save=kw["save"],
                feature_workers=kw["feature_workers"],
                rank_workers=kw["rank_workers"],
            )
        except (OSError, ValueError) as error:  # one line, not a traceback
            raise click.ClickException(str(error)) from error

    return scaling


scaling_command = _command()
