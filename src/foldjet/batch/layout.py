"""Where a batch worker reads its inputs and how it writes each target's outputs.

A layout is chosen per run (worker option ``--layout module:Class``). `StandardLayout` is the public one: every (target, seed) gets the
files of one ``foldjet fold`` run, written by the predictor itself, under ``<out>/<target>/seed-<trunk_seed>/``; the target gets a
``ranking.csv`` over all its seeds, ``best.cif`` (the top-ranked sample of all seeds), a ``batch.json`` record and the ``done`` marker that makes a re-run skip it. Other layouts (the
FoldBench benchmark keeps its own file names and chain ids, ``benchmarks/foldbench/fb_layout.py``) implement the same five methods.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from typing import Any

RANKING_HEADER = (
    "seed,sample,ranking_score,ptm,iptm,fraction_disordered,has_clash,mean_plddt,cif"
)


def seed_name(pair: tuple[int, int]) -> str:
    """seed-<s> for trunk seed == diffusion seed (``--seed s``), else seed-<trunk>_<diffusion>."""
    t, d = pair
    return f"seed-{t}" if t == d else f"seed-{t}_{d}"


def load_any(path: str | Path, samples: int | None = None) -> Any:
    """`foldjet.load_inputs` of a YAML spec or an AF3 JSON input, with ``samples`` applied as ``foldjet fold --samples`` applies it."""
    import foldjet as ff  # noqa: PLC0415

    inputs = ff.load_inputs(path)
    if samples is None or inputs.target is None:
        return inputs
    spec = inputs.target.spec
    spec = spec.__class__.model_validate(
        {
            **spec.model_dump(),
            "n_diffusion_samples": samples,
            "diffusion_batch_size": samples,
        }
    )
    return replace(inputs, target=replace(inputs.target, spec=spec))


def residues(inputs: Any) -> int:
    """Polymer residues of a loaded input (copies counted)."""
    if inputs.target is not None:
        return sum(
            len(c.sequence)
            for c in inputs.target.chains
            if getattr(c, "sequence", None)
        )
    total = 0
    for entry in (inputs.payload or {}).get("sequences", []):
        kind, body = next(iter(entry.items()))
        if kind != "ligand":
            copies = len(body["id"]) if isinstance(body.get("id"), list) else 1
            total += copies * len(body.get("sequence", ""))
    return total


def _done(value: Any) -> Future:
    f: Future = Future()
    f.set_result(value)
    return f


class StandardLayout:
    """``foldjet fold``'s files per (target, seed); the input of a target is the path the parent assigned."""

    #: the predictor writes a seed's files itself (``sample_diffusion(out=...)``)
    native_save = True

    def __init__(self, args: Any, writer: Any = None) -> None:
        self.samples = args.samples
        self.model_name = args.model
        del writer  # no CPU writer processes: the predictor saves on the decode thread

    def load_target(self, name: str, path: str) -> Any:
        del name
        return load_any(path, self.samples)

    def load(self, name: str, path: str) -> tuple[Any, Any]:
        return {"path": str(path)}, self.load_target(name, path)

    def seed_dir(self, d: Path, pair: tuple[int, int]) -> Path:
        return Path(d) / seed_name(pair)

    def write_seed(
        self,
        res: Any,
        d: Path,
        t: str,
        pair: tuple[int, int],
        meta: Any,
        rb: dict,
        extra: Any = None,
    ) -> Future:
        """-> a future of this seed's ranking rows. ``res`` is saved already unless ``extra`` = (model, trunk) asks for the grouped save."""
        del t, meta
        out = self.seed_dir(d, pair)
        if (
            extra is not None
        ):  # a grouped sample: no out= in the sampler, save it here with the same input records
            _write_inputs(*extra, pair, out)
            res = res.save(out)
        report = res.report
        ranking = report.get("af3_ranking") or {}
        samples = ranking.get("samples") or [{} for _ in res.cifs]
        rb["v"] = (
            "af3 ranking_score (foldjet.eval.ranking)"
            if ranking
            else "mean pLDDT (the model returned no pTM)"
        )
        plddt = res.prediction.plddt
        mean_plddt = (
            [None] * len(res.cifs)
            if plddt is None
            else plddt.float().mean(-1).reshape(-1).tolist()
        )
        cifs = report.get("prediction_cifs") or [None] * len(res.cifs)
        rows = []
        for k, r in enumerate(samples):
            score = r.get("ranking_score", mean_plddt[k])
            rows.append(
                (
                    pair[0],
                    k,
                    score,
                    r.get("ptm"),
                    r.get("iptm"),
                    r.get("fraction_disordered"),
                    r.get("has_clash"),
                    mean_plddt[k],
                    None
                    if cifs[k] is None
                    else str(Path(cifs[k]).relative_to(Path(d))),
                )
            )
        return _done(rows)

    def finish(self, t: str, d: Path, rows: list[tuple], info: dict) -> None:
        """ranking.csv (every sample of every seed, best first), batch.json, done."""

        def fmt(v: Any) -> str:
            if v is None:
                return ""
            if isinstance(v, bool):
                return str(int(v))
            return f"{v:.6f}" if isinstance(v, float) else str(v)

        ranked = sorted(
            rows,
            key=lambda r: (-(r[2] if r[2] is not None else float("-inf")), r[0], r[1]),
        )
        (Path(d) / "ranking.csv").write_text(
            RANKING_HEADER
            + "\n"
            + "".join(",".join(fmt(x) for x in r) + "\n" for r in ranked)
        )
        best = ranked[0] if ranked and ranked[0][2] is not None else None
        if best is not None and best[8] is not None:
            # <target>/best.cif: the top-ranked sample over all seeds, as `fold` writes
            shutil.copyfile(Path(d) / best[8], Path(d) / "best.cif")
        (Path(d) / "batch.json").write_text(
            json.dumps(
                {
                    "target": t,
                    "model": self.model_name,
                    "input": info.get("meta", {}).get("path"),
                    "seeds": [list(p) for p in info["seeds"]],
                    "ranking": info.get("rank_basis"),
                    "best": None
                    if best is None
                    else {
                        "seed": best[0],
                        "sample": best[1],
                        "score": best[2],
                        "cif": best[8],
                    },
                    **{
                        k: info[k]
                        for k in (
                            "timings_s",
                            "stages",
                            "gpu_s",
                            "load_wait_s",
                            "graphs",
                            "peak_alloc_gib",
                            "peak_reserved_gib",
                            "worker",
                        )
                    },
                },
                indent=1,
            )
            + "\n"
        )
        (Path(d) / "done").write_text("ok\n")


def _write_inputs(model: Any, trunk: Any, pair: tuple[int, int], out: Path) -> None:
    """The input records ``foldjet fold`` writes next to its outputs (config, spec, adapter input, prepared MSA), for a grouped seed."""
    from foldjet.api import PredictionPlan, prepare_prediction  # noqa: PLC0415
    from foldjet.models.io.paths import output_directory  # noqa: PLC0415

    record = trunk._require()  # noqa: SLF001 - the worker owns this predictor and trunk
    request = replace(
        record.request,
        diffusion_seed=pair[1],
        out=output_directory(out),
        write_outputs=True,
    )
    prepare_prediction(
        PredictionPlan(request, request.to_config(), model._options.cache)  # noqa: SLF001
    )
