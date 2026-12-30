"""The FoldBench output layout of a `foldjet.runtime.batch` run (worker option ``--layout fb_layout:FoldBenchLayout``; fb_multi.py passes it).

Inputs: ``<specs>/<target>.yaml`` (build_specs.py) and ``<specs>/<target>.chains.json`` (FoldJet chain letter -> FoldBench chain id).
Per target: ``<target>_seed<s>_sample<k>_pred.cif`` with FoldBench's chain ids, ``ranking.csv`` (fb_io.RANKING_HEADER), ``run.json`` and
``done`` -- the files of the earlier one-process runner, written by forked writer processes (fb_io.write_seed: chain renaming + AF3 ranking).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import fb_io


class FoldBenchLayout:
    native_save = False

    def __init__(self, args: Any, writer: Any) -> None:
        self.args = args
        self.writer = writer

    def load_target(self, name: str, path: str) -> Any:
        import foldjet as ff

        del name
        return ff.load_inputs(path)

    def load(self, name: str, path: str) -> tuple[list[str], Any]:
        return json.loads(
            (Path(self.args.specs) / f"{name}.chains.json").read_text()
        ), self.load_target(name, path)

    def seed_dir(self, d: Path, pair: tuple[int, int]) -> None:
        del d, pair

    def _score(self, res: Any) -> tuple[list[float], tuple, str]:
        """-> (scores, extra write_seed args, ranking basis) of one seed's PredictionResult."""
        pr = res.prediction
        if pr.ptm is not None:
            ptm = pr.ptm.float().cpu().numpy()
            iptm = None if pr.iptm is None else pr.iptm.float().cpu().numpy()
            basis = "ptm/iptm"
        else:
            ptm = pr.plddt.float().mean(-1).cpu().numpy()
            iptm = None
            basis = "mean pLDDT (the model returned no pTM)"
        scores = [
            float(ptm[k]) if iptm is None else float(0.8 * iptm[k] + 0.2 * ptm[k])
            for k in range(len(res.cifs))
        ]
        extra = (
            (
                [float(x) for x in ptm],
                None if iptm is None else [float(x) for x in iptm],
            )
            if self.args.af3_ranking and basis == "ptm/iptm"
            else ()
        )
        return scores, extra, basis

    def write_seed(
        self,
        res: Any,
        d: Path,
        t: str,
        pair: tuple[int, int],
        meta: Any,
        rb: dict,
        extra: Any = None,
    ) -> Any:
        """Rank one seed and hand its CIFs to the writer processes -> the writer's future; the ranking basis goes to rb["v"]."""
        del extra
        scores, af3_args, rb["v"] = self._score(res)
        return self.writer.submit(
            fb_io.write_seed,
            str(d),
            t,
            pair[0],
            list(res.cifs),
            scores,
            meta,
            *af3_args,
        )

    def finish(self, t: str, d: Path, rows: list[tuple], info: dict) -> None:
        del t
        a = self.args
        d = Path(d)
        (d / "ranking.csv").write_text(
            fb_io.RANKING_HEADER
            + "\n"
            + "".join(
                f"{r[0]},{r[1]},{r[2]:.6f},{r[3]:.6f},"
                + ",".join(str(x) for x in r[4:])
                + "\n"
                for r in sorted(rows, key=lambda r: (r[0], r[1]))
            )
        )
        rank_basis = info["rank_basis"]
        if a.af3_ranking and rank_basis == "ptm/iptm":
            rank_basis = "af3: ptm_iptm + 0.5 fraction_disordered - 100 has_clash (foldjet.runtime.eval.ranking)"
        (d / "run.json").write_text(
            json.dumps(
                {
                    "model": a.model,
                    "backend": a.backend,
                    "chains": info["chains"],
                    "ranking": rank_basis,
                    "timings_s": info["timings_s"],
                    "total_s": round(info["gpu_s"] + info["load_wait_s"], 1),
                    "gpu_s": round(info["gpu_s"], 1),
                    "load_wait_s": round(info["load_wait_s"], 2),
                    "overlap": True,
                    "deferred_finish": info["deferred_finish"],
                    "release_graphs": info["release_graphs"],
                    "stages": info["stages"],
                    "peak_alloc_gib": info.get("peak_alloc_gib"),
                    "peak_reserved_gib": info.get("peak_reserved_gib"),
                    "multi": {"worker": info["worker"], "graphs": info["graphs"]},
                    **({"fp8": info["fp8"]} if info.get("fp8") else {}),
                }
            )
        )
        (d / "done").write_text("ok\n")
