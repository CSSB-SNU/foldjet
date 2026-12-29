"""pad_census_table.py WORKDIR OUT.csv: reads the ``census_<model>_L<len>_T<arm>/run.log`` files ``pad_census.py`` leaves (STEPMS / TRUNKMS / CENSUS / PROF lines) and writes one row per (model, length).

Padding share of the step = 1 - T_free(real) / T(run), where T(run) is the step time measured at the real length (rows the model really runs at) and T_free(real) is the step time a
step with NO padding rows would take at the real token count, interpolated (power law in the rows) between steps measured at exact multiples of 64 (the ``exact`` rows: real == run rows).
``kernel_share_*`` are the shares of the replayed step's kernel time by kernel family (from the PROF lines; the 60 largest kernels only)."""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

FAM = [
    ("triattn", re.compile(r"triattn|tri_attn", re.IGNORECASE)),
    (
        "trimul",
        re.compile(
            r"b7_|single_b1|width_k|save_k|tri_head|tri_gate|tri_front|tri_tail|uni64|mw_aux|tri_pack|trimul|tri_mul",
            re.IGNORECASE,
        ),
    ),
    ("transition", re.compile(r"transition", re.IGNORECASE)),
    ("opm_pwa", re.compile(r"opm_|pwa_|wide_d64|dgv_", re.IGNORECASE)),
    ("gemm", re.compile(r"nvjet|cutlass|gemm", re.IGNORECASE)),
]
PAIR = re.compile(
    r"Pairformer|Triangle|IPA|InvariantPoint|Transition|AttentionPairBias|TokenDiT"
)


def parse(path: Path) -> dict:
    d: dict = {
        "step_ms": None,
        "ext": {},
        "real": {},
        "fam": defaultdict(float),
        "tot": 0.0,
    }
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith(("STEPMS", "TRUNKMS")):
            d["step_ms"] = json.loads(line.split(" ", 1)[1])["median_ms"]
        elif line.startswith("PROFTOT"):
            d["tot"] = json.loads(line.split(" ", 1)[1])["kernel_ms_per_step"]
        elif line.startswith("PROF "):
            r = json.loads(line.split(" ", 1)[1])
            fam = next((n for n, rx in FAM if rx.search(r["kernel"])), "other")
            d["fam"][fam] += r["ms_per_step"]
        elif line.startswith("CENSUS"):
            r = json.loads(line.split(" ", 1)[1])
            ext = max(
                (
                    (int(k), n)
                    for k, n in r["extents"].items()
                    if re.search(
                        "Triangle|Pairformer|IPA|InvariantPoint|AttentionPairBias|TokenDiT",
                        r["module"],
                    )
                    and int(k) > 1
                ),
                default=(0, 0),
                key=lambda kn: kn[1],
            )[
                0
            ]  # the extent most calls ran at (a warm-up call at the bucket is not the step)
            if ext:
                d["ext"][r["module"]] = ext
                d["real"][r["module"]] = r["real"]
    return d


def main() -> None:
    work, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []
    for log in sorted(work.glob("census_*_L*_T*/run.log")):
        m = re.match(r"census_(.+)_L(\d+)_T(\d+)$", log.parent.name)
        model, ln, arm = m.group(1), int(m.group(2)), int(m.group(3))
        d = parse(log)
        if d["step_ms"] is None:
            continue
        pair_ext = max(d["ext"].values(), default=0)
        tri = [v for k, v in d["real"].items() if "Triangle" in k and v]
        real_tokens = max(tri) if tri else max(d["real"].values(), default=0)
        if (
            model == "rfd4"
        ):  # the trunk graph runs an all-true mask: the real tokens are the binder + the 115-residue target (cropped 5o45 chain A)
            real_tokens = ln + 115
        rows.append(
            {
                "model": model,
                "binder_len": ln,
                "arm": arm,
                "real_tokens": real_tokens,
                "run_rows": pair_ext,
                "step_ms": d["step_ms"],
                **{
                    f"kshare_{k}": round(v / d["tot"], 3) if d["tot"] else ""
                    for k, v in d["fam"].items()
                },
            }
        )
    for log in sorted(
        (work.parent / "logs").glob("f6apn_*.log")
    ):  # the AlphaProtein-novo sampler bench: ms per sampler step of B=8 designs
        arm = 0
        for line in log.read_text(errors="ignore").splitlines():
            if line.startswith("=== apnovo"):
                arm = int(line.split("TIGHT=")[1])
            elif line.startswith("BENCH"):
                head, js = line.split(" {", 1)
                info = dict(kv.split("=") for kv in head.split()[1:])
                b = json.loads("{" + js)
                rows.append(
                    {
                        "model": "apnovo",
                        "binder_len": int(info["real"]),
                        "arm": arm,
                        "real_tokens": int(info["real"]),
                        "run_rows": int(info["padded"]),
                        "step_ms": round(b["warm_s"][0] / b["steps"] * 1e3, 3),
                    }
                )
    # exact points: arm 0 rows whose real tokens == run rows (a whole multiple of 64, nothing to pad)
    by_model = defaultdict(list)
    for r in rows:
        if (
            r["arm"] == 0
            and r["run_rows"]
            and r["real_tokens"] == r["run_rows"]
            and r["run_rows"] % 64 == 0
        ):
            by_model[r["model"]].append((r["run_rows"], r["step_ms"]))
    for r in rows:
        pts = sorted(set(by_model.get(r["model"], [])))
        r["padding_share"] = ""
        if len(pts) >= 2 and r["arm"] == 0 and r["real_tokens"] % 64 != 0:
            x = r["real_tokens"]
            lo = max((p for p in pts if p[0] <= x), default=None, key=lambda p: p[0])
            hi = min((p for p in pts if p[0] >= x), default=None, key=lambda p: p[0])
            a, b = (
                (lo, hi)
                if lo and hi and lo != hi
                else (pts[0], pts[1])
                if x < pts[0][0]
                else (pts[-2], pts[-1])
            )
            free = a[1] * (b[1] / a[1]) ** (
                math.log(x / a[0]) / math.log(b[0] / a[0])
            )  # power law in the rows between the two exact steps
            r["padding_share"] = round(1 - free / r["step_ms"], 3)
    t8 = {(r["model"], r["binder_len"]): r for r in rows if r["arm"] != 0}
    for r in rows:
        o = t8.get((r["model"], r["binder_len"]))
        r["tight_rows"] = o["run_rows"] if o and r["arm"] == 0 else ""
        r["tight_step_ms"] = o["step_ms"] if o and r["arm"] == 0 else ""
        r["tight_arm_share"] = (
            round(1 - o["step_ms"] / r["step_ms"], 3) if o and r["arm"] == 0 else ""
        )
    rows = [r for r in rows if r["arm"] == 0]
    for r in rows:
        r["method"] = (
            "step-time A/B: tight arm"
            if r["model"] == "apnovo"
            else "exact-multiple interpolation"
        )
        if r["model"] == "apnovo":
            r["padding_share"] = r.get("tight_arm_share", "")
        elif (
            r["run_rows"]
            and r["real_tokens"] % 64 == 0
            and r["real_tokens"] == r["run_rows"]
        ):
            r["padding_share"] = 0.0
            r["method"] = "exact multiple (reference point)"
        elif (
            r["model"] == "ef2inv"
        ):  # no exact points: the pair-stack share of the step (~0.6, from the kernel list) x the pair rows that are padding
            r["padding_share"] = round(
                0.6 * (1 - (r["real_tokens"] / r["run_rows"]) ** 2), 3
            )
            r["method"] = "estimate: 0.6 pair-stack share x (1-(real/run)^2)"
    keys = sorted(
        {k for r in rows for k in r}, key=lambda k: (k.startswith("kshare"), k)
    )
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
