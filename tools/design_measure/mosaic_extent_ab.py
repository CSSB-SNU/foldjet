"""mosaic_extent_ab.py: same-process alternating A/B of the Mosaic (AB_MODEL=boltzdesign1: BoltzDesign1) design step, the 64 bucket (``design.tight_extent`` off) against the 16-row extent (default on, H100).

env: AB_TARGET (pdb), AB_CHAIN, AB_WEIGHTS, AB_TOTALS="131,157" (complex tokens: binder length = total - target length),
     AB_REPS (default 7: the first two dropped; per arm median + spread), AB_N (replays per rep, default 20),
     AB_TRAJ=1 (also run the full schedule of both arms for one seed and print the per-step loss / pLDDT difference; AB_TRAJ_SEED, default 0)
Both arms are built and captured once per length (two models in one process), then replayed in a rotating order, CUDA graph replay only.
Prints ``ABSTEP``, ``ABRATIO old/new`` and (AB_TRAJ) ``TRAJ`` lines.
"""

import os
import sys
from pathlib import Path

import torch

import foldjet.models.design.shared.graphs as _graphs
from foldjet.config import scoped_config
from foldjet.models.design.hallucination import targets
from foldjet.models.design.hallucination.targets import read_chain

_POOL = torch.cuda.graph_pool_handle()  # the two arms never replay at once: one memory pool (the peak, not the sum) so a long complex fits both on one card
_capture_graph = _graphs.capture_graph


def _pooled(*, pool=None, **kw):
    return _capture_graph(pool=_POOL if pool is None else pool, **kw)


if os.environ.get("AB_SHARE_POOL", "0") == "1":
    _graphs.capture_graph = _pooled

MODEL = os.environ.get(
    "AB_MODEL", "mosaic"
)  # mosaic | boltzdesign1 (AB_TARGET: a Boltz yaml; AB_CCD unused)
TARGET = os.environ.get(
    "AB_TARGET",
    "/home/psk6950/kitenv/mosaic/inputs/1BRS.pdb"
    if MODEL == "mosaic"
    else "/home/psk6950/util-audit/idle5/pdl1.yaml",
)
CHAIN = os.environ.get("AB_CHAIN", "D")
WEIGHTS = os.environ.get(
    "AB_WEIGHTS",
    "/home/psk6950/mosaic-weights/boltz2/boltz2.miniworld.pt"
    if MODEL == "mosaic"
    else "/home/psk6950/.cache/foldforge/checkpoints/boltz2/boltz2.miniworld.pt",
)
_ALL = {
    "old": {"design.tight_extent": False},
    "old2": {"design.tight_extent": False},
    "new": {},
    "ks1": {},
    "ks2": {},
    "rowpad": {},
    "ref128": {"design.tight_extent": False},
}  # ref128: the old route at the 128 bucket (another valid extent: the noise floor of "a different extent")
ARMS = {k: _ALL[k] for k in os.environ.get("AB_ARMS", "old+new").split("+")}


def build(total: int, tight_cfg: dict, target_len: int, name: str = ""):
    from pathlib import Path

    import foldjet.models.bucketing as _bk

    saved = _bk.design_token_bucket
    if name == "ref128":
        _bk.design_token_bucket = lambda size: -(-size // 128) * 128
    import contextlib

    from foldjet_engine import _switches as _sw

    ksw = {"ks1": "1", "ks2": "2"}.get(
        name
    )  # ks1 / ks2: the tight extent with the split-tail key-side backward (FJE_TRIATTN_KVSPLIT=1 / 2)
    with (
        scoped_config(tight_cfg),
        (
            _sw.override(FJE_TRIMUL_FLAT_D128="0")
            if name == "rowpad"
            else _sw.override(FJE_TRIATTN_KVSPLIT=ksw)
            if ksw
            else contextlib.nullcontext()
        ),
    ):  # rowpad: the tight extent on the row-padded plane (flat tight-extent TriMul off)
        if MODEL == "mosaic":
            setup = targets.mosaic_setup(
                target=Path(TARGET),
                chain=CHAIN,
                binder_length=total - target_len,
                checkpoint=Path(WEIGHTS),
                seed=0,
                device=torch.device("cuda"),
                graph=True,
                recycles=0,
            )
        else:
            setup = targets.boltzdesign1_setup(
                target=Path(TARGET),
                binder_length=total - target_len,
                checkpoint=Path(WEIGHTS),
                ccd=Path("/unused"),
                seed=0,
                device=torch.device("cuda"),
                graph=True,
                recycles=0,
                tight=True,
            )
        stage = next(s for s in setup.stages if s.kind == "gradient")
        setup.loop.capture(stage, stage.values(0), connect=setup.connect)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    _bk.design_token_bucket = saved
    return setup, stage


def one(name: str, total: int, target_len: int, reps: int, n: int) -> None:
    setup, stage = build(total, ARMS[name], target_len, name)
    loop, values = setup.loop, stage.values(0)
    runs = []
    for _ in range(reps + 2):
        for _ in range(5):
            loop.gradient_step(stage, values, defer=True)
        torch.cuda.synchronize()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(n):
            loop.gradient_step(stage, values, defer=True)
        b.record()
        torch.cuda.synchronize()
        loop.flush()
        runs.append(a.elapsed_time(b) / n)
    t = sorted(runs[2:])
    print(
        f"ONESTEP {name} total {total} median {t[len(t) // 2]:.3f} ms spread {t[0]:.3f}-{t[-1]:.3f} ({100 * (t[-1] - t[0]) / t[0]:.1f} %) reps {len(t)}",
        flush=True,
    )


def timing(built, names, total, reps, n) -> None:
    res = {a: [] for a in names}
    for rep in range(reps + 2):
        order = names[rep % len(names) :] + names[: rep % len(names)]
        for name in order:
            setup, stage = built[name]
            loop, values = setup.loop, stage.values(0)
            for _ in range(5):
                loop.gradient_step(stage, values, defer=True)
            torch.cuda.synchronize()
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(n):
                loop.gradient_step(stage, values, defer=True)
            b.record()
            torch.cuda.synchronize()
            loop.flush()
            res[name].append(a.elapsed_time(b) / n)
    med = {}
    for name, runs in res.items():
        t = sorted(runs[2:])
        med[name] = t[len(t) // 2]
        print(
            f"ABSTEP {name} total {total} median {med[name]:.3f} ms spread {t[0]:.3f}-{t[-1]:.3f} ({100 * (t[-1] - t[0]) / t[0]:.1f} %) reps {len(t)}",
            flush=True,
        )
    for other in [k for k in med if k not in ("old",)]:
        if "old" in med:
            print(
                f"ABRATIO total {total} old/{other} {med['old'] / med[other]:.4f}",
                flush=True,
            )
    if False:
        print(
            f"ABRATIO total {total} old/new {med['old'] / med['new']:.4f}", flush=True
        )


def trajectories(built, total) -> None:
    for seed in [int(x) for x in os.environ.get("AB_TRAJ_SEED", "0").split("+")]:
        logs, upd = {}, {}
        for name in [*built, "old"]:
            setup, stage = built[name]
            loop = setup.loop
            loop.restart(seed)
            p0 = loop.params.detach().clone()
            loop.gradient_step(stage, stage.values(0))
            upd[name if name not in upd else "old2"] = (
                loop.params.detach() - p0
            ).float()
            loop.restart(seed)
            logs[name if name not in logs else "old2"] = loop.run(setup.stages)
        rows = {k: [r.loss for r in v.log] for k, v in logs.items()}
        print(
            f"TRAJ total {total} seed {seed} steps {len(rows['old'])} old==old2 {rows['old'] == rows['old2']} update(old)==update(old2) {bool((upd['old'] == upd['old2']).all())}",
            flush=True,
        )
        for other in [k for k in built if k != "old"]:
            rel = float((upd[other] - upd["old"]).norm() / upd["old"].norm())
            d = [abs(a - b) for a, b in zip(rows["old"], rows[other], strict=True)]
            at = " ".join(
                f"{i}:{d[i]:.2e}"
                for i in (0, 1, 2, 5, 10, 25, 50, 100, len(d) - 1)
                if i < len(d)
            )
            tail = lambda r: sum(r[-10:]) / 10
            print(
                f"TRAJ total {total} seed {seed} old vs {other}: step-1 update rel diff {rel:.3e}; |loss diff| at step {at}; min loss {min(rows['old']):.4f}/{min(rows[other]):.4f}; last-10 mean {tail(rows['old']):.4f}/{tail(rows[other]):.4f}; final {rows['old'][-1]:.4f}/{rows[other][-1]:.4f}; seq_equal {logs['old'].sequence == logs[other].sequence}",
                flush=True,
            )


def main() -> None:
    target_len = (
        len(str(read_chain(TARGET, CHAIN)["sequence"]))
        if MODEL == "mosaic"
        else sum(len(s) for _, s in targets._boltz_yaml_chains(Path(TARGET))[0])
    )
    reps, n = int(os.environ.get("AB_REPS", "7")), int(os.environ.get("AB_N", "20"))
    if os.environ.get(
        "AB_ARM"
    ):  # one arm per process (a long complex does not fit two captured steps on one card): the caller alternates processes
        one(os.environ["AB_ARM"], int(os.environ["AB_TOTALS"]), target_len, reps, n)
        os._exit(0)
    for total in [int(x) for x in os.environ["AB_TOTALS"].split(",")]:
        built = {}
        for name, cfg in ARMS.items():
            built[name] = build(total, cfg, target_len, name)
            feats = built[name][0].loop.feats
            print(
                f"ARM {name} total {total} rows {int(feats['token_pad_mask'].shape[-1]) if 'token_pad_mask' in feats else '?'}",
                flush=True,
            )
        names = list(ARMS)
        if int(os.environ.get("AB_REPS", "7")) > 0:
            timing(built, names, total, reps, n)
        if os.environ.get("AB_TRAJ"):
            trajectories(built, total)
        del built
        torch.cuda.empty_cache()
    sys.stdout.flush()
    os._exit(0)


main()
