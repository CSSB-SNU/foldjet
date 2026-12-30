"""foldjet.runtime.batch without a GPU: scheduler, seeds, inputs, runner failure handling."""

import json
import textwrap
from pathlib import Path

import click
import pytest

from foldjet.runtime.batch import _seeds_arg, collect_inputs, runner, schedule
from foldjet.runtime.batch.layout import seed_name
from foldjet.runtime.batch.worker import parse_seeds

# A worker speaking the runner protocol without a model: targets named oom* fail with
# "oom_graphs" while CUDA graphs are on, crash* kill the process once, bad* always fail.
FAKE_WORKER = """
import argparse, os, sys, time
from multiprocessing.connection import Client
from pathlib import Path

p = argparse.ArgumentParser()
for flag in ("--wid", "--addr", "--authkey-file", "--model", "--out"):
    p.add_argument(flag)
a, _ = p.parse_known_args()
out = Path(a.out)
c = Client(a.addr, authkey=Path(a.authkey_file).read_bytes())
send = lambda *m: c.send((time.time(), *m))
send("hello", int(a.wid), os.getpid())
send("ready", 0.0, 0)
queue = []
while True:
    try:
        while c.poll(0 if queue else 0.05):
            m = c.recv()
            if m[0] == "assign":
                queue.append(m[1])
            elif m[0] == "revoke":
                hit = [x for x in queue if x["t"] == m[1]]
                for x in hit:
                    queue.remove(x)
                send("revoked", m[1], bool(hit))
            elif m[0] == "exit":
                send("bye", 0.0, 0)
                sys.exit(0)
    except EOFError:
        sys.exit(0)
    if not queue:
        continue
    it = queue.pop(0)
    t = it["t"]
    with open(out / "calls.tsv", "a") as f:
        f.write(f"{t}\\t{a.wid}\\t{int(it['nographs'])}\\n")
    send("start", t, not it["nographs"])
    if t.startswith("oom") and not it["nographs"]:
        send("fail", t, "oom_graphs", "CUDA out of memory")
        continue
    if t.startswith("crash") and not (out / f"{t}.crashed").exists():
        (out / f"{t}.crashed").touch()
        os._exit(3)
    if t.startswith("bad"):
        send("fail", t, "ValueError", "bad input")
        continue
    if t.startswith("rej"):
        send("fail", t, "InputError", "no template conditioning path")
        continue
    send("computed", t, 0.01, 0.0)
    (out / t).mkdir(parents=True, exist_ok=True)
    (out / t / "done").write_text("ok\\n")
    send("done", t)
"""


def _items(spec: dict[str, tuple[int, int]]) -> list[dict]:
    return [
        {
            "t": t,
            "path": f"{t}.yaml",
            "tokens": b[0],
            "atoms": b[1],
            "bucket": b,
            "cost": 10.0 + i,
            "idx": i,
        }
        for i, (t, b) in enumerate(spec.items())
    ]


def test_seed_parsing_matches_fold_seed():
    assert parse_seeds("42,66") == [(42, 42), (66, 66)]
    assert parse_seeds("1:7, 2") == [(1, 7), (2, 2)]
    with pytest.raises(ValueError, match="once"):
        parse_seeds("1,1:3")
    assert _seeds_arg(None) == ([], 1)
    assert _seeds_arg([1, (2, 5)]) == (["--seeds", "1,2:5"], 2)
    with pytest.raises(ValueError, match="empty"):
        _seeds_arg([])
    assert seed_name((3, 3)) == "seed-3"
    assert seed_name((3, 4)) == "seed-3_4"


def test_collect_inputs(tmp_path):
    for name in ("b.yaml", "a.json", "c.yml", "notes.md"):
        (tmp_path / name).write_text("")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.yaml").write_text("")
    (tmp_path / "list.txt").write_text("# comment\nsub/d.yaml\n\nb.yaml\n")
    names = [p.name for p in collect_inputs(tmp_path)]
    assert names == ["a.json", "b.yaml", "c.yml"]
    listed = collect_inputs(tmp_path / "list.txt")
    assert [p.name for p in listed] == ["d.yaml", "b.yaml"]
    both = collect_inputs([tmp_path / "list.txt", str(sub / "d.yaml")])
    assert [p.name for p in both] == ["d.yaml", "b.yaml", "d.yaml"]
    with pytest.raises(FileNotFoundError):
        collect_inputs(tmp_path / "missing.yaml")


def test_scheduler_affinity_claim_steal():
    items = _items({"a1": (128, 1024), "a2": (128, 1024), "b1": (256, 2048)})
    items[0]["cost"], items[1]["cost"], items[2]["cost"] = 5.0, 6.0, 100.0
    s = schedule.Scheduler(items)
    first = s.pick(0)
    assert (first[0]["t"], first[1]) == ("b1", "claim")  # the largest remaining cost
    second = s.pick(1)
    assert (second[0]["t"], second[1]) == ("a2", "claim")  # largest first in a bucket
    assert s.pick(1)[0]["t"] == "a1"  # affinity
    assert s.pick(0) is None
    s.requeue("a1")
    took = s.pick(0)
    assert (took[0]["t"], took[1]) == ("a1", "steal")  # its holder (1) is still there
    s2 = schedule.Scheduler(_items({"x1": (128, 1024), "x2": (128, 1024)}))
    s2.pick(0)
    assert s2.pick(1)[1] == "steal"


def test_default_cost_is_monotonic_and_scales_with_runs():
    costs = [schedule.default_cost(n) for n in (64, 256, 1024, 4096)]
    assert costs == sorted(costs)
    assert costs[0] == pytest.approx(schedule.FIT_FLOOR_S)
    assert schedule.default_cost(1024, 10) == pytest.approx(2 * costs[2])


def test_model_cost_table_rows_are_per_seed_and_unknown_models_use_the_af3_fit():
    for model, (_, _, floor) in schedule.MODEL_COST.items():
        costs = [schedule.default_cost(n, 1, model) for n in (64, 256, 1024, 4096)]
        assert costs == sorted(costs)
        assert costs[0] == pytest.approx(floor)
        assert schedule.default_cost(1024, 3, model) == pytest.approx(3 * costs[2])
    assert schedule.default_cost(512, 2, "no-such-model") == schedule.default_cost(
        512, 2
    )


def test_runner_retries_oom_without_graphs_respawns_and_resumes(tmp_path):
    (tmp_path / "mod").mkdir()
    (tmp_path / "mod" / "fakeworker.py").write_text(textwrap.dedent(FAKE_WORKER))
    out = tmp_path / "out"
    small, large = (128, 1024), (256, 2048)
    items = _items(
        {
            "a1": small,
            "a2": small,
            "oom1": small,
            "crash1": large,
            "b1": large,
            "bad1": large,
            "rej1": small,
        }
    )
    summary = runner.run(
        items,
        out,
        model="fake",
        worker_args=[],
        gpus=["0", "1"],
        max_fails=2,
        worker_env={"PYTHONPATH": str(tmp_path / "mod")},
        worker_module="fakeworker",
        startup_timeout=60,
        quiet=True,
    )
    assert sorted(summary["failed"]) == ["bad1", "rej1"]
    assert summary["done"] == 5
    lines = (out / "calls.tsv").read_text().splitlines()
    calls = [line.split("\t") for line in lines]
    ran = [c[0] for c in calls]
    oom = [int(c[2]) for c in calls if c[0] == "oom1"]
    assert oom == [0, 1]  # out of memory with graphs -> retried without graphs
    assert ran.count("crash1") == 2  # the worker died, the target ran again
    assert ran.count("bad1") == 2  # max_fails
    assert ran.count("rej1") == 1  # an input the model rejects is not retried
    assert (out / "rej1" / "failed" / "marker").read_text() == "InputError\n"
    events = (out / "multi_events.log").read_text()
    assert " dead " in events
    assert "inc=2" in events  # the dead worker was respawned
    assert (out / "bad1" / "failed" / "marker").read_text() == "ValueError\n"
    failures = (out / "failures.tsv").read_text().splitlines()
    assert any(line.startswith("bad1\tValueError\t") for line in failures)
    assert any(line.startswith("rej1\tInputError\t") for line in failures)
    assert json.loads((out / "multi_summary.json").read_text())["done"] == 5
    # A re-run resumes: every target is done or failed.
    names = [it["t"] for it in items]
    assert runner.pending(names, out) == []
    (out / "a1" / "done").unlink()
    assert runner.pending(names, out) == ["a1"]
    again = runner.run(
        [it for it in items if it["t"] == "a1"],
        out,
        model="fake",
        worker_args=[],
        gpus=["0"],
        worker_env={"PYTHONPATH": str(tmp_path / "mod")},
        worker_module="fakeworker",
        startup_timeout=60,
        quiet=True,
    )
    assert again["done"] == 1
    assert again["failed"] == []
    assert Path(out / "a1" / "done").exists()


def _missing_assets() -> str:
    """What the real worker needs and this machine lacks ("" when it has it all)."""
    from foldjet.models import checkpoints
    from foldjet.runtime import paths

    missing = []
    if not (paths.ccd_db() / "manifest.json").is_file():
        missing.append(
            f"a prepared CCD database ({paths.ccd_db()}/manifest.json; "
            "`foldjet ccd prepare`)"
        )
    try:
        checkpoints.resolve("esmfold2")
    except FileNotFoundError:
        missing.append("the esmfold2 checkpoint (paths.checkpoint_dir)")
    return " and ".join(missing)


_MISSING = _missing_assets()


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


@pytest.mark.skipif(not _cuda(), reason="the real worker loads a model on a GPU")
@pytest.mark.skipif(bool(_MISSING), reason=f"the real worker needs {_MISSING}")
@pytest.mark.checkpoints
def test_real_worker_fails_a_rejected_first_target_once_without_respawn(tmp_path):
    """esmfold2 rejects template inputs with an InputError.

    The worker used to plan its first assigned target before the per-target
    try to read the MSA cap, so a rejected first target raised there, killed
    the worker and the runner respawned it until its retry cap (9 spawns in a
    calibration run) instead of recording one InputError.
    """
    import foldjet as fj

    src = Path(__file__).parents[1] / "release_references" / "inputs" / "5i28"
    spec = (src / "foldjet.yaml").read_text()
    # A template request the model must refuse; template_n: 0 keeps the (absent)
    # template LMDB unread, so the input loads and only the capability check fails.
    d = tmp_path / "in" / "t5i28"
    d.mkdir(parents=True)
    (d / "A.fasta").write_text((src / "A.fasta").read_text())
    (d / "foldjet.yaml").write_text(
        spec.replace("name: 5i28", "name: t5i28")
        .replace("template: {}", "template:\n  '0': P0\ntemplate_n: 0\n")
        .replace("template_db: null", "template_db: unread.lmdb")
    )
    out = tmp_path / "out"
    result = fj.predict_batch(
        [str(tmp_path / "in" / "t5i28" / "foldjet.yaml")],
        out,
        model="esmfold2",
        config={"trunk": {"recycles": 1}, "diffusion": {"steps": 2}},
        seeds=[1],
        samples=1,
        quiet=True,
    )
    assert list(result.failed) == ["t5i28"]
    events = (out / "multi_events.log").read_text()
    assert events.count(" spawn ") == 1, events
    assert " dead " not in events, events
    assert "kind=InputError fails=1" in events, events
    failures = (out / "failures.tsv").read_text().splitlines()
    assert any(line.startswith("t5i28\tInputError\t") for line in failures)


def test_fold_batch_states_the_options_it_shares_with_fold_as_fold_states_them():
    """An option both commands take is one option: same values, same sentence.

    `fold-batch` declares its own options rather than reusing `fold`'s decorators,
    which is how `--execution-scope` came to refuse `model` -- a scope `fold`
    accepts, the configuration defines and the batch passes straight through to the
    same `resolve_cli_config` -- and how three help lines came to drop the default
    they state in `fold`. Where an option of `fold-batch` has a counterpart in
    `fold`, it must offer the same values and say the same thing; `fold-batch` may
    add "As in `foldjet fold`: " in front, and may state a default of its own where
    it has one (`--download`, `--msa-server`).
    """
    from foldjet.models.io.options import fold_command
    from foldjet.runtime.batch.cli import fold_batch_command

    def options(command):
        return {
            o.name: o
            for o in command.params
            if isinstance(o, click.Option) and o.name is not None
        }

    fold, batch = options(fold_command), options(fold_batch_command)
    prefix = "As in `foldjet fold`: "
    drift = []
    for name, option in sorted(batch.items()):
        theirs = fold.get(name)
        if theirs is None or option.default is not None:  # the batch's own default
            continue
        mine = (option.help or "").removeprefix(prefix)
        mine = mine[0].upper() + mine[1:] if mine else mine
        if mine != (theirs.help or ""):
            drift.append(
                f"--{name.replace('_', '-')} help: {mine!r} != {theirs.help!r}"
            )
        ours = getattr(option.type, "choices", None)
        yours = getattr(theirs.type, "choices", None)
        if ours != yours:
            drift.append(f"--{name.replace('_', '-')} values: {ours} != {yours}")
    assert not drift, (
        "fold-batch and fold disagree about an option they share:\n" + "\n".join(drift)
    )
