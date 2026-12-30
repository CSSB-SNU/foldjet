"""BoltzGen Infer as a stage pipeline: the designs of one command in chunks, each chunk in its own process (a lane).

One sequential process leaves the card idle whenever the host works: building a model, packing weights, capturing graphs,
waiting for the writers, the first batch of a loader. Here the designs are split into chunks that run the whole
``design -> inverse_folding -> folding -> design_folding`` chain in separate processes on the same card, so while one lane
is on the host another one is on the device; the last stage, ``analysis``, runs once over all of them.

* The command's process is lane 0 and the **coordinator**: after upstream's ``configure`` it starts the other lanes (a fresh
  interpreter of the same ``generate`` call, :data:`foldjet.models.design.generation.driver.CALL`, whose imports overlap lane 0's
  design step), runs its own chunk, waits for them, then runs ``analysis`` in-process. Its forked analysis children watch the
  whole refold directory, so the metrics of a design are computed as soon as any lane has refolded it.
* **Chunks.** The design step's item is a batch of ``diffusion_samples`` designs. A lane runs the same config with
  ``diffusion_samples = chunk`` and ``multiplicity * (diffusion_samples / chunk)`` items; everything that depended on the item
  is mapped back to the original item (the step-scale / checkpoint schedule position, the featuriser's random scope, the file
  numbers) and the sampler's noise rows keep their global sample index, so design ``i`` is a function of ``(--seed, i)``
  only. The later stages take the files whose design index falls in the lane's range.
* ``runtime.off=stagepipeline`` leaves upstream's sequential pipeline; ``design.boltzgen.lanes`` (default 2) sets the lane count. A command the
  lanes cannot express (several inputs, a step other than the five, devices != 1, a resumed run) takes the sequential path.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import itertools
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from foldjet.config import get_config

#: The stages a lane runs, in upstream's order; ``analysis`` runs once at the end.
LANE_STEPS = ("design", "inverse_folding", "folding", "design_folding")
#: This process' lane (``"index:count"``) and the coordinator's sync directory: ``""`` in the command's own process; a lane child gets
#: them from the call it is started with (:data:`_CHILD`), not from the environment.
LANE_ID: list[str] = [""]
LANE_SYNC: list[str] = [""]


@dataclasses.dataclass
class Lane:
    """One lane's share of a command."""

    index: int
    count: int
    chunk: int  # designs per lane item (the lane's ``diffusion_samples``)
    split: int  # lane items per original item
    items: int  # original design items
    lo: int  # this lane's first / last+1 lane item
    hi: int
    steps: tuple[str, ...]
    first: int = (
        0  # the designs (numbers first .. last-1) this lane runs after the design step
    )
    last: int = 0
    kind: str = ""  # "design" or "generated": what the running Predict step reads
    full_len: bool = False
    output: str = ""  # the run's output directory
    #: the designs this lane inverse-folds (``None``: its own range, :attr:`design_range`)
    if_range: tuple[int, int] | None = None

    @property
    def design_range(self) -> tuple[int, int]:
        return self.first, self.last

    def range_for(self, *, inverse_fold: bool) -> tuple[int, int]:
        """The designs this lane takes in a step: the inverse-folding step's own range, else :attr:`design_range`."""
        if inverse_fold and self.if_range is not None:
            return self.if_range
        return self.design_range


STATE: Lane | None = None
#: what the running Predict step reads ("design": the yaml, "generated": design files), lane or not
KIND: list[str] = [""]
#: the coordinator's analysis children (``core.start_analysis_watch``), once forked
WATCH: dict[str, Any] = {}


def is_lane_process() -> bool:
    """Whether this process is a lane the coordinator started (not the command's own process)."""
    return bool(LANE_ID[0])


def design_index(stem: str) -> int | None:
    """The design number a file stem ends in (``1g13prot_7`` -> 7)."""
    _head, sep, tail = str(stem).rpartition("_")
    return int(tail) if sep and tail.isdigit() else None


def plan(output: Path, args: Any, count: int, chunk: int | None) -> Lane | None:
    """The lane layout of a configured run, or ``None`` when the sequential pipeline has to run it."""
    import omegaconf
    import yaml

    from foldjet.models.design.generation.driver import switched_off

    if count < 2 or any(
        switched_off(name)
        for name in ("stagepipeline", "itemrng", "batchednoise", "ifbatch")
    ):
        return None
    steps_file = Path(output) / "steps.yaml"
    if not steps_file.is_file():
        return None
    names = [s["name"] for s in yaml.safe_load(steps_file.read_text())["steps"]]
    enabled = [n for n in names if args.steps is None or n in args.steps]
    if (
        not enabled
        or enabled[0] != "design"
        or any(n not in (*LANE_STEPS, "analysis") for n in enabled)
    ):
        return None
    if getattr(args, "subprocess", None):
        return None
    cfg = omegaconf.OmegaConf.load(Path(output) / "config" / "design.yaml")
    data = cfg.get("data")
    if data is None or not str(data.get("_target_", "")).endswith("FromYamlDataModule"):
        return None
    inner = data.cfg
    paths = inner.yaml_path
    if not isinstance(paths, str) and len(paths) != 1:
        return None
    if inner.get("skip_existing") or int(cfg.trainer.get("devices", 1)) != 1:
        return None
    samples, items = int(cfg.diffusion_samples), int(inner.multiplicity)
    # a design item (one sampler call over ``diffusion_samples`` designs) is split only on request (:func:`subbatches`): the
    # engine's kernels are not batch-invariant (a batch of 5 draws other bf16 roundings than a batch of 10), so by default a
    # chunk is a whole item for the design step and a range of designs for the stages after it
    count = min(count, samples * items)
    if count < 2:
        return None
    steps = tuple(n for n in enabled if n in LANE_STEPS)
    split = subbatches(samples)
    return Lane(
        0, count, samples // split, split, items, 0, 0, steps, output=str(output)
    )


def subbatches(samples: int) -> int:
    """How many sampler calls one design item is split in (``design.boltzgen.subbatches``, ``runtime.off=subbatch``): 1 = never.

    The first sub-batch's designs then reach inverse folding (lane 1, which takes every design) and the refolds while the next
    sub-batch samples, instead of everything waiting for the whole item. Only a count that divides ``diffusion_samples``, and
    only where lane 1 is the idle inverse-folding lane (:func:`if_in_idle_lane`).
    """
    from foldjet.models.design.generation.driver import switched_off

    split = int(get_config().design.boltzgen.subbatches)
    if (
        split < 2
        or switched_off("subbatch")
        or not if_in_idle_lane()
        or samples % split
    ):
        return 1
    return split


def lane_of(base: Lane, index: int) -> Lane:
    """Lane ``index`` of ``base.count``: whole design items when there are as many as lanes, else lane 0 designs them all."""
    if base.items >= base.count and base.split == 1:
        lo, hi = (
            base.items * index // base.count,
            base.items * (index + 1) // base.count,
        )
        return dataclasses.replace(
            base, index=index, lo=lo, hi=hi, first=lo * base.chunk, last=hi * base.chunk
        )
    designs = base.items * base.split * base.chunk
    weights = [1.0] * base.count
    total = sum(weights)
    cut = [round(designs * sum(weights[:k]) / total) for k in range(base.count + 1)]
    first, last = cut[index], cut[index + 1]
    lo, hi = (0, base.items * base.split) if index == 0 else (0, 0)
    if_range = None
    if if_in_idle_lane():
        # lane 0 is on the design sampler while lane 1 waits with its inverse-folding model built and its decode graph captured:
        # lane 1 takes every design's inverse folding (the decode is one graph of IF_GROUP rows either way), lane 0 goes straight
        # on to its refolds. A design's sequence is a function of its own number (the decode's draws are), not of the lane.
        if_range = (0, designs) if index == 1 else (0, 0)
    return dataclasses.replace(
        base, index=index, lo=lo, hi=hi, first=first, last=last, if_range=if_range
    )


def if_group(default: int) -> int:
    """The inverse-folding group size in this process: a sampler sub-batch's designs in a lane that cuts its share into them."""
    lane = STATE
    if lane is None or lane.split < 2:
        return default
    return max(1, min(default, lane.chunk))


def if_in_idle_lane() -> bool:
    """Whether lane 1 inverse-folds every design when lane 0 designs them all (``runtime.off=handoffif`` / ``stagehandoff``: no)."""
    from foldjet.models.design.generation.driver import switched_off

    return not (switched_off("stagehandoff") or switched_off("handoffif"))


#: Called once by a lane that waits for its designs (``hook(lane, inverse_fold)``): work for the idle host and card meanwhile.
WAIT_HOOKS: list[Any] = []
#: Called with ``(dataset, first, last)`` when a lane step's dataset is deferred (:func:`_defer`): the hand-off reads the share's
#: features ahead.
DEFER_HOOKS: list[Any] = []


# ----------------------------------------------------------------------------------------------------------- patches


def _item_map(dataset: Any, idx: int) -> tuple[int, int]:
    """``(index to read, index the featuriser's random scope is named by)`` of lane item ``idx`` of a dataset."""
    lane = STATE
    if lane is None:
        return idx, idx
    if hasattr(dataset, "generated_paths"):
        stem = Path(dataset.generated_paths[idx % len(dataset.generated_paths)]).stem
        scope = design_index(stem)
        return idx, idx if scope is None else scope
    glob = lane.lo + idx
    return glob, glob // lane.split


def item_map(dataset: Any, idx: int) -> tuple[int, int]:
    """Public wrapper of :func:`_item_map` (used by ``core.item_scoped_rng``)."""
    return _item_map(dataset, idx)


#: the lane interpreters started at the command's first line (:func:`spawn_standby`) and the directory they listen in
STANDBY: dict[str, Any] = {}
_CHILD = (
    "import json, sys\n"
    "from foldjet.models.design import generation\n"
    "from foldjet.models.design.models.boltzgen import lanes\n"
    "c = json.loads(sys.argv[1])\n"
    "lanes.LANE_ID[0], lanes.LANE_SYNC[0] = c.get('lane', ''), c.get('sync', '')\n"
    "row = generation.spec_for(c['model'])\n"
    "generation.generate(row, tuple(c['argv']), arguments=c['arguments'], seed=c['seed'], "
    "deterministic=c['deterministic'], **c['options'])\n"
    "sys.exit(generation.leave(0))\n"
)


def _spawn(
    output: Any, steps: Any, count: int, sync: str | None = None
) -> list[subprocess.Popen]:
    """Start lanes ``1 .. count-1``: the same ``generate`` call, running ``execute`` on ``output`` for the lane's stages."""
    from foldjet.config import child_environment
    from foldjet.models.design.generation import driver

    env = {
        **os.environ,
        **child_environment(),
    }  # the children run on this process' config
    children = []
    for index in range(1, count):
        call = {
            **driver.CALL,
            "argv": ["execute", str(output), "--steps", *steps],
            "lane": f"{index}:{count}",
            "sync": sync or "",
        }
        payload = json.dumps(call, default=str)
        children.append(
            subprocess.Popen([sys.executable, "-c", _CHILD, payload], env=env)  # noqa: S603
        )
    return children


def spawn_standby() -> None:
    """At the first line of a ``run`` command, start the other lanes' interpreters.

    Their imports (6 s) then overlap lane 0's own instead of its design step; they wait for the coordinator's verdict
    (:func:`_await_go`) once ``configure`` has written the run's configs.
    """
    import tempfile

    from foldjet.models.design.generation import driver

    argv = list(driver.CALL.get("argv", ()))
    count = int(get_config().design.boltzgen.lanes)
    if (
        LANE_ID[0]
        or count < 2
        or not argv
        or argv[0] != "run"
        or driver.switched_off("stagepipeline")
    ):
        return
    output = None
    for k, token in enumerate(argv):
        if token == "--output" and k + 1 < len(argv):  # noqa: S105 - an argv token, not a credential
            output = argv[k + 1]
        elif token.startswith("--output="):
            output = token.split("=", 1)[1]
    if output is None:
        return
    asked = None
    if "--steps" in argv:
        tail = argv[argv.index("--steps") + 1 :]
        asked = list(
            tail[
                : next((i for i, t in enumerate(tail) if t.startswith("-")), len(tail))
            ]
        )
    steps = [s for s in LANE_STEPS if asked is None or s in asked]
    if not steps or steps[0] != "design":
        return
    sync = tempfile.mkdtemp(prefix="foldjet-lanes-")
    STANDBY.update(
        sync=sync, children=_spawn(Path(output).resolve(), steps, count, sync)
    )


def _await_go(output: Path, timeout: float = 600.0) -> bool:
    """A standby lane: wait for the coordinator's verdict (``go`` / ``no``) and for the run's configs; ``False``: stand down."""
    import time

    sync = LANE_SYNC[0]
    if not sync:
        return True
    parent = os.getppid()
    start = time.monotonic()
    while time.monotonic() - start < timeout and os.getppid() == parent:
        if Path(sync, "no").exists():
            return False
        if Path(sync, "go").exists() and (output / "steps.yaml").is_file():
            return True
        time.sleep(0.02)
    return False


def _prebuild(lane: Lane) -> None:
    """A lane that waits for designs builds the refold model meanwhile (its host is idle, so no GIL is contended).

    It goes into upstream's own cross-step model cache under the key the folding step looks it up by, and on to the card.
    """
    import omegaconf

    from boltzgen.cli import boltzgen as cli
    from boltzgen.model.models.boltz import Boltz
    from boltzgen.task.predict import predict as predicted

    cache = predicted._ACTIVE_MODEL_CACHE
    folding = Path(lane.output) / "config" / "folding.yaml"
    if cache is None or "folding" not in lane.steps or not folding.is_file():
        return
    cfg = omegaconf.OmegaConf.load(folding)
    key = cli._predict_step_cache_key(cfg)
    if key is None or key in cache["models"]:
        return
    predict_args = {
        "recycling_steps": cfg.recycling_steps,
        "sampling_steps": cfg.sampling_steps,
        "diffusion_samples": cfg.diffusion_samples,
        "save_traj": False,
    }
    override = cfg.get("override")
    model = Boltz.load_from_checkpoint(
        cfg.checkpoint,
        strict=True,
        use_ema=bool(cfg.get("use_ema", False)),
        checkpoint_diffusion_conditioning=bool(
            cfg.get("checkpoint_diffusion_conditioning", False)
        ),
        map_location="cpu",
        weights_only=False,
        predict_args=predict_args,
        **(override if override is not None else {}),
    )
    model.eval()
    model.to("cuda")
    cache["models"][key] = model
    from foldjet.models.design.shared import connector

    for ensure in connector.ENSURE:  # the engine stacks go on now too (the first forward would do it while the card waits)
        ensure(model)


def _wait_for_designs(
    directory: Path,
    lane: Lane,
    timeout: float = 900.0,
    *,
    inverse_fold: bool = False,
    work: bool = True,
    part: tuple[int, int] | None = None,
) -> None:
    """Block until every design of the lane's range (or of ``part``, a sub-range of it) has its structure and its archive in ``directory``.

    A lane runs the stages after ``design`` on a range of designs another lane may still be making; the files are
    written atomically (the archive after the structure), so a design is complete when both exist.
    """
    import time

    from foldjet.models.design.generation.driver import switched_off

    first, last = (
        part if part is not None else lane.range_for(inverse_fold=inverse_fold)
    )
    if (
        last <= first
    ):  # no share in this step: still the directory upstream lists must hold designs (its own ones will do)
        first, last = lane.design_range
    want = set(range(first, last))
    parent = os.getppid()
    start = time.monotonic()
    announced = False
    prebuilt = not work
    hooked = not want or not work
    while True:
        have: dict[str, set[int]] = {".cif": set(), ".npz": set()}
        for path in directory.iterdir() if directory.is_dir() else ():
            number = design_index(path.stem)
            if number is not None and path.suffix in have:
                have[path.suffix].add(number)
        if want <= have[".cif"] and want <= have[".npz"]:
            return
        if not announced:
            print(
                f"[lane {lane.index}] waiting for designs {first}..{last - 1} in {directory.name}",
                flush=True,
            )
            announced = True
        if lane.index and not prebuilt and not switched_off("lanemodel"):
            prebuilt = True
            try:
                _prebuild(lane)
            except Exception as error:  # noqa: BLE001 -- the folding step builds its model itself
                print(
                    f"[lane {lane.index}] model pre-build failed: {error!r}", flush=True
                )
            continue
        if not hooked:
            hooked = True
            for hook in WAIT_HOOKS:
                try:
                    hook(lane, inverse_fold)
                except Exception as error:  # noqa: BLE001 -- a warm-up: the step does the work itself
                    print(
                        f"[lane {lane.index}] wait hook failed: {error!r}", flush=True
                    )
            continue
        if time.monotonic() - start > timeout or (
            lane.index and os.getppid() != parent
        ):
            return  # nothing more is coming: the step takes what exists, as the sequential pipeline would
        time.sleep(
            0.05 if work else 0.005
        )  # a deferred dataset's first read waits here: the step is set up, poll closely


#: The canonical molecules a deferred dataset's second ``init_dataset`` reuses (that thread only): its first one loaded them.
_CANONICALS = threading.local()


class _Deferred:
    """A lane step's dataset whose designs are still being made: its length is known, its items are not.

    Upstream builds a step's dataset in the data module's constructor (``init_dataset`` lists the design directory), and
    the step's model, trainer, loader, writer processes and graph warm-ups all come after it. A lane that waited there for
    its designs did all of that on the way from the previous stage's last kernel to this stage's first (0.4-0.6 s a step,
    stack samples). Here the step is set up at once: the length is the lane's share of the step (what the listing will
    find), the configuration is the first listing's (made now, on whatever exists), and the first item read -- on the
    loader's thread, once the step is waiting for its first batch -- waits for the designs and lists the directory again,
    as upstream would have then (same ``init_dataset``, same lane filter). An index past what the listing found is read as
    upstream reads a design it cannot load (an ``exception`` record, no files).

    A share that spans several sampler sub-batches (``parts``, :func:`segments`) is read part by part: an item of part ``k``
    waits only for the designs of part ``k`` (and lists the directory for them), so the first sub-batch's designs go through the
    step while the next one is still being sampled; ``build(k)`` makes part ``k``'s dataset.
    """

    def __init__(
        self,
        module: Any,
        template: Any,
        parts: list[tuple[int, int]],
        design_dir: Path,
        build: Any,
    ) -> None:
        sizes = [hi - lo for lo, hi in parts]
        self.__dict__.update(
            _module=module,
            _template=template,
            _count=sum(sizes),
            _sizes=sizes,
            design_dir=design_dir,
            _build=build,
            _real=None,
            _reals=[None] * len(parts),
            _locks=[threading.Lock() for _ in parts],
        )

    def __len__(self) -> int:
        return self._count

    def materialised(self, part: int = 0) -> Any:
        real = self._reals[part]
        if real is None:
            with self._locks[part]:
                if self._reals[part] is None:
                    self._reals[part] = self._build(part)
                    if self._real is None:
                        self.__dict__["_real"] = self._reals[part]
                real = self._reals[part]
        return real

    def __getitem__(self, idx: int) -> Any:
        part, offset = 0, int(idx)
        while part < len(self._sizes) - 1 and offset >= self._sizes[part]:
            offset -= self._sizes[part]
            part += 1
        real = self.materialised(part)
        if offset < len(real):
            return real[offset]
        return {
            "exception": True,
            "id": f"missing_{idx}",
            "path": self.design_dir / f"missing_{idx}.cif",
        }

    def __getattr__(self, name: str) -> Any:
        real = self.__dict__.get("_real")
        source = real if real is not None else self.__dict__["_template"]
        return getattr(source, name)


#: The design range a deferred dataset's part lists (that thread only; ``None``: the lane's whole range for the step).
_PART = threading.local()


def segments(lane: Lane, first: int, last: int) -> list[tuple[int, int]]:
    """``[first, last)`` cut at the sampler sub-batch boundaries (multiples of ``lane.chunk``): the parts of a deferred share."""
    if lane.split < 2 or last <= first:
        return [(first, last)]
    cuts = [
        first,
        *list(range((first // lane.chunk + 1) * lane.chunk, last, lane.chunk)),
        last,
    ]
    return list(itertools.pairwise(cuts))


def _deferrable(module: Any, design_dir: Path, lane: Lane, inverse_fold: bool) -> bool:
    """Whether a lane step's dataset can be set up before its designs exist (:class:`_Deferred`)."""
    from foldjet.models.design.generation.driver import switched_off

    if switched_off("lanedefer") or switched_off("stagehandoff"):
        return False
    if (
        getattr(module, "skip_existing", False)
        or getattr(module, "subset_target_ids", None) is not None
    ):
        return False
    first, last = lane.range_for(inverse_fold=inverse_fold)
    if last <= first:
        return False
    targets = getattr(module.cfg, "num_targets", None)
    # a cap on the targets listed is no cap when it is at least the share's designs (a design has one target): the step's
    # configs set it to 1e9; a real cap could drop designs from the listing, and the length is then unknown ahead
    if int(getattr(module.cfg, "multiplicity", 1) or 1) != 1 or (
        targets is not None and int(targets) < last - first
    ):
        return False
    return not _complete(design_dir, set(range(first, last)))


def _complete(directory: Path, want: set[int]) -> bool:
    have: dict[str, set[int]] = {".cif": set(), ".npz": set()}
    for path in directory.iterdir() if directory.is_dir() else ():
        number = design_index(path.stem)
        if number is not None and path.suffix in have:
            have[path.suffix].add(number)
    return want <= have[".cif"] and want <= have[".npz"]


def _defer(
    module: Any,
    design_dir: Path,
    lane: Lane,
    inverse_fold: bool,
    init: Any,
    args: tuple,
    kwargs: dict,
) -> Any:
    """Set ``module``'s dataset up as a :class:`_Deferred` (the lane's warm-ups run now, on this thread)."""
    _lane_work(lane, inverse_fold)
    design_dir.mkdir(parents=True, exist_ok=True)
    fail = getattr(module, "fail_if_no_designs", False)
    module.fail_if_no_designs = False
    try:
        result = init(module, design_dir, *args, **kwargs)
    finally:
        module.fail_if_no_designs = fail
    template = module.predict_set
    first, last = lane.range_for(inverse_fold=inverse_fold)
    for hook in DEFER_HOOKS:
        try:
            hook(template, first, last)
        except Exception as error:  # noqa: BLE001 -- a read-ahead: the loader reads the blobs itself
            print(f"[lane {lane.index}] defer hook failed: {error!r}", flush=True)

    parts = segments(lane, first, last)

    def build(part: int) -> Any:
        _wait_for_designs(
            design_dir, lane, inverse_fold=inverse_fold, work=False, part=parts[part]
        )
        _CANONICALS.value = getattr(template, "canonicals", None)
        _PART.value = parts[part] if len(parts) > 1 else None
        try:
            init(module, design_dir, *args, **kwargs)
        finally:
            _CANONICALS.value = None
            _PART.value = None
        real = module.predict_set
        module.predict_set = deferred
        return real

    deferred = _Deferred(module, template, parts, design_dir, build)
    module.predict_set = deferred
    return result


def _lane_work(lane: Lane, inverse_fold: bool) -> None:
    """What a lane does while its designs are being made: build the refold model, then the wait hooks (once each)."""
    from foldjet.models.design.generation.driver import switched_off

    if (
        lane.index
        and not getattr(lane, "_prebuilt", False)
        and not switched_off("lanemodel")
    ):
        object.__setattr__(lane, "_prebuilt", True)
        try:
            _prebuild(lane)
        except Exception as error:  # noqa: BLE001 -- the folding step builds its model itself
            print(f"[lane {lane.index}] model pre-build failed: {error!r}", flush=True)
    for hook in WAIT_HOOKS:
        try:
            hook(lane, inverse_fold)
        except Exception as error:  # noqa: BLE001 -- a warm-up: the step does the work itself
            print(f"[lane {lane.index}] wait hook failed: {error!r}", flush=True)


def positions(items: list[Any], base: int) -> list[int]:
    """The step positions of a group of inverse-folding items: the design numbers in a lane, else ``base + k``."""
    if STATE is None:
        return [base + k for k in range(len(items))]
    out = []
    for k, item in enumerate(items):
        number = design_index(
            item["id"][0]
            if isinstance(item.get("id"), (list, tuple))
            else item.get("id", "")
        )
        out.append(base + k if number is None else number)
    return out


@contextlib.contextmanager
def patches() -> contextlib.AbstractContextManager:
    """What a lane needs of upstream, active while a lane runs; and the entry point that starts the lanes."""
    import omegaconf

    from boltzgen.cli import boltzgen as cli
    from boltzgen.model.models import boltz as boltz_mod
    from boltzgen.task.predict import data_from_generated as generated
    from boltzgen.task.predict import data_from_yaml as yaml_data
    from boltzgen.task.predict import predict as predicted
    from foldjet.models.design.models.boltzgen import core
    from foldjet.runtime.utils import seed as seeding

    load = omegaconf.OmegaConf.load
    schedule = boltz_mod._schedule_position
    predict_step = boltz_mod.Boltz.predict_step
    run = predicted.Predict.run
    gen_init = generated.FromGeneratedDataset.__init__
    init = generated.FromGeneratedDataModule.init_dataset
    yaml_len = yaml_data.PredictionDataset.__len__
    execute = cli.execute_command

    def loaded(path: Any, *a: Any, **k: Any) -> Any:
        cfg = load(path, *a, **k)
        lane = STATE
        if (
            lane is not None
            and lane.split > 1
            and Path(str(path)).name == "design.yaml"
        ):
            cfg.diffusion_samples = lane.chunk
            cfg.data.cfg.multiplicity = lane.items * lane.split
        return cfg

    def length(self: Any) -> int:
        lane = STATE
        if lane is None:
            return yaml_len(self)
        return yaml_len(self) // lane.split if lane.full_len else lane.hi - lane.lo

    def gen_dataset(self: Any, *args: Any, **kwargs: Any) -> None:
        lane = STATE
        if lane is not None:
            lo, hi = getattr(_PART, "value", None) or lane.range_for(
                inverse_fold=bool(kwargs.get("inverse_fold", False))
            )
            kept = [
                lo <= (design_index(Path(p).stem) or 0) < hi
                for p in kwargs["generated_paths"]
            ]
            for name in (
                "generated_paths",
                "metadata_paths",
                "native_paths",
            ):  # parallel lists
                values = kwargs.get(name)
                if values is not None and len(values) == len(kept):
                    kwargs[name] = [
                        v for v, keep in zip(values, kept, strict=True) if keep
                    ]
        gen_init(self, *args, **kwargs)

    def init_dataset(self: Any, design_dir: Any, *args: Any, **kwargs: Any) -> Any:
        lane = STATE
        if lane is None:
            return init(self, design_dir, *args, **kwargs)
        inverse_fold = bool(getattr(self.cfg, "inverse_fold", False))
        if _deferrable(self, Path(design_dir), lane, inverse_fold):
            return _defer(
                self, Path(design_dir), lane, inverse_fold, init, args, kwargs
            )
        _wait_for_designs(Path(design_dir), lane, inverse_fold=inverse_fold)
        return init(self, design_dir, *args, **kwargs)

    inner_canonicals = generated.load_canonicals

    def load_canonicals(*args: Any, **kwargs: Any) -> Any:
        given = getattr(_CANONICALS, "value", None)
        return given if given is not None else inner_canonicals(*args, **kwargs)

    def position(module: Any, batch_idx: int) -> int:
        lane = STATE
        if lane is not None and lane.kind == "design":
            return (lane.lo + batch_idx) // lane.split
        return schedule(module, batch_idx)

    def step(self: Any, batch: Any, batch_idx: int = 0, dataloader_idx: int = 0) -> Any:
        lane = STATE
        if lane is not None:
            if lane.kind == "design":
                core._sampler_position["call"] = lane.lo + batch_idx
            else:
                number = design_index(batch["id"][0]) if "id" in batch else None
                if number is not None:
                    core._sampler_position["call"] = number
        if KIND[0] == "design":
            # the design sampler draws from the process-wide streams (the masker, the graphs' Philox offset): item i drew
            # after items 0..i-1 of its process, so a lane that starts at item i saw another design. One seed per item
            # makes design i a function of (--seed, i); the streams are put back after it.
            position = boltz_mod._schedule_position(self, batch_idx)
            with seeding.seed_context(
                seeding.derive(core._run_seed(), "design item", position)
            ):
                return predict_step(self, batch, batch_idx, dataloader_idx)
        return predict_step(self, batch, batch_idx, dataloader_idx)

    def predict_run(self: Any, *args: Any, **kwargs: Any) -> Any:
        lane = STATE
        KIND[0] = (
            "design"
            if type(getattr(self, "data", None)).__name__ == "FromYamlDataModule"
            else "generated"
        )
        if lane is not None:
            name = type(getattr(self, "data", None)).__name__
            lane.kind = "design" if name == "FromYamlDataModule" else "generated"
            dataset = getattr(getattr(self, "data", None), "predict_set", None)
            paths = getattr(dataset, "generated_paths", None)
            design_dir = (
                dataset.design_dir
                if isinstance(dataset, _Deferred)
                else (Path(paths[0]).parent if paths else None)
            )
            if (
                lane.index == 0
                and lane.kind == "generated"
                and design_dir is not None
                and "watch" not in WATCH
            ):
                # the refold directory exists from the first inverse-folded design on: the analysis children (forked
                # here, as in the sequential pipeline) take each design as any lane refolds it
                started = core.start_analysis_watch(
                    Path(self.output).parent, design_dir=design_dir
                )
                if started is not None:
                    WATCH["watch"] = started
        try:
            return run(self, *args, **kwargs)
        finally:
            if lane is not None:
                lane.kind = ""

    setup = boltz_mod.Boltz.setup

    def boltz_setup(self: Any, *args: Any, **kwargs: Any) -> Any:
        lane = STATE
        if lane is not None:
            lane.full_len = True
        try:
            return setup(self, *args, **kwargs)
        finally:
            if lane is not None:
                lane.full_len = False

    def execute_command(args: Any) -> None:
        global STATE  # noqa: PLW0603

        env = LANE_ID[0]
        output = Path(args.output)
        if env:  # a lane process: lane k of K runs the stages on its chunk and stops
            index, count = (int(x) for x in env.split(":")[:2])
            if not _await_go(output):
                return None  # the command takes the sequential pipeline
            base = plan(output, args, count, None)
            if base is None or index >= base.count:
                msg = "stage-pipeline lane started for a command the lanes cannot run"
                raise RuntimeError(msg)
            STATE = lane_of(base, index)
            try:
                return execute(args)
            finally:
                STATE = None
        count = int(get_config().design.boltzgen.lanes)
        base = plan(output, args, count, None)
        sync = STANDBY.get("sync")
        if sync:
            Path(sync, "go" if base is not None else "no").touch()
        if base is None:
            return execute(args)
        return _coordinate(execute, args, output, base)

    def _coordinate(inner: Any, args: Any, output: Path, base: Lane) -> None:
        global STATE  # noqa: PLW0603

        children: list[subprocess.Popen] = list(STANDBY.get("children", []))
        if not children:  # not started at the command's first line (an `execute` command): start them now
            children = _spawn(output, base.steps, base.count)
        try:
            STATE = lane_of(base, 0)
            mine = copy.copy(args)
            mine.steps = list(base.steps)
            designs_only = (
                STATE.first == STATE.last
            )  # no designs of its own after the design step: the other lanes take them all
            if designs_only:
                mine.steps = [s for s in base.steps if s == "design"]
            try:
                inner(mine)
            finally:
                STATE = None
            if designs_only and "watch" not in WATCH:
                started = core.start_analysis_watch(output)
                if started is not None:
                    WATCH["watch"] = started
            codes = [child.wait() for child in children]
            if any(codes):
                msg = f"stage-pipeline lanes ended with exit codes {codes}"
                raise RuntimeError(msg)
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
            core.finish_analysis_watch(WATCH.pop("watch", None))
        if args.steps is None or "analysis" in args.steps:
            last = copy.copy(args)
            last.steps = ["analysis"]
            inner(last)

    omegaconf.OmegaConf.load = loaded
    boltz_mod._schedule_position = position
    boltz_mod.Boltz.predict_step = step
    boltz_mod.Boltz.setup = boltz_setup
    predicted.Predict.run = predict_run
    generated.FromGeneratedDataset.__init__ = gen_dataset
    generated.FromGeneratedDataModule.init_dataset = init_dataset
    generated.load_canonicals = load_canonicals
    yaml_data.PredictionDataset.__len__ = length
    cli.execute_command = execute_command
    try:
        yield
    finally:
        omegaconf.OmegaConf.load = load
        boltz_mod._schedule_position = schedule
        boltz_mod.Boltz.predict_step = predict_step
        boltz_mod.Boltz.setup = setup
        predicted.Predict.run = run
        generated.FromGeneratedDataset.__init__ = gen_init
        generated.FromGeneratedDataModule.init_dataset = init
        generated.load_canonicals = inner_canonicals
        yaml_data.PredictionDataset.__len__ = yaml_len
        cli.execute_command = execute
