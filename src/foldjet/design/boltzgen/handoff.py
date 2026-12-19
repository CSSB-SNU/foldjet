"""BoltzGen Infer stage hand-off: the next stage's input features, made while the previous stage is still running.

Upstream's pipeline hands a design from one stage to the next as files (``design`` writes ``<id>.cif`` + ``<id>.npz``, ``inverse_folding``
reads them, writes its own, ``folding`` / ``design_folding`` read those), and each stage's loader parses and featurises its files only
when the stage has started. On the card that is a stretch between the last kernel of one stage and the first of the next in which the
host parses, tokenises and featurises the first group of designs: 0.4-0.7 s per stage boundary, on a dependency chain that nothing else
can fill at ``N <= 10`` (one design batch, then the stages that depend on it).

Here a small pool of **feature daemons** (forked processes, started with the command, never touching the device) watches the directories
the stages write into. The moment a design's two files are complete it runs the *same* function the stage's dataset runs --
``FromGeneratedDataset.getitem_from_paths``, on a dataset the stage's own config describes, in the same random scope (the design
number) -- and leaves the features in a ``/dev/shm`` blob named by the dataset configuration and the design. The stage's dataset
(``getitem_from_paths`` patched here) takes the blob instead of parsing, **only if** every input is provably the one it would have read:

* the blob's dataset configuration digest (every constructor argument that reaches the featuriser) equals the asking dataset's;
* the size and ``st_mtime_ns`` of the structure and the archive equal the files' now (a rewritten file is never served from a blob);
* the random scope (``item``, design number) and the run seed equal the asking item's.

Anything else is computed exactly as upstream does (and logged as a miss), so the files on disk are byte-identical with and without the
hand-off by construction: the function, its inputs and its random stream are the same, and ``tests/design/test_boltzgen_handoff.py`` checks the
tensors bit for bit on real designs. A blob is taken as a fresh unpickled copy, so the stage's later in-place edits never reach the next reader.

``FOLDJET_OFF=stagehandoff`` leaves upstream's loaders alone. Not served (the stage computes as before): ``skip_existing`` runs,
``reference_metadata_dir``, a run that ``--subprocess`` splits, ``--devices`` other than 1.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import multiprocessing
import os
import pickle
import shutil
import gc
import threading
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from foldjet.utils import seed as seeding

if TYPE_CHECKING:
    from collections.abc import Iterator

#: Feature daemons per command (forked, host only).
PROCS = 5
#: Directory poll interval of a daemon (s).
POLL = 0.02
#: A lookup that finds a daemon part-way through a design waits for it at most this long (s) before computing the design itself.
WAIT = 8.0
#: A lookup of a served dataset whose design has no blob yet (a daemon is queued behind others) waits this long (s) for it.
LAG = 1.5
#: Steps whose datasets are served, in pipeline order; each reads the directory named by its own config.
STAGES = ("inverse_folding", "folding", "design_folding")

#: Dataset attributes (all of them reach ``get_feat`` / ``getitem_from_paths``) the digest of a dataset configuration is made of.
_ATTRS = (
    "return_native", "target_templates", "design_mask_templates", "compute_affinity", "design", "backbone_only", "atom14",
    "max_seqs", "inverse_fold", "disulfide_prob", "disulfide_on", "design_mask_override", "use_new_design_mask",
    "return_designfolding", "reference_metadata_dir", "extra_mol_dir", "moldir",
)

#: The blob directory of this command (``None``: no hand-off in this process).
ROOT: list[Path | None] = [None]


def root_for(output: Any) -> Path:  # noqa: ANN401
    """The ``/dev/shm`` directory of the command whose output directory is ``output`` (the same in every lane)."""
    key = hashlib.sha1(str(Path(output).resolve()).encode(), usedforsecurity=False).hexdigest()[:16]
    return Path("/dev/shm") / f"foldjet-handoff-{key}"


def _plain(value: Any) -> Any:  # noqa: ANN401
    """``value`` as something whose ``repr`` is the same in every process: simple values kept, objects by type and simple attributes."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    attrs = {k: _plain(v) for k, v in sorted(vars(value).items()) if not k.startswith("_")} if hasattr(value, "__dict__") else {}
    return [type(value).__module__ + "." + type(value).__qualname__, attrs]


def _parts(dataset: Any) -> list:  # noqa: ANN401
    parts = [(name, _plain(getattr(dataset, name, None))) for name in _ATTRS]
    parts.append(("extra_features", _plain(getattr(dataset, "extra_features", None))))
    parts.append(("tokenizer", _plain(dataset.tokenizer)))
    parts.append(("featurizer", _plain(dataset.featurizer)))
    return parts


def digest(dataset: Any) -> str:  # noqa: ANN401
    """The configuration digest of a ``FromGeneratedDataset``: what its features are a function of besides the files."""
    return hashlib.sha1(repr(_parts(dataset)).encode(), usedforsecurity=False).hexdigest()[:16]


def _signature(*paths: Path | None) -> tuple | None:
    """``(size, mtime_ns)`` of each file; ``None`` when one of them is missing."""
    out = []
    for path in paths:
        if path is None:
            out.append(None)
            continue
        try:
            st = path.stat()
        except OSError:
            return None
        out.append((st.st_size, st.st_mtime_ns))
    return tuple(out)


def _scope() -> tuple | None:
    """The random scope keys the running item draws under (``("item", design number)``), ``None`` outside one."""
    state = getattr(seeding._RNG_SCOPE, "state", None)  # noqa: SLF001
    return tuple(state[0]) if state is not None else None


def _blob(root: Path, key: str, stem: str) -> Path:
    return root / key / f"{stem}.pkl"


def _run_seed() -> int:
    from foldjet.design.boltzgen import core  # noqa: PLC0415

    return core._run_seed()  # noqa: SLF001


# ------------------------------------------------------------------------------------------------------------ lookup


def lookup(dataset: Any, metadata_path: Path, generated_path: Path, native_path: Path | None) -> Any:  # noqa: ANN401
    """The featurised design a feature daemon left for this dataset, or ``None`` (the caller computes it)."""
    root = ROOT[0]
    if root is None:
        return None
    stem = Path(generated_path).stem
    key = digest(dataset)
    path = _blob(root, key, stem)
    busy = path.with_suffix(".busy")
    served = (root / key / "_config.txt").exists()  # a dataset the daemons watch for; the analysis step's datasets are not
    if not served:
        return None
    start = time.monotonic()
    while not path.exists() and time.monotonic() - start < (WAIT if busy.exists() else LAG):
        time.sleep(0.005)
    if not path.exists():
        _miss(stem, "no blob yet")
        return None
    try:
        with open(path, "rb") as handle:
            saved_scope, saved_sig, saved_seed, features = pickle.load(handle)  # noqa: S301 -- our own daemon's file
    except (OSError, EOFError, pickle.UnpicklingError):
        _miss(stem, "unreadable")
        return None
    if saved_sig != _signature(Path(generated_path), Path(metadata_path)):
        _miss(stem, "files changed")
        return None
    if saved_scope != _scope() or saved_seed != _run_seed():
        _miss(stem, f"scope {saved_scope} != {_scope()}")
        return None
    if "path" in features:
        features["path"] = generated_path
    return features


def _miss(stem: str, why: str) -> None:
    print(f"[handoff] computed {stem}: {why}", flush=True)


# ------------------------------------------------------------------------------------------------------------ daemons


def _ready(directory: Path) -> list[str]:
    """Stems of the designs whose structure and archive both exist (the archive is published last)."""
    cif: set[str] = set()
    npz: set[str] = set()
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                if name.startswith("."):
                    continue
                stem, dot, suffix = name.rpartition(".")
                if not dot or stem.endswith("_native") or "_metadata" in stem:
                    continue
                if suffix == "cif":
                    cif.add(stem)
                elif suffix == "npz":
                    npz.add(stem)
    except OSError:
        return []
    return sorted(cif & npz)


def _templates(output: Path, steps: list[str]) -> list[tuple[str, Path, Any]]:
    """``(step, directory it reads, dataset)`` for every served step: the dataset its own config builds, with no designs yet."""
    import hydra  # noqa: PLC0415
    import omegaconf  # noqa: PLC0415

    out = []
    for step in STAGES:
        if step not in steps:
            continue
        cfg = omegaconf.OmegaConf.load(output / "config" / f"{step}.yaml")
        data = cfg.get("data")
        if data is None or not str(data.get("_target_", "")).endswith("FromGeneratedDataModule"):
            continue
        if data.get("skip_existing") or data.get("reference_metadata_dir") or data.get("subset_target_ids"):
            continue
        directory = Path(str(data.design_dir))
        directory.mkdir(parents=True, exist_ok=True)  # the writer makes it at its start; the dataset asserts it exists
        with contextlib.redirect_stdout(io.StringIO()):  # "Initializing ... Found 1 targets" is the stage's own line, not ours
            module = hydra.utils.instantiate(data, fail_if_no_designs=False)
        out.append((step, directory, module.predict_set))
    return out


def _daemon(index: int, count: int, output: str, steps: list[str], root: str, seed: int, stop: Any, parent: int) -> None:  # noqa: ANN401
    """One feature daemon: featurise each design of its share the moment its files are complete."""
    import torch  # noqa: PLC0415

    from foldjet.design.boltzgen import core, lanes  # noqa: PLC0415

    torch.set_num_threads(1)
    core._RUN["seed"] = seed  # noqa: SLF001
    kinds = []
    for step, directory, dataset in _templates(Path(output), steps):
        kinds.append((step, directory, dataset, digest(dataset)))
    rootp = Path(root)
    for _step, _, dataset, key in kinds:
        (rootp / key).mkdir(parents=True, exist_ok=True)
        (rootp / key / "_config.txt").write_text(f"{_step}: {_parts(dataset)!r}")
    done: set[tuple[str, str]] = set()
    while not stop.is_set() and os.getppid() == parent:
        worked = False
        for step, directory, dataset, key in kinds:
            for stem in _ready(directory):
                if (key, stem) in done:
                    continue
                number = lanes.design_index(stem)
                if (number if number is not None else zlib.crc32(stem.encode())) % count != index:
                    continue
                done.add((key, stem))
                worked = True
                _featurise(dataset, directory, stem, number, rootp / key, seed)
        if not worked:
            time.sleep(POLL)


def _featurise(dataset: Any, directory: Path, stem: str, number: int | None, folder: Path, seed: int) -> None:  # noqa: ANN401
    """One design: ``getitem_from_paths`` as the dataset's own ``__getitem__`` would call it, under the same random scope."""
    cif, npz = directory / f"{stem}.cif", directory / f"{stem}.npz"
    native = directory / f"{stem}_native.cif" if dataset.return_native else None
    before = _signature(cif, npz)
    if before is None:
        return
    target = folder / f"{stem}.pkl"
    busy = target.with_suffix(".busy")
    folder.mkdir(parents=True, exist_ok=True)
    busy.touch()
    try:
        scope = stem if number is None else number
        item_seed = seeding.derive(seed, "item", scope)
        seeding.seed_all(item_seed)
        with seeding.rng_scope("item", scope):
            features = dataset.getitem_from_paths(npz, cif, native)
        if isinstance(features, dict) and features.get("exception"):
            return
        if _signature(cif, npz) != before:
            return
        tmp = target.with_suffix(".tmp")
        with open(tmp, "wb") as handle:
            pickle.dump((("item", scope), before, seed, features), handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, target)
    except BaseException as error:  # noqa: BLE001 -- the stage computes it itself, and reports the real error
        print(f"[handoff] daemon skipped {stem}: {error!r}", flush=True)
    finally:
        busy.unlink(missing_ok=True)


class Service:
    """The feature daemons of one command."""

    def __init__(self, output: Path, steps: list[str]) -> None:
        self.root = root_for(output)
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True)
        context = multiprocessing.get_context("fork")
        self.stop = context.Event()
        seed = _run_seed()
        self.children = [
            context.Process(
                target=_daemon,
                args=(k, PROCS, str(output), list(steps), str(self.root), seed, self.stop, os.getpid()),
                name="foldjet-handoff", daemon=True,
            )
            for k in range(PROCS)
        ]
        for child in self.children:
            child.start()

    def close(self) -> None:
        self.stop.set()
        for child in self.children:
            child.join(timeout=10.0)
            if child.is_alive():
                child.kill()
        blobs = sum(1 for _ in self.root.glob("*/*.pkl"))
        print(f"[handoff] {blobs} feature blobs made by the daemons", flush=True)
        shutil.rmtree(self.root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------------------ models built ahead

#: Inverse-folding models built before their step, by the arguments the step constructs them with.
IF_PREBUILT: dict[tuple, Any] = {}
#: The thread that builds the models of the stages after ``design`` while the design step starts up and samples.
BUILD: list[Any] = []


def _if_key(checkpoint: Any, temperature: Any, restriction: Any, tie: Any) -> tuple:  # noqa: ANN401
    return (str(checkpoint), temperature, tuple(restriction) if restriction is not None else None, tie)


def prebuild_inverse_folding(output: Path) -> None:
    """``SolubleMPNN.__init__`` (1.5-2 s of host work) before the inverse-folding step needs it; the step takes this one's state."""
    import omegaconf  # noqa: PLC0415
    from boltzgen.task.predict import predict_solublempnn as released  # noqa: PLC0415

    path = output / "config" / "inverse_folding.yaml"
    if not path.is_file():
        return
    cfg = omegaconf.OmegaConf.load(path)
    restriction = cfg.get("inverse_fold_restriction")
    restriction = list(restriction) if restriction is not None else None
    key = _if_key(cfg.checkpoint, cfg.sampling_temperature, restriction, cfg.get("tie_symmetric_sequences", True))
    if key not in IF_PREBUILT:
        IF_PREBUILT[key] = released.SolubleMPNN(
            cfg.checkpoint, cfg.sampling_temperature, restriction, cfg.get("tie_symmetric_sequences", True)
        ).eval()


#: Set when the inverse-folding model (and its decode graph) is ready / when the refold model is in the cache; ``mpnn_new`` and the refold step wait for them.
IF_READY = threading.Event()
FOLD_READY = threading.Event()
#: ``lanes._prebuild`` as it was (a lane's wait loop calls the waiting stand-in while this module's thread builds the model).
_REAL_PREBUILD: list[Any] = []
#: The token count the design step featurised (the inverse-folding backbone has the same residues): the length bucket to warm.
TOKENS: list[int] = []


def publish_tokens(tokens: int) -> None:
    """The command's process, at the design step's first item: tell the build threads (its own and the lanes') the length."""
    if TOKENS or ROOT[0] is None:
        return
    TOKENS.append(tokens)
    ROOT[0].mkdir(parents=True, exist_ok=True)
    tmp = ROOT[0] / ".tokens.tmp"
    tmp.write_text(str(tokens))
    os.replace(tmp, ROOT[0] / "tokens")


def _wait_tokens(timeout: float = 30.0) -> int | None:
    """The published token count, once the command's process has featurised its first design item."""
    if TOKENS:
        return TOKENS[0]
    root = ROOT[0]
    deadline = time.monotonic() + timeout
    while root is not None and time.monotonic() < deadline:
        try:
            value = int((root / "tokens").read_text())
        except (OSError, ValueError):
            time.sleep(0.02)
            continue
        TOKENS.append(value)
        return value
    return None


def _build_ahead(output: Path, steps: list[str], coordinator: bool) -> None:
    """The thread body: the inverse-folding model, then (the command's process only: a lane builds its own while it
    waits) the refold model. Each has its own event: a step waits for the one it needs, not for the whole thread."""
    from types import SimpleNamespace  # noqa: PLC0415

    from boltzgen.task.predict import predict as predicted  # noqa: PLC0415

    from foldjet.design.boltzgen import lanes  # noqa: PLC0415
    from foldjet.design.generation.driver import switched_off  # noqa: PLC0415

    try:
        if "inverse_folding" in steps:
            try:
                prebuild_inverse_folding(output)
            except Exception as error:  # noqa: BLE001 -- the first real group captures it itself
                print(f"[handoff] inverse-folding pre-build failed: {error!r}", flush=True)
        IF_READY.set()
        if "folding" in steps:
            deadline = time.monotonic() + 60.0
            while predicted._ACTIVE_MODEL_CACHE is None and time.monotonic() < deadline:  # noqa: SLF001 -- upstream makes it when ``execute`` starts
                time.sleep(0.01)
            _REAL_PREBUILD[0](SimpleNamespace(output=str(output), steps=tuple(steps), index=0))
    except Exception as error:  # noqa: BLE001 -- the steps build their own
        print(f"[handoff] model pre-build failed: {error!r}", flush=True)
    finally:
        IF_READY.set()
        FOLD_READY.set()


def start_build(output: Path, steps: list[str], *, coordinator: bool) -> None:
    thread = threading.Thread(target=_build_ahead, args=(output, steps, coordinator), name="foldjet-handoff-build", daemon=True)
    BUILD.append(thread)
    thread.start()


def wait_if_ready(timeout: float = 60.0) -> None:
    """The inverse-folding step: take the model built ahead, once it is built (no wait when no thread was started)."""
    if BUILD and threading.current_thread() not in BUILD:
        IF_READY.wait(timeout)


def wait_fold_ready(timeout: float = 60.0) -> None:
    """A refold step: wait for the model the thread is building (no wait when no thread was started)."""
    if BUILD and threading.current_thread() not in BUILD:
        FOLD_READY.wait(timeout)


# ------------------------------------------------------------------------------------------------------------ patches


def _supported(args: Any, output: Path) -> list[str] | None:  # noqa: ANN401
    """The served steps of this command, or ``None`` when it is one the hand-off does not take."""
    import yaml  # noqa: PLC0415

    steps_file = output / "steps.yaml"
    if not steps_file.is_file() or getattr(args, "subprocess", None):
        return None
    names = [s["name"] for s in yaml.safe_load(steps_file.read_text())["steps"]]
    enabled = [n for n in names if args.steps is None or n in args.steps]
    served = [n for n in enabled if n in STAGES]
    return served or None


@contextlib.contextmanager
def patches() -> Iterator[None]:
    """The lookup in every ``FromGeneratedDataset``, and the daemons for the command's process (lane processes only look up)."""
    from foldjet.design.generation.driver import switched_off  # noqa: PLC0415

    if switched_off("stagehandoff"):
        yield
        return
    from boltzgen.cli import boltzgen as cli  # noqa: PLC0415
    from boltzgen.task.predict import data_from_generated as generated  # noqa: PLC0415
    from boltzgen.task.predict import predict as predicted  # noqa: PLC0415
    from boltzgen.model.models import boltz as boltz_mod  # noqa: PLC0415
    from boltzgen.task.predict import predict_solublempnn as released_mpnn  # noqa: PLC0415

    from foldjet.design.boltzgen import lanes  # noqa: PLC0415

    inner = generated.FromGeneratedDataset.getitem_from_paths
    execute = cli.execute_command
    mpnn_init = released_mpnn.SolubleMPNN.__init__
    real_prebuild = lanes._prebuild  # noqa: SLF001

    def prebuild_waiting(lane: Any) -> None:  # noqa: ANN401
        if BUILD:
            wait_fold_ready()  # the build thread makes (and warms) the refold model; a second build would only compete with it
            return
        real_prebuild(lane)

    boltz_step = boltz_mod.Boltz.predict_step
    predict_run = predicted.Predict.run
    ahead = not switched_off("handoffbuild")
    features = not switched_off("handofffeat")

    def mpnn_new(self: Any, checkpoint: Any, sampling_temperature: Any = 0.1, restriction: Any = None, tie: Any = True) -> None:  # noqa: ANN401
        wait_if_ready()
        ready = IF_PREBUILT.pop(_if_key(checkpoint, sampling_temperature, restriction, tie), None)
        if ready is None:
            mpnn_init(self, checkpoint, sampling_temperature, restriction, tie)
        else:  # the module built ahead takes this one's place (same parameters, no second build)
            self.__dict__.update(ready.__dict__)

    def step(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if not TOKENS and lanes.KIND[0] == "design" and not lanes.is_lane_process() and "token_pad_mask" in batch:
            publish_tokens(int(batch["token_pad_mask"].shape[1]))  # the inverse-folding backbone has the same residues
        return boltz_step(self, batch, *args, **kwargs)

    def run(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if type(getattr(self, "data", None)).__name__ == "FromGeneratedDataModule":  # a refold step: its model may be in the making
            wait_fold_ready()
        return predict_run(self, *args, **kwargs)

    class _Cuda:
        def __getattr__(self, name: str) -> Any:  # noqa: ANN401
            return getattr(torch.cuda, name)

        @staticmethod
        def empty_cache() -> None:
            return None

    class _Torch:
        cuda = _Cuda()

        def __getattr__(self, name: str) -> Any:  # noqa: ANN401
            return getattr(torch, name)

    class _Gc:
        def __getattr__(self, name: str) -> Any:  # noqa: ANN401
            return getattr(gc, name)

        @staticmethod
        def collect(*args: Any, **kwargs: Any) -> int:  # noqa: ARG004
            return 0

    cli_gc, cli_torch = cli.gc, cli.torch
    release = predicted.release_unused_cached_models
    quiet = not switched_off("handoffgc")

    def release_quiet(retain_keys: set) -> None:
        cache = predicted._ACTIVE_MODEL_CACHE  # noqa: SLF001
        if cache is None:
            return
        cache["retain_keys"] = set(retain_keys)
        for key in [k for k in cache["models"] if k not in retain_keys]:
            del cache["models"][key]

    def getitem_from_paths(self: Any, metadata_path: Any, generated_path: Any, native_path: Any) -> Any:  # noqa: ANN401
        hit = lookup(self, metadata_path, generated_path, native_path)
        return hit if hit is not None else inner(self, metadata_path, generated_path, native_path)

    def execute_command(args: Any) -> Any:  # noqa: ANN401
        _run_seed()  # fixed before any loader forks
        output = Path(args.output)
        steps = _supported(args, output)
        if steps is None or "design" not in _all_steps(output, args):
            return execute(args)
        service = None
        previous = ROOT[0]
        try:
            if lanes.is_lane_process():
                ROOT[0] = root_for(output)  # the command's process made it (or no daemon runs: every lookup misses)
            elif features:
                service = Service(output, steps)
                ROOT[0] = service.root
            if ahead:
                start_build(output, _all_steps(output, args), coordinator=not lanes.is_lane_process())
            return execute(args)
        finally:
            ROOT[0] = previous
            if service is not None:
                service.close()

    generated.FromGeneratedDataset.getitem_from_paths = getitem_from_paths
    cli.execute_command = execute_command
    released_mpnn.SolubleMPNN.__init__ = mpnn_new
    _REAL_PREBUILD[:] = [real_prebuild]
    lanes._prebuild = prebuild_waiting  # noqa: SLF001
    boltz_mod.Boltz.predict_step = step
    if quiet:
        cli.gc, cli.torch = _Gc(), _Torch()  # the loop between two steps: gc.collect() + empty_cache() are 0.3-0.5 s each with the card idle
        predicted.release_unused_cached_models = release_quiet
    predicted.Predict.run = run
    try:
        yield
    finally:
        generated.FromGeneratedDataset.getitem_from_paths = inner
        cli.execute_command = execute
        released_mpnn.SolubleMPNN.__init__ = mpnn_init
        lanes._prebuild = real_prebuild  # noqa: SLF001
        boltz_mod.Boltz.predict_step = boltz_step
        cli.gc, cli.torch = cli_gc, cli_torch
        predicted.release_unused_cached_models = release
        predicted.Predict.run = predict_run


def _all_steps(output: Path, args: Any) -> list[str]:  # noqa: ANN401
    import yaml  # noqa: PLC0415

    names = [s["name"] for s in yaml.safe_load((output / "steps.yaml").read_text())["steps"]]
    return [n for n in names if args.steps is None or n in args.steps]
