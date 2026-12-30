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

``runtime.off=stagehandoff`` leaves upstream's loaders alone. Not served (the stage computes as before): ``skip_existing`` runs,
``reference_metadata_dir``, a run that ``--subprocess`` splits, ``--devices`` other than 1.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import io
import multiprocessing
import os
import pickle
import shutil
import threading
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from foldjet.runtime.utils import seed as seeding

if TYPE_CHECKING:
    from collections.abc import Iterator

#: Feature daemons per command (forked, host only): one per design of a ten-design batch (a design is ~0.11 s per served dataset).
PROCS = 10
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
    "return_native",
    "target_templates",
    "design_mask_templates",
    "compute_affinity",
    "design",
    "backbone_only",
    "atom14",
    "max_seqs",
    "inverse_fold",
    "disulfide_prob",
    "disulfide_on",
    "design_mask_override",
    "use_new_design_mask",
    "return_designfolding",
    "reference_metadata_dir",
    "extra_mol_dir",
    "moldir",
)

#: The blob directory of this command (``None``: no hand-off in this process).
ROOT: list[Path | None] = [None]


def root_for(output: Any) -> Path:
    """The ``/dev/shm`` directory of the command whose output directory is ``output`` (the same in every lane)."""
    key = hashlib.sha1(
        str(Path(output).resolve()).encode(), usedforsecurity=False
    ).hexdigest()[:16]
    return Path("/dev/shm") / f"foldjet-handoff-{key}"  # noqa: S108 - POSIX shared memory, named per handoff key


def _plain(value: Any) -> Any:
    """``value`` as something whose ``repr`` is the same in every process: simple values kept, objects by type and simple attributes."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    attrs = (
        {k: _plain(v) for k, v in sorted(vars(value).items()) if not k.startswith("_")}
        if hasattr(value, "__dict__")
        else {}
    )
    return [type(value).__module__ + "." + type(value).__qualname__, attrs]


def _parts(dataset: Any) -> list:
    parts = [(name, _plain(getattr(dataset, name, None))) for name in _ATTRS]
    parts.append(("extra_features", _plain(getattr(dataset, "extra_features", None))))
    parts.append(("tokenizer", _plain(dataset.tokenizer)))
    parts.append(("featurizer", _plain(dataset.featurizer)))
    return parts


def digest(dataset: Any) -> str:
    """The configuration digest of a ``FromGeneratedDataset``: what its features are a function of besides the files."""
    return hashlib.sha1(
        repr(_parts(dataset)).encode(), usedforsecurity=False
    ).hexdigest()[:16]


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
    state = getattr(seeding._RNG_SCOPE, "state", None)
    return tuple(state[0]) if state is not None else None


def _blob(root: Path, key: str, stem: str) -> Path:
    return root / key / f"{stem}.pkl"


def _run_seed() -> int:
    from foldjet.models.design.models.boltzgen import core

    return core._run_seed()


#: Blobs a waiting lane read ahead (:func:`preload`): ``(dataset digest, stem) -> the unpickled blob``; a lookup takes each once.
_LOADED: dict[tuple[str, str], tuple] = {}
_LOADED_LOCK = threading.Lock()
#: Poll interval of a lane's read-ahead thread (s).
PRELOAD_POLL = 0.003


def preload(dataset: Any, first: int, last: int, timeout: float = 900.0) -> None:
    """A lane that waits for designs ``first..last-1`` of a served step: read their blobs on a side thread as the daemons publish them.

    The step's loader then takes each from memory instead of unpickling it, one after the other, on the way to the step's first
    batch (10 x 15 ms, traces). The thread only reads files and unpickles; nothing is drawn.
    """
    from foldjet.models.design.models.boltzgen import lanes

    root = ROOT[0]
    if root is None or last <= first:
        return
    key = digest(dataset)
    folder = root / key
    if not (folder / "_config.txt").exists():
        return
    want = set(range(first, last))

    def run() -> None:
        deadline = time.monotonic() + timeout
        while want and time.monotonic() < deadline:
            try:
                names = [e.name for e in os.scandir(folder) if e.name.endswith(".pkl")]
            except OSError:
                return
            for name in names:
                stem = name[:-4]
                number = lanes.design_index(stem)
                if number not in want:
                    continue
                try:
                    with open(folder / name, "rb") as handle:
                        value = pickle.load(handle)  # noqa: S301 -- our own daemon's file
                except (OSError, EOFError, pickle.UnpicklingError):
                    continue
                with _LOADED_LOCK:
                    _LOADED[(key, stem)] = value
                want.discard(number)
            if want:
                time.sleep(PRELOAD_POLL)

    threading.Thread(target=run, name="foldjet-preload", daemon=True).start()


def _preloaded(key: str, stem: str) -> tuple | None:
    with _LOADED_LOCK:
        return _LOADED.pop((key, stem), None)


# ------------------------------------------------------------------------------------------------------------ lookup


def lookup(
    dataset: Any, metadata_path: Path, generated_path: Path, native_path: Path | None
) -> Any:
    """The featurised design a feature daemon left for this dataset, or ``None`` (the caller computes it)."""
    root = ROOT[0]
    if root is None:
        return None
    stem = Path(generated_path).stem
    key = digest(dataset)
    path = _blob(root, key, stem)
    busy = path.with_suffix(".busy")
    served = (
        root / key / "_config.txt"
    ).exists()  # a dataset the daemons watch for; the analysis step's datasets are not
    if not served:
        return None
    ahead = _preloaded(key, stem)
    if ahead is not None:
        saved_scope, saved_sig, saved_seed, features = ahead
    else:
        start = time.monotonic()
        while not path.exists() and time.monotonic() - start < (
            WAIT if busy.exists() else LAG
        ):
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
    import hydra
    import omegaconf

    out = []
    for step in STAGES:
        if step not in steps:
            continue
        cfg = omegaconf.OmegaConf.load(output / "config" / f"{step}.yaml")
        data = cfg.get("data")
        if data is None or not str(data.get("_target_", "")).endswith(
            "FromGeneratedDataModule"
        ):
            continue
        if (
            data.get("skip_existing")
            or data.get("reference_metadata_dir")
            or data.get("subset_target_ids")
        ):
            continue
        directory = Path(str(data.design_dir))
        directory.mkdir(
            parents=True, exist_ok=True
        )  # the writer makes it at its start; the dataset asserts it exists
        with contextlib.redirect_stdout(
            io.StringIO()
        ):  # "Initializing ... Found 1 targets" is the stage's own line, not ours
            module = hydra.utils.instantiate(data, fail_if_no_designs=False)
        out.append((step, directory, module.predict_set))
    return out


def _daemon(
    index: int,
    count: int,
    output: str,
    steps: list[str],
    root: str,
    seed: int,
    stop: Any,
    parent: int,
) -> None:
    """One feature daemon: featurise each design of its share the moment its files are complete."""
    import torch

    from foldjet.models.design.models.boltzgen import core, lanes

    torch.set_num_threads(1)
    core._RUN["seed"] = seed
    _warm_featuriser()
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
        for _step, directory, dataset, key in kinds:
            for stem in _ready(directory):
                if (key, stem) in done:
                    continue
                number = lanes.design_index(stem)
                if (
                    number if number is not None else zlib.crc32(stem.encode())
                ) % count != index:
                    continue
                done.add((key, stem))
                worked = True
                _featurise(dataset, directory, stem, number, rootp / key, seed)
        if not worked:
            time.sleep(POLL)


def _warm_featuriser() -> None:
    """The featuriser's one per-process compile, made while the daemon waits for its first design.

    ``prepare_msa_arrays`` builds a ``numba.typed.Dict`` of the MSA deletions; numba compiles the typed dictionary's methods
    in each process the first time one is made and filled (0.2-0.3 s, stack samples), which was on the way from a stage's
    last kernel to the next stage's first. Making one of the same key and value types compiles them; nothing is drawn.
    """
    try:
        import numba

        key = numba.types.Tuple(
            [numba.types.int64, numba.types.int64, numba.types.int64]
        )
        made = numba.typed.Dict.empty(key_type=key, value_type=numba.types.int64)
        made.update({(0, 0, 0): 0})
    except Exception as error:  # noqa: BLE001 -- a warm-up: the first design compiles it instead
        print(f"[handoff] featuriser warm-up skipped: {error!r}", flush=True)


def _featurise(
    dataset: Any,
    directory: Path,
    stem: str,
    number: int | None,
    folder: Path,
    seed: int,
) -> None:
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
            pickle.dump(
                (("item", scope), before, seed, features),
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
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
                args=(
                    k,
                    PROCS,
                    str(output),
                    list(steps),
                    str(self.root),
                    seed,
                    self.stop,
                    os.getpid(),
                ),
                name="foldjet-handoff",
                daemon=True,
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


def _if_key(checkpoint: Any, temperature: Any, restriction: Any, tie: Any) -> tuple:
    return (
        str(checkpoint),
        temperature,
        tuple(restriction) if restriction is not None else None,
        tie,
    )


def prebuild_inverse_folding(output: Path) -> None:
    """``SolubleMPNN.__init__`` (1.5-2 s of host work) before the inverse-folding step needs it; the step takes this one's state."""
    import omegaconf

    from boltzgen.task.predict import predict_solublempnn as released

    path = output / "config" / "inverse_folding.yaml"
    if not path.is_file():
        return
    cfg = omegaconf.OmegaConf.load(path)
    restriction = cfg.get("inverse_fold_restriction")
    restriction = list(restriction) if restriction is not None else None
    key = _if_key(
        cfg.checkpoint,
        cfg.sampling_temperature,
        restriction,
        cfg.get("tie_symmetric_sequences", True),
    )
    if key not in IF_PREBUILT:
        IF_PREBUILT[key] = released.SolubleMPNN(
            cfg.checkpoint,
            cfg.sampling_temperature,
            restriction,
            cfg.get("tie_symmetric_sequences", True),
        ).eval()


#: Set when the inverse-folding model (and its decode graph) is ready / when the refold model is in the cache; ``mpnn_new`` and the refold step wait for them.
IF_READY = threading.Event()
FOLD_READY = threading.Event()
#: ``lanes._prebuild`` as it was (a lane's wait loop calls the waiting stand-in while this module's thread builds the model).
_REAL_PREBUILD: list[Any] = []
#: ``[tokens, design-chain tokens]`` of the design step's first item (the refolds' token counts: the whole complex, the design's
#: chains alone; the inverse-folding backbone has the whole complex's residues): the shapes a waiting lane captures ahead.
TOKENS: list[int] = []
#: The counts the design step's first item gave, until its sampler starts (:func:`publish_pending`).
PENDING: list[int] = []


def publish_tokens(tokens: int, design_tokens: int) -> None:
    """The command's process, at the design step's first item: tell the lanes the token counts."""
    if TOKENS or ROOT[0] is None:
        return
    TOKENS[:] = [tokens, design_tokens]
    ROOT[0].mkdir(parents=True, exist_ok=True)
    tmp = ROOT[0] / ".tokens.tmp"
    tmp.write_text(f"{tokens} {design_tokens}")
    os.replace(tmp, ROOT[0] / "tokens")


def publish_pending() -> None:
    """At the design sampler's start (``core.SAMPLER_HOOKS``): hand the lanes the token counts the design step's first item gave.

    Not at the item's start: what a waiting lane does with them (its decode graph and trunk graph captures, each with warm-ups
    that fill the card) would then run beside the design step's own trunk and sampler set-up, which it slowed. From here on it
    runs beside the sampler's graph replays, and into the gaps the sampler's host leaves.
    """
    if PENDING and not TOKENS:
        publish_tokens(*PENDING)


def _wait_tokens(timeout: float = 30.0) -> list[int] | None:
    """The published token counts, once the command's process has featurised its first design item."""
    if TOKENS:
        return TOKENS
    root = ROOT[0]
    deadline = time.monotonic() + timeout
    while root is not None and time.monotonic() < deadline:
        try:
            values = [int(v) for v in (root / "tokens").read_text().split()]
        except (OSError, ValueError):
            time.sleep(0.02)
            continue
        if len(values) == 2:
            TOKENS[:] = values
            return TOKENS
        time.sleep(0.02)
    return None


def _design_tokens(batch: dict) -> int:
    """Tokens of the chains that carry a designed residue (what the design-folding step refolds), from a design-step batch."""
    asym, design, valid = (
        batch.get("asym_id"),
        batch.get("design_mask"),
        batch.get("token_pad_mask"),
    )
    if asym is None or design is None or valid is None:
        return 0
    asym, valid = asym[0], valid[0].bool()
    chains = asym[design[0].bool() & valid].unique()
    return int((torch.isin(asym, chains) & valid).sum())


def prewarm_decode(tokens: int) -> None:
    """Capture the inverse-folding decode graph of the length bucket ``tokens`` falls in, on a stand-in backbone, before the step.

    The graph is a function of ``(B, padded length, temperature, model)`` only (the data is refilled at every call), so a captured
    graph on random coordinates serves the run's designs. The model's own engine encoder and first Triton launches are made too.
    Called on the main thread of a lane that waits for its designs (no other thread of it draws meanwhile; the capture's warm-up
    puts the process streams back), with the matmul precision the step will run under.
    """
    import torch

    from foldjet.models.design.models.boltzgen import core

    entries = list(IF_PREBUILT.items())
    if not entries:
        return
    key, ready = entries[0]
    ready.to("cuda")
    model = ready.model
    core.engine_mpnn(model)
    length = -(-tokens // core.IF_BUCKET) * core.IF_BUCKET
    rows = core.IF_GROUP
    gen = seeding.make_generator(0)
    dev = torch.device("cuda")
    ca = (
        torch.cumsum(torch.randn(rows, length, 3, generator=gen), dim=1) * 1.2
    )  # a random walk: consecutive CA ~ 1.2 apart
    offsets = torch.randn(rows, length, 4, 3, generator=gen) * 0.5
    f = {
        "X": (ca[:, :, None, :] + offsets).to(dev),
        "S": torch.zeros(rows, length, dtype=torch.long, device=dev),
        "mask": torch.ones(rows, length, device=dev),
        "chain_mask": torch.ones(rows, length, device=dev),
        "chain_labels": torch.zeros(rows, length, dtype=torch.long, device=dev),
        "R_idx": torch.arange(length, device=dev)[None].expand(rows, -1).contiguous(),
        "bias": torch.zeros(rows, length, 21, device=dev),
        "randn": torch.randn(rows, length, generator=gen).to(dev),
        "gumbel": torch.zeros(rows, length, 20, device=dev),
        "temperature": float(key[1]),
        "batch_size": 1,
    }
    start = time.monotonic()
    with torch.no_grad():
        core._GRAPHS.decode(model, f)
    torch.cuda.synchronize()
    print(
        f"[handoff] inverse-folding decode graph for {tokens} tokens (bucket {length}) ready in {time.monotonic() - start:.2f} s",
        flush=True,
    )


def _cached_refold_model(output: Path) -> Any:
    """The refold model in upstream's cross-step cache (built ahead by the build thread), or ``None``."""
    import omegaconf

    from boltzgen.cli import boltzgen as cli
    from boltzgen.task.predict import predict as predicted

    cache = predicted._ACTIVE_MODEL_CACHE
    path = output / "config" / "folding.yaml"
    if cache is None or not path.is_file():
        return None
    cfg = omegaconf.OmegaConf.load(path)
    key = cli._predict_step_cache_key(cfg)
    return None if key is None else cache["models"].get(key)


#: what this process has warmed already (``"if"``, ``"trunk"``)
WARMED: set[str] = set()


#: Device memory a refold step's first forward adds to its process's cache, per token pair (bytes): 3.4-3.7 GB at 320 tokens
#: (``memory_reserved`` before and after the first step of each lane, traces).
REFOLD_BYTES_PER_PAIR = 36_000
#: Device memory left free when the cache is grown ahead (bytes).
RESERVE_MARGIN = 8 << 30


def reserve_ahead(tokens: int) -> None:
    """Grow this process's device memory cache to what its first refold step will hold, while the lane waits.

    The caching allocator (expandable segments, FoldJet's default) maps new physical memory the first time a step needs it,
    on the step's thread, with the card idle: the first refold forward of a lane sat in its first large allocation for
    ~0.3 s (stack samples) after the lane's own trunk captures. One block of the expected size, made and freed here, leaves
    that memory mapped in the cache, and the step's tensors are cut from it. Nothing is computed; values are unaffected.
    """
    from foldjet.models.design.generation.driver import switched_off

    if tokens <= 0 or not torch.cuda.is_available() or switched_off("reserveahead"):
        return
    want = REFOLD_BYTES_PER_PAIR * tokens * tokens
    try:
        free, _total = torch.cuda.mem_get_info()
        size = min(want, free - RESERVE_MARGIN)
        if size <= 0:
            return
        block = torch.empty(size, dtype=torch.uint8, device="cuda")
        del block
    except (
        RuntimeError
    ) as error:  # out of memory: the step grows the cache itself, as before
        print(f"[handoff] cache not grown ahead: {error!r}", flush=True)


def lane_warmup(lane: Any, inverse_fold: bool) -> None:
    """A lane waiting for its designs (main thread, the card idle): what its next steps would do first, done now.

    * Waiting to inverse-fold: the engine's encoder and the decode graph of the run's length bucket (:func:`prewarm_decode`).
    * The refold model's trunk graphs of both refolds' token counts (:func:`core.precapture_trunk`).

    Each under the matmul precision its step runs under (the inverse-folding step leaves the process's own; the refolds set
    theirs), put back after.
    """
    import omegaconf

    from foldjet.models.design.generation.driver import switched_off
    from foldjet.models.design.models.boltzgen import core

    if switched_off("handoffwarm") or not torch.cuda.is_available():
        return
    output = Path(lane.output)
    first, last = lane.range_for(inverse_fold=inverse_fold)
    if (
        inverse_fold
        and last > first
        and "if" not in WARMED
        and "inverse_folding" in lane.steps
    ):
        WARMED.add("if")
        IF_READY.wait(60.0)
        tokens = _wait_tokens()
        cfg = omegaconf.OmegaConf.load(output / "config" / "inverse_folding.yaml")
        wanted = cfg.get("matmul_precision")
        if tokens and (
            wanted is None or wanted == torch.get_float32_matmul_precision()
        ):
            prewarm_decode(tokens[0])
    refolds = [s for s in ("folding", "design_folding") if s in lane.steps]
    if "trunk" in WARMED or not refolds or lane.first == lane.last:
        return
    WARMED.add("trunk")
    FOLD_READY.wait(60.0)
    model = _cached_refold_model(output)
    tokens = _wait_tokens()
    if model is None or not tokens:
        return
    lengths = [
        n
        for step, n in zip(("folding", "design_folding"), tokens, strict=True)
        if step in refolds and n > 0
    ]
    cfg = omegaconf.OmegaConf.load(output / "config" / f"{refolds[0]}.yaml")
    wanted = cfg.get("matmul_precision")
    before = torch.get_float32_matmul_precision()
    start = time.monotonic()
    try:
        if wanted is not None:
            torch.set_float32_matmul_precision(wanted)
        done = core.precapture_trunk(model, lengths)
    finally:
        torch.set_float32_matmul_precision(before)
    print(
        f"[handoff] lane {lane.index}: refold trunk graphs {[k[0][0][1] for k in done]} captured in {time.monotonic() - start:.2f} s",
        flush=True,
    )
    reserve_ahead(max(lengths))


def _build_ahead(
    output: Path, steps: list[str], coordinator: bool, if_elsewhere: bool = False
) -> None:
    """The thread body: the inverse-folding model, then (the command's process only: a lane builds its own while it
    waits) the refold model. Each has its own event: a step waits for the one it needs, not for the whole thread.
    """
    from types import SimpleNamespace

    from boltzgen.task.predict import predict as predicted

    try:
        if "inverse_folding" in steps and not if_elsewhere:
            try:
                prebuild_inverse_folding(output)
            except Exception as error:  # noqa: BLE001 -- the step builds its own
                print(
                    f"[handoff] inverse-folding pre-build failed: {error!r}", flush=True
                )
        IF_READY.set()
        if "folding" in steps:
            deadline = time.monotonic() + 60.0
            while predicted._ACTIVE_MODEL_CACHE is None and time.monotonic() < deadline:
                time.sleep(0.01)
            _REAL_PREBUILD[0](
                SimpleNamespace(output=str(output), steps=tuple(steps), index=0)
            )
    except Exception as error:  # noqa: BLE001 -- the steps build their own
        print(f"[handoff] model pre-build failed: {error!r}", flush=True)
    finally:
        IF_READY.set()
        FOLD_READY.set()


def start_build(
    output: Path, steps: list[str], *, coordinator: bool, if_elsewhere: bool = False
) -> None:
    thread = threading.Thread(
        target=_build_ahead,
        args=(output, steps, coordinator, if_elsewhere),
        name="foldjet-handoff-build",
        daemon=True,
    )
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


# ------------------------------------------------------------------------------------------------------------ collate

#: The keys upstream ``data_from_generated.collate`` keeps as lists; it stacks every other one.
_LISTED = frozenset(
    {
        "metadata",
        "str_gen",
        "id",
        "path",
        "native_metadata",
        "native_str_gen",
        "native_id",
        "native_path",
        "exception",
        "native_exception",
        "skip",
        "native_skip",
        "structure_bonds",
        "native_structure_bonds",
        "extra_mols",
        "native_extra_mols",
        "structure",
        "tokenized",
        "data_sample_idx",
        "source_context",
    }
)


def _row_major(shape: torch.Size) -> tuple[int, ...]:
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step *= max(size, 1)
    return tuple(reversed(strides))


def single_collate(collate: Any) -> Any:
    """``collate`` with a one-item batch as views: ``torch.stack([v])`` copies every tensor of the item (0.1 s an item, the
    pull thread's stack samples at N=32: 16 items before the first inverse-folding group moves), ``v.unsqueeze(0)`` is the
    same values, shape, dtype and (contiguous) layout without the copy. Anything else is the upstream collate's.
    """

    def run(data: list) -> Any:
        if len(data) != 1 or data[0].get("exception"):
            return collate(data)
        out = {}
        for key, value in data[0].items():
            if key in _LISTED:
                out[key] = [value]
            elif isinstance(value, torch.Tensor):
                view = value.unsqueeze(0)
                # the strides torch.stack gives (row-major, an empty dimension counted as 1), else the stack itself
                out[key] = (
                    view
                    if view.stride() == _row_major(view.shape)
                    else torch.stack([value])
                )
            else:
                return collate(data)
        return out

    return run


# ------------------------------------------------------------------------------------------------------------ patches


def _supported(args: Any, output: Path) -> list[str] | None:
    """The served steps of this command, or ``None`` when it is one the hand-off does not take."""
    import yaml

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
    from foldjet.models.design.generation.driver import switched_off

    if switched_off("stagehandoff"):
        yield
        return
    from boltzgen.cli import boltzgen as cli
    from boltzgen.model.models import boltz as boltz_mod
    from boltzgen.task.predict import data_from_generated as generated
    from boltzgen.task.predict import predict as predicted
    from boltzgen.task.predict import (
        predict_solublempnn as released_mpnn,
    )
    from foldjet.models.design.models.boltzgen import core, lanes

    inner = generated.FromGeneratedDataset.getitem_from_paths
    inner_loader = generated.FromGeneratedDataModule.predict_dataloader
    execute = cli.execute_command
    mpnn_init = released_mpnn.SolubleMPNN.__init__
    real_prebuild = lanes._prebuild

    def prebuild_waiting(lane: Any) -> None:
        if BUILD:
            wait_fold_ready()  # the build thread makes (and warms) the refold model; a second build would only compete with it
            return
        real_prebuild(lane)

    boltz_step = boltz_mod.Boltz.predict_step
    predict_run = predicted.Predict.run
    ahead = not switched_off("handoffbuild")
    features = not switched_off("handofffeat")

    def mpnn_new(
        self: Any,
        checkpoint: Any,
        sampling_temperature: Any = 0.1,
        restriction: Any = None,
        tie: Any = True,
    ) -> None:
        wait_if_ready()
        ready = IF_PREBUILT.pop(
            _if_key(checkpoint, sampling_temperature, restriction, tie), None
        )
        if ready is None:
            mpnn_init(self, checkpoint, sampling_temperature, restriction, tie)
        else:  # the module built ahead takes this one's place (same parameters, no second build)
            self.__dict__.update(ready.__dict__)

    def step(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
        first = (
            not TOKENS
            and not PENDING
            and lanes.KIND[0] == "design"
            and not lanes.is_lane_process()
            and "token_pad_mask" in batch
        )
        if first:
            PENDING[:] = [
                int(batch["token_pad_mask"].shape[1]),
                _design_tokens(batch),
            ]  # the inverse-folding backbone has the same residues
        try:
            return boltz_step(self, batch, *args, **kwargs)
        finally:
            if first:
                publish_pending()  # a design call that did not sample (no hook ran): the lanes still get the counts

    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            type(getattr(self, "data", None)).__name__ == "FromGeneratedDataModule"
        ):  # a refold step: its model may be in the making
            wait_fold_ready()
        return predict_run(self, *args, **kwargs)

    class _Cuda:
        def __getattr__(self, name: str) -> Any:
            return getattr(torch.cuda, name)

        @staticmethod
        def empty_cache() -> None:
            return None

    class _Torch:
        cuda = _Cuda()

        def __getattr__(self, name: str) -> Any:
            return getattr(torch, name)

    class _Gc:
        def __getattr__(self, name: str) -> Any:
            return getattr(gc, name)

        @staticmethod
        def collect(*args: Any, **kwargs: Any) -> int:  # noqa: ARG004
            return 0

    cli_gc, cli_torch = cli.gc, cli.torch
    release = predicted.release_unused_cached_models
    quiet = not switched_off("handoffgc")
    views = not switched_off("viewcollate")

    def release_quiet(retain_keys: set) -> None:
        cache = predicted._ACTIVE_MODEL_CACHE
        if cache is None:
            return
        cache["retain_keys"] = set(retain_keys)
        for key in [k for k in cache["models"] if k not in retain_keys]:
            del cache["models"][key]

    def predict_dataloader(self: Any) -> Any:
        # a served step's items are blobs the daemons made: a lookup is an unpickle, which the loader's own pull thread
        # does in less time than worker processes take to fork and hand tensors over (0.3-0.5 s a step, stack samples)
        root, dataset = ROOT[0], getattr(self, "predict_set", None)
        if (
            root is not None
            and dataset is not None
            and (root / digest(dataset) / "_config.txt").exists()
        ):
            # and unpinned: without workers the loader pins in the thread that pulls it, beside the main thread's graph
            # captures, and a pinned allocation during a capture is refused (cudaErrorStreamCaptureUnsupported, N=20 lanes=3)
            self.cfg.num_workers = 0
            self.cfg.pin_memory = False
        loader = inner_loader(self)
        if views:
            loader.collate_fn = single_collate(loader.collate_fn)
        return loader

    def getitem_from_paths(
        self: Any, metadata_path: Any, generated_path: Any, native_path: Any
    ) -> Any:
        hit = lookup(self, metadata_path, generated_path, native_path)
        return (
            hit
            if hit is not None
            else inner(self, metadata_path, generated_path, native_path)
        )

    def execute_command(args: Any) -> Any:
        _run_seed()  # fixed before any loader forks
        output = Path(args.output)
        if lanes.is_lane_process() and not lanes._await_go(output):
            return execute(
                args
            )  # configs are written (its own wait, inside, stands it down)
        steps = _supported(args, output)
        if steps is None or "design" not in _all_steps(output, args):
            return execute(args)
        service = None
        previous = ROOT[0]
        try:
            if lanes.is_lane_process():
                ROOT[0] = root_for(
                    output
                )  # the command's process made it (or no daemon runs: every lookup misses)
            elif features:
                service = Service(output, steps)
                ROOT[0] = service.root
            if ahead:
                coordinator = not lanes.is_lane_process()
                start_build(
                    output,
                    _all_steps(output, args),
                    coordinator=coordinator,
                    if_elsewhere=coordinator and _if_elsewhere(output, args),
                )
            return execute(args)
        finally:
            ROOT[0] = previous
            if service is not None:
                service.close()

    generated.FromGeneratedDataset.getitem_from_paths = getitem_from_paths
    if features:
        generated.FromGeneratedDataModule.predict_dataloader = predict_dataloader
    cli.execute_command = execute_command
    released_mpnn.SolubleMPNN.__init__ = mpnn_new
    _REAL_PREBUILD[:] = [real_prebuild]
    lanes._prebuild = prebuild_waiting
    boltz_mod.Boltz.predict_step = step
    if quiet:
        cli.gc, cli.torch = (
            _Gc(),
            _Torch(),
        )  # the loop between two steps: gc.collect() + empty_cache() are 0.3-0.5 s each with the card idle
        predicted.release_unused_cached_models = release_quiet
    predicted.Predict.run = run
    lanes.WAIT_HOOKS.append(lane_warmup)
    lanes.DEFER_HOOKS.append(preload)
    core.SAMPLER_HOOKS.append(publish_pending)
    try:
        yield
    finally:
        lanes.WAIT_HOOKS.remove(lane_warmup)
        lanes.DEFER_HOOKS.remove(preload)
        with _LOADED_LOCK:
            _LOADED.clear()
        core.SAMPLER_HOOKS.remove(publish_pending)
        PENDING.clear()
        WARMED.clear()
        generated.FromGeneratedDataset.getitem_from_paths = inner
        generated.FromGeneratedDataModule.predict_dataloader = inner_loader
        cli.execute_command = execute
        released_mpnn.SolubleMPNN.__init__ = mpnn_init
        lanes._prebuild = real_prebuild
        boltz_mod.Boltz.predict_step = boltz_step
        cli.gc, cli.torch = cli_gc, cli_torch
        predicted.release_unused_cached_models = release
        predicted.Predict.run = predict_run


def _if_elsewhere(output: Path, args: Any) -> bool:
    """Whether the command's process leaves every design's inverse folding to lane 1 (:func:`lanes.lane_of`)."""
    from foldjet.config import get_config
    from foldjet.models.design.models.boltzgen import lanes

    try:
        base = lanes.plan(output, args, int(get_config().design.boltzgen.lanes), None)
    except Exception:  # noqa: BLE001 -- no plan: the sequential pipeline, which inverse-folds itself
        return False
    return (
        base is not None
        and (base.items < base.count or base.split > 1)
        and lanes.if_in_idle_lane()
    )


def _all_steps(output: Path, args: Any) -> list[str]:
    import yaml

    names = [
        s["name"] for s in yaml.safe_load((output / "steps.yaml").read_text())["steps"]
    ]
    return [n for n in names if args.steps is None or n in args.steps]
