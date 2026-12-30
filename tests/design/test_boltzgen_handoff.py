"""BoltzGen Infer stage hand-off: features made ahead by the daemons are the ones the stage would have made (host only).

The last test runs upstream's own featuriser on real designs and needs a finished run's directory (``FOLDJET_HANDOFF_FIXTURE``) and
the ``boltzgen`` package; the rest need neither.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from foldjet.models.design.models.boltzgen import core, handoff
from foldjet.runtime.utils import seed as seeding


class _Tok:
    atomize = False


class _Feat:
    pass


class _Dataset:
    """What ``digest`` and ``_featurise`` read of a ``FromGeneratedDataset``, with a featuriser that draws from the item's stream."""

    def __init__(self, **over: object) -> None:
        self.return_native = False
        self.target_templates = True
        self.design_mask_templates = False
        self.compute_affinity = False
        self.design = True
        self.backbone_only = True
        self.atom14 = False
        self.max_seqs = 1
        self.inverse_fold = True
        self.disulfide_prob = 1.0
        self.disulfide_on = False
        self.design_mask_override = None
        self.use_new_design_mask = False
        self.return_designfolding = False
        self.reference_metadata_dir = None
        self.extra_mol_dir = Path("/x/molecules")
        self.moldir = Path("/x/mols.zip")
        self.extra_features = set()
        self.tokenizer = _Tok()
        self.featurizer = _Feat()
        self.calls = 0
        for k, v in over.items():
            setattr(self, k, v)

    def getitem_from_paths(
        self, metadata_path: Path, generated_path: Path, native_path: Path | None
    ) -> dict:
        self.calls += 1
        rng = np.random.default_rng(None)  # the featuriser's own unseeded generator
        return {
            "id": generated_path.stem,
            "path": generated_path,
            "x": torch.arange(6, dtype=torch.float32).reshape(2, 3)
            * float(rng.random()),
            "n": np.asarray([int(rng.integers(0, 10**6))]),
            "exception": False,
        }


@pytest.fixture(autouse=True)
def _unseeded_rng_is_the_driver_s():
    with seeding.seeded_default_rng(
        seeding.derive(7, "numpy")
    ):  # what the driver installs: default_rng(None) is a function of the scope
        yield


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(core._RUN, "seed", 123)
    monkeypatch.setattr(handoff, "ROOT", [tmp_path / "blobs"])
    monkeypatch.setattr(handoff, "LAG", 0.01)
    (tmp_path / "blobs").mkdir()
    return tmp_path


def _design(directory: Path, stem: str, text: str = "data_x\n") -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    cif, npz = directory / f"{stem}.cif", directory / f"{stem}.npz"
    cif.write_text(text)
    np.savez_compressed(npz, design_mask=np.ones(3))
    return cif, npz


def _ahead(ds: _Dataset, root: Path, stem: str, number: int) -> None:
    """What a daemon leaves: the blob and the marker that the dataset is one the daemons watch."""
    folder = root / "blobs" / handoff.digest(ds)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "_config.txt").write_text("test")
    handoff._featurise(ds, root / "d", stem, number, folder, 123)


def _under_scope(number: int):
    seed = seeding.derive(123, "item", number)
    seeding.seed_all(seed)
    return seeding.rng_scope("item", number)


def test_digest_is_the_dataset_configuration() -> None:
    assert handoff.digest(_Dataset()) == handoff.digest(_Dataset())
    assert handoff.digest(_Dataset()) != handoff.digest(
        _Dataset(return_designfolding=True)
    )
    assert handoff.digest(_Dataset()) != handoff.digest(
        _Dataset(extra_mol_dir=Path("/y/molecules"))
    )
    assert handoff.digest(_Dataset()) != handoff.digest(_Dataset(disulfide_prob=0.5))


def test_only_complete_designs_are_ready(tmp_path: Path) -> None:
    _design(tmp_path, "a_1")
    (tmp_path / "a_2.cif").write_text(
        "x"
    )  # the archive is published last: not ready yet
    _design(tmp_path, "a_3_native")
    (tmp_path / ".a_4.npz.tmp").write_text("x")
    assert handoff._ready(tmp_path) == ["a_1"]


def test_a_daemon_blob_is_served_bit_for_bit_and_as_a_fresh_copy(root: Path) -> None:
    ds = _Dataset()
    cif, npz = _design(root / "d", "a_5")
    _ahead(ds, root, "a_5", 5)
    assert ds.calls == 1
    with _under_scope(5):
        direct = _Dataset().getitem_from_paths(npz, cif, None)
        served = handoff.lookup(ds, npz, cif, None)
    assert ds.calls == 1  # not computed again
    assert torch.equal(served["x"], direct["x"])
    assert np.array_equal(served["n"], direct["n"])
    assert served["path"] == cif
    served["x"].add_(1)  # a stage's in-place edit
    with _under_scope(5):
        again = handoff.lookup(ds, npz, cif, None)
    assert torch.equal(again["x"], direct["x"])


@pytest.mark.parametrize(
    "why", ["rewritten", "other scope", "other seed", "other config", "no blob"]
)
def test_a_blob_is_refused_unless_every_input_is_the_same(
    root: Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    ds = _Dataset()
    cif, npz = _design(root / "d", "a_5")
    _ahead(ds, root, "a_5", 5)
    asking = ds
    number = 5
    if why == "rewritten":
        cif.write_text("data_x\n# a different structure\n")
    elif why == "other scope":
        number = 6
    elif why == "other seed":
        monkeypatch.setitem(core._RUN, "seed", 124)
    elif why == "other config":
        asking = _Dataset(return_designfolding=True)
    elif why == "no blob":
        (root / "blobs" / handoff.digest(ds) / "a_5.pkl").unlink()
    with _under_scope(number):
        assert handoff.lookup(asking, npz, cif, None) is None


def test_without_a_service_nothing_is_served(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(handoff, "ROOT", [None])
    assert handoff.lookup(_Dataset(), Path("a.npz"), Path("a.cif"), None) is None


def test_a_design_the_featuriser_rejects_leaves_no_blob(root: Path) -> None:
    class Bad(_Dataset):
        def getitem_from_paths(self, *args: object) -> dict:
            return {"exception": True}

    ds = Bad()
    _design(root / "d", "a_1")
    folder = root / "blobs" / handoff.digest(ds)
    folder.mkdir()
    handoff._featurise(ds, root / "d", "a_1", 1, folder, 123)
    assert not list(folder.glob("*.pkl"))
    assert not list(folder.glob("*.busy"))


def test_root_is_one_directory_per_output(tmp_path: Path) -> None:
    assert handoff.root_for(tmp_path / "o") == handoff.root_for(
        tmp_path / "x" / ".." / "o"
    )
    assert handoff.root_for(tmp_path / "o") != handoff.root_for(tmp_path / "p")


def _same(a: object, b: object) -> bool:
    if isinstance(a, torch.Tensor):
        return (
            isinstance(b, torch.Tensor)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and torch.equal(a, b)
        )
    if isinstance(a, np.ndarray):
        return (
            isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and a.tobytes() == b.tobytes()
        )
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_same(a[k], b[k]) for k in a)
        )
    if isinstance(a, (list, tuple)):
        return (
            isinstance(b, type(a))
            and len(a) == len(b)
            and all(_same(x, y) for x, y in zip(a, b, strict=True))
        )
    if hasattr(a, "__dataclass_fields__") or (
        hasattr(a, "__dict__") and not isinstance(a, type)
    ):
        return type(a) is type(b) and _same(vars(a), vars(b))
    return a == b or (a != a and b != b)  # noqa: PLR0124 -- NaN


@pytest.mark.skipif(
    not os.environ.get("FOLDJET_HANDOFF_FIXTURE"),
    reason="needs a finished BoltzGen run directory",
)
def test_real_designs_featurised_ahead_equal_the_stage_loaders_bit_for_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("boltzgen")
    run = Path(os.environ["FOLDJET_HANDOFF_FIXTURE"])
    monkeypatch.setitem(core._RUN, "seed", 123)
    kinds = handoff._templates(run, list(handoff.STAGES))
    assert [k[0] for k in kinds] == list(handoff.STAGES)
    checked = 0
    for step, directory, dataset in kinds:
        stems = handoff._ready(directory)
        assert stems, f"{step}: no design in {directory}"
        folder = tmp_path / handoff.digest(dataset)
        folder.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            number = int(stem.rpartition("_")[2])
            handoff._featurise(dataset, directory, stem, number, folder, 123)
            cif, npz = directory / f"{stem}.cif", directory / f"{stem}.npz"
            with _under_scope(number):
                direct = dataset.getitem_from_paths(npz, cif, None)
            with open(folder / f"{stem}.pkl", "rb") as handle:
                scope, _, seed, ahead = pickle.load(handle)  # noqa: S301
            assert scope == ("item", number)
            assert seed == 123
            assert direct.get("exception") is False
            assert _same(direct, ahead), f"{step} {stem}: features differ"
            checked += 1
    assert checked >= 3
    # the dataset's own second call is the same too: the featuriser's draws are a function of the item's scope only
    step, directory, dataset = kinds[0]
    stem = handoff._ready(directory)[0]
    cif, npz = directory / f"{stem}.cif", directory / f"{stem}.npz"
    number = int(stem.rpartition("_")[2])
    with _under_scope(number):
        first = dataset.getitem_from_paths(npz, cif, None)
    with _under_scope(number):
        second = dataset.getitem_from_paths(npz, cif, None)
    assert _same(first, second)


@pytest.mark.skipif(
    not os.environ.get("FOLDJET_HANDOFF_FIXTURE"),
    reason="needs a finished BoltzGen run directory",
)
def test_the_daemons_dataset_has_the_digest_of_the_one_each_step_builds() -> None:
    pytest.importorskip("boltzgen")
    import hydra
    import omegaconf

    run = Path(os.environ["FOLDJET_HANDOFF_FIXTURE"])
    for step, _directory, template in handoff._templates(run, list(handoff.STAGES)):
        cfg = omegaconf.OmegaConf.load(run / "config" / f"{step}.yaml")
        real = hydra.utils.instantiate(
            cfg.data
        ).predict_set  # as the step's own task builds it
        assert real.generated_paths, step
        assert handoff.digest(real) == handoff.digest(template), (
            step,
            handoff._plain(real.featurizer),
            handoff._plain(template.featurizer),
        )
        for name in handoff._ATTRS:
            assert handoff._plain(getattr(real, name, None)) == handoff._plain(
                getattr(template, name, None)
            ), (step, name)


def _same_layout(a: object, b: object) -> bool:
    if isinstance(a, torch.Tensor):
        return (
            _same(a, b)
            and a.stride() == b.stride()
            and a.is_contiguous() == b.is_contiguous()
        )
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and list(a) == list(b)
            and all(_same_layout(a[k], b[k]) for k in a)
        )
    return _same(a, b)


def test_a_one_item_batch_collates_to_the_upstream_batch() -> None:
    generated = pytest.importorskip("boltzgen.task.predict.data_from_generated")
    item = {
        "token_pad_mask": torch.ones(7, dtype=torch.bool),
        "coords": torch.randn(3, 5, 3),
        "res_type": torch.randint(0, 20, (7, 33)),
        "scalar": torch.tensor(4.5, dtype=torch.float64),
        "empty": torch.zeros(0, 2, dtype=torch.int32),
        "one_row": torch.randn(5, 1).t(),
        "id": "x_0",
        "path": Path("x_0.cif"),
        "structure": object(),
        "data_sample_idx": 0,
    }
    fast = handoff.single_collate(generated.collate)
    assert _same_layout(generated.collate([dict(item)]), fast([dict(item)]))
    # a non-contiguous tensor, two items, an exception record: the upstream collate itself
    odd = dict(item, coords=torch.randn(3, 3, 5).transpose(1, 2))
    assert _same_layout(generated.collate([dict(odd)]), fast([dict(odd)]))
    assert _same_layout(
        generated.collate([dict(item), dict(item)]), fast([dict(item), dict(item)])
    )
    failed = {"exception": True, "id": "x_1", "path": Path("x_1.cif")}
    assert _same(generated.collate([failed]), fast([failed]))


@pytest.mark.skipif(
    not os.environ.get("FOLDJET_HANDOFF_FIXTURE"),
    reason="needs a finished BoltzGen run directory",
)
def test_real_items_collate_to_the_upstream_batch() -> None:
    generated = pytest.importorskip("boltzgen.task.predict.data_from_generated")
    run = Path(os.environ["FOLDJET_HANDOFF_FIXTURE"])
    fast = handoff.single_collate(generated.collate)
    checked = 0
    for _step, directory, dataset in handoff._templates(run, list(handoff.STAGES)):
        for stem in handoff._ready(directory)[:2]:
            cif, npz = directory / f"{stem}.cif", directory / f"{stem}.npz"
            with _under_scope(int(stem.rpartition("_")[2])):
                item = dataset.getitem_from_paths(npz, cif, None)
            assert _same_layout(generated.collate([item]), fast([item]))
            checked += 1
    assert checked >= 3
