"""A generator's designs into MPNN in one process: the hand-off is the file route's input, bit for bit, and the files are the same.

The contract (``foldjet.models.design.shared.fused``): the stage gets the coordinates *as the structure file holds them* (3 decimals), so every field
of the ``Structure`` equals ``read_structure(file)`` of the file the generator wrote. Tested with FoldJet's own PDB and mmCIF writers.
"""

import numpy as np
import pytest
import torch

from foldjet.models.design.shared import fused
from foldjet.models.design.shared.structure import read_structure


def _table(coords, chains, numbers, ligand=None, inserted=()):
    from foldjet.data.structure import build_atom_table

    length = len(chains)
    names = np.tile(np.array(["N", "CA", "C", "O"]), length)
    rows = {
        "coord": coords.reshape(-1, 3),
        "chain_id": np.repeat(chains, 4),
        "res_id": np.repeat(numbers, 4).astype(np.int32),
        "res_name": np.repeat(
            np.array(["ALA", "GLY", "TRP", "LYS"])[np.arange(length) % 4], 4
        ),
        "atom_name": names,
        "element": np.array([n[0] for n in names]),
        "hetero": np.zeros(length * 4, bool),
        "ins_code": np.repeat(
            np.where(np.isin(np.arange(length), list(inserted)), "A", ""), 4
        ),
    }
    if ligand is not None:
        rows = {
            "coord": np.concatenate([rows["coord"], ligand]),
            "chain_id": np.concatenate([rows["chain_id"], ["C"] * len(ligand)]),
            "res_id": np.concatenate([rows["res_id"], np.ones(len(ligand), np.int32)]),
            "res_name": np.concatenate([rows["res_name"], ["ZN"] * len(ligand)]),
            "atom_name": np.concatenate([rows["atom_name"], ["ZN"] * len(ligand)]),
            "element": np.concatenate([rows["element"], ["ZN"] * len(ligand)]),
            "hetero": np.concatenate([rows["hetero"], np.ones(len(ligand), bool)]),
            "ins_code": np.concatenate([rows["ins_code"], [""] * len(ligand)]),
        }
    return build_atom_table(**rows)


def _coordinates(rng, shape):
    """Values that exercise the rounding: ties at the 4th decimal, negative zero, large and small magnitudes."""
    values = rng.normal(0, 20, shape).astype(np.float32)
    flat = values.reshape(-1)
    flat[::7] = np.float32(1.0005)  # not a tie in binary, a near one
    flat[1::11] = np.float32(0.125)  # exactly representable: 0.125 -> 0.125
    flat[2::13] = np.float32(-0.0004)  # rounds to negative zero
    flat[3::17] = np.float32(0.0625)
    return values


def _assert_equal(a, b):
    assert a.sequence == b.sequence
    for field in (
        "backbone",
        "residue_mask",
        "residue_index",
        "chain_index",
        "chain_id",
        "ligand_coordinates",
        "ligand_types",
    ):
        np.testing.assert_array_equal(
            getattr(a, field), getattr(b, field), err_msg=field
        )
        if (
            field != "chain_id"
        ):  # a string column's width is the longest name of its table, not a value
            assert getattr(a, field).dtype == getattr(b, field).dtype, field


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
@pytest.mark.parametrize("ligand", [False, True])
def test_the_handed_over_structure_is_the_file_route_s_bit_for_bit(
    tmp_path, suffix, ligand
):
    from foldjet.data.structure import write_cif, write_pdb

    rng = np.random.default_rng(0)
    length = 41
    coords = _coordinates(rng, (length, 4, 3))
    chains = np.array(["A"] * 25 + ["B"] * 16)
    numbers = np.concatenate([np.arange(1, 26), np.arange(5, 21)])
    numbers[10] = numbers[9]  # an insertion code: the reader shifts every later number
    zinc = _coordinates(rng, (2, 3)) if ligand else None
    table = _table(coords, chains, numbers, zinc, inserted=[10])
    path = tmp_path / f"d{suffix}"
    (write_pdb if suffix == ".pdb" else write_cif)(path, table)
    from_file = read_structure(path)
    sequence = "".join("AGWK"[i % 4] for i in range(length))
    handed = fused.structure_from_backbone(
        coords, chain_id=chains, residue_number=numbers, sequence=sequence,
        ligand_coordinates=zinc, ligand_types=None if zinc is None else [30, 30],
    )  # fmt: skip
    _assert_equal(handed, from_file)


def test_as_written_is_printf_rounding_for_every_float32():
    rng = np.random.default_rng(1)
    values = np.concatenate(
        [
            _coordinates(rng, (200000,)),
            (rng.integers(-2_000_000, 2_000_000, 100000) / 8000).astype(np.float32),
        ]
    )
    expected = np.array([np.float32(float(f"{v:.3f}")) for v in values], np.float32)
    np.testing.assert_array_equal(fused.as_written(values), expected)
    assert np.signbit(
        fused.as_written(np.float32(-0.0004))
    )  # the file says -0.000, the parser reads negative zero


def test_atom37_hand_off_drops_a_residue_without_ca_and_masks_a_missing_oxygen(
    tmp_path,
):
    from foldjet.data.structure import write_pdb

    rng = np.random.default_rng(2)
    length = 12
    atoms = _coordinates(rng, (length, 37, 3))
    mask = np.zeros((length, 37), bool)
    mask[:, [0, 1, 2, 4]] = True
    mask[5, 4] = False  # no oxygen: kept, masked
    mask[8, :] = False  # nothing: not a residue
    chains = np.array(["A"] * 12)
    numbers = np.arange(1, 13)
    keep = mask[:, 1]
    residue, slot = np.nonzero(mask)
    names = np.array(["N", "CA", "C", "CB", "O"] + ["X"] * 32)[slot]
    from foldjet.data.structure import build_atom_table

    table = build_atom_table(
        coord=atoms[residue, slot], chain_id=chains[residue], res_id=numbers[residue].astype(np.int32),
        res_name=np.array(["GLY"] * len(residue)), atom_name=names, element=np.array([n[0] for n in names]),
    )  # fmt: skip
    path = tmp_path / "d.pdb"
    write_pdb(path, table)
    from_file = read_structure(path)
    handed = fused.structure_from_atom37(
        atoms, mask, chain_id=chains, residue_number=numbers, sequence="G" * length
    )
    assert int(keep.sum()) == len(handed.sequence) == len(from_file.sequence)
    _assert_equal(handed, from_file)
    assert not handed.residue_mask[5]  # the residue without O


def test_unrounded_hand_off_is_the_generators_float32():
    x = np.array([[[1.00049, 2.0, 3.0]] * 4], np.float32)
    got = fused.structure_from_backbone(
        x, chain_id=["A"], residue_number=[1], sequence="A", decimals=None
    )
    np.testing.assert_array_equal(got.backbone, x)


def test_the_bounded_writer_never_holds_more_than_it_may_and_reports_a_failure():
    import threading
    import time

    gate = threading.Event()
    done = []

    def job(i):
        gate.wait(5)
        done.append(i)

    writer = fused.BoundedWriter(threads=2, pending=3)
    futures = [
        writer.submit(job, i) for i in range(3)
    ]  # 2 running + 1 queued fill the room
    blocked = threading.Event()

    def fourth():
        writer.submit(job, 3)
        blocked.set()

    thread = threading.Thread(target=fourth)
    thread.start()
    time.sleep(0.3)
    assert not blocked.is_set()  # the fourth waits for room
    gate.set()
    thread.join(5)
    writer.wait()
    assert sorted(done) == [0, 1, 2, 3]
    assert all(f.done() for f in futures)

    failing = fused.BoundedWriter(threads=1, pending=2)
    failing.submit(lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        failing.wait()
    failing.close()
    writer.close()


# ---- the stage against the two-command route (CPU, random weights) ---------------------------------


def _model():
    pytest.importorskip("foldjet_engine.modules.mpnn")
    from foldjet.models.design.models.mpnn import core

    torch.manual_seed(0)
    return core.ProteinMPNN(
        core.ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30)
    ).eval()


def _backbones(tmp_path):
    from foldjet.data.structure import write_pdb

    rng = np.random.default_rng(3)
    out = {}
    (tmp_path / "files").mkdir(exist_ok=True)
    for name, length in (("a", 30), ("b", 70), ("c", 33)):
        line = np.stack(
            [3.8 * np.arange(length), np.zeros(length), np.zeros(length)], -1
        )[:, None, :]
        coords = (line + rng.normal(0, 0.8, (length, 4, 3))).astype(np.float32)
        chains = np.array(["A"] * length)
        numbers = np.arange(1, length + 1)
        write_pdb(tmp_path / "files" / f"{name}.pdb", _table(coords, chains, numbers))
        out[name] = (
            coords,
            chains,
            numbers,
            "".join("AGWK"[i % 4] for i in range(length)),
        )
    return out


def test_the_stage_writes_what_design_sample_writes(tmp_path):
    from foldjet.models.design.generation.sequence_base import SummaryTable
    from foldjet.models.design.models.mpnn import batch as mpnn_batch
    from foldjet.models.design.models.mpnn import run as mpnn_run
    from foldjet.models.design.shared import inputs
    from foldjet.models.design.shared.prefetch import read_backbone

    model = _model()
    sets = _backbones(tmp_path)
    settings = {
        "seed": 5,
        "num": 3,
        "temperature": 0.2,
        "batch": 2,
        "graph": False,
        "device": "cpu",
        "backend": "pytorch",
    }

    # the file route, with the same sink and sampler
    files = sorted((tmp_path / "files").glob("*.pdb"))
    route = tmp_path / "route"
    route.mkdir()
    table = SummaryTable(route / "summary.tsv", mpnn_run.SAMPLE_COLUMNS, append=False)
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(1)
    options = {p.stem: inputs.Options() for p in files}
    sink = mpnn_run.SampleSink(
        table,
        pool,
        out_dir=route,
        tables_dir=None,
        temperature=0.2,
        options=options,
        where=dict(enumerate(files)),
    )
    mpnn_batch.sample_many(
        model, [(i, p.stem, read_backbone(p)) for i, p in enumerate(files)], sink,
        seed=5, sequences=3, temperature=0.2, batch=2, graph=False, options=options,
    )  # fmt: skip
    sink.wait()
    table.close()
    pool.shutdown()

    fused_out = tmp_path / "fused"
    stage = fused.SequenceStage(
        None,
        fused_out,
        model=model,
        source=lambda name: tmp_path / "files" / f"{name}.pdb",
        **settings,
    )
    designs = (
        (
            name,
            fused.structure_from_backbone(c, chain_id=ch, residue_number=n, sequence=s),
        )
        for name, (c, ch, n, s) in sets.items()
    )
    report = stage.run(designs)
    assert report["done"] == 3
    for name in sets:
        assert (fused_out / f"{name}.fa").read_bytes() == (
            route / f"{name}.fa"
        ).read_bytes()
    assert (fused_out / "summary.tsv").read_text().replace("fused/", "route/") == (
        route / "summary.tsv"
    ).read_text()  # even the path column: source() names the file


def test_the_pushed_stage_orders_and_finishes(tmp_path):
    model = _model()
    sets = _backbones(tmp_path)
    stage = fused.SequenceStage(
        None,
        tmp_path / "out",
        model=model,
        seed=1,
        num=2,
        graph=False,
        device="cpu",
        backend="pytorch",
        depth=2,
    )
    stage.start()
    for (
        name,
        (c, ch, n, s),
    ) in (
        sets.items()
    ):  # more designs than the queue holds: the offers wait for the stage
        stage.offer(
            name,
            fused.structure_from_backbone(c, chain_id=ch, residue_number=n, sequence=s),
        )
    report = stage.finish()
    assert report["done"] == 3
    rows = (tmp_path / "out" / "summary.tsv").read_text().splitlines()[1:]
    assert sorted(r.split("\t")[1] for r in rows) == ["a", "b", "c"]


# ---- generic generator hooks ----------------------------------------------------------------------


def _atom37_design(design_id, length, seed):
    from foldjet.models.design.generation.native import GeneratedDesign

    rng = np.random.default_rng(seed)
    line = np.zeros((length, 37, 3), np.float32)
    line[:, :, 0] = 3.8 * np.arange(length)[:, None]
    atoms = (line + rng.normal(0, 0.8, (length, 37, 3))).astype(np.float32)
    mask = np.zeros((length, 37), bool)
    mask[:, [0, 1, 2, 4]] = True
    return GeneratedDesign(
        design_id=design_id, coords_ca=atoms[:, 1], coords_atom37=atoms, atom37_mask=mask, sequence="A" * length,
        chain_ids=["A"] * length, residue_indices=np.arange(1, length + 1, dtype=np.int32),
    )  # fmt: skip


def test_a_ca_only_design_is_refused_and_an_atom37_one_is_the_backbone():
    from foldjet.models.design.generation.native import GeneratedDesign

    trace = GeneratedDesign(
        design_id="t", coords_ca=np.zeros((5, 3), np.float32), sequence="AAAAA"
    )
    from foldjet.models.design.shared.structure import is_trace

    assert is_trace(
        fused.structure_from_design(trace)
    )  # a C-alpha-only design is a trace: the Calpha-only model takes it
    design = _atom37_design("d", 9, 0)
    got = fused.structure_from_design(design)
    np.testing.assert_array_equal(
        got.backbone, fused.as_written(design.coords_atom37[:, [0, 1, 2, 4]])
    )
    assert got.residue_mask.all()
    assert got.sequence == "A" * 9


def test_the_cif_of_an_atom37_design_is_what_the_stage_was_given(tmp_path):
    """The native loop writes the backbone it hands over: ``design sample`` on the file gets the stage's input, field by field (a residue missing its O included)."""
    from foldjet.models.design.generation.sampler_base import write_design_cif

    design = _atom37_design("d", 12, 1)
    design.atom37_mask[4, 4] = False  # no O on residue 5
    design.chain_ids = ["A"] * 7 + ["B"] * 5
    design.sequence = "ACDEFGHIKLMN"
    path = write_design_cif(design, tmp_path / "d.cif")
    from_file, handed = read_structure(path), fused.structure_from_design(design)
    for name in (
        "sequence",
        "backbone",
        "residue_mask",
        "residue_index",
        "chain_index",
        "chain_id",
        "ligand_coordinates",
        "ligand_types",
    ):
        got, want = getattr(from_file, name), getattr(handed, name)
        assert np.array_equal(got, want), name


def test_the_native_loop_hands_every_design_to_the_stage_and_still_writes_its_files(
    tmp_path,
):
    from foldjet.models.design.generation import native

    class Backend:
        name = "fake"

        def load(self, weights, device):
            pass

        def target_length(self, task):
            return 0

        def sample_one(self, task, *, design_idx, binder_len, bucket_len, device):
            return _atom37_design(f"d{design_idx}", binder_len, design_idx)

    native.register_backend("fake", Backend)
    task = native.DesignTask(
        model="fake",
        weights=tmp_path,
        out_dir=tmp_path / "cif",
        num_designs=4,
        binder_min_len=20,
        binder_max_len=40,
    )
    stage = fused.SequenceStage(
        None,
        tmp_path / "seq",
        model=_model(),
        seed=2,
        num=2,
        graph=False,
        device="cpu",
        backend="pytorch",
    )
    paths = native.run_native_generation(task, device="cpu", stage=stage)
    assert len(paths) == 4
    assert all(path.exists() for path in paths)
    rows = (tmp_path / "seq" / "summary.tsv").read_text().splitlines()[1:]
    assert sorted(r.split("\t")[1] for r in rows) == [f"d{i}" for i in range(4)]
    assert all((tmp_path / "seq" / f"d{i}.fa").exists() for i in range(4))


def test_mpnn_options_are_checked_before_anything_runs():
    from click.testing import CliRunner

    from foldjet.models.design.cli import commands

    runner = CliRunner()
    result = runner.invoke(commands.design, ["generate", "rfd4", "--mpnn-samples", "2"])
    assert result.exit_code == 2
    assert "--mpnn-* options need --mpnn" in result.output
    result = runner.invoke(
        commands.design,
        ["generate", "boltzgen", "--mpnn", "--mpnn-checkpoint", __file__],
    )
    assert result.exit_code == 2
    assert "--mpnn is wired for" in result.output


@pytest.mark.parametrize(
    ("capability", "want"),
    [
        ((9, 0), "triton"),
        ((8, 6), "triton"),
        ((12, 0), "triton"),
        ((8, 0), "pytorch"),
        ((10, 0), "pytorch"),
        (None, "pytorch"),
    ],
)
def test_the_fused_stage_runs_triton_on_the_h100_and_design_sample_does_not(
    capability, want
):
    from foldjet.models.design.shared.mpnn_backend import mpnn_backend_for_capability

    assert fused.stage_backend_for_capability(capability) == want
    assert (
        mpnn_backend_for_capability((9, 0)) == "pytorch"
    )  # the file route's policy is untouched
    assert fused.stage_backend("cpu") == "pytorch"


@pytest.mark.parametrize(("decimals", "suffix"), [(3, ".cif"), (3, ".pdb")])
def test_columns_of_an_all_atom_array_hand_over_what_the_file_gives_back(
    tmp_path, decimals, suffix
):
    """The PXDesign / RFD4 hook: columns of the generator's atom array, built through the file route's own function."""
    from foldjet.data.structure import write_cif, write_pdb

    rng = np.random.default_rng(1)
    length = 30
    coords = _coordinates(rng, (length, 4, 3))
    chains = (
        np.array(["A0"] * 18 + ["B0"] * 12)
        if suffix == ".cif"
        else np.array(["A"] * 18 + ["B"] * 12)
    )
    numbers = np.concatenate([np.arange(1, 19), np.arange(1, 13)])
    table = _table(coords, chains, numbers)
    path = tmp_path / f"d{suffix}"
    (write_pdb if suffix == ".pdb" else write_cif)(path, table)
    from_file = read_structure(path, (str(chains[-1]),))
    handed = fused.structure_from_columns(
        coords.reshape(-1, 3), chain_id=table.chain_id, res_id=table.res_id, res_name=table.res_name, atom_name=table.atom_name,
        element=table.element, chains=(str(chains[-1]),), decimals=decimals,
    )  # fmt: skip
    _assert_equal(handed, from_file)


@pytest.mark.parametrize("decimals", [3, 6, None])
@pytest.mark.parametrize("where", ["cpu", "cuda"])
def test_the_device_rounding_is_the_host_rounding_value_for_value(decimals, where):
    if where == "cuda" and not torch.cuda.is_available():
        pytest.skip("no card")
    rng = np.random.default_rng(7)
    values = _coordinates(rng, (50_000,))
    ties = np.array(
        [
            0.0005,
            0.0015,
            0.0025,
            0.5,
            1.5,
            2.5,
            -0.0005,
            -0.0015,
            1e-4,
            -1e-4,
            0.0,
            -0.0,
            123.4565,
            -123.4565,
            999.9995,
            8.8285913,
            1e-7,
        ],
        np.float32,
    )
    scaled = (
        np.arange(-3000, 3000, dtype=np.float64) + 0.5
    ) / 1000.0  # every half-way case of three decimals the float32 can hold
    values = np.concatenate(
        [
            values,
            ties,
            scaled.astype(np.float32),
            np.nextafter(ties, np.float32(1e9)),
            np.nextafter(ties, np.float32(-1e9)),
        ]
    )
    want = fused.as_written(values, decimals)
    got = (
        fused.as_written_device(torch.as_tensor(values, device=where), decimals)
        .cpu()
        .numpy()
    )
    assert got.dtype == want.dtype
    assert got.tobytes() == want.tobytes()  # including the sign of every zero


def test_a_device_resident_structure_gives_the_same_sequences_as_the_host_one(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("no card")
    model = _model().cuda()
    sets = _backbones(tmp_path)
    settings = {
        "seed": 5,
        "num": 3,
        "temperature": 0.2,
        "batch": 2,
        "graph": False,
        "device": "cuda",
        "backend": "pytorch",
    }
    outs = {}
    for label, resident in (("host", False), ("card", True)):
        stage = fused.SequenceStage(None, tmp_path / label, model=model, **settings)
        designs = (
            (
                name,
                fused.structure_from_backbone(
                    torch.as_tensor(c).cuda() if resident else c,
                    chain_id=ch,
                    residue_number=n,
                    sequence=s,
                    resident=resident,
                ),
            )
            for name, (c, ch, n, s) in sets.items()
        )
        if resident:
            first = next(iter(sets.values()))
            made = fused.structure_from_backbone(
                torch.as_tensor(first[0]).cuda(),
                chain_id=first[1],
                residue_number=first[2],
                sequence=first[3],
                resident=True,
            )
            assert made.backbone is None
            assert made.device_backbone.is_cuda
            np.testing.assert_array_equal(
                fused.structure_from_backbone(
                    first[0],
                    chain_id=first[1],
                    residue_number=first[2],
                    sequence=first[3],
                ).backbone,
                made.device_backbone.cpu().numpy(),
            )
        assert stage.run(designs)["done"] == 3
        outs[label] = {
            name: (tmp_path / label / f"{name}.fa").read_bytes() for name in sets
        }
    assert outs["host"] == outs["card"]


@pytest.mark.parametrize("sequence", ["", "ARNDCQEGHILKMFPSTWYVB"])
def test_calpha_trace_hand_off_is_the_written_files_bit_for_bit(tmp_path, sequence):
    """Genie 3 / the native RFD4 hand over a C-alpha trace: what ``write_design_cif`` writes and ``design sample`` reads back."""
    from foldjet.models.design.generation.native import GeneratedDesign
    from foldjet.models.design.generation.sampler_base import write_design_cif
    from foldjet.models.design.shared.structure import is_trace

    rng = np.random.default_rng(3)
    length = 21
    design = GeneratedDesign(
        design_id="d", coords_ca=_coordinates(rng, (length, 3)), sequence=sequence,
        chain_ids=["A"] * 12 + ["B"] * 9, residue_indices=np.concatenate([np.arange(1, 13), np.arange(1, 10)]).astype(np.int32),
    )  # fmt: skip
    path = write_design_cif(design, tmp_path / "d.cif")
    from_file = read_structure(path)
    handed = fused.structure_from_design(design)
    _assert_equal(handed, from_file)
    assert is_trace(handed)
    assert handed.residue_mask.all()
    assert handed.backbone[:, [0, 2, 3]].any() == 0


def test_a_calpha_trace_is_refused_by_the_full_backbone_model():
    from foldjet.models.design.models.mpnn import batch as mpnn_batch

    trace = fused.structure_from_design(
        __import__("types").SimpleNamespace(
            coords_atom37=None,
            atom37_mask=None,
            coords_ca=np.cumsum(np.full((6, 3), 2.0, np.float32), 0),
            sequence="",
            chain_ids=None,
            residue_indices=None,
        )
    )
    model = __import__("types").SimpleNamespace(
        config=__import__("types").SimpleNamespace(ca_only=False)
    )
    with pytest.raises(ValueError, match="Calpha-only"):
        mpnn_batch._encode_group(model, [trace], __import__("torch").device("cpu"))
