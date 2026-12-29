"""Many backbones in one process: the selection of files, the seeds, the read-ahead and the batched decode.

The decode is compared with the single-structure path at the seed the batched run gave that
backbone (``backbone_seed``), on CPU with random weights, in the same bucket and in two.
"""

import numpy as np
import pytest

from foldjet.design.shared import inputs
from foldjet.design.shared.prefetch import Readahead, ReadError, read_backbone


def write_pdb(path, residues, seed, *, ligand=False):
    """One chain of ``residues`` residues on a noisy line, optionally one zinc."""
    rng = np.random.default_rng(seed)
    lines = []
    for index in range(residues):
        for name in ("N", "CA", "C", "O"):
            x, y, z = np.array([3.8 * index, 0.0, 0.0]) + rng.normal(0, 0.8, 3)
            head = f"ATOM  {len(lines) + 1:>5}  {name:<3} ALA A{index + 1:>4}    "
            lines.append(
                f"{head}{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {name[0]:>2}"
            )
    if ligand:
        lines.append(
            f"HETATM{len(lines) + 1:>5}  ZN   ZN B   1    "
            f"{0.0:8.3f}{5.0:8.3f}{0.0:8.3f}{1.0:6.2f}{0.0:6.2f}          ZN"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "set"
    root.mkdir()
    for name, residues in (("b", 70), ("a", 20), ("c", 33), ("d", 30), ("e", 71)):
        write_pdb(root / f"{name}.pdb", residues, hash(name) % 100)
    return root


# ---- which files ----------------------------------------------------------------------


def test_a_directory_is_sorted_and_a_glob_matches_it(folder):
    expected = [folder / f"{n}.pdb" for n in "abcde"]
    assert inputs.expand([str(folder)]) == expected
    assert inputs.expand([str(folder / "*.pdb")]) == expected


def test_a_list_file_repeated_inputs_and_duplicates(folder, tmp_path):
    listing = tmp_path / "list.txt"
    listing.write_text(
        f"# the set\n{folder / 'c.pdb'}\n\n{folder / 'a.pdb'}  # again\n"
    )
    got = inputs.expand([str(folder / "a.pdb")], [listing])
    assert [p.name for p in got] == ["a.pdb", "c.pdb"]  # first mention wins, no repeats


def test_relative_list_entries_are_relative_to_the_list(folder):
    listing = folder / "list.txt"
    listing.write_text("a.pdb\nb.pdb\n")
    assert [p.name for p in inputs.expand([], [listing])] == ["a.pdb", "b.pdb"]


@pytest.mark.parametrize("bad", ["nothing.pdb", "nothing_*.pdb"])
def test_what_names_no_file_is_refused(folder, bad):
    with pytest.raises(ValueError, match=r"no such|matches no"):
        inputs.expand([str(folder / bad)])


def test_an_empty_directory_and_a_wrong_suffix_are_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match=r"no .pdb"):
        inputs.expand([str(tmp_path / "empty")])
    other = tmp_path / "x.txt"
    other.write_text("")
    with pytest.raises(ValueError, match=r"expected a .pdb"):
        inputs.expand([str(other)])


def test_two_files_with_one_stem_would_collide(tmp_path):
    for sub in ("p", "q"):
        (tmp_path / sub).mkdir()
        write_pdb(tmp_path / sub / "same.pdb", 10, 0)
    with pytest.raises(ValueError, match="collide"):
        inputs.expand(
            [str(tmp_path / "p" / "same.pdb"), str(tmp_path / "q" / "same.pdb")]
        )


def test_a_backbone_seed_is_a_function_of_the_run_seed_and_the_name():
    assert inputs.backbone_seed(3, "x") == inputs.backbone_seed(3, "x")
    assert len({inputs.backbone_seed(3, n) for n in "abcdefgh"}) == 8
    assert inputs.backbone_seed(3, "x") != inputs.backbone_seed(4, "x")


# ---- the reads ---------------------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 3])
def test_readahead_yields_every_structure_in_input_order(folder, workers):
    paths = inputs.expand([str(folder)])
    ahead = Readahead(paths, workers=workers)
    got = list(ahead)
    assert [i for i, _ in got] == list(range(len(paths)))
    for (_, structure), path in zip(got, paths, strict=True):
        direct = read_backbone(path)
        assert structure.sequence == direct.sequence
        assert np.array_equal(structure.backbone, direct.backbone)


def test_readahead_reports_a_bad_file_and_goes_on(folder, tmp_path):
    bad = tmp_path / "broken.pdb"
    bad.write_text("")
    paths = [folder / "a.pdb", bad, folder / "b.pdb"]
    got = list(Readahead(paths, workers=2))
    assert isinstance(got[1][1], ReadError)
    assert got[0][1].sequence and got[2][1].sequence


def test_readahead_without_fork_reads_in_process(folder, monkeypatch):
    monkeypatch.delattr("os.fork")
    ahead = Readahead(inputs.expand([str(folder)]), workers=2)
    assert not ahead.forked
    assert len(list(ahead)) == 5


# ---- the batched decode -------------------------------------------------------------------


def _model(*, ligand):
    torch = pytest.importorskip("torch")
    pytest.importorskip("foldjet_engine.modules.mpnn")
    from foldjet.design.models import mpnn

    torch.manual_seed(0)
    if ligand:
        return mpnn.LigandMPNN().eval()
    return mpnn.ProteinMPNN(
        mpnn.ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30)
    ).eval()


def _stream(paths):
    return [(i, p.stem, read_backbone(p)) for i, p in enumerate(paths)]


@pytest.mark.parametrize("ligand", [False, True])
@pytest.mark.parametrize("items", [1, 2, 0])
def test_a_batched_backbone_is_the_single_structure_run_at_its_seed(
    folder, ligand, items
):
    """Same sequences, same numbers, whatever the backbone shared its batch with.

    Two buckets (20/30/33 residues -> 64, 70/71 -> 128); the last group of a bucket is
    short and repeats its first backbone, which must change nothing.
    """
    from foldjet.design import mpnn_batch, mpnn_generate

    paths = inputs.expand([str(folder)])
    if ligand:
        for p in paths:
            write_pdb(
                p, len(p.read_text().splitlines()) // 4, hash(p.stem) % 100, ligand=True
            )
    model = _model(ligand=ligand)
    got = {}
    mpnn_batch.sample_many(
        model,
        _stream(paths),
        lambda r: got.__setitem__(r.name, r),
        seed=5,
        sequences=3,
        temperature=0.2,
        batch=2,
        items=items,
        graph=False,
        probabilities=True,
    )
    assert set(got) == {p.stem for p in paths}
    for path in paths:
        result = got[path.stem]
        assert result.seed == inputs.backbone_seed(5, path.stem)
        single = mpnn_generate.generate(
            model,
            read_backbone(path),
            sequences=3,
            temperature=0.2,
            seed=result.seed,
            batch=2,
            graph=False,
        )
        assert [d.sequence for d in result.designs] == [d.sequence for d in single]
        for a, b in zip(result.designs, single, strict=True):
            assert a.decoding_order.tolist() == b.decoding_order.tolist()
            np.testing.assert_allclose(a.probabilities, b.probabilities, atol=1e-5)
            assert a.negative_log_likelihood == pytest.approx(
                b.negative_log_likelihood, abs=1e-4
            )
            assert a.recovery == pytest.approx(b.recovery)


def test_a_backbone_does_not_depend_on_the_others_in_the_run(folder):
    from foldjet.design import mpnn_batch

    paths = inputs.expand([str(folder)])
    model = _model(ligand=False)

    def run(subset):
        got = {}
        mpnn_batch.sample_many(
            model, _stream(subset), lambda r: got.__setitem__(r.name, r), seed=9,
            sequences=2, graph=False, items=3,
        )  # fmt: skip
        return {n: [d.sequence for d in r.designs] for n, r in got.items()}

    whole = run(paths)
    reversed_ = run(paths[::-1])
    alone = run([paths[2]])
    assert whole == reversed_
    assert alone[paths[2].stem] == whole[paths[2].stem]


def test_an_unreadable_backbone_fails_alone(folder, tmp_path):
    from foldjet.design import mpnn_batch

    bad = tmp_path / "broken.pdb"
    bad.write_text("")
    paths = [folder / "a.pdb", bad, folder / "d.pdb"]
    got = {}
    model = _model(ligand=False)
    mpnn_batch.sample_many(
        model, ((i, p.stem, s) for i, s in Readahead(paths, 2) for p in [paths[i]]),
        lambda r: got.__setitem__(r.name, r), sequences=1, graph=False,
    )  # fmt: skip
    assert isinstance(got["broken"], mpnn_batch.Failure)
    assert {"a", "d"} <= set(got) and not isinstance(got["a"], mpnn_batch.Failure)


def test_scores_match_the_single_structure_score(folder):
    from foldjet.design import mpnn_batch
    from foldjet.design.models import mpnn

    paths = inputs.expand([str(folder)])
    model = _model(ligand=False)
    got = {}
    mpnn_batch.score_many(
        model,
        _stream(paths),
        lambda r: got.__setitem__(r.name, r),
        seed=2,
        orders=2,
        items=2,
    )
    for path in paths:
        single = mpnn.score(
            model,
            read_backbone(path),
            orders=2,
            seed=inputs.backbone_seed(2, path.stem),
        )[0]
        assert got[path.stem].negative_log_likelihood == pytest.approx(
            single.negative_log_likelihood, abs=1e-4
        )


@pytest.mark.parametrize("ligand", [False, True])
@pytest.mark.parametrize("workers", [1, 3])
def test_shared_slot_reading_scores_as_the_ordinary_path_does(folder, ligand, workers):
    """Helpers that fill shared slots (no unpickling in the parent) give the same scores bit for bit."""
    pytest.importorskip("torch")
    from foldjet.design import mpnn_batch
    from foldjet.design.models.mpnn.fast import Arena, FastReader

    paths = inputs.expand([str(folder)])
    names = [p.stem for p in paths]
    model = _model(ligand=ligand)
    count = model.config.atom_context_num if ligand else None

    def run(stream, reader=None):
        got = {}
        mpnn_batch.score_many(
            model, stream, lambda r: got.__setitem__(r.name, r), seed=3, orders=2, items=2,
            reader=reader,
        )  # fmt: skip
        return {
            n: (r.negative_log_likelihood, r.seed, r.structure.sequence.__len__())
            for n, r in got.items()
        }

    ordinary = run(_stream(paths))
    reader = FastReader(
        paths, names, Arena(16, 2, count), workers=workers, seed=3, chains=()
    )
    shared = run(((i, names[i], s) for i, s in reader), reader)
    assert shared == ordinary
    assert not reader.arena.fields["flag"].any()  # every slot was given back


# ---- the command -----------------------------------------------------------------------------


def test_more_than_one_structure_needs_an_output_directory(folder):
    import rich_click as click

    from foldjet.design.cli.commands import _backbones

    with pytest.raises(click.UsageError, match="--out-dir"):
        _backbones((folder,), (), (), None)
    with pytest.raises(click.ClickException, match="no such file"):
        _backbones((folder / "missing.pdb",), (), (), None)


def test_the_single_structure_call_is_unchanged(folder):
    from foldjet.design.cli.commands import _backbones

    assert _backbones((folder / "a.pdb",), (), (), None) is None
    assert [b.path.name for b in _backbones((folder,), (), (), folder / "out")] == [
        f"{n}.pdb" for n in "abcde"
    ]


def test_a_replayed_graph_serves_every_group_of_its_bucket(folder):
    """GPU: the one captured graph of a bucket, refilled with each group's backbones, gives the eager result."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from foldjet.design import mpnn_batch

    paths = inputs.expand([str(folder)])
    model = _model(ligand=False).cuda()

    def run(graph):
        got = {}
        timing = mpnn_batch.sample_many(
            model, _stream(paths), lambda r: got.__setitem__(r.name, r), seed=1,
            sequences=2, items=2, graph=graph,
        )  # fmt: skip
        return {n: [d.sequence for d in r.designs] for n, r in got.items()}, timing

    eager, _ = run(False)
    graphed, timing = run(True)
    assert timing.captures == 2  # one per bucket (64, 128), however many groups
    assert timing.groups > timing.captures
    assert eager == graphed


@pytest.mark.parametrize("ligand", [False, True])
def test_a_captured_scoring_group_gives_the_eager_score(folder, ligand):
    """GPU: the captured encoder + score of a bucket, refilled with each group, equals the eager score."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from foldjet.design import mpnn_batch

    paths = inputs.expand([str(folder)])
    model = _model(ligand=ligand).cuda()

    def run(graph):
        got = {}
        timing = mpnn_batch.score_many(
            model, _stream(paths), lambda r: got.__setitem__(r.name, r), seed=1,
            orders=2, items=2, graph=graph,
        )  # fmt: skip
        return {n: r.negative_log_likelihood for n, r in got.items()}, timing

    eager, _ = run(False)
    graphed, timing = run(True)
    assert timing.captures >= 1
    assert timing.groups > timing.captures
    for name, value in eager.items():
        assert graphed[name] == pytest.approx(value, abs=2e-3)


# ---- the manifest ------------------------------------------------------------------------------


def _write_manifest(folder, name, records):
    import json

    path = folder / name
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def test_a_jsonl_manifest_with_the_official_spellings(folder):
    manifest = _write_manifest(
        folder,
        "m.jsonl",
        [
            {"path": "a.pdb", "name": "first", "chain_id": [["A"], []], "num_seq_per_target": 4,
             "sampling_temp": "0.2", "omit_AA": "CW", "bias_AA": {"A": -1.0},
             "fixed_positions": {"A": [1, 2, 3], "B": []}},
            {"pdb_path": "b.pdb", "redesigned_residues": "A5 A6 A7", "ligand_context": 0, "seed": 11},
            {"path": "c.pdb"},
        ],
    )  # fmt: skip
    first, second, third = inputs.read_manifest(manifest)
    assert (first.name, second.name, third.name) == ("first", "b", "c")
    assert first.options == inputs.Options(
        chains=("A",),
        fixed=("A:1,2,3",),
        omit="CW",
        bias={"A": -1.0},
        num=4,
        temperature=0.2,
    )
    assert second.options.redesigned == ("A:5", "A:6", "A:7")
    assert second.options.ligand is False and second.options.seed == 11
    assert third.options == inputs.Options()


def test_a_ligandmpnn_style_object_manifest(folder):
    import json

    manifest = folder / "multi.json"
    manifest.write_text(
        json.dumps({"a.pdb": "", "b.pdb": "A1 A2", "c.pdb": {"num": 3, "chains": "A"}})
    )
    a, b, c = inputs.read_manifest(manifest)
    assert a.options == inputs.Options()
    assert b.options.fixed == ("A:1", "A:2")
    assert c.options.num == 3 and c.options.chains == ("A",)


@pytest.mark.parametrize(
    ("record", "match"),
    [
        ({"path": "a.pdb", "tied_positions": {}}, "tied"),
        ({"path": "a.pdb", "colour": 1}, "unknown option"),
        ({"name": "x", "seq_chain_A": "AAA"}, "no path|parsed-structure"),
        ({"path": "nothing.pdb"}, "no such file"),
        ({"path": "a.pdb", "fixed": "12"}, "reads A12"),
    ],
)
def test_a_manifest_with_a_problem_is_refused_with_its_place(folder, record, match):
    with pytest.raises(ValueError, match=match):
        inputs.read_manifest(_write_manifest(folder, "bad.jsonl", [record]))


def test_manifest_names_must_be_unique(folder):
    manifest = _write_manifest(
        folder,
        "dup.jsonl",
        [{"path": "a.pdb", "name": "x"}, {"path": "b.pdb", "name": "x"}],
    )
    with pytest.raises(ValueError, match="collide"):
        inputs.read_manifest(manifest)


def test_per_backbone_options_equal_the_single_structure_call_with_them(folder):
    """Number of sequences, temperature, omit, a fixed range and a chain per backbone, in one run."""
    from foldjet.design import mpnn_batch, mpnn_generate

    torch = pytest.importorskip("torch")  # noqa: F841
    paths = inputs.expand([str(folder)])
    model = _model(ligand=False)
    given = {
        "a": inputs.Options(num=4, temperature=0.3, omit="XW"),
        "c": inputs.Options(fixed=("A:1-5",), num=2),
        "d": inputs.Options(redesigned=("A:3-9",), bias={"A": -2.0}),
        "b": inputs.Options(),
    }
    got = {}
    mpnn_batch.sample_many(
        model, _stream(paths), lambda r: got.__setitem__(r.name, r), seed=3,
        sequences=3, graph=False, items=4, options=given,
    )  # fmt: skip
    for path in paths:
        name = path.stem
        want = given.get(name, inputs.Options())
        structure = read_backbone(path)
        keep = None
        if want.fixed:
            keep = mpnn_generate.fixed_positions(structure, want.fixed)
        if want.redesigned:
            keep = ~mpnn_generate.fixed_positions(structure, want.redesigned)
        single = mpnn_generate.generate(
            model, structure, sequences=want.num or 3, temperature=want.temperature or 0.1,
            omit=want.omit or "X", fixed=keep, seed=got[name].seed, graph=False,
            bias=mpnn_generate.logit_bias(len(structure.sequence), amino_acids=want.bias)
            if want.bias else None,
        )  # fmt: skip
        assert [d.sequence for d in got[name].designs] == [
            d.sequence for d in single
        ], name
        assert len(got[name].designs) == (want.num or 3)


def test_exact_is_one_backbone_per_batch(folder):
    """Items=1 groups equal the single-structure call exactly (numbers included)."""
    from foldjet.design import mpnn_batch, mpnn_generate

    paths = inputs.expand([str(folder)])
    model = _model(ligand=False)
    got = {}
    mpnn_batch.sample_many(
        model, _stream(paths), lambda r: got.__setitem__(r.name, r), seed=5,
        sequences=3, graph=False, items=1, probabilities=True,
    )  # fmt: skip
    for path in paths:
        single = mpnn_generate.generate(
            model,
            read_backbone(path),
            sequences=3,
            seed=got[path.stem].seed,
            graph=False,
        )
        for a, b in zip(got[path.stem].designs, single, strict=True):
            assert a.sequence == b.sequence
            np.testing.assert_array_equal(a.probabilities, b.probabilities)
            assert a.negative_log_likelihood == b.negative_log_likelihood


def test_score_options_per_backbone(folder):
    from foldjet.design import mpnn_batch
    from foldjet.design.models import mpnn

    paths = inputs.expand([str(folder)])
    model = _model(ligand=False)
    given = {
        "a": inputs.Options(orders=3, fixed=("A:1-4",)),
        "b": inputs.Options(orders=2),
    }
    got = {}
    mpnn_batch.score_many(
        model, _stream(paths), lambda r: got.__setitem__(r.name, r), seed=2, orders=1,
        items=3, options=given,
    )  # fmt: skip
    for name, want in given.items():
        structure = read_backbone(folder / f"{name}.pdb")
        fixed = None
        if want.fixed:
            from foldjet.design import mpnn_generate

            fixed = mpnn_generate.fixed_positions(structure, want.fixed)
        counted = got[name].scored
        assert counted.sum() == len(structure.sequence) - (
            0 if fixed is None else int(fixed.sum())
        )
        single = mpnn.score(model, structure, orders=want.orders, seed=got[name].seed)[
            0
        ]
        if fixed is None:
            assert got[name].negative_log_likelihood == pytest.approx(
                single.negative_log_likelihood, abs=1e-4
            )
