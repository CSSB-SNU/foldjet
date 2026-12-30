# ruff: noqa: RUF005, RUF043
"""The MPNN settings table shared by ``design sample`` and ``design generate --mpnn``: parsing, layering, files, checkpoint lookup, options."""

import json
from pathlib import Path

import numpy as np
import pytest

from foldjet.models.design.models.mpnn import settings as ms
from foldjet.models.design.shared import fused
from foldjet.models.design.shared.structure import Structure


def test_design_sample_defaults_are_the_documented_ones():
    s = ms.resolve({}, fused=False)
    assert (
        s.num,
        s.temperature,
        s.omit,
        s.seed,
        s.batch,
        s.graph,
        s.backend,
        s.precision,
        s.device,
    ) == (1, 0.1, "X", 0, 0, True, "triton", "bf16", "cuda")
    assert (
        s.argmax is False
        and s.ligand is True
        and s.fix_interface == 0.0
        and s.chains == ()
        and s.bias == {}
    )


@pytest.mark.parametrize(
    ("generator", "model", "variant", "omit", "temperature"),
    [
        ("apnovo", "ligandmpnn", "v_32_030_25", "X", 0.1),
        ("pxdesign", "proteinmpnn", "v_48_020", "XC", 0.0001),
        ("rfd4", "proteinmpnn", "v_48_020", "X", 0.1),
    ],
)
def test_the_generators_upstream_defaults_are_the_default_choice(
    generator, model, variant, omit, temperature
):
    s = ms.resolve({}, upstream=fused.UPSTREAM_DEFAULTS[generator])
    assert (s.model, s.variant, s.omit, s.temperature, s.num) == (
        model,
        variant,
        omit,
        temperature,
        1,
    )
    assert (
        s.backend == "auto" and s.seed is None
    )  # the stage picks the card's backend; the seed is the generator's
    assert s.stage_keywords(7)["seed"] == 7
    assert (
        ms.resolve(
            {"seed": 3}, upstream=fused.UPSTREAM_DEFAULTS[generator]
        ).stage_keywords(7)["seed"]
        == 3
    )


def test_a_model_chosen_against_the_upstream_default_drops_the_upstream_variant():
    s = ms.resolve({"model": "proteinmpnn"}, upstream=fused.UPSTREAM_DEFAULTS["apnovo"])
    assert s.model == "proteinmpnn" and s.variant is None
    assert s.sources["model"] == "cli" and s.sources["omit"] == "upstream"


@pytest.mark.parametrize("suffix", [".yaml", ".toml", ".json"])
def test_file_layers_under_the_command_line_and_over_the_upstream_default(
    tmp_path, suffix
):
    values = {
        "num": 4,
        "temperature": 0.3,
        "omit": "XC",
        "bias": {"A": -0.5},
        "chains": ["B"],
        "graph": False,
        "writer-threads": 3,
    }
    path = tmp_path / f"s{suffix}"
    if suffix == ".yaml":
        path.write_text(
            "num: 4\ntemperature: 0.3\nomit: XC\nbias: {A: -0.5}\nchains: [B]\ngraph: false\nwriter-threads: 3\n"
        )
    elif suffix == ".toml":
        path.write_text(
            'num = 4\ntemperature = 0.3\nomit = "XC"\nchains = ["B"]\ngraph = false\nwriter-threads = 3\n[bias]\nA = -0.5\n'
        )
    else:
        path.write_text(json.dumps(values))
    s = ms.resolve(
        {"temperature": 0.7}, file=path, upstream=fused.UPSTREAM_DEFAULTS["apnovo"]
    )
    assert (s.num, s.temperature, s.omit, s.chains, s.graph, s.writer_threads) == (
        4,
        0.7,
        "XC",
        ("B",),
        False,
        3,
    )
    assert s.bias == {"A": -0.5}
    assert (
        s.sources["num"] == "file"
        and s.sources["temperature"] == "cli"
        and s.sources["model"] == "upstream"
    )


def test_unknown_keys_and_bad_values_are_all_reported_together(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("nmu: 2\ntemperature: -1\nbackend: gpu\nomit: XZ1\n")
    with pytest.raises(ms.SettingsError) as raised:
        ms.resolve({"num": 0}, file=path)
    text = "\n".join(raised.value.errors)
    assert (
        "unknown setting 'nmu'" in text
        and "temperature" in text
        and "backend" in text
        and "omit" in text
        and "num: 0" in text
    )
    assert len(raised.value.errors) == 5
    assert "settings file" in text


def test_a_file_that_is_not_a_mapping_or_has_a_bad_suffix_is_refused(tmp_path):
    (tmp_path / "a.json").write_text("[1, 2]")
    (tmp_path / "b.ini").write_text("x")
    for name in ("a.json", "b.ini", "missing.yaml"):
        with pytest.raises(ms.SettingsError):
            ms.load_file(tmp_path / name)


def test_stage_only_settings_are_refused_by_design_sample():
    with pytest.raises(ms.SettingsError, match="--mpnn setting"):
        ms.resolve({"writer_threads": 2}, fused=False)
    assert ms.resolve({"writer_threads": 2}).writer_threads == 2


def test_a_residue_entry_must_be_chain_colon_numbers():
    with pytest.raises(ms.SettingsError, match="CHAIN:1,5-9"):
        ms.resolve({"fix": ["A12"]})
    assert ms.resolve({"fix": ["A:1,5-9"], "redesign": "B:3"}).redesign == ("B:3",)


def test_variant_and_checkpoint_exclude_each_other(tmp_path):
    with pytest.raises(ms.SettingsError, match="both set"):
        ms.resolve({"variant": "v_48_020", "checkpoint": tmp_path / "x.pt"})


@pytest.mark.parametrize(
    ("model", "variant", "name"),
    [
        ("proteinmpnn", "v_48_020", "v_48_020.pt"),
        ("ligandmpnn", "v_32_010_25", "ligandmpnn_v_32_010_25.pt"),
        ("proteinmpnn", "solublempnn_v_48_020", "solublempnn_v_48_020.pt"),
        ("ligandmpnn", "my.pt", "my.pt"),
    ],
)
def test_variant_file_names(model, variant, name):
    assert ms.checkpoint_file(model, variant) == name


def _roots(monkeypatch, tmp_path):
    from foldjet.models import checkpoints

    monkeypatch.setattr(checkpoints, "DEFAULT_DIR", tmp_path / "ck")
    monkeypatch.setattr(checkpoints, "REGISTRY", tmp_path / "ck" / "registry.yaml")
    return tmp_path / "ck"


def test_model_alone_resolves_the_released_checkpoint_and_says_where_it_looked(
    monkeypatch, tmp_path
):
    root = _roots(monkeypatch, tmp_path)
    kind = {"ligandmpnn_v_32_030_25.pt": "ligandmpnn", "v_48_020.pt": "proteinmpnn"}
    with pytest.raises(ms.SettingsError) as raised:
        ms.locate(
            ms.resolve({}, upstream=fused.UPSTREAM_DEFAULTS["apnovo"]),
            kind_of=lambda p: kind[p.name],
        )
    message = str(raised.value)
    assert (
        str(root / "ligandmpnn") in message
        and "ligandmpnn_v_32_030_25.pt" in message
        and "--checkpoint FILE" in message
    )
    (root / "ligandmpnn").mkdir(parents=True)
    (root / "ligandmpnn" / "ligandmpnn_v_32_030_25.pt").write_bytes(b"")
    (root / "proteinmpnn").mkdir()
    (root / "proteinmpnn" / "v_48_020.pt").write_bytes(b"")
    found = ms.locate(
        ms.resolve({}, upstream=fused.UPSTREAM_DEFAULTS["apnovo"]),
        kind_of=lambda p: kind[p.name],
    )
    assert (
        found.checkpoint == root / "ligandmpnn" / "ligandmpnn_v_32_030_25.pt"
        and found.model == "ligandmpnn"
    )
    other = ms.locate(
        ms.resolve(
            {"model": "proteinmpnn"}, upstream=fused.UPSTREAM_DEFAULTS["apnovo"]
        ),
        kind_of=lambda p: kind[p.name],
    )
    assert (
        other.checkpoint == root / "proteinmpnn" / "v_48_020.pt"
        and other.variant == "v_48_020"
    )


def test_an_explicit_checkpoint_decides_the_model_unless_the_model_was_asked_for(
    tmp_path,
):
    file = tmp_path / "v_48_020.pt"
    file.write_bytes(b"")
    s = ms.locate(
        ms.resolve({"checkpoint": file}, upstream=fused.UPSTREAM_DEFAULTS["apnovo"]),
        kind_of=lambda _: "proteinmpnn",
    )
    assert s.model == "proteinmpnn" and s.checkpoint == file
    with pytest.raises(ms.SettingsError, match="but v_48_020.pt is a proteinmpnn"):
        ms.locate(
            ms.resolve({"checkpoint": file, "model": "ligandmpnn"}),
            kind_of=lambda _: "proteinmpnn",
        )
    with pytest.raises(ms.SettingsError, match="does not exist"):
        ms.locate(
            ms.resolve({"checkpoint": tmp_path / "none.pt"}),
            kind_of=lambda _: "proteinmpnn",
        )


def _structure(offset=0.0, ligand=None):
    # two chains of 3 residues on a line, 3.8 A apart; chain B starts `offset` A after chain A's end
    ca = np.array([[3.8 * i + (offset if i >= 3 else 0.0), 0.0, 0.0] for i in range(6)])
    backbone = np.stack(
        [ca + [-1.2, 0.5, 0], ca, ca + [1.2, 0.5, 0], ca + [1.2, 1.5, 0]], axis=1
    ).astype(np.float32)
    atoms = (
        np.zeros((0, 3), np.float32)
        if ligand is None
        else np.asarray(ligand, np.float32)
    )
    return Structure(
        backbone=backbone,
        residue_mask=np.ones(6, bool),
        residue_index=np.array([1, 2, 3, 1, 2, 3]),
        chain_index=np.array([0, 0, 0, 1, 1, 1]),
        chain_id=np.array(list("AAABBB")),
        sequence="GGGGGG",
        ligand_coordinates=atoms,
        ligand_types=np.full(len(atoms), 6, np.int64),
    )


def test_interface_residues_are_the_designed_ones_near_another_chain():
    s = _structure(offset=2.0)
    assert ms.interface_mask(s, ("B",), 8.0).tolist() == [
        False,
        False,
        False,
        True,
        False,
        False,
    ]
    assert ms.interface_mask(s, (), 8.0).tolist() == [
        False,
        False,
        True,
        True,
        False,
        False,
    ]
    assert not ms.interface_mask(_structure(offset=60.0), ("B",), 8.0).any()
    with_ligand = _structure(offset=60.0, ligand=[[80.0, 3.0, 0.0]])
    assert ms.interface_mask(with_ligand, ("B",), 6.0)[5]


def test_layering_puts_the_runs_settings_under_the_designs_own_options():
    from foldjet.models.design.shared.inputs import Options

    s = _structure(offset=2.0)
    own = Options(chains=("B",), fixed=("A:1",), ligand=True)
    assert ms.layer_options(own, s) is own  # defaults change nothing
    layered = ms.layer_options(
        own, s, ligand=False, redesign=("B:1",), fix_interface=8.0, chains=("A",)
    )
    assert (
        layered.ligand is True
        and layered.redesigned == ("B:1",)
        and layered.chains == ("B",)
    )  # the design's own wins where it has a value
    assert layered.fixed == ("A:1", "B:1")
    assert ms.layer_options(Options(), s, ligand=False).ligand is False


def test_the_same_names_on_both_commands_and_the_old_spellings_still_work(tmp_path):
    import click
    from click.testing import CliRunner

    def command(fused):
        @click.command()
        @click.option("--out-dir", "out_dir", type=click.Path(path_type=Path))
        @click.option("--batch-size", "batch_size", type=int, default=0)
        @click.option("--tables-dir", "tables_dir", type=click.Path(path_type=Path))
        @click.option("--summary", "summary", type=click.Path(path_type=Path))
        def run(**_):
            click.echo(
                json.dumps(
                    {
                        k: str(v) if isinstance(v, Path) else v
                        for k, v in ms.given(fused=fused).items()
                    }
                )
            )

        if fused:  # the declared-elsewhere options are the fused command's own: here only the table's
            run.params = [
                p
                for p in run.params
                if not p.name.startswith(
                    ("out_dir", "batch_size", "tables_dir", "summary")
                )
            ]
        return ms.click_options(run, fused=fused)

    sample = CliRunner().invoke(
        command(False),
        [
            "--num",
            "3",
            "--chain",
            "A",
            "--chain",
            "B",
            "--bias",
            "A=-0.5",
            "--no-graph",
            "--sample",
            "--backend",
            "auto",
            "--batch-size",
            "4",
            "--out-dir",
            "o",
            "--fix-interface",
            "8",
            "--no-ligand",
        ],
    )
    assert sample.exit_code == 0, sample.output
    got = json.loads(sample.output)
    assert got == {
        "num": 3,
        "chains": ["A", "B"],
        "bias": ["A=-0.5"],
        "graph": False,
        "argmax": False,
        "backend": "auto",
        "items": 4,
        "out": "o",
        "fix_interface": 8.0,
        "ligand": False,
    }
    fusedrun = CliRunner().invoke(
        command(True),
        [
            "--mpnn-samples",
            "3",
            "--mpnn-chain",
            "A",
            "--mpnn-bias",
            "A=-0.5",
            "--no-mpnn-graph",
            "--mpnn-sample",
            "--mpnn-backend",
            "auto",
            "--mpnn-batch-size",
            "4",
            "--mpnn-out",
            "o",
            "--mpnn-fix-interface",
            "8",
            "--no-mpnn-ligand",
            "--mpnn-no-such",
        ],
    )
    assert fusedrun.exit_code == 2
    fusedrun = CliRunner().invoke(
        command(True),
        [
            "--mpnn-samples",
            "3",
            "--mpnn-chain",
            "A",
            "--mpnn-bias",
            "A=-0.5",
            "--no-mpnn-graph",
            "--mpnn-sample",
            "--mpnn-backend",
            "auto",
            "--mpnn-batch-size",
            "4",
            "--mpnn-out",
            "o",
            "--mpnn-fix-interface",
            "8",
            "--no-mpnn-ligand",
            "--mpnn-fix-motif",
        ],
    )
    assert fusedrun.exit_code == 0, fusedrun.output
    assert json.loads(fusedrun.output) == {**got, "chains": ["A"], "fix_motif": True}
    assert ms.resolve(got).bias == {"A": -0.5}


def test_the_stage_api_collects_every_error_and_needs_an_output_directory(
    monkeypatch, tmp_path
):
    _roots(monkeypatch, tmp_path)
    with pytest.raises(ms.SettingsError) as raised:
        fused.SequenceStage.from_settings({"num": 0, "wrong": 1})
    assert len(raised.value.errors) == 2
    with pytest.raises(ms.SettingsError, match="does not exist"):
        fused.SequenceStage.from_settings(
            {"checkpoint": tmp_path / "x.pt"}, out_dir=tmp_path
        )
    assert (
        fused.StageSettings is ms.MpnnSettings
        and fused.SettingsError is ms.SettingsError
    )


def test_the_record_names_every_setting_and_where_it_came_from():
    s = ms.resolve({"num": 2}, upstream=fused.UPSTREAM_DEFAULTS["pxdesign"])
    record = s.record()
    assert set(record["settings"]) == {setting.key for setting in ms.SETTINGS}
    assert (
        record["sources"]["num"] == "cli"
        and record["sources"]["temperature"] == "upstream"
        and record["sources"]["seed"] == "generator --seed"
    )
    json.dumps(record)


def test_design_sample_and_generate_declare_the_same_rows():
    from foldjet.models.design.cli import commands

    sample = {p.name for p in commands.design.get_command(None, "sample").params}
    generate = {p.name for p in commands.design.get_command(None, "generate").params}
    for setting in ms.SETTINGS:
        if not setting.fused_only:
            assert (setting.sample_dest or setting.key) in sample, setting.key
        assert f"mpnn_{setting.key}" in generate, setting.key
    assert "mpnn_config" in generate and "config" in sample


def test_design_sample_still_takes_its_structure_arguments_and_a_settings_file(
    tmp_path,
):
    from foldjet.models.design.cli import commands

    listing = tmp_path / "l.txt"
    listing.write_text("")
    config = tmp_path / "c.yaml"
    config.write_text("num: 3\n")
    command = commands.design.get_command(None, "sample")
    context = command.make_context(
        "sample",
        [
            "a.pdb",
            "--list",
            str(listing),
            "--config",
            str(config),
            "--num",
            "2",
            "--model",
            "proteinmpnn",
        ],
    )
    assert context.params["structures"] == (Path("a.pdb"),)
    assert context.params["config"] == config
    assert context.params["num"] == 2
    assert context.params["model"] == "proteinmpnn"
    assert context.params["seed"] == 0  # design sample shows and keeps its own defaults
    assert context.get_parameter_source("seed").name == "DEFAULT"


def test_caliby_defaults_and_validation():
    s = ms.resolve({"model": "caliby"}, fused=False)
    assert (s.model, s.temperature, s.precision) == (
        "caliby",
        0.01,
        "fp32",
    ) and ms.DEFAULT_VARIANTS["caliby"] == "caliby"
    assert s.stage_keywords(0)["caliby"] == {
        "sweeps": s.sweeps,
        "regularize": s.regularize,
    }
    assert (
        ms.resolve({"model": "caliby", "temperature": 0.05}, fused=False).temperature
        == 0.05
    )
    with pytest.raises(ms.SettingsError):
        ms.resolve({"model": "proteinmpnn", "sweeps": 10}, fused=False)
    with pytest.raises(ms.SettingsError):
        ms.resolve({"model": "caliby", "argmax": True}, fused=False)
    with pytest.raises(ms.SettingsError):
        ms.resolve({"model": "caliby", "regularize": "bogus"}, fused=False)


def test_a_haiku_npz_checkpoint_is_read_through_the_released_state(
    monkeypatch, tmp_path
):
    from foldjet.models.design.models.mpnn import haiku, run

    seen = []
    monkeypatch.setattr(
        haiku,
        "released_state",
        lambda path: seen.append(path) or {"model_state_dict": {}},
    )
    assert run._load_checkpoint_state(tmp_path / "negative_v_48_020.npz") == {
        "model_state_dict": {}
    }
    assert seen == [str(tmp_path / "negative_v_48_020.npz")]
