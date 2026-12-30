# ruff: noqa: SIM300
"""The command-line layer is data: one registry of models, one set of shared options, one error translation."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
import rich_click as click

from foldjet.models.design import cli
from foldjet.models.design.cli import commands, options
from foldjet.models.design.shared import registry


def test_the_registry_has_one_row_per_model_and_every_model_is_listed_once():
    names = [m.name for m in registry.MODELS]
    assert len(names) == len(set(names))
    assert {m.capability for m in registry.MODELS} == set(registry.CAPABILITY_ORDER)
    assert cli.CAPABILITIES == registry.capabilities()


def test_the_tables_cli_used_to_hold_by_hand_are_the_registry_rows():
    assert commands._DETERMINISTIC_BY_DEFAULT == dict.fromkeys(
        (
            "pxdesign",
            "boltzgen",
            "rfd4",
            "bindcraft",
            "bindcraft2",
            "boltzdesign1",
            "ef2inv",
        ),
        False,
    )
    assert commands._MPNN_CONNECTED == ("apnovo", "bindcraft", "bindcraft2", "genie3")
    assert commands._HANDOFF_MODELS == ("pxdesign", "rfd4")


def test_every_dispatched_model_has_its_own_command_in_the_verb_table():
    tables = {
        "generate": commands._GENERATE_MODELS,
        "sample": commands._SAMPLE_MODELS,
        "score": commands._SCORE_MODELS,
    }
    for verb, table in tables.items():
        assert set(table) == set(registry.dispatch_commands(verb))
        for model, command in table.items():
            assert isinstance(command, click.Command), (verb, model)
    assert set(commands._GENERATE_MODELS) == {"esm3"}
    assert set(commands._SAMPLE_MODELS) == set(commands._SCORE_MODELS) == {"esmif1"}


def test_shared_options_have_one_spelling():
    @click.command()
    @options.seed()
    @options.deterministic("d")
    @options.accept_terms("--old", name="ack", help="t")
    @options.graph("g")
    @options.device()
    @options.precision()
    @options.num("n")
    def command(**kwargs):
        return kwargs

    by_name = {p.name: p for p in command.params}
    assert by_name["seed"].default == 0 and by_name["seed"].show_default
    assert (
        by_name["deterministic"].envvar is None
        and by_name["deterministic"].default is None
    )
    assert by_name["ack"].opts == ["--accept-terms", "--old"] and by_name["ack"].is_flag
    assert (
        by_name["graph"].secondary_opts == ["--no-graph"]
        and by_name["graph"].default is True
    )
    assert by_name["device"].default == "cuda"
    assert (
        tuple(by_name["precision"].type.choices) == ("bf16", "fp32")
        and by_name["precision"].default == "bf16"
    )
    assert by_name["num"].default == 1
    assert [p.name for p in command.params][:2] == [
        "seed",
        "deterministic",
    ]  # first listed, first shown


def test_user_errors_turns_a_library_failure_into_a_click_error_and_leaves_the_rest():
    with (
        pytest.raises(click.ClickException, match="no such file"),
        options.user_errors(),
    ):
        raise OSError("no such file")
    with (
        pytest.raises(click.ClickException, match="'k'"),
        options.user_errors(KeyError),
    ):
        raise KeyError("k")
    with (
        pytest.raises(RuntimeError),
        options.user_errors(*options.BUILD_ERRORS),
    ):  # a build command's RuntimeError is a bug
        raise RuntimeError
    with pytest.raises(click.UsageError), options.user_errors():
        raise click.UsageError("x")
    with pytest.raises(TypeError), options.user_errors():
        raise TypeError


def test_the_command_line_layer_imports_no_torch():
    """``foldjet design --help`` must stay light: the registry, the options and both command modules load without torch."""
    code = (
        "import sys; import foldjet.models.design, foldjet.models.design.api, foldjet.models.design.cli.commands, "
        "foldjet.models.design.cli, foldjet.models.design.shared.registry, foldjet.models.design.cli.options; "
        "assert 'torch' not in sys.modules, 'torch imported'"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_design_models_cli_json_plain_and_filter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["models", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["model"] for row in rows] == [m.name for m in registry.MODELS]
    assert all(row["summary"] for row in rows)

    assert cli.main(["models", "--capability", "sequence", "--plain"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [line.split("\t")[0] for line in lines] == [
        "proteinmpnn",
        "ligandmpnn",
        "esmif1",
    ]

    assert cli.main(["models", "--json", "--plain"]) != 0


def test_public_design_api_lists_models_and_runs_cli() -> None:
    import foldjet.models.design as design_pkg

    assert set(design_pkg.__all__) >= {
        "describe_models",
        "list_models",
        "run_design",
        "sample_sequence",
        "score_sequence",
    }
    seq_models = design_pkg.list_models("sequence")
    assert [m.name for m in seq_models] == ["proteinmpnn", "ligandmpnn", "esmif1"]
    with pytest.raises(ValueError, match="unknown design capability"):
        design_pkg.list_models("unknown")
    assert design_pkg.run_design("models", "--plain") == 0
    with pytest.raises(FileNotFoundError, match="checkpoint file not found"):
        design_pkg.sample_sequence("missing.pdb", "/nonexistent/checkpoint.pt")
    with pytest.raises(FileNotFoundError, match="checkpoint file not found"):
        design_pkg.score_sequence("missing.pdb", "/nonexistent/checkpoint.pt")
