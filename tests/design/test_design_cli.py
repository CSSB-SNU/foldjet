"""The target command line: every old name still answers, every random command has --seed."""

from click.testing import CliRunner

from foldjet.models.design import cli
from foldjet.models.design.cli import commands as old


def _names(command):
    return {parameter.name for parameter in command.params}


def test_every_existing_command_name_still_resolves():
    for name in old.design.commands:
        assert name in cli.design_group.commands, name
        assert name in cli.ALIASES, name


def test_every_command_that_draws_a_number_takes_seed():
    group = cli.design_group
    runnable = [
        group.commands["generate"],
        group.commands["hallucinate"],
        group.commands["sequence"].commands["score"],
        group.commands["sequence"].commands["sample"],
        group.commands["train"],
        group.commands["score"],
        group.commands["sample"],
        group.commands["binder"],
        group.commands["mpnn-train"],
    ]
    for command in runnable:
        assert "seed" in _names(command), command.name
        seed = next(p for p in command.params if p.name == "seed")
        assert seed.default == 0


def test_capabilities_are_the_documented_ones():
    assert set(cli.CAPABILITIES) == {"generate", "hallucinate", "sequence"}
    group = cli.design_group
    assert {"generate", "hallucinate", "sequence"} <= set(group.commands)
    # the capability table is the registry's rows, and the one hallucinate command takes the model as its first word
    assert cli.CAPABILITIES["hallucinate"] == (
        "bindcraft",
        "bindcraft2",
        "boltzdesign1",
        "ef2inv",
        "mosaic",
        "colabdesign",
    )
    assert "model" in _names(group.commands["hallucinate"])


def test_pxdesign_gets_its_own_seeds_flag_from_seed():
    out = cli._px_seed(
        {"model": "pxdesign", "seed": 5, "arguments": ("infer", "-i", "x.yaml")}
    )
    assert out["arguments"][-2:] == ("--seeds", "5")


def test_an_explicit_upstream_seeds_flag_wins():
    given = ("infer", "--seeds", "101")
    out = cli._px_seed({"model": "pxdesign", "seed": 5, "arguments": given})
    assert out["arguments"] == given


def test_boltzgen_arguments_are_left_alone():
    given = ("run", "x.yaml")
    out = cli._px_seed({"model": "boltzgen", "seed": 5, "arguments": given})
    assert out["arguments"] == given


def test_the_sequence_commands_accept_a_leading_model_word():
    for word in ("proteinmpnn", "ligandmpnn"):
        result = CliRunner().invoke(
            cli.design_group, ["sequence", "sample", word, "--help"]
        )
        assert result.exit_code == 0, result.output
        assert "--seed" in result.output


def test_the_hidden_sample_and_score_verbs_still_dispatch_esmif1(tmp_path):
    """``design sample|score esmif1 ...`` (the documented spelling) is the model's own command line, not a structure path."""
    structure = tmp_path / "x.pdb"
    structure.write_text("END\n")
    checkpoint = tmp_path / "w.pt"
    checkpoint.write_bytes(b"0")
    common = [str(structure), "--checkpoint", str(checkpoint), "--chain", "A"]
    scored = CliRunner().invoke(cli.design_group, ["score", "esmif1", *common])
    assert scored.exit_code != 0
    assert "needs at least one --sequence" in scored.output
    sampled = CliRunner().invoke(
        cli.design_group, ["sample", "esmif1", *common, "--sequence", "AAA"]
    )
    assert sampled.exit_code != 0
    assert "takes no --sequence" in sampled.output


def test_hallucinate_goes_through_the_shared_runner(tmp_path):
    """v2 and the old CLI share one path: a model's missing option is the runner's own usage error."""
    result = CliRunner().invoke(
        cli.design_group,
        [
            "hallucinate",
            "ef2inv",
            "--target",
            __file__,
            "--binder-length",
            "60",
            "--out",
            str(tmp_path / "o"),
        ],
    )
    assert result.exit_code == 2
    assert "--weights" in result.output
