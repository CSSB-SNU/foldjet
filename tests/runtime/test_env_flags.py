"""Guard test: FoldJet runtime code uses foldjet.config, not ad-hoc env vars."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from foldjet import config
from foldjet.runtime import env

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "foldjet"

#: Only these files may touch FoldJet-owned env vars directly in os.environ.
EXEMPT_FILES = {
    "runtime/env.py": "bootstrap environment variable registry",
    "config.py": "reads FOLDJET_CONFIG and FOLDJET_HOME during config bootstrap",
    "runtime/paths.py": "reads FOLDJET_HOME fallback when paths.home is unset",
    "models/config/runtime.py": "rejects removed FOLDJET_* environment variables",
    "data/structure/_bg_site/sitecustomize.py": "spawned-child bootstrap before import",
}


def _is_foldjet_env_name(name: str) -> bool:
    return name.startswith(("FOLDJET_", "FOLDFORGE_", "FJ_", "FF_")) or (
        name.startswith("BG") and name.isupper()
    )


def _find_direct_env_reads(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            is_environ_call = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in ("get", "setdefault", "pop")
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "environ"
            )
            is_getenv_call = (
                isinstance(node.func, ast.Attribute) and node.func.attr == "getenv"
            )
            if (
                (is_environ_call or is_getenv_call)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and _is_foldjet_env_name(node.args[0].value)
            ):
                hits.append((node.lineno, node.args[0].value))
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "environ"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
            and _is_foldjet_env_name(node.slice.value)
        ):
            hits.append((node.lineno, node.slice.value))
    return hits


def test_no_direct_foldjet_env_reads_in_runtime():
    """Every runtime file must read configuration via foldjet.config, not os.environ."""
    offenders: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel in EXEMPT_FILES:
            continue
        for lineno, name in _find_direct_env_reads(path):
            offenders.append(f"{rel}:{lineno}: {name}")
    assert not offenders, (
        "Direct FoldJet env var reads outside foldjet.config / bootstrap:\n"
        + "\n".join(offenders)
    )


def test_only_bootstrap_env_flags_remain():
    """Only minimal bootstrap/internal env vars remain in foldjet.runtime.env.FLAGS."""
    assert set(env.FLAGS) == {
        "FOLDJET_CONFIG",
        "FOLDJET_HOME",
        "FOLDJET_BG_COMPAT",
        "FOLDJET_BG_BLOCK",
    }
    with pytest.raises(KeyError):
        env.get_raw("FOLDJET_NOT_A_REAL_FLAG")


def test_foldjet_config_load_and_scoped_override(tmp_path):
    """FoldJetConfig loads TOML, rejects unknown keys, and supports scoped_config."""
    toml_file = tmp_path / "config.toml"
    toml_file.write_text(
        '[design.boltzgen]\nwriters = 5\nsingle_precision = "bf16"\n'
        "[runtime]\ndeterministic = true\n",
        encoding="utf-8",
    )
    loaded = config.load_config(toml_file)
    assert loaded.design.boltzgen.writers == 5
    assert loaded.design.boltzgen.single_precision == "bf16"
    assert loaded.runtime.deterministic is True

    overrides = {"design.boltzgen.writers": 7, "design.rfd4.fast_data": False}
    with config.scoped_config(overrides) as active:
        assert active.design.boltzgen.writers == 7
        assert active.design.rfd4.fast_data is False
        assert config.get_config().design.boltzgen.writers == 7

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[design]\nnot_a_key = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown FoldJet config key"):
        config.load_config(bad_toml)


# ---- documented FOLDJET_* switches work through the config -------------------------------

#: Names docs may mention that are not config switches: read by shell tooling or by tests only.
NOT_CONFIG = {
    "FOLDJET_ENV": "tools/activate_env.sh: which pixi environment",
    "FOLDJET_FLASH2": "tools/setup_env.sbatch: build FlashAttention-2",
    "FOLDJET_ENGINE_ANTHROPIC_ROOT": "tests/models: checkout of the anthropic baseline",
    "FOLDJET_ENGINE_TEST_SOURCE": "tests: engine source tree",
    "FOLDJET_TEST_CCD_DB": "tests: CCD database",
    "FOLDJET_IO_TIMING": "read by the native C++ core (fjstruct_fast.cpp), a profiling print",
    "FOLDJET_ENGINE_FP8": "the engine's own FP8 switch (foldjet_engine.fp8); the batch worker only asks the engine",
    "FOLDJET_RFD4_WEIGHTS": "tests: RFD4 weights fixture path",
    "FOLDJET_RFD4_DATA": "tests: RFD4 data fixture path",
    "FOLDJET_ENGINE_NO_DOWNLOAD": "the engine's own kernel-download switch, read as it reads it (`foldjet gpu`)",
    "FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD": "the engine's own kernel-download switch (its older name)",
    "FOLDJET_ENGINE_KERNEL_CACHE": "where the engine unpacks its prebuilt kernels (README, CLUSTER.md)",
}


def _declared() -> set[str]:
    from foldjet.models.config.runtime import REMOVED_ENVIRONMENT

    return (
        set(env.FLAGS)
        | set(config.REMOVED_ENVIRONMENT)
        | set(config.REMOVED_ENVIRONMENT_PREFIXES)
        | set(REMOVED_ENVIRONMENT)
        | set(NOT_CONFIG)
    )


def test_docs_and_docstrings_name_only_declared_env_vars():
    import re

    root = SRC_ROOT.parents[1]
    files = [
        *SRC_ROOT.rglob("*.py"),
        *(root / "docs").rglob("*.md"),
        root / "README.md",
    ]
    pattern = re.compile(r"\bFOLDJET_[A-Z0-9_]+")
    declared = _declared()
    bad = []
    for path in files:
        if path.name in ("config.py", "env.py") and path.parent == SRC_ROOT:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            bad += [
                f"{path.relative_to(root)}:{number}: {name}"
                for name in pattern.findall(line)
                if name not in declared
            ]
    assert not bad, (
        "undeclared FOLDJET_* names (add to foldjet.config.REMOVED_ENVIRONMENT or fix the text):\n"
        + "\n".join(bad)
    )


def test_every_removed_env_var_names_a_real_config_field():
    import dataclasses

    for name, dotted in config.REMOVED_ENVIRONMENT.items():
        node = config.FoldJetConfig()
        for part in dotted.split("."):
            assert part in {f.name for f in dataclasses.fields(node)}, (name, dotted)
            node = getattr(node, part)
    assert "design.static_models" in config.REMOVED_ENVIRONMENT_PREFIXES.values()


def test_a_removed_env_var_that_is_still_set_raises_naming_the_field(
    tmp_path, monkeypatch
):
    toml_file = tmp_path / "c.toml"
    toml_file.write_text("[design.boltzgen]\nwriters = 5\n", encoding="utf-8")
    assert config.load_config(toml_file).design.boltzgen.writers == 5
    for name, field in (
        ("FOLDJET_WRITERS", "design.boltzgen.writers"),
        ("FOLDJET_OFF", "runtime.off"),
        ("FJ_EF2_RAGGED", "design.hallucination.ragged_rows"),
        ("FOLDJET_STATIC_DEMO", "design.static_models"),
    ):
        monkeypatch.setenv(name, "1")
        with pytest.raises(RuntimeError, match=field):
            config.load_config(toml_file)
        monkeypatch.delenv(name)


def test_dump_toml_round_trips_and_child_environment_carries_overrides(tmp_path):
    overrides = {
        "design.tight_extent": False,
        "design.static_models": ("demo=weights",),
        "design.hallucination.activation_share": 0.25,
        "design.hallucination.af2_shallow_msa": ("col",),
        "design.pxdesign.one_noise": False,
        "runtime.off": ("sampler", "overlap"),
        "design.rfd4.example_cache": tmp_path / "ex",
    }
    with config.scoped_config(overrides) as active:
        text = config.dump_toml(active)
        toml_file = tmp_path / "c.toml"
        toml_file.write_text(text, encoding="utf-8")
        assert config.load_config(toml_file) == active
        child = config.child_environment()
        assert set(child) == {"FOLDJET_CONFIG"}
        assert config.load_config(Path(child["FOLDJET_CONFIG"])) == active


def test_foldjet_off_is_honoured_and_defaults_are_unchanged():
    pytest.importorskip("foldjet.models.design.generation.driver")
    from foldjet.models.design.generation.driver import switched_off

    assert config.FoldJetConfig().io.native is True
    assert config.FoldJetConfig().design.boltzgen.single_precision == "fp32"
    assert not switched_off("sampler")
    with config.scoped_config({"runtime.off": ("sampler",)}):
        assert switched_off("sampler")
        assert not switched_off("overlap")


def test_native_io_switch_reaches_the_structure_core():
    from foldjet.data.structure import bg_compat

    assert bg_compat.native_io_wanted() is True
    with config.scoped_config({"io.native": False}):
        assert bg_compat.native_io_wanted() is False


def test_boltzgen_single_bf16_switches_the_inference_pair_and_single_dtype(monkeypatch):
    core = pytest.importorskip("foldjet.models.design.models.boltzgen.core")

    class Stack(torch.nn.Module):
        backend = "cuda"

    stack = Stack().eval()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    pair = torch.zeros(1, 4, 4, 8)
    residue = torch.ones(1, 4)
    single = torch.zeros(1, 4, 8)
    with torch.no_grad():
        # default: fp32 pair stream and fp32 single on the H100 kernel backend
        assert core._fp32_tracks(stack, torch.bfloat16) is True
        default = core._prepare(stack, pair, residue, single)
        with config.scoped_config({"design.boltzgen.single_precision": "bf16"}):
            assert core._fp32_tracks(stack, torch.bfloat16) is False
            optout = core._prepare(stack, pair, residue, single)
    assert default.pair.dtype == torch.float32
    assert default.single.dtype == torch.float32
    assert optout.pair.dtype == torch.bfloat16
    assert optout.single.dtype == torch.bfloat16
