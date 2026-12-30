"""All seed handling of FoldJet goes through ``foldjet.runtime.utils.seed``.

Scans every ``src/foldjet`` source file (prediction, training, data, structure and design)
and fails on a direct touch of a global generator's seed or state, or on a private
generator built from a seed in place.
"""

import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "foldjet"
DESIGN = SRC / "models" / "design"

FORBIDDEN = re.compile(
    r"manual_seed|set_rng_state|get_rng_state|torch\.Generator\(|np\.random\.seed"
    r"|numpy\.random\.seed|\brandom\.seed|(?<![\w])default_rng\(|RandomState\(|torch\.random\.fork_rng"
    r"|np\.random\.(?:get|set)_state|design\.seeding|design import seeding"
)

# The module itself.
OWNER = SRC / "runtime" / "utils" / "seed.py"

# Vendored upstream data transforms (OpenFold): each takes ``seed=None`` and builds its
# generator only when a caller passes one; no FoldJet caller does, and one that did would
# have to pass ``foldjet.runtime.utils.seed.derive(...)``.
VENDORED = "_openfold"

# Not yet routed (outside this change's scope): the ``np.random.RandomState(seed)`` of the
# data featurisers is a reference-conformance stream with its own seed, kept as the
# released code draws it (``seed.legacy_random_state`` is the helper for new code).
LEGACY_RANDOMSTATE = re.compile(r"RandomState\(")
RANDOMSTATE_FILES = {
    "data/features/structural_tokens.py",
    "data/featurise/pipeline.py",
    "train/recipes.py",  # a message quoting the recipe, not a draw
}


# Calls of the owner module's own helpers: routed, whatever they are called (``seeding.default_rng(seed)``
# hands a release's own seed value to numpy through ``foldjet.runtime.utils.seed``, which is the point of the rule).
ROUTED = re.compile(r"\bseeding\.\w+\(")


def _hits(path: Path) -> list[str]:
    out = []
    rel = path.relative_to(SRC).as_posix()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        code = ROUTED.sub("routed_(", line.split("#", 1)[0])
        if '"""' in code or not FORBIDDEN.search(code):
            continue
        if rel in RANDOMSTATE_FILES and not FORBIDDEN.search(
            LEGACY_RANDOMSTATE.sub("RS_(", code)
        ):
            continue
        out.append(f"{rel}:{number}: {line.strip()}")
    return out


def _files(root: Path = SRC) -> list[Path]:
    return sorted(
        p
        for p in root.rglob("*.py")
        if VENDORED not in p.parts and "__pycache__" not in p.parts and p != OWNER
    )


def test_no_direct_seed_handling_anywhere_in_foldjet():
    found = [h for p in _files() for h in _hits(p)]
    assert not found, "seed handling outside foldjet.runtime.utils.seed:\n" + "\n".join(
        found
    )


def test_the_scan_sees_the_files_it_is_about():
    names = {p.relative_to(SRC).as_posix() for p in _files()}
    assert {
        "models/design/models/rfd4/core.py",
        "models/execution.py",
        "models/diffusion/geometry/se3.py",
    } <= names
    assert "runtime/utils/seed.py" not in names
    assert not any(VENDORED in n for n in names)


@pytest.mark.parametrize(
    "name", ["manual_seed(3)", "torch.Generator(device)", "np.random.get_state()"]
)
def test_the_pattern_catches_what_it_is_for(name):
    assert FORBIDDEN.search(name)


def test_the_old_module_is_gone():
    assert not (DESIGN / "seeding.py").exists()


def test_deterministic_is_a_switch_with_a_per_model_default():
    from foldjet.models.design.cli import commands

    assert set(commands._DETERMINISTIC_BY_DEFAULT) >= {
        "pxdesign",
        "boltzgen",
        "rfd4",
        "bindcraft",
        "boltzdesign1",
        "ef2inv",
    }
    for name in ("generate", "hallucinate"):
        option = next(
            p
            for p in commands.design.commands[name].params
            if p.name == "deterministic"
        )
        assert option.secondary_opts == ["--no-deterministic"]
        assert option.envvar is None
        assert option.default is None
