"""The featuriser and the model imports need neither JAX nor AlphaFold 3's package."""

import subprocess
import sys


def test_public_and_feature_imports_without_jax_or_alphafold3():
    script = """
import sys, importlib.abc
FORBIDDEN = {'jax', 'jaxlib', 'haiku', 'chex', 'alphafold3'}
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in FORBIDDEN:
            raise AssertionError('Forbidden import: ' + fullname)
sys.meta_path.insert(0, Forbid())
import foldjet as ff
from foldjet.data.featurise import pipeline, templates, msa, ref
from foldjet.data.features import (
    bond_orders,
    chirality,
    dense_conventions,
    structural_tokens,
)
from foldjet.eval import ranking
from foldjet.models.architectures.af3 import AlphaFold3
from foldjet.models.io import dense_atoms
assert ff.load_inputs(ff.protein('AG')).payload['sequences']
assert not any(k.split('.')[0] in FORBIDDEN for k in sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603


def test_package_dependencies_exclude_jax_and_alphafold3():
    import re
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    forbidden = {"jax", "jaxlib", "dm-haiku", "haiku", "chex", "foldjet-af3-data"}
    data = tomllib.loads((root / "pyproject.toml").read_text())
    requirements = list(data["project"]["dependencies"])
    for extra in data["project"].get("optional-dependencies", {}).values():
        requirements.extend(extra)
    for requirement in requirements:
        name = (
            re.split(r"[<>=!~;\[ @]", requirement, maxsplit=1)[0]
            .lower()
            .replace("_", "-")
        )
        assert name not in forbidden, requirement
