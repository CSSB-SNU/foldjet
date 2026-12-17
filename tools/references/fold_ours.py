"""Fold one reference input with FoldJet under the references' conditions.

Usage: fold_ours.py FAMILY TARGET SEED RUN_ROOT [--precision P] [-- extra config]
Writes <RUN_ROOT>/<family>/<target>/seed<k>/ (RUN_ROOT is relative to the runs
tree, foldjet.paths.runs()),
the tree ``foldjet validate`` reads.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from foldjet.cli import main as foldjet  # noqa: E402
from foldjet.eval.references import FAMILIES, REFERENCES  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("family", choices=list(FAMILIES))
parser.add_argument("target")
parser.add_argument("seed", type=int)
parser.add_argument("run_root")
parser.add_argument(
    "--precision",
    default=None,
    help="default: the family's reference precision (FAMILIES), else af3_default",
)
parser.add_argument("--mode", choices=("fast", "exact"), default="fast")
parser.add_argument(
    "--backend",
    default="pytorch",
    help=(
        "the engine backend (the references run on pytorch; "
        "miniworld = the engine kernels)"
    ),
)
parser.add_argument(
    "--unsupported",
    choices=("fallback", "pytorch", "error"),
    default=None,
    help="engine.unsupported: error refuses any call the backend cannot take",
)
args = parser.parse_args()
family = FAMILIES[args.family]
config = {
    "backend": args.backend,
    "precision": args.precision or family.get("precision", "af3_default"),
    "mode": args.mode,
    "ref_conformers": family.get("ref_conformers", "ccd"),
    "trunk_seed": args.seed,
    "diffusion_seed": args.seed,
    "trunk": {"recycles": family["recycles"], "msa_depth": 16384},
    "diffusion": {"steps": 200},
    "execution": {"compile": False, "cuda_graph": False, "bucketing": True},
}
if args.unsupported:
    config["engine"] = {"unsupported": args.unsupported}
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
    yaml.safe_dump(config, fh)
out = f"{args.run_root}/{args.family}/{args.target}/seed{args.seed}"
raise SystemExit(
    foldjet(
        [
            "fold",
            family["model"],
            "--spec",
            str(REFERENCES / "inputs" / args.target / "foldjet.yaml"),
            "--config",
            fh.name,
            "--out",
            out,
        ]
    )
)
