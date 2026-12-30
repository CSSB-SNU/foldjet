#!/bin/bash
# Verify a built wheel in a CLEAN virtualenv (CPU job; private path; never a shared env):
#   no compiler on PATH, no .so from the source tree (the source tree is not on sys.path),
#   third-party deps (torch, numpy ...) come read-only from DEPS_SITE via a .pth, FoldJet itself only from the wheel.
# usage: verify_native_wheel.sh WHEEL VENV DEPS_SITE_PACKAGES [BASE_PYTHON]
set -euo pipefail
wheel=$(readlink -f "$1"); venv=$2; deps=$3; base=${4:-python3}
root=$(cd "$(dirname "$0")/.." && pwd)
rm -rf "$venv"; "$base" -m venv "$venv"
"$venv/bin/python" -m pip install -q --no-deps "$wheel" pytest
echo "$deps" > "$venv"/lib/python3.12/site-packages/zz_deps.pth
work=$(mktemp -d "$venv/work.XXXX")
cp "$root"/tests/structure/test_*.py "$work"/ && cp "$root"/tools/native_wheel_smoke.py "$work"/
clean="env -i HOME=$HOME PATH=$venv/bin:/nonexistent PYTHONDONTWRITEBYTECODE=1"
echo "--- compiler on PATH: $($clean /usr/bin/bash -c 'command -v g++ gcc cc c++ || echo none')"
cd "$work"
net=""; if unshare -rn true 2>/dev/null; then net="unshare -rn"; echo "--- no network (unshare -rn)"; else echo "--- network not disabled (unshare unavailable)"; fi
$net $clean "$venv/bin/python" -I native_wheel_smoke.py "$root"
for level in $(python3 -c "import json,sys;print(*sorted({e[\"level\"] for e in json.load(open(sys.argv[1]))[\"libraries\"]}))" "$venv"/lib/python3.12/site-packages/foldjet/structure/_native/MANIFEST.json); do
  echo "--- io.native_level=$level"
  cfg=$(mktemp); printf "[io]\nnative_level = \"%s\"\n" "$level" > "$cfg"  # io.native_level (config), not an environment variable
  $net $clean FOLDJET_CONFIG="$cfg" "$venv/bin/python" -I -c "import foldjet.data.structure._lib as L, foldjet.data.structure.geom as g; print(L.native_level(), g._lib()._name.rsplit('/',1)[1])"
done
echo "--- missing library error"
mv "$venv"/lib/python3.12/site-packages/foldjet/structure/_native "$venv"/native_hidden
$net $clean "$venv/bin/python" -I -c "import foldjet.data.structure._lib as L; L.lib()" 2>&1 | tail -2 | cut -c1-600 || true
mv "$venv"/native_hidden "$venv"/lib/python3.12/site-packages/foldjet/structure/_native
echo "--- pytest tests/structure"
$net $clean "$venv/bin/python" -m pytest -q -p no:cacheprovider --rootdir="$work" "$work"/test_*.py 2>&1 | tail -25
