#!/bin/bash
# Build the FoldJet platform wheel with the prebuilt native structure libraries.  Never publishes anything.
# Run inside a CPU job (never on a login node):
#   sbatch --gres=none --cpus-per-task=4 --mem=16G --time=00:25:00 --wrap 'bash tools/build_native_wheels.sh local'
#
#   local        g++ from $CXX / PATH (cluster: /opt/ohpc/pub/compiler/gcc/12.4.0/bin), wheel tag linux_x86_64.
#                That compiler has no libstdc++.a, so build.sh bundles its libstdc++.so.6 / libgcc_s.so.1 next to the
#                libraries (rpath $ORIGIN).  Fine for this cluster and for machines you copy the wheel to.
#   manylinux    the same build inside quay.io/pypa/manylinux_2_28_x86_64 (gcc-toolset-12, static libstdc++), wheel tag
#                manylinux_2_28_x86_64, the one to upload.  Needs podman or docker WITH network access to pull the image
#                (not available on the cluster CPU nodes: run it on a workstation).   env CONTAINER=podman|docker
#
# env: OUT (default dist/), PYTHON (default python3; needs `build`, or hatchling with --no-isolation)
set -euo pipefail
mode=${1:-local}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
OUT=${OUT:-$root/dist}
PYTHON=${PYTHON:-python3}
native=src/foldjet/data/structure/_native

build_wheel() {  # plat
  FOLDJET_WHEEL_PLAT=$1 "$PYTHON" -m build --wheel --outdir "$OUT" .
}

case "$mode" in
  local)
    JOBS=${JOBS:-4} bash "$native/build.sh"
    build_wheel linux_x86_64
    ;;
  manylinux)
    ctr=${CONTAINER:-$(command -v podman || command -v docker || true)}
    [ -n "$ctr" ] || { echo "manylinux mode needs podman or docker (and network for the image)" >&2; exit 2; }
    "$ctr" run --rm -v "$root":/src -w /src quay.io/pypa/manylinux_2_28_x86_64 bash -c '
      set -euo pipefail
      source /opt/rh/gcc-toolset-12/enable
      JOBS=4 bash '"$native"'/build.sh
      /opt/python/cp312-cp312/bin/python -m pip install -q build hatchling
      FOLDJET_WHEEL_PLAT=manylinux_2_28_x86_64 /opt/python/cp312-cp312/bin/python -m build --wheel --outdir dist .'
    ;;
  *) echo "usage: $0 local|manylinux" >&2; exit 2 ;;
esac
ls -la "$OUT"/*.whl
