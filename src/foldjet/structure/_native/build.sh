#!/bin/bash
# Build the prebuilt libraries shipped in the wheel (run inside a CPU job, never on a login node):
#   libfjstruct_x86-64.so      baseline
#   libfjstruct_x86-64-v3.so   AVX2/BMI2 (chosen at load time from /proc/cpuinfo)
#   libfjgeom_x86-64{,-v3}.so  the geometry kernels (build_geom.sh, called at the end)
# usage: build.sh [outdir]      env: CXX (default g++), JOBS (<= 4)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here}
CXX=${CXX:-g++}
srcs=$(ls "$here"/fjstruct_*.cpp)
for arch in x86-64 x86-64-v3; do
  $CXX -O3 -std=c++20 -shared -fPIC -pthread -march=$arch -fvisibility=default \
       -Wall -Wextra -Wno-unused-parameter $srcs -o "$out/libfjstruct_${arch}.so" &
  while [ "$(jobs -r | wc -l)" -ge "${JOBS:-2}" ]; do wait -n; done
done
wait
# the geometry libraries (separate flags: no fused multiply-add) are part of the same build step
JOBS=${JOBS:-2} CXX=$CXX bash "$here/build_geom.sh" "$out" >/dev/null
ls -la "$out"/libfjstruct_*.so "$out"/libfjgeom_*.so
