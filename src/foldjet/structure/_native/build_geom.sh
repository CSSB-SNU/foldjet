#!/bin/bash
# Build the prebuilt geometry libraries (run inside a CPU job, never on a login node):
#   libfjgeom_x86-64.so      baseline
#   libfjgeom_x86-64-v3.so   AVX2/BMI2 (chosen at load time from /proc/cpuinfo)
# -ffp-contract=off keeps the float32 arithmetic equal to the reference (no fused multiply-add).
# usage: build_geom.sh [outdir]      env: CXX (default g++), JOBS (<= 4)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here}
CXX=${CXX:-g++}
for arch in x86-64 x86-64-v3; do
  $CXX -O3 -std=c++20 -shared -fPIC -pthread -march=$arch -ffp-contract=off -fno-fast-math \
       -fvisibility=hidden -Wall -Wextra -Wno-unused-parameter -Wno-unused-variable \
       "$here/fjstruct_geom.cpp" -o "$out/libfjgeom_${arch}.so" &
  while [ "$(jobs -r | wc -l)" -ge "${JOBS:-2}" ]; do wait -n; done
done
wait
ls -la "$out"/libfjgeom_*.so
