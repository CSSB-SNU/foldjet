#!/bin/bash
# Build the prebuilt libraries shipped in the wheel (run inside a CPU job, never on a login node):
#   libfjstruct_x86-64.so      baseline
#   libfjstruct_x86-64-v3.so   AVX2/BMI2 (chosen at load time from /proc/cpuinfo)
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
ls -la "$out"/libfjstruct_*.so
