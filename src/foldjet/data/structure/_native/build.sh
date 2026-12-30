#!/bin/bash
# The ONE build entry point for every native library of foldjet.data.structure.  Run inside a CPU job
# (never on a login node).  It builds, for each CPU level, two shared libraries and a manifest:
#
#   libfjstruct_<level>.so   readers / writers / serialisers / CCD / PXDesign helpers (every fjstruct_*.cpp but geom)
#   libfjgeom_<level>.so     neighbour search, SASA, H-bonds (fjstruct_geom.cpp; -ffp-contract=off, see below)
#   MANIFEST.json            library, level, file name, sha256, size, flags, compiler, source digest
#
# CPU levels (psABI micro-architecture levels; _lib.py picks the best one the CPU supports at load time):
#   x86-64     baseline          x86-64-v3  AVX2 / BMI2 / FMA          x86-64-v4  AVX-512 (F, BW, CD, DQ, VL)
#
# -ffp-contract=off everywhere: a fused multiply-add changes float32 edge cases (the geometry results must
# equal the reference).  Threads are std::thread (no OpenMP runtime).  libstdc++ / libgcc are linked
# statically and their symbols are not exported (--exclude-libs), so the wheel does not depend on the
# libstdc++ of the machine it runs on and cannot interpose on torch's.  The remaining dynamic dependencies
# are glibc only; check_portable.sh (run at the end) fails the build if one needs glibc > GLIBC_MAX.
#
# usage: build.sh [outdir]
#   outdir          default: this directory
#   env  CXX        compiler (default g++; on the cluster /opt/ohpc/pub/compiler/gcc/12.4.0/bin/g++)
#        LEVELS     space-separated levels (default "x86-64 x86-64-v3"; x86-64-v4 builds and loads, but measured no faster: see docs)
#        JOBS       parallel compiles (default 2; <= 4)
#        GLIBC_MAX  highest allowed GLIBC symbol version (default 2.28 = manylinux_2_28)
#        GLIBCXX_MAX highest allowed GLIBCXX version when libstdc++ is dynamic (default 3.4.30 = gcc 12)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(mkdir -p "${1:-$here}" && cd "${1:-$here}" && pwd)
CXX=${CXX:-g++}
LEVELS=${LEVELS:-"x86-64 x86-64-v3"}
JOBS=${JOBS:-2}
GLIBC_MAX=${GLIBC_MAX:-2.28}

struct_srcs=$(ls "$here"/fjstruct_*.cpp | grep -v '/fjstruct_geom\.cpp$' | sort)
geom_src="$here/fjstruct_geom.cpp"
static_flags=""; bundle_rt=0
case "$($CXX -print-file-name=libstdc++.a)" in /*) static_flags="-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL" ;; *) bundle_rt=1; static_flags="-Wl,-rpath,\$ORIGIN"; echo "note: $CXX has no libstdc++.a: libstdc++.so.6 / libgcc_s.so.1 of this compiler are copied next to the libraries (rpath \$ORIGIN) so the wheel does not depend on the target machine's libstdc++" >&2 ;; esac
common="-O3 -std=c++20 -shared -fPIC -pthread -ffp-contract=off -fno-fast-math $static_flags -Wl,-z,noexecstack -Wall -Wextra -Wno-unused-parameter -Wno-unused-variable"

build_one() {  # lib level sources...
  local lib=$1 level=$2 vis=$3; shift 3
  $CXX $common -march="$level" -fvisibility="$vis" "$@" -o "$out/lib${lib}_${level}.so"
  echo "built lib${lib}_${level}.so"
}
throttle() { while [ "$(jobs -r | wc -l)" -ge "$JOBS" ]; do wait -n; done; }
if [ $bundle_rt = 1 ]; then
  for l in libstdc++.so.6 libgcc_s.so.1; do cp -L "$($CXX -print-file-name=$l)" "$out/$l"; done
fi

for level in $LEVELS; do
  rm -f "$out/libfjstruct_${level}.so" "$out/libfjgeom_${level}.so"
  build_one fjstruct "$level" default $struct_srcs & throttle
  build_one fjgeom "$level" hidden "$geom_src" & throttle
done
wait
for level in $LEVELS; do  # `wait` loses the failures of background jobs: check the files
  for lib in fjstruct fjgeom; do
    [ -s "$out/lib${lib}_${level}.so" ] || { echo "build failed: lib${lib}_${level}.so" >&2; exit 1; }
  done
done

src_digest=$(cat $struct_srcs "$geom_src" "$here"/*.h | sha256sum | cut -d' ' -f1)
cxx_version=$($CXX --version | head -1)
{
  echo '{'
  echo '  "format": 1,'
  echo "  \"compiler\": \"$cxx_version\","
  echo "  \"flags\": \"$common\","
  echo "  \"source_sha256\": \"$src_digest\","
  echo '  "libraries": ['
  first=1
  for level in $LEVELS; do
    for lib in fjstruct fjgeom; do
      f="lib${lib}_${level}.so"
      [ $first = 1 ] || echo ','
      first=0
      printf '    {"library": "%s", "level": "%s", "file": "%s", "sha256": "%s", "bytes": %s}' \
        "$lib" "$level" "$f" "$(sha256sum "$out/$f" | cut -d' ' -f1)" "$(stat -c %s "$out/$f")"
    done
  done
  echo
  echo '  ]'
  echo '}'
} > "$out/MANIFEST.json"

GLIBC_MAX=$GLIBC_MAX GLIBCXX_MAX=${GLIBCXX_MAX:-3.4.30} bash "$here/check_portable.sh" "$out"
ls -la "$out"/lib*.so "$out/MANIFEST.json"
