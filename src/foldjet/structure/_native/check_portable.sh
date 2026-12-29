#!/bin/bash
# Fail when a built library is not portable: dynamic dependencies other than glibc (and libstdc++/libgcc_s when
# the compiler had no static libstdc++), any GLIBC symbol version above GLIBC_MAX (default 2.28), any GLIBCXX
# version above GLIBCXX_MAX (default 3.4.30).   usage: check_portable.sh dir
set -euo pipefail
dir=${1:?dir}
max=${GLIBC_MAX:-2.28}
xmax=${GLIBCXX_MAX:-3.4.30}
over() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -1)" != "$2" ]; }  # $1 > $2
bad=0
for so in "$dir"/libfj*.so; do
  needed=$(objdump -p "$so" | awk '/NEEDED/{print $2}' | grep -vE '^(libc\.so\.6|libm\.so\.6|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|ld-linux-x86-64\.so\.2|libstdc\+\+\.so\.6|libgcc_s\.so\.1)$' || true)
  [ -z "$needed" ] || { echo "$so: unexpected dynamic dependency: $needed" >&2; bad=1; }
  dyn=$(objdump -T "$so")
  top=$(echo "$dyn" | grep -oE 'GLIBC_[0-9.]+' | sed 's/GLIBC_//' | sort -V | tail -1)
  xtop=$(echo "$dyn" | grep -oE 'GLIBCXX_[0-9.]+' | sed 's/GLIBCXX_//' | sort -V | tail -1)
  echo "$(basename "$so"): max GLIBC ${top:-none}; max GLIBCXX ${xtop:-none (static)}"
  if [ -n "$top" ] && over "$top" "$max"; then echo "$so: needs GLIBC_$top > $max" >&2; bad=1; fi
  if [ -n "$xtop" ] && over "$xtop" "$xmax"; then echo "$so: needs GLIBCXX_$xtop > $xmax" >&2; bad=1; fi
done
exit $bad
