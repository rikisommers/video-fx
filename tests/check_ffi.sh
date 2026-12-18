#!/bin/sh
# Every OpenFX string constant in crates/ofx/src/ffi.rs must be defined, with the same value, in the
# official headers (third_party/openfx/include). Clip names "Source"/"Output" are checked too.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
inc="$root/third_party/openfx/include"
[ -d "$inc" ] || { echo "missing $inc: git clone --depth 1 https://github.com/AcademySoftwareFoundation/openfx.git third_party/openfx"; exit 2; }
fail=0; n=0
for v in $(grep -oE 'c"[^"]+"' "$root/crates/ofx/src/ffi.rs" | sed 's/^c"//; s/"$//' | sort -u); do
  n=$((n+1))
  if ! grep -qE "#define[[:space:]]+kOfx[A-Za-z0-9_]+[[:space:]]+\"$v\"" "$inc"/*.h; then
    echo "NOT IN HEADERS: $v"; fail=1
  fi
done
echo "checked $n constants"
exit $fail
