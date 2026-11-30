#!/usr/bin/env bash
# Build ns-3.48 (only the modules the validation needs) and the fecarq program, then install
# the program with its ns-3 libraries into bin/ so it survives without the build tree.
#
#   bash setup_ns3.sh            # skips everything if bin/ already holds this fecarq.cc
#   bash setup_ns3.sh --force    # rebuild anyway (resumable: run again until "BUILD DONE")
#   NS3_DIR=/path bash setup_ns3.sh
# bin/fecarq runs on Linux x86-64 (glibc >= 2.35, e.g. Ubuntu 22.04 / WSL).
#
# Source: ns-3.48-src.tar.gz next to this script if present, otherwise the official
# ns-3.48 release tag is downloaded from the ns-3 GitLab (commit d2add90b).
# Needs: g++ >= 11, python3, cmake + ninja (pip install --user cmake ninja).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NS3_DIR="${NS3_DIR:-$HOME/ns3build/ns-3.48}"
export PATH="$HOME/.local/bin:$PATH"
INST="$HERE/bin"
SRC_MD5="$(md5sum < "$HERE/fecarq.cc" | cut -c1-32)"
if [ "${1:-}" != "--force" ] && [ -x "$INST/fecarq" ] && [ "$(cat "$INST/fecarq.src.md5" 2>/dev/null)" = "$SRC_MD5" ] \
   && "$INST/fecarq" --help >/dev/null 2>&1; then
  echo "BUILD DONE (installed): $INST/fecarq"
  exit 0
fi
command -v cmake >/dev/null || pip install --user -q cmake ninja

if [ ! -f "$NS3_DIR/ns3" ]; then
  mkdir -p "$(dirname "$NS3_DIR")"
  if [ -f "$HERE/ns-3.48-src.tar.gz" ]; then
    tar xzf "$HERE/ns-3.48-src.tar.gz" -C "$(dirname "$NS3_DIR")"
  else
    git clone --depth 1 --branch ns-3.48 https://gitlab.com/nsnam/ns-3-dev.git "$NS3_DIR"
  fi
fi
mkdir -p "$NS3_DIR/scratch/fecarq"
cp "$HERE/fecarq.cc" "$NS3_DIR/scratch/fecarq/fecarq.cc"
cd "$NS3_DIR"
if [ ! -f cmake-cache/build.ninja ]; then
  ./ns3 configure -d optimized --enable-modules=core,network,internet,point-to-point,applications \
    --disable-examples --disable-tests -G Ninja
fi
cmake --build cmake-cache -j "$(nproc)" --target scratch_fecarq_fecarq
BIN="$NS3_DIR/build/scratch/fecarq/ns3.48-fecarq-optimized"
test -x "$BIN"
mkdir -p "$INST/lib"
cp "$BIN" "$INST/fecarq.bin"
for lib in $(ldd "$BIN" | awk '/libns3/ {print $3}'); do cp "$lib" "$INST/lib/"; done
cat > "$INST/fecarq" <<'WRAP'
#!/usr/bin/env bash
D="$(cd "$(dirname "$0")" && pwd)"
LD_LIBRARY_PATH="$D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec "$D/fecarq.bin" "$@"
WRAP
chmod +x "$INST/fecarq" "$INST/fecarq.bin"
echo "$SRC_MD5" > "$INST/fecarq.src.md5"
"$INST/fecarq" --help >/dev/null 2>&1
echo "BUILD DONE: $INST/fecarq"
