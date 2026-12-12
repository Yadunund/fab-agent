#!/usr/bin/env bash
# Fetch and build the external tools fab-agent drives. Each step is skipped when its output exists.
#   OrcaSlicer 2.5.3 (AppImage, extracted) and its profiles for popular printers
#   bambu-rs (printer client, patched for binary FTPS transfers)
#   fakebambu (mock A1 for tests)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
ORCA_VERSION=2.5.3
mkdir -p .tools/orca .tools/bin external

if [ ! -x .tools/orca/squashfs-root/AppRun ]; then
  echo "== OrcaSlicer $ORCA_VERSION"
  curl -fsSL -o .tools/orca/OrcaSlicer.AppImage \
    "https://github.com/OrcaSlicer/OrcaSlicer/releases/download/v$ORCA_VERSION/OrcaSlicer_Linux_AppImage_Ubuntu2404_V$ORCA_VERSION.AppImage"
  chmod +x .tools/orca/OrcaSlicer.AppImage
  (cd .tools/orca && ./OrcaSlicer.AppImage --appimage-extract >/dev/null)
fi

MAKERS="BBL OrcaFilamentLibrary Prusa Creality Elegoo Anycubic Voron Qidi Sovol Flashforge FLSun Artillery"
if [ ! -d external/orca-profiles ]; then
  echo "== OrcaSlicer profiles"
  git clone -q --depth 1 --branch "v$ORCA_VERSION" --filter=blob:none --sparse \
    https://www.github.com/OrcaSlicer/OrcaSlicer.git external/orca-profiles
fi
for maker in $MAKERS; do
  [ -d "external/orca-profiles/resources/profiles/$maker" ] ||
    git -C external/orca-profiles sparse-checkout add "resources/profiles/$maker"
done

clone_patched() {  # repo dir patch
  if [ ! -d "external/$2" ]; then
    git clone -q --depth 1 "https://www.github.com/$1.git" "external/$2"
    git -C "external/$2" apply "$ROOT/sim/patches/$3"
  fi
}
clone_patched sksat/bambu-rs bambu-rs bambu-rs-ftp-binary-mode.patch
[ -d external/fakebambu ] || git clone -q --depth 1 https://www.github.com/jc21/fakebambu.git external/fakebambu

if [ ! -x .tools/cargo-target/release/bambu ]; then
  echo "== bambu-rs"
  # the system C toolchain links aws-lc against the same glibc it was compiled with
  pixi run -e printer env CC=/usr/bin/cc CC_x86_64_unknown_linux_gnu=/usr/bin/cc \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=/usr/bin/cc \
    cargo build --release --locked --manifest-path external/bambu-rs/Cargo.toml
fi

if [ ! -x .tools/bin/fakebambu ]; then
  echo "== fakebambu"
  pixi run -e printer go build -C external/fakebambu -o "$ROOT/.tools/bin/fakebambu" .
fi

echo "tools ready: $(ls .tools/orca/squashfs-root/AppRun .tools/cargo-target/release/bambu .tools/bin/fakebambu | tr '\n' ' ')"
