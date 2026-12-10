#!/bin/bash
# Download MuJoCo in mujoco-gym/lib_mujoco, where CMake looks for it (see MUJOCO_DIR in CMakeLists.txt).
# Runs on Linux, macOS and Windows (Git Bash), with curl and CMake.
set -e

MUJOCO_VERSION=3.6.0
INSTALL_DIR="$(cd "$(dirname "$0")" && pwd)/lib_mujoco"

# Archive of the release for this system
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)        ARCHIVE="linux-x86_64.tar.gz" ;;
    Linux-aarch64)       ARCHIVE="linux-aarch64.tar.gz" ;;
    Darwin-*)            ARCHIVE="macos-universal2.dmg" ;;
    MINGW*|MSYS*|CYGWIN*) ARCHIVE="windows-x86_64.zip" ;;
    *) echo "Error: no MuJoCo release for $(uname -s) $(uname -m)."; exit 1 ;;
esac
ARCHIVE="mujoco-${MUJOCO_VERSION}-${ARCHIVE}"

rm -rf "$INSTALL_DIR"
mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"

echo "Downloading $ARCHIVE..."
curl -fL -o "$ARCHIVE" "https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VERSION}/${ARCHIVE}"

echo "Extracting MuJoCo..."
if [[ "$ARCHIVE" == *.dmg ]]; then
    hdiutil attach -quiet -nobrowse -mountpoint dmg "$ARCHIVE"
    cp -R dmg/mujoco.framework .
    hdiutil detach -quiet dmg
else
    cmake -E tar xf "$ARCHIVE"
    # The Linux archive has a folder mujoco-X.Y.Z, the Windows one does not.
    if [ -d "mujoco-${MUJOCO_VERSION}" ]; then
        mv "mujoco-${MUJOCO_VERSION}"/* .
        rmdir "mujoco-${MUJOCO_VERSION}"
    fi
fi
rm "$ARCHIVE"

echo "MuJoCo is installed in $INSTALL_DIR."
