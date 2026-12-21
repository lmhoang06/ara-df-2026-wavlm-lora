#!/usr/bin/env bash
set -euo pipefail

TARGET_DIR="${1:-.}"
mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR"

download_file() {
    local url="$1"
    local out="$2"
    if command -v aria2c >/dev/null 2>&1; then
        aria2c -x 16 -s 16 -k 1M --console-log-level=warn --summary-interval=0 -o "$out" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --show-progress -O "$out" "$url"
    else
        curl -L --progress-bar -o "$out" "$url"
    fi
}

if [ ! -d "musan" ]; then
    echo "Downloading MUSAN corpus..."
    download_file "https://www.openslr.org/resources/17/musan.tar.gz" "musan.tar.gz"
    echo "Extracting MUSAN..."
    tar -xzf musan.tar.gz
    rm -f musan.tar.gz
else
    echo "MUSAN already exists at $(pwd)/musan"
fi

if [ ! -d "RIRS_NOISES" ]; then
    echo "Downloading RIRS_NOISES corpus..."
    download_file "https://www.openslr.org/resources/28/rirs_noises.zip" "rirs_noises.zip"
    echo "Extracting RIRS_NOISES..."
    unzip -q rirs_noises.zip
    rm -f rirs_noises.zip
else
    echo "RIRS_NOISES already exists at $(pwd)/RIRS_NOISES"
fi

echo "Done. MUSAN and RIRS_NOISES are ready in $(pwd)."
