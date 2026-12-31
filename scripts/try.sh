#!/bin/sh
# Unpacks an archive and lets its program answer, on the CPU and with a tiny model:
#
#   scripts/try.sh dist/ollm-x86_64-linux.tar.gz
set -eu

folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
tar -xzf "$1" -C "$folder"
"$folder/ollm" --version
"$folder/ollm" info
"$folder/ollm" list | head -n 5

# The tiny model takes the place of a real one.
commit=c1899de289a04d12100db370d81485cdf75e47ca
export HF_HUB_CACHE="$folder/models"
page=$HF_HUB_CACHE/models--Qwen--Qwen3-0.6B/snapshots/$commit
mkdir -p "$page"
cp tests/tiny/* "$page"
"$folder/ollm" run qwen3:0.6b hello --device cpu --max-tokens 5
