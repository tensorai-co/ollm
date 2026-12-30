#!/bin/sh
# Builds the archive for a release, for the computer it runs on:
#
#   scripts/package.sh dist
#
# For a program that runs on other computers, use a Linux with an old glibc. The releases
# use quay.io/pypa/manylinux_2_28.
set -eu

to=$1
name=ollm-$(uname -m)-linux.tar.gz
target=${CARGO_TARGET_DIR:-target}
NN_TARGETS=${NN_TARGETS:-all} cargo build --release --locked --features cuda,fetch
mkdir -p "$to"
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
cp "$target/release/ollm" LICENSE README.md "$folder"
tar -czf "$to/$name" -C "$folder" ollm LICENSE README.md
cd "$to"
sha256sum "$name" >"$name.sha256"
ls -l "$name"
