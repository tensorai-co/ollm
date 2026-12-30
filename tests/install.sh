#!/bin/sh
# Tests docs/install.sh with files of its own instead of a release. Needs no network.
#
#   sh tests/install.sh
set -eu

here=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/release" "$work/tools" "$work/home"

tool() {
    printf '#!/bin/sh\n%s\n' "$2" >"$work/tools/$1"
    chmod +x "$work/tools/$1"
}
# So that this also runs on other systems, and always finds the same GPU
tool uname 'case $1 in -s) echo "${TEST_OS:-Linux}" ;; -m) echo "${TEST_ARCH:-x86_64}" ;; esac'
tool getconf 'echo "glibc ${TEST_GLIBC:-2.35}"'
tool nvidia-smi 'echo "${TEST_DRIVER:-580.95.05}"'
command -v sha256sum >/dev/null || tool sha256sum 'exec shasum -a 256 "$@"'
PATH=$work/tools:$PATH

release() {
    printf '#!/bin/sh\necho "ollm %s"\n' "$1" >"$work/ollm"
    chmod +x "$work/ollm"
    for arch in x86_64 aarch64; do
        name=ollm-$arch-linux.tar.gz
        tar -czf "$work/release/$name" -C "$work" ollm
        (cd "$work/release" && sha256sum "$name" >"$name.sha256")
    done
}

install() {
    env HOME="$work/home" OLLM_DOWNLOAD_URL="file://$work/release" "$@" \
        sh "$here/docs/install.sh" >"$work/out" 2>&1
}
says() { grep -q -- "$1" "$work/out" || wrong "it does not say: $1"; }
wrong() {
    echo "FAILED: $1"
    cat "$work/out"
    exit 1
}
refuses() {
    message=$1
    shift
    if install "$@"; then wrong "it should refuse: $message"; fi
    says "$message"
}

release 1.0.0
refuses "for Linux" TEST_OS=Darwin
refuses "no version for riscv64" TEST_ARCH=riscv64
refuses "2.28 or later" TEST_GLIBC=2.27
[ ! -e "$work/home/.local" ] || wrong "it left something behind"

install || wrong "it does not install"
program=$work/home/.local/bin/ollm
[ "$("$program")" = "ollm 1.0.0" ] || wrong "another program"
says "export PATH="
if grep -q "driver" "$work/out"; then wrong "the driver is fine"; fi

release 1.1.0
install TEST_ARCH=aarch64 TEST_DRIVER=570.10 PATH="$work/home/.local/bin:$PATH" || wrong "no update"
[ "$("$program")" = "ollm 1.1.0" ] || wrong "it does not update"
says "needs 580 or later"
if grep -q "export PATH=" "$work/out"; then wrong "the folder is in PATH"; fi

# A file that was changed on the way
echo more >>"$work/release/ollm-x86_64-linux.tar.gz"
refuses "checksum is wrong"
[ "$("$program")" = "ollm 1.1.0" ] || wrong "it replaced the program"

release 1.2.0
install OLLM_INSTALL_DIR="$work/other folder" || wrong "no other folder"
[ "$("$work/other folder/ollm")" = "ollm 1.2.0" ] || wrong "another folder"
[ "$(ls -A "$work/other folder")" = ollm ] || wrong "it left something behind"
echo "The installer works."
