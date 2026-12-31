#!/bin/sh
# Installs ollm on Linux, or updates it:
#
#   curl -fsSL https://tensorai-co.github.io/ollm/install.sh | sh
#
# It downloads one program from the releases on GitHub, checks it, and puts it into
# ~/.local/bin. It needs no root and changes nothing else. To remove ollm, delete that file.
#
#   OLLM_VERSION=0.1.0            another version than the latest
#   OLLM_INSTALL_DIR=/opt/bin     another folder
#   OLLM_DOWNLOAD_URL=https://…   another place with the same files, such as a mirror

set -eu

say() { printf '%s\n' "$*" >&2; }
fail() {
    say "error: $*"
    exit 1
}
has() { command -v "$1" >/dev/null 2>&1; }

download() {
    if has curl; then
        curl -fsSL --retry 3 -o "$2" "$1"
    elif has wget; then
        wget -q -O "$2" "$1"
    else
        fail "curl or wget is needed"
    fi
}

# Whether version $1 is at least $2.$3
at_least() {
    major=${1%%.*}
    minor=${1#*.}
    minor=${minor%%.*}
    [ "$major" -gt "$2" ] || { [ "$major" -eq "$2" ] && [ "$minor" -ge "$3" ]; }
}

check_system() {
    [ "$(uname -s)" = Linux ] ||
        fail "this installs the version for Linux. For others, see https://github.com/tensorai-co/ollm"
    case $(uname -m) in
        x86_64 | amd64) arch=x86_64 ;;
        aarch64 | arm64) arch=aarch64 ;;
        *) fail "there is no version for $(uname -m), only for x86_64 and aarch64" ;;
    esac
    glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null) ||
        fail "ollm needs glibc. Alpine and others with musl do not have it"
    glibc=${glibc#glibc }
    at_least "$glibc" 2 28 || fail "ollm needs glibc 2.28 or later, and this is $glibc"
}

check_gpu() {
    if ! has nvidia-smi; then
        say "There is no NVIDIA driver here, so models will run on the CPU, which is slow."
        return
    fi
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1) || driver=
    case $driver in
        [0-9]*.*)
            at_least "$driver" 580 0 ||
                say "Your NVIDIA driver is $driver. ollm needs 580 or later to use the GPU."
            ;;
        *) say "The NVIDIA driver does not answer. \`nvidia-smi\` shows why." ;;
    esac
}

main() {
    check_system
    has tar || fail "tar is needed"
    has sha256sum || fail "sha256sum is needed"
    folder=${OLLM_INSTALL_DIR:-${HOME:?}/.local/bin}
    releases=https://github.com/tensorai-co/ollm/releases
    version=${OLLM_VERSION:-}
    if [ -n "${OLLM_DOWNLOAD_URL:-}" ]; then
        from=${OLLM_DOWNLOAD_URL%/}
    elif [ -n "$version" ]; then
        from=$releases/download/v${version#v}
    else
        from=$releases/latest/download
    fi

    file=ollm-$arch-linux.tar.gz
    temporary=$(mktemp -d)
    trap 'rm -rf "$temporary"' EXIT
    trap 'exit 1' HUP INT TERM
    say "Downloading $from/$file"
    download "$from/$file" "$temporary/$file" || fail "the download failed"
    download "$from/$file.sha256" "$temporary/$file.sha256" || fail "there is no checksum"
    (cd "$temporary" && sha256sum -c "$file.sha256" >/dev/null 2>&1) ||
        fail "the checksum is wrong, so nothing was installed"
    tar -xzf "$temporary/$file" -C "$temporary"
    installed=$("$temporary/ollm" --version) || fail "the program does not start on this computer"

    mkdir -p "$folder" || fail "cannot create $folder. OLLM_INSTALL_DIR changes the folder"
    # Moving also works while an old version runs.
    { cp "$temporary/ollm" "$folder/.ollm.new" && mv -f "$folder/.ollm.new" "$folder/ollm"; } ||
        fail "cannot write to $folder. OLLM_INSTALL_DIR changes the folder"
    say "Installed $installed into $folder"
    check_gpu

    say ""
    case ":$PATH:" in
        *":$folder:"*) ;;
        *)
            say "Your shell does not look into this folder yet. Add this line to ~/.profile, and run it now:"
            say ""
            say "  export PATH=\"$folder:\$PATH\""
            say ""
            ;;
    esac
    say "To pick a model:   ollm add"
    say "To chat with it:   ollm run"
}

# The last line, so that half a download does nothing
main
