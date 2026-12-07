#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
    printf 'Usage: bash %s llama-b13043-bin-android-arm64-snapdragon.tar.gz\n' "$0" >&2
    exit 2
fi

archive=$1
expected=54d63017a1104eadb15ca36256e61882d494f5e6400adca8d737346baef69c50
if command -v sha256sum >/dev/null 2>&1; then
    digest=$(sha256sum "$archive")
else
    digest=$(shasum -a 256 "$archive")
fi
if [ "${digest%% *}" != "$expected" ]; then
    printf 'Unexpected archive SHA-256. Use the pinned b13043 Snapdragon release.\n' >&2
    exit 1
fi

package_dir=$(cd -- "$(dirname -- "$0")" && pwd)
destination="$package_dir/b13043"
staging=$(mktemp -d "$package_dir/.b13043-stage.XXXXXX")
trap 'rm -rf -- "$staging"' EXIT

members=(
    LICENSE
    include
    lib/libllama.so
    lib/libggml.so
    lib/libggml-base.so
    lib/libggml-cpu.so
    lib/libggml-hexagon.so
    lib/libggml-opencl.so
    lib/libggml-rpc.so
    lib/libggml-htp-v73.so
)
release_members=()
for member in "${members[@]}"; do
    release_members+=("llama-b13043/$member")
done
tar -xzf "$archive" -C "$staging" "${release_members[@]}"

if [ -e "$destination" ]; then
    diff -qr "$staging/llama-b13043" "$destination" || {
        printf 'The existing %s differs from the pinned archive.\n' "$destination" >&2
        exit 1
    }
else
    mv "$staging/llama-b13043" "$destination"
fi
printf 'Staged llama.cpp b13043 at %s\n' "$destination"
