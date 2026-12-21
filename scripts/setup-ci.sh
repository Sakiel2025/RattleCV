#!/usr/bin/env bash
set -euo pipefail
cd "${RUNNER_TEMP:?}"
rev=3237c1496bb7566637d2bacf51c67d8c984d4e56
mkdir -p upstream bin
curl -fsSL --retry 3 "https://codeload.github.com/anthropics/rattle/tar.gz/$rev" |
    tar -xz --strip-components=1 -C upstream
root="$PWD/upstream/rattle"
mkdir -p "$root/build"
name=rattle-3237c1496-x86_64-linux
curl -fsSL --retry 3 "https://github.com/CS21B043/rattle-bench/releases/download/rattle-3237c1496/$name.tar.zst" -o compiler.tar.zst
echo '05c736b843a8db2713e532f3c047bb35ba4d3f7d05e24341dc5c36dc4b74af8d  compiler.tar.zst' | sha256sum -c -
tar --zstd -xOf compiler.tar.zst "$name/rattle" > "$root/build/rattle"
echo "f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0  $root/build/rattle" | sha256sum -c -
curl -fsSL --retry 3 https://github.com/bazelbuild/bazelisk/releases/download/v1.31.0/bazelisk-linux-amd64 -o bin/bazel
echo '37c6c243a5a0d2cb6a16a74012c108c47ae9eb5c0455251881e66e7f393a4ce1  bin/bazel' | sha256sum -c -
chmod +x "$root/build/rattle" bin/bazel
echo "$PWD/bin" >> "$GITHUB_PATH"
echo "RATTLE_ROOT=$root" >> "$GITHUB_ENV"
