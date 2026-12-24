#!/usr/bin/env bash
# Builds a Linux x86-64 manylinux wheel bundling verified cvpipe, cvextra and librcv.so,
# plus a clean source distribution (without prebuilt binaries).
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"

bin_dir="$repo/python/rattlecv/_bin"
cleanup() {
    rm -rf "$bin_dir"
}
trap cleanup EXIT

mkdir -p dist
rm -rf dist/*

# 1. Build clean sdist (no binaries bundled)
rm -rf "$bin_dir"
python3 -m build --sdist --outdir dist

# 2. Ensure verified binaries and C bridge exist
# Incremental Bazel builds also refresh an older cvextra without resize support.
if [[ -n ${RATTLECV_VERIFIED_DIR:-} ]]; then
    binaries="$RATTLECV_VERIFIED_DIR"
    (cd "$binaries" && sha256sum -c SHA256SUMS)
    pipe_bin="$binaries/cvpipe"
    extra_bin="$binaries/cvextra"
    gui_bin="$binaries/cvgui"
else
    opts=()
    if [[ -n ${RATTLE_ROOT:-} ]]; then
        opts+=("--override_module=rattle=$RATTLE_ROOT")
    fi
    bazel build "${opts[@]}" //cli:cvpipe //extra_cli:cvextra //gui_cli:cvgui
    pipe_bin=bazel-bin/cli/cvpipe
    extra_bin=bazel-bin/extra_cli/cvextra
    gui_bin=bazel-bin/gui_cli/cvgui
fi
bash native/build.sh

# 3. Stage binaries inside package and build wheel
mkdir -p "$bin_dir"
cp -f "$pipe_bin" "$bin_dir/cvpipe"
cp -f "$extra_bin" "$bin_dir/cvextra"
cp -f "$gui_bin" "$bin_dir/cvgui"
cp -f build/librcv.so "$bin_dir/librcv.so"
chmod 0755 "$bin_dir/cvpipe" "$bin_dir/cvextra" "$bin_dir/cvgui" "$bin_dir/librcv.so"

python3 -m build --wheel --outdir dist

# 4. Retag wheel for Linux x86-64 manylinux_2_28_x86_64
whl=$(ls dist/rattlecv-*-py3-none-any.whl)
python3 -m wheel tags --remove --platform-tag=manylinux_2_28_x86_64 "$whl"

# 5. Validate metadata
twine check dist/*
ls -lh dist/
