#!/usr/bin/env bash
# Builds a Linux x86-64 manylinux wheel bundling verified cvpipe, cvextra, cvgui and librcv.so,
# plus a clean source distribution (without prebuilt binaries).
# Default builds strictly exclude optional nonfree binaries (RATTLECV_ENABLE_NONFREE=0).
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"

enable_nonfree="${RATTLECV_ENABLE_NONFREE:-0}"
case "$enable_nonfree" in
    0|false|FALSE|no|NO) enable_nonfree=0 ;;
    1|true|TRUE|yes|YES) enable_nonfree=1 ;;
    *) echo "Invalid RATTLECV_ENABLE_NONFREE value: $enable_nonfree (expected 0 or 1)" >&2; exit 2 ;;
esac

bin_dir="$repo/python/rattlecv/_bin"
cleanup() {
    rm -rf "$bin_dir"
}
trap cleanup EXIT

mkdir -p dist
rm -rf dist/*

build_opts=()
if [[ "${RATTLECV_BUILD_NO_ISOLATION:-0}" == "1" ]]; then
    build_opts+=("--no-isolation")
fi

# 1. Build clean sdist (no binaries bundled)
rm -rf "$bin_dir"
python3 -m build "${build_opts[@]}" --sdist --outdir dist

# 2. Ensure verified binaries and C bridge exist
# Incremental Bazel builds also refresh an older cvextra without resize support.
nonfree_bin=""
if [[ -n ${RATTLECV_VERIFIED_DIR:-} ]]; then
    binaries="$RATTLECV_VERIFIED_DIR"
    (cd "$binaries" && sha256sum -c SHA256SUMS)
    if [[ "$enable_nonfree" == "0" && -e "$binaries/cvnonfree" ]]; then
        echo "Refusing default build: unexpected cvnonfree found in RATTLECV_VERIFIED_DIR ($binaries)" >&2
        exit 1
    fi
    pipe_bin="$binaries/cvpipe"
    extra_bin="$binaries/cvextra"
    gui_bin="$binaries/cvgui"
    if [[ "$enable_nonfree" == "1" ]]; then
        nonfree_bin="$binaries/cvnonfree"
        [[ -x "$nonfree_bin" ]] || { echo "Missing executable $nonfree_bin for nonfree build" >&2; exit 1; }
    fi
else
    opts=()
    if [[ -n ${RATTLE_ROOT:-} ]]; then
        opts+=("--override_module=rattle=$RATTLE_ROOT")
    fi
    bazel build "${opts[@]}" //cli:cvpipe //extra_cli:cvextra //gui_cli:cvgui
    pipe_bin=bazel-bin/cli/cvpipe
    extra_bin=bazel-bin/extra_cli/cvextra
    gui_bin=bazel-bin/gui_cli/cvgui
    if [[ "$enable_nonfree" == "1" ]]; then
        echo "WARNING: Building local opt-in nonfree wheel (--//nonfree:enable_nonfree=true). Do NOT upload to default public PyPI." >&2
        bazel build "${opts[@]}" --//nonfree:enable_nonfree=true //nonfree:cvnonfree
        nonfree_bin=bazel-bin/nonfree/cvnonfree
    fi
fi
bash native/build.sh

# 3. Stage binaries inside package cleanly (wipe first to avoid stale on->off leftovers)
rm -rf "$bin_dir"
mkdir -p "$bin_dir"
cp -f "$pipe_bin" "$bin_dir/cvpipe"
cp -f "$extra_bin" "$bin_dir/cvextra"
cp -f "$gui_bin" "$bin_dir/cvgui"
cp -f build/librcv.so "$bin_dir/librcv.so"
chmod 0755 "$bin_dir/cvpipe" "$bin_dir/cvextra" "$bin_dir/cvgui" "$bin_dir/librcv.so"
if [[ "$enable_nonfree" == "1" ]]; then
    cp -f "$nonfree_bin" "$bin_dir/cvnonfree"
    chmod 0755 "$bin_dir/cvnonfree"
fi

python3 -m build "${build_opts[@]}" --wheel --outdir dist

# 4. Retag wheel for Linux x86-64 manylinux_2_28_x86_64
whl=$(ls dist/rattlecv-*-py3-none-any.whl)
python3 -m wheel tags --remove --platform-tag=manylinux_2_28_x86_64 "$whl"

# 5. Validate metadata
twine check dist/*
ls -lh dist/
