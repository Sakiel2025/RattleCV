#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
cd "${RATTLE_ROOT:?Set RATTLE_ROOT to the inner rattle directory}"
[[ -x build/rattle && -f MODULE.bazel && -f bazel/rules.bzl ]] || {
    echo 'Expected a Rattle workspace with build/rattle' >&2
    exit 1
}
stage=$(mktemp -d rattlecv_check_XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
cp -R "$repo/rattlecv" "$stage/"
bazel test --jobs="${JOBS:-2}" --nocache_test_results --test_output=all "//$stage/rattlecv:suite"

# Optional negative controls. Each build must fail at the intended proof goal.
if [[ ${1:-} == --negative ]]; then
    reject() {
        local label=$1 edit=$2 diagnostic=$3 rc=0
        sed "$edit" "$repo/rattlecv/src/lib.rt" > "$stage/rattlecv/src/lib.rt"
        bazel build --jobs="${JOBS:-2}" --nokeep_going "//$stage/rattlecv:rattlecv" > "$stage/report" 2>&1 || rc=$?
        if [[ $rc != 1 ]] || ! grep -Eq "$diagnostic" "$stage/report"; then
            cat "$stage/report" >&2
            exit 1
        fi
        echo "Expected rejection: $label"
    }
    reject invalid_rect 's/if x1 < x2/if x1 <= x2/' 'goal invariant_of-result'
    reject wrong_area '0,/w \* h/s//w + h/' 'goal returns,.*result = w.result \+ h.result'
    reject underflow 's/if lo < hi { (hi - lo) as u64 } else { 0 }/(hi - lo) as u64/' 'goal overflow_sub-result'
    reject inclusive_iou 's/ > u \*/ >= u */' 'goal returns,.*ltb'
    reject classless 's/a.class_id == b.class_id \&\& above/above/' 'goal returns,.*specs.clash'
    reject ties 's/score < xs/score <= xs/' 'goal returns-then-score-score'
    reject stalled_loop 's/j += 1;/j += 0;/' 'goal loop-j-smaller'
    reject inverted_mask 's/keep\[i\] = value;/keep[i] = !value;/' 'expected type .*Decision.*not known.accepted-value.result'
fi
