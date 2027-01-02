#!/usr/bin/env bash
# =============================================================================
# sweep_ab.sh
#
# Does a change move any result? Builds two commits of this repo side by side, runs the correctness
# suite on the new one, writes the fixed and off-grid accuracy sweeps of both, and compares them bit
# for bit, and does the same with the hashes of tools/bench/batch_bits.cpp (every batch call, edges
# and extreme parameters included). Linux and macOS; on Windows through scripts/freeze_visit.py, which
# sets up the compiler. Written for the corvus v1.3.0 pin (PLAN.md, "Sweep runbook: the corvus
# v1.3.0 baseline"); it serves any commit pair that must not change bits.
#
# The commits are built in detached worktrees under --out, so this checkout is not touched and may
# be dirty. The compiler and Highway are the same for both. An installed corvus is ignored: each
# tree fetches the release it pins, because a system v1.3.0 would satisfy the old tree's v1.2.1
# floor and the comparison would test nothing.
#
# Results do not depend on load, so no quiet machine is needed.
#
# USAGE (from the repository root)
#   scripts/sweep_ab.sh --old 0296770d --new 538ba00f --isa AVX2 --out ~/Development/runs/libstats/sweep-v130
#
# Options:
#   --old REV, --new REV  the commits to compare (required)
#   --isa NAME            the tier the sweeps must report: AVX-512, AVX2, AVX or NEON (required)
#   --out DIR             work folder, outside this checkout (required); a rerun reuses it
#   --jobs N              build parallelism (default 4)
#   --skip-tests          leave out the correctness suite on the new tree
#   --expect FILE         the moves that are intended, for commits that differ on purpose: only a
#                         move the file does not name fails (compare_sweeps.py)
#   --cap TIER            build both at LIBSTATS_MAX_SIMD_TIER=TIER, to check a lower tier here
#
# The last line is "RESULT: PASS" or "RESULT: FAIL"; the summary is also in <out>/summary.txt. A pass
# can carry notes on NaNs whose sign changed (compare_sweeps.py); the batch hashes ignore NaN signs.
# Exit codes: 0 pass; 1 setup or build error; 2 a test failed or a row moved.
# =============================================================================
set -u

OLD=""
NEW=""
ISA=""
OUT=""
JOBS=4
TESTS=true
EXPECT=""
CAP=""

usage() { sed -n '/^# USAGE/,/^# Exit codes/p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 1; }
die() { echo "ERROR: $*" >&2; exit 1; }
need() { [ "$#" -ge 2 ] || die "missing value for $1"; }

while [ "$#" -gt 0 ]; do
    case "$1" in
        --old) need "$@"; OLD=$2; shift 2 ;;
        --new) need "$@"; NEW=$2; shift 2 ;;
        --isa) need "$@"; ISA=$2; shift 2 ;;
        --out) need "$@"; OUT=$2; shift 2 ;;
        --jobs) need "$@"; JOBS=$2; shift 2 ;;
        --skip-tests) TESTS=false; shift ;;
        --expect) need "$@"; EXPECT=$2; shift 2 ;;
        --cap) need "$@"; CAP=$2; shift 2 ;;
        *) usage ;;
    esac
done
[ -n "$OLD" ] && [ -n "$NEW" ] && [ -n "$ISA" ] && [ -n "$OUT" ] || usage

REPO=$(git rev-parse --show-toplevel) || die "not in a git checkout"
PYTHON=${PYTHON:-python3}
for tool in cmake ninja "$PYTHON"; do
    command -v "$tool" >/dev/null || die "$tool is not on PATH"
done
[ -z "$EXPECT" ] || [ -s "$EXPECT" ] || die "no list at $EXPECT"
for rev in "$OLD" "$NEW"; do
    git -C "$REPO" cat-file -e "$rev^{commit}" 2>/dev/null || die "no commit $rev here: git fetch"
done
# The Claude Code sandbox hides these sysctls, and the library then tunes itself differently.
if [ "$(uname)" = Darwin ]; then
    [ "$(sysctl -n hw.l1dcachesize 2>/dev/null || echo 0)" -gt 0 ] ||
        die "cache-size sysctls are hidden: run this outside the Claude Code sandbox"
fi

mkdir -p "$OUT" || die "cannot create $OUT"
OUT=$(cd "$OUT" && pwd)
# Git Bash: CMake cannot read /c/...
command -v cygpath >/dev/null && OUT=$(cygpath -m "$OUT")
case "$OUT/" in "$REPO"/*) die "--out must be outside $REPO" ;; esac
mkdir -p "$OUT/old-csv" "$OUT/new-csv" "$OUT/logs"
SUMMARY="$OUT/summary.txt"
: >"$SUMMARY"
say() { echo "$*" | tee -a "$SUMMARY"; }

say "host $(uname -sm), $(date '+%Y-%m-%d %H:%M'), old $OLD, new $NEW, expected tier $ISA"

# Both trees build this checkout's batch_bits.cpp, which the old commit may not have. The calls are
# deferred to the end of the top-level CMakeLists.txt, where libstats_static exists.
cp "$REPO/tools/bench/batch_bits.cpp" "$OUT/batch_bits.cpp"
cat >"$OUT/batch_bits.cmake" <<EOF
cmake_language(DEFER CALL add_executable batch_bits "$OUT/batch_bits.cpp")
cmake_language(DEFER CALL target_link_libraries batch_bits PRIVATE libstats_static)
EOF

build() { # side rev [cmake --build arguments]
    local side=$1 rev=$2
    local tree="$OUT/$side" log="$OUT/logs/$side"
    shift 2
    if [ ! -e "$tree/.git" ]; then
        git -C "$REPO" worktree add --detach "$tree" "$rev" >"$log.worktree.log" 2>&1 ||
            die "worktree for $rev failed: $log.worktree.log"
    fi
    [ "$(git -C "$tree" rev-parse HEAD)" = "$(git -C "$REPO" rev-parse "$rev^{commit}")" ] ||
        die "$tree is not at $rev: use a fresh --out"
    [ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] || die "$tree is dirty"
    # The logs are appended to, so a rerun that builds nothing still reports the first build.
    cmake -S "$tree" -B "$tree/build-release" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_DISABLE_FIND_PACKAGE_corvus=ON ${CAP:+"-DLIBSTATS_MAX_SIMD_TIER=$CAP"} \
        -DCMAKE_PROJECT_libstats_INCLUDE="$OUT/batch_bits.cmake" >>"$log.configure.log" 2>&1 ||
        die "configure of $side failed: $log.configure.log"
    cmake --build "$tree/build-release" --parallel "$JOBS" "$@" >>"$log.build.log" 2>&1 ||
        die "build of $side failed: $log.build.log"
    say "$side: $(grep -o 'fetched corvus v[0-9.]*' "$log.configure.log" | tail -1), $(grep -c 'warning:' "$log.build.log") compiler warnings, $(sed -n 's/^-- The CXX compiler identification is //p' "$log.configure.log" | tail -1)"
}
build old "$OLD" --target accuracy_sweep batch_bits
if $TESTS; then build new "$NEW"; else build new "$NEW" --target accuracy_sweep batch_bits; fi

fail=0
if $TESTS; then
    ctest --test-dir "$OUT/new/build-release" -LE "timing|benchmark" --parallel "$JOBS" \
        --output-on-failure >"$OUT/logs/new.ctest.log" 2>&1 || fail=1
    say "tests (new): $(grep 'tests passed' "$OUT/logs/new.ctest.log" || echo 'no summary: see logs/new.ctest.log')"
fi

# Each sweep runs inside its own tree, because it stamps the commit of the current directory. The
# output is emptied first, so an earlier run's rows cannot stand in for a sweep that failed.
pids=()
for side in old new; do
    for kind in fixed offgrid; do
        csv="$OUT/$side-csv/$kind.csv"
        : >"$csv"
        args=("$csv")
        [ "$kind" = offgrid ] && args+=(--offgrid)
        (cd "$OUT/$side" && exec build-release/tools/accuracy_sweep "${args[@]}") \
            >"$OUT/logs/$side.$kind.log" 2>&1 &
        pids+=($!)
    done
done
for side in old new; do
    "$OUT/$side/build-release/batch_bits" >"$OUT/$side-csv/bits.txt" 2>"$OUT/logs/$side.bits.log" &
    pids+=($!)
done
for pid in "${pids[@]}"; do
    wait "$pid" || { say "a sweep failed: see $OUT/logs"; fail=1; }
done

"$PYTHON" "$REPO/scripts/compare_sweeps.py" "$OUT/old-csv" "$OUT/new-csv" --isa "$ISA" \
    ${EXPECT:+--expect "$EXPECT"} \
    >"$OUT/logs/compare.log" 2>&1 || fail=1
tee -a "$SUMMARY" <"$OUT/logs/compare.log"

rows=$(wc -l <"$OUT/new-csv/bits.txt" | tr -d ' ')
moved=$(diff "$OUT/old-csv/bits.txt" "$OUT/new-csv/bits.txt" | grep -c '^>')
say "batch bits: $rows hashes, $moved differ"
if [ -n "$EXPECT" ]; then
    [ "$rows" -ge 10000 ] || fail=1 # compare_sweeps.py judged the moved ones
elif [ "$rows" -lt 10000 ] || [ "$moved" -ne 0 ] ||
    ! cmp -s "$OUT/old-csv/bits.txt" "$OUT/new-csv/bits.txt"; then
    diff "$OUT/old-csv/bits.txt" "$OUT/new-csv/bits.txt" | grep '^>' | cut -c3- | cut -d, -f1-3 |
        sort | uniq -c | head -20 | tee -a "$SUMMARY"
    fail=1
fi

if [ "$fail" -ne 0 ]; then
    say "RESULT: FAIL"
    exit 2
fi
say "RESULT: PASS"
