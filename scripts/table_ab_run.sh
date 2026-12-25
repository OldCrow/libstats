#!/usr/bin/env bash
# =============================================================================
# table_ab_run.sh
#
# Step 7 table A/B on Linux or macOS (PLAN.md, step 7 runbook): AUTO against forced VECTORIZED and
# PARALLEL under the current dispatch table (old) and the candidate header (new), timed spaced by
# tools/bench/table_ab_bench.cpp, old/new alternated for N passes behind a quiet gate. Then
# scripts/table_ab_judge.py rules on every row the derivation changes for this tier's table.
#
# Trees: old is this checkout, as committed; new is a detached worktree of HEAD at
# build-ab/candidate-src with the candidate header copied over include/libstats/core/. Both build
# libstats_static Release (tests, tools, examples off) under build-ab/; the bench is built from this
# checkout's tools/ against each. Nothing is committed and data/ is not touched.
#
# USAGE (from the repository root, a clean tree)
#   scripts/table_ab_run.sh --table kAvx2 --gate load:2.0                    # K
#   scripts/table_ab_run.sh --table kAvx --gate load:0.30 --expect-governor schedutil   # I
#   scripts/table_ab_run.sh --table kNeon --gate cpu:15                      # M
#   scripts/table_ab_run.sh --table kAvx2 --smoke                            # plumbing: 1 pass, one case
#
# Options:
#   --table T            kAvx512, kAvx2, kAvx or kNeon (required): the rows judged, and the cases run
#   --candidate PATH     candidate header (default docs/bench-evidence/2026-12-16-step7-table-ab/
#                        dispatch_thresholds.h.candidate), relative to the repo root
#   --passes N           old/new passes (default 2: old, new, old, new)
#   --gap-us N           bench --gap-us (default 2000, the capture's gap; 0 = back to back)
#   --gate KIND:MAX      quiet gate before each run, as capture_dispatcher_profile.sh
#                        (default: Linux load:0.30; macOS x86_64 load:2.0; macOS arm64 cpu:15)
#   --wait-min N         minutes to wait for the gate before aborting (default 60)
#   --expect-governor G  Linux: refuse unless cpu0's scaling_governor is G
#   --warmup S           discarded warm-up of the bench before each run, seconds (default 25)
#   --jobs N             build parallelism (default 4)
#   --cap TIER           LIBSTATS_MAX_SIMD_TIER for both builds (a capped tier's A/B)
#   --only NAMES         bench these cases instead of the table's changed ones (implies --smoke)
#   --smoke              1 pass, the first case only, gate cpu:100, warm-up 3 s: plumbing only
#   --allow-dirty        run on a tree with uncommitted tracked changes
#
# QUIET RULES: as capture_dispatcher_profile.sh: caffeinate on macOS (the screen may lock), the
# gate before every run, the busiest other processes logged once a minute (logs/noise_<run>.txt).
# Exit codes: 0 done; 1 setup error; 2 gate did not settle; 4 a run failed.
# =============================================================================
set -u

TABLE=""
CANDIDATE="docs/bench-evidence/2026-12-16-step7-table-ab/dispatch_thresholds.h.candidate"
PASSES=2
GAP_US=2000
GATE=""
WAIT_MIN=60
EXPECT_GOVERNOR=""
WARMUP=25
JOBS=4
CAP=""
ONLY=""
SMOKE=false
ALLOW_DIRTY=false
ORIG_ARGS=("$@")

usage() { sed -n '/^# Options:/,/^# QUIET RULES/p' "$0" | sed '$d; s/^# \{0,1\}//' >&2; exit 1; }
need() { [ "$#" -ge 2 ] || { echo "Missing value for $1" >&2; exit 1; }; }
while [ "$#" -gt 0 ]; do
    case "$1" in
        --table) need "$@"; TABLE="$2"; shift 2 ;;
        --candidate) need "$@"; CANDIDATE="$2"; shift 2 ;;
        --passes) need "$@"; PASSES="$2"; shift 2 ;;
        --gap-us) need "$@"; GAP_US="$2"; shift 2 ;;
        --gate) need "$@"; GATE="$2"; shift 2 ;;
        --wait-min) need "$@"; WAIT_MIN="$2"; shift 2 ;;
        --expect-governor) need "$@"; EXPECT_GOVERNOR="$2"; shift 2 ;;
        --warmup) need "$@"; WARMUP="$2"; shift 2 ;;
        --jobs) need "$@"; JOBS="$2"; shift 2 ;;
        --cap) need "$@"; CAP="$2"; shift 2 ;;
        --only) need "$@"; ONLY="$2"; SMOKE=true; shift 2 ;;
        --smoke) SMOKE=true; shift ;;
        --allow-dirty) ALLOW_DIRTY=true; shift ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1" >&2; usage ;;
    esac
done

int_in() { [[ "$2" =~ ^[0-9]+$ ]] && [ "$2" -ge "$3" ] && [ "$2" -le "$4" ] || { echo "$1 must be an integer from $3 to $4 (got: '$2')" >&2; exit 1; }; }
case "$TABLE" in kAvx512|kAvx2|kAvx|kNeon) ;; *) echo "--table must be kAvx512, kAvx2, kAvx or kNeon" >&2; exit 1 ;; esac
int_in --passes "$PASSES" 1 10
int_in --gap-us "$GAP_US" 0 10000000
int_in --wait-min "$WAIT_MIN" 0 1440
int_in --warmup "$WARMUP" 0 600
int_in --jobs "$JOBS" 1 64
if $SMOKE; then PASSES=1; [ -n "$GATE" ] || GATE="cpu:100"; WARMUP=3; fi

OS_NAME="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"
case "$OS_NAME" in linux|darwin) ;; *) echo "Unsupported OS '$OS_NAME' (Windows: the runbook's manual steps)" >&2; exit 1 ;; esac

if [ "$OS_NAME" = darwin ] && [ -z "${LIBSTATS_CAPTURE_CAFFEINATED:-}" ]; then
    export LIBSTATS_CAPTURE_CAFFEINATED=1
    exec caffeinate -d -i -s "$0" "${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}"
fi

if [ -z "$GATE" ]; then
    if [ "$OS_NAME" = linux ]; then GATE="load:0.30"
    elif [ "$ARCH" = arm64 ]; then GATE="cpu:15"
    else GATE="load:2.0"; fi
fi
GATE_KIND="${GATE%%:*}"
GATE_MAX="${GATE#*:}"
if ! { [ "$GATE_KIND" = load ] || [ "$GATE_KIND" = cpu ]; } || ! [[ "$GATE_MAX" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "--gate must be load:MAX or cpu:MAX (got: '$GATE')" >&2; exit 1
fi
GOVERNOR="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
if [ -n "$EXPECT_GOVERNOR" ] && [ "$GOVERNOR" != "$EXPECT_GOVERNOR" ]; then
    echo "cpu0 governor is '$GOVERNOR', expected '$EXPECT_GOVERNOR'." >&2; exit 1
fi

# ── TREES ────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
case "$CANDIDATE" in /*) ;; *) CANDIDATE="$ROOT/$CANDIDATE" ;; esac
[ -f "$CANDIDATE" ] || { echo "Candidate header not found: $CANDIDATE" >&2; exit 1; }
GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD)"
BRANCH="$(git -C "$ROOT" branch --show-current)"
DIRTY="$(git -C "$ROOT" status --porcelain --untracked-files=no | wc -l | tr -d ' ')"
if [ "$DIRTY" -gt 0 ] && ! $ALLOW_DIRTY; then
    echo "The tree has $DIRTY uncommitted tracked change(s). Commit, or pass --allow-dirty." >&2; exit 1
fi
PY="$(command -v python3)"
[ -n "$PY" ] || { echo "python3 not found" >&2; exit 1; }

AB="$ROOT/build-ab"
STAMP="$(date -u +%Y-%m-%dT%H-%M-%SZ)"
RUN_ID="${STAMP}_${TABLE}_${OS_NAME}-${ARCH}_sha-${GIT_SHA}$($SMOKE && echo _smoke)"
OUT="$AB/runs/$RUN_ID"
LOG_DIR="$OUT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run.txt"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

log "==== table A/B $RUN_ID table=$TABLE passes=$PASSES gap_us=$GAP_US gate=$GATE cap=${CAP:-none} smoke=$SMOKE dirty=$DIRTY"
log "kernel=$(uname -srm) governor=$GOVERNOR caffeinated=${LIBSTATS_CAPTURE_CAFFEINATED:-no} branch=$BRANCH"

# The rows this table's derivation changes, and the cases they belong to.
"$PY" "$ROOT/scripts/derive_threshold_rows.py" --tables "$TABLE" --out "$OUT/derive" >"$LOG_DIR/derive.txt" 2>&1 \
    || { log "derive_threshold_rows.py failed: see logs/derive.txt"; exit 1; }
CASES="$(awk '$2 ~ /^(PDF|LogPDF|CDF)$/ && / CHANGE/ { print $1 }' "$OUT/derive/rows_$TABLE.txt" | sort -u | paste -sd, -)"
[ -n "$ONLY" ] && CASES="$ONLY"
$SMOKE && [ -z "$ONLY" ] && CASES="${CASES%%,*}"
[ -n "$CASES" ] || { log "no changed rows in $TABLE: nothing to A/B"; exit 1; }
log "cases: $CASES"

# The candidate tree: a detached worktree of HEAD, the candidate header copied in.
NEWSRC="$AB/candidate-src"
if [ -d "$NEWSRC" ]; then
    git -C "$NEWSRC" checkout -q -f --detach "$(git -C "$ROOT" rev-parse HEAD)" || { log "candidate worktree checkout failed"; exit 1; }
else
    git -C "$ROOT" worktree add -q --detach "$NEWSRC" HEAD >>"$LOG" 2>&1 || { log "worktree add failed"; exit 1; }
fi
/bin/cp -f "$CANDIDATE" "$NEWSRC/include/libstats/core/dispatch_thresholds.h"
log "candidate=$CANDIDATE sha256=$(shasum -a 256 "$CANDIDATE" | cut -c1-16) header_diff_lines=$(diff "$ROOT/include/libstats/core/dispatch_thresholds.h" "$CANDIDATE" | grep -c '^[<>]')"

build_tree() {  # src, build dir, tag
    local src="$1" b="$2" tag="$3"
    { cmake -S "$src" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLIBSTATS_BUILD_TESTS=OFF \
          -DLIBSTATS_BUILD_TOOLS=OFF -DLIBSTATS_BUILD_EXAMPLES=OFF ${CAP:+-DLIBSTATS_MAX_SIMD_TIER=$CAP} \
      && cmake --build "$b" --target libstats_static --parallel "$JOBS"; } >"$LOG_DIR/build_$tag.txt" 2>&1
    local rc=$?
    log "build $tag exit=$rc warnings=$(grep -c 'warning:' "$LOG_DIR/build_$tag.txt")"
    [ "$rc" -eq 0 ] || exit 1
    local cxx hwy_dir hwy_link
    cxx="$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$b/CMakeCache.txt" | head -1)"
    hwy_dir="$(sed -n 's/^hwy_DIR:[A-Z]*=//p' "$b/CMakeCache.txt" | head -1)"
    if [ -f "$b/_deps/highway-build/libhwy.a" ]; then
        # A fetched Highway builds only what libstats_static needs: libhwy.a, no contrib.
        hwy_link="$b/_deps/highway-build/libhwy.a"
        [ -f "$b/_deps/highway-build/libhwy_contrib.a" ] \
            && hwy_link="$b/_deps/highway-build/libhwy_contrib.a $hwy_link"
    elif [ -n "$hwy_dir" ] && [ "${hwy_dir%-NOTFOUND}" = "$hwy_dir" ]; then
        hwy_link="-L$(cd "$hwy_dir/../.." && pwd) -lhwy -lhwy_contrib"
    else
        log "build $tag: no Highway library found"; exit 1
    fi
    # A Linux build that found TBB runs std::execution on it (libstats_config.h, #179).
    grep -q '^#define LIBSTATS_HAS_TBB' "$b/generated/libstats_config.h" && hwy_link="$hwy_link -ltbb"
    # shellcheck disable=SC2086  # hwy_link is a list of arguments
    "$cxx" -std=c++20 -O2 -DNDEBUG -I"$src/include" -I"$b/generated" -I"$ROOT/tools" \
        "$ROOT/tools/bench/table_ab_bench.cpp" "$b/libstats.a" "$b/_deps/corvus-build/libcorvus.a" \
        $hwy_link -lpthread -o "$AB/table_ab_$tag" >>"$LOG_DIR/build_$tag.txt" 2>&1
    rc=$?
    log "bench $tag exit=$rc"
    [ "$rc" -eq 0 ] || exit 1
}
build_tree "$ROOT" "$AB/old" old
build_tree "$NEWSRC" "$AB/new" new
/bin/cp -f "$AB/table_ab_old" "$AB/table_ab_new" "$OUT/"
# The two programs must dispatch differently, or the A/B times one table twice (Standards
# PERFORMANCE-MEASUREMENT.md, rule 2).
FP_OLD="$("$AB/table_ab_old" --fingerprint)"; FP_NEW="$("$AB/table_ab_new" --fingerprint)"
log "dispatch fingerprint old=$FP_OLD new=$FP_NEW"
if [ -z "$FP_OLD" ] || [ -z "$FP_NEW" ] || [ "$FP_OLD" = "$FP_NEW" ]; then
    log "old and new choose the same strategies everywhere (or gave no fingerprint): ABORT"; exit 1
fi

# ── QUIET GATE AND NOISE (as capture_dispatcher_profile.sh) ──────────────────
load1() {
    if [ "$OS_NAME" = linux ]; then cut -d' ' -f1 /proc/loadavg
    else sysctl -n vm.loadavg | awk '{print $2}'; fi
}
cpu_pct() {
    if [ "$OS_NAME" = linux ]; then
        local a b
        read -r -a a <<<"$(awk '/^cpu /{print $2+$3+$4+$5+$6+$7+$8+$9, $5+$6}' /proc/stat)"
        sleep 10
        read -r -a b <<<"$(awk '/^cpu /{print $2+$3+$4+$5+$6+$7+$8+$9, $5+$6}' /proc/stat)"
        awk -v t="$((b[0] - a[0]))" -v i="$((b[1] - a[1]))" 'BEGIN { printf "%.1f", (t > 0 ? 100 * (t - i) / t : 100) }'
    else
        top -l 2 -s 10 -n 0 | awk '/^CPU usage/ { idle = $7 } END { sub("%", "", idle); printf "%.1f", 100 - idle }'
    fi
}
gate_sample() { if [ "$GATE_KIND" = load ]; then sleep 10; load1; else cpu_pct; fi; }
below() {
    if [ "$GATE_KIND" = load ]; then awk -v v="$1" -v m="$2" 'BEGIN { exit !(v <= m) }'
    else awk -v v="$1" -v m="$2" 'BEGIN { exit !(v < m) }'; fi
}
wait_quiet() {
    local deadline=$(( $(date +%s) + WAIT_MIN * 60 )) a b
    while [ "$(date +%s)" -lt "$deadline" ]; do
        a="$(gate_sample)"; b="$(gate_sample)"
        if below "$a" "$GATE_MAX" && below "$b" "$GATE_MAX"; then log "$1 gate $GATE_KIND=$a,$b quiet"; return 0; fi
        log "$1 gate $GATE_KIND=$a,$b waiting"
        sleep 20
    done
    log "$1 gate did not settle ($GATE) in $WAIT_MIN min: ABORT"
    return 1
}
noise_sample() {  # the busiest processes over 1 s, the bench and the top sampler excluded
    local top3
    if [ "$OS_NAME" = linux ]; then
        top3="$(top -b -n 2 -d 1 -w 200 | awk '/^top -/{blk++} blk==2 && $1 ~ /^[0-9]+$/ {print $12, $9}' \
            | grep -Ev '^(table_ab_|top )' | head -3 | paste -sd, -)"
    else
        top3="$(top -l 2 -s 1 -n 6 -o cpu -stats command,cpu | tail -6 | grep -Ev '^(table_ab_|top )' | head -3 \
            | awk '{print $1, $NF}' | paste -sd, -)"
    fi
    echo "$(date '+%Y-%m-%d %H:%M:%S') load=$(load1) top3: $top3" >>"$1"
}

# ── RUNS: old, new, old, new ... ─────────────────────────────────────────────
RC=0
for (( p = 1; p <= PASSES; p++ )); do
    for v in old new; do
        run="${v}_$p"
        wait_quiet "$run" || { RC=2; break 2; }
        if [ "$WARMUP" -gt 0 ]; then
            "$AB/table_ab_$v" --gap-us "$GAP_US" --only "${CASES%%,*}" >/dev/null 2>&1 &
            wpid=$!; sleep "$WARMUP"; kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
            log "$run warm-up ${WARMUP}s discarded"
        fi
        csv="$OUT/tab_$run.csv"
        t0="$(date +%s)"
        "$AB/table_ab_$v" --gap-us "$GAP_US" --only "$CASES" >"$csv" 2>"$LOG_DIR/$run.err" &
        pid=$!
        log "$run start load=$(load1)"
        next=$(( t0 + 50 ))
        while kill -0 "$pid" 2>/dev/null; do
            sleep 1
            if [ "$(date +%s)" -ge "$next" ] && kill -0 "$pid" 2>/dev/null; then
                noise_sample "$LOG_DIR/noise_$run.txt"; next=$(( $(date +%s) + 50 ))
            fi
        done
        wait "$pid"; code=$?
        lines="$(wc -l <"$csv" | tr -d ' ')"
        log "$run end exit=$code csv_lines=$lines $(( $(date +%s) - t0 ))s load=$(load1)"
        if [ "$code" -ne 0 ] || [ "$lines" -lt 2 ]; then log "$run failed: ABORT"; RC=4; break 2; fi
    done
done

if [ "$RC" -eq 0 ]; then
    "$PY" "$ROOT/scripts/table_ab_judge.py" --rows "$OUT/derive/rows_$TABLE.txt" --header "$CANDIDATE" "$OUT"/tab_*.csv \
        >"$OUT/judge.txt" 2>&1
    log "judge exit=$? -> judge.txt"
    # Rule 10: did the passes see one clock? Recorded, not enforced (scripts/check_run_clock.py).
    "$PY" "$ROOT/scripts/check_run_clock.py" "$OUT"/tab_*.csv >"$OUT/clock_check.txt" 2>&1
    log "clock check exit=$? -> clock_check.txt: $(tail -1 "$OUT/clock_check.txt")"
fi
log "==== table A/B end exit=$RC"
echo "Run directory: $OUT"
exit "$RC"
