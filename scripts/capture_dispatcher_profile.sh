#!/usr/bin/env bash
# =============================================================================
# capture_dispatcher_profile.sh
#
# Captures one dispatcher profile bundle on Linux or macOS: N quiet runs of
# strategy_profile into one directory, as strategy_profile_run{1..N}.csv, the
# layout scripts/derive_row_costs.py and analyze_crossovers.py read. The bundle is written under
# <build>/profiles/dispatcher/<run id> and copied to data/profiles/dispatcher/
# (tracked) once every run has passed. Nothing is committed. Windows:
# capture_dispatcher_profile.ps1.
#
# USAGE (from the repository root; a Release build of tools/strategy_profile)
#   scripts/capture_dispatcher_profile.sh --build-dir build                      # defaults below
#   scripts/capture_dispatcher_profile.sh --gate load:0.30 --expect-governor schedutil   # I
#   scripts/capture_dispatcher_profile.sh --gate load:2.0                        # K
#   scripts/capture_dispatcher_profile.sh --gate cpu:15                          # M
#   scripts/capture_dispatcher_profile.sh --large                                # sizes to 2M
#   scripts/capture_dispatcher_profile.sh --gap-us 0                             # back to back
#   scripts/capture_dispatcher_profile.sh --runs 1 --warmup 3 --gate cpu:100 --only Uniform  # plumbing only
#
# Options:
#   --runs N             runs in the bundle (default 3)
#   --large              extend the sizes to 2M
#   --strategies LIST    what to time (default SCALAR,VECTORIZED: the costs and the speedup table read
#                        no PARALLEL cell). analyze_crossovers.py needs VECTORIZED,PARALLEL.
#   --gap-us N           serial work after each call, microseconds (default 2000, the accepted
#                        conservative gap; 0 = back to back). The row
#                        costs are for a caller that leaves a gap.
#   --build-dir DIR      build tree (default build, or $BUILD_DIR), relative to the repo root
#   --gate KIND:MAX      quiet gate before each run, both of two consecutive 10 s windows:
#                        load:MAX  1-minute load average <= MAX
#                        cpu:MAX   ambient CPU % (100 - idle, all cores) < MAX
#                        default: Linux load:0.30; macOS x86_64 load:2.0; macOS arm64 cpu:15
#   --wait-min N         minutes to wait for the gate before aborting (default 60)
#   --expect-governor G  Linux: refuse unless cpu0's scaling_governor is G
#   --warmup S           discarded warm-up of the same command, seconds (default 25; 0 = none)
#   --allow-dirty        measure a tree with uncommitted tracked changes
#   --only NAMES         strategy_profile --only (plumbing checks; implies --smoke)
#   --smoke              do not copy the bundle to data/
#
# QUIET RULES: on macOS the script re-runs itself under `caffeinate -d -i -s`, so
# the screen may lock. A gate that does not settle aborts: an unquiet run is not
# a record. The load average and the three busiest other processes are logged
# once a minute during each run (logs/noise_run<i>.txt). LIBSTATS_THREAD_COUNT
# is unset: the default ships.
#
# ENVIRONMENT PAD: each run gets a longer environment than the last, which moves the program's
# stack. On Kaby Lake a kernel's time can depend on where its stack lies (corvus #120); with one
# size, every run of a bundle would share one position. logs/run.txt names each run's pad.
#
# Exit codes: 0 done; 1 setup error; 2 gate did not settle; 4 a run failed. On a
# non-zero exit the partial bundle stays under the build directory and nothing
# is copied to data/.
# =============================================================================
set -u

RUNS=3
INCLUDE_LARGE=false
STRATEGIES="SCALAR,VECTORIZED"
GAP_US=2000
BUILD_DIR_ARG="${BUILD_DIR:-build}"
GATE=""
WAIT_MIN=60
EXPECT_GOVERNOR=""
WARMUP=25
ALLOW_DIRTY=false
ONLY=""
SMOKE=false
ORIG_ARGS=("$@")

usage() { sed -n '/^# Options:/,/^# QUIET RULES/p' "$0" | sed '$d; s/^# \{0,1\}//' >&2; exit 1; }
need() { [ "$#" -ge 2 ] || { echo "Missing value for $1" >&2; exit 1; }; }
while [ "$#" -gt 0 ]; do
    case "$1" in
        --runs) need "$@"; RUNS="$2"; shift 2 ;;
        --large) INCLUDE_LARGE=true; shift ;;
        --strategies) need "$@"; STRATEGIES="$2"; shift 2 ;;
        --gap-us) need "$@"; GAP_US="$2"; shift 2 ;;
        --build-dir) need "$@"; BUILD_DIR_ARG="$2"; shift 2 ;;
        --gate) need "$@"; GATE="$2"; shift 2 ;;
        --wait-min) need "$@"; WAIT_MIN="$2"; shift 2 ;;
        --expect-governor) need "$@"; EXPECT_GOVERNOR="$2"; shift 2 ;;
        --warmup) need "$@"; WARMUP="$2"; shift 2 ;;
        --allow-dirty) ALLOW_DIRTY=true; shift ;;
        --only) need "$@"; ONLY="$2"; SMOKE=true; shift 2 ;;
        --smoke) SMOKE=true; shift ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1" >&2; usage ;;
    esac
done

int_in() { [[ "$2" =~ ^[0-9]+$ ]] && [ "$2" -ge "$3" ] && [ "$2" -le "$4" ] || { echo "$1 must be an integer from $3 to $4 (got: '$2')" >&2; exit 1; }; }
int_in --runs "$RUNS" 1 20
# The profiler ignores a name it does not know, and would time nothing for it.
[[ "$STRATEGIES" =~ ^(SCALAR|VECTORIZED|PARALLEL)(,(SCALAR|VECTORIZED|PARALLEL))*$ ]] ||
    { echo "--strategies takes SCALAR, VECTORIZED and PARALLEL, separated by commas (got: '$STRATEGIES')" >&2; exit 1; }
int_in --gap-us "$GAP_US" 0 10000000
int_in --wait-min "$WAIT_MIN" 0 1440
int_in --warmup "$WARMUP" 0 600

OS_NAME="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"
case "$OS_NAME" in linux|darwin) ;; *) echo "Unsupported OS '$OS_NAME' (Windows: capture_dispatcher_profile.ps1)" >&2; exit 1 ;; esac

# macOS: hold the machine awake for the whole capture (display, idle and system sleep).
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

# ── PATHS AND TOOLS ──────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
case "$BUILD_DIR_ARG" in /*) BUILD_DIR="$BUILD_DIR_ARG" ;; *) BUILD_DIR="$PROJECT_ROOT/$BUILD_DIR_ARG" ;; esac
STRATEGY_PROFILE="$BUILD_DIR/tools/strategy_profile"
SYSTEM_INSPECTOR="$BUILD_DIR/tools/system_inspector"
for tool in "$STRATEGY_PROFILE" "$SYSTEM_INSPECTOR"; do
    if [ ! -x "$tool" ]; then
        echo "Required tool not found: $tool" >&2
        echo "Build Release: cmake --build $BUILD_DIR --target strategy_profile system_inspector" >&2
        exit 1
    fi
done
cache_value() { sed -n "s/^$1:[A-Z]*=//p" "$BUILD_DIR/CMakeCache.txt" 2>/dev/null | head -1; }
BUILD_TYPE="$(cache_value CMAKE_BUILD_TYPE)"
if [ "$BUILD_TYPE" != Release ]; then
    echo "Build type is '${BUILD_TYPE:-unset}'; capture from a Release build." >&2; exit 1
fi
CXX_COMPILER="$(cache_value CMAKE_CXX_COMPILER)"
TIER_CAP="$(cache_value LIBSTATS_MAX_SIMD_TIER)"

GOVERNOR="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
if [ -n "$EXPECT_GOVERNOR" ] && [ "$GOVERNOR" != "$EXPECT_GOVERNOR" ]; then
    echo "cpu0 governor is '$GOVERNOR', expected '$EXPECT_GOVERNOR'." >&2; exit 1
fi

# ── TREE STATE ───────────────────────────────────────────────────────────────
BRANCH="$(git -C "$PROJECT_ROOT" branch --show-current)"
GIT_SHA="$(git -C "$PROJECT_ROOT" rev-parse --short HEAD)"
if [ -z "$GIT_SHA" ]; then echo "Cannot read the git state of $PROJECT_ROOT." >&2; exit 1; fi
DIRTY="$(git -C "$PROJECT_ROOT" status --porcelain --untracked-files=no | wc -l | tr -d ' ')"
if [ "$DIRTY" -gt 0 ] && ! $ALLOW_DIRTY; then
    echo "The tree has $DIRTY uncommitted tracked change(s); the bundle would not match a commit. Commit, or pass --allow-dirty." >&2
    exit 1
fi
# File times, not commit times: committing after a build does not make the build stale, a pull does.
NEWER="$(cd "$PROJECT_ROOT" && find src include tools/strategy_profile.cpp tools/tool_utils.h tools/bench/*.h \
    -type f \( -name '*.cpp' -o -name '*.h' -o -name '*.inc' \) -newer "$STRATEGY_PROFILE" | head -1)"
if [ -n "$NEWER" ]; then
    echo "strategy_profile is older than $NEWER: rebuild it (--allow-dirty measures it anyway)." >&2
    $ALLOW_DIRTY || exit 1
fi

STAMP="$(date -u +%Y-%m-%dT%H-%M-%SZ)"
RUN_ID="${STAMP}_${OS_NAME}-${ARCH}_$(echo "$BRANCH" | tr '/' '-')_sha-${GIT_SHA}"
BUNDLE="$BUILD_DIR/profiles/dispatcher/$RUN_ID"
LOG_DIR="$BUNDLE/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run.txt"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
load1() {
    if [ "$OS_NAME" = linux ]; then cut -d' ' -f1 /proc/loadavg
    else sysctl -n vm.loadavg | awk '{print $2}'; fi
}
# Ambient CPU % (100 - idle) over 10 s, all cores.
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
gate_sample() {
    if [ "$GATE_KIND" = load ]; then sleep 10; load1; else cpu_pct; fi
}
below() {  # value, max: the load gate is <=, the cpu gate is <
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
    log "$1 gate did not settle ($GATE) in $WAIT_MIN min: ABORT, an unquiet run is not a record"
    ps -Ao pcpu,comm | sort -rn | head -5 >>"$LOG"
    return 1
}
# The load average and the three busiest processes over 1 s, the profiler and the top sampler
# itself excluded (top reads its own CPU at 13-14% on K, and led every sample).
noise_sample() {
    local top3
    if [ "$OS_NAME" = linux ]; then
        top3="$(top -b -n 2 -d 1 -w 200 | awk '/^top -/{blk++} blk==2 && $1 ~ /^[0-9]+$/ {print $12, $9}' \
            | grep -Ev '^(strategy_prof|top )' | head -3 | paste -sd, -)"
    else
        top3="$(top -l 2 -s 1 -n 6 -o cpu -stats command,cpu | tail -6 | grep -Ev '^(strategy_prof|top )' | head -3 \
            | awk '{print $1, $NF}' | paste -sd, -)"
    fi
    echo "$(date '+%Y-%m-%d %H:%M:%S') load=$(load1) top3: $top3" >>"$1"
}
PROFILE_ARGS=(--gap-us "$GAP_US" --strategies "$STRATEGIES")
$INCLUDE_LARGE && PROFILE_ARGS+=(--large)
[ -n "$ONLY" ] && PROFILE_ARGS+=(--only "$ONLY")

# Bytes added to run N's environment: thirds of a 4 KB page, in steps of 16, so that three runs
# put the stack at three offsets within a page.
env_pad() { echo $(( ($1 - 1) * 1360 % 4096 )); }

# ── CAPTURE ──────────────────────────────────────────────────────────────────
unset LIBSTATS_THREAD_COUNT
RC=0
RUN_STARTS=""
log "==== capture $RUN_ID runs=$RUNS gap_us=$GAP_US large=$INCLUDE_LARGE strategies=$STRATEGIES gate=$GATE dirty=$DIRTY cap=$TIER_CAP smoke=$SMOKE"
log "kernel=$(uname -srm) governor=$GOVERNOR caffeinated=${LIBSTATS_CAPTURE_CAFFEINATED:-no}"
"$SYSTEM_INSPECTOR" --performance >"$LOG_DIR/system_inspector.txt" 2>&1

for (( i = 1; i <= RUNS; i++ )); do
    wait_quiet "run $i" || { RC=2; break; }
    if [ "$WARMUP" -gt 0 ]; then
        "$STRATEGY_PROFILE" --output-csv "$BUNDLE/warmup_discard.csv" "${PROFILE_ARGS[@]}" >/dev/null 2>&1 &
        wpid=$!
        sleep "$WARMUP"
        kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
        rm -f "$BUNDLE/warmup_discard.csv"
        log "run $i warm-up ${WARMUP}s discarded"
    fi
    csv="$BUNDLE/strategy_profile_run$i.csv"
    t0="$(date +%s)"
    RUN_STARTS="${RUN_STARTS:+$RUN_STARTS, }$(date -u +%H:%MZ)"
    pad="$(env_pad "$i")"
    LIBSTATS_CAPTURE_PAD="$(printf '%*s' "$pad" '' | tr ' ' x)" \
        "$STRATEGY_PROFILE" --output-csv "$csv" "${PROFILE_ARGS[@]}" >"$LOG_DIR/strategy_profile_run$i.txt" 2>&1 &
    pid=$!
    log "run $i start load=$(load1) env_pad=$pad"
    next=$(( t0 + 50 ))
    while kill -0 "$pid" 2>/dev/null; do
        sleep 1
        if [ "$(date +%s)" -ge "$next" ] && kill -0 "$pid" 2>/dev/null; then
            noise_sample "$LOG_DIR/noise_run$i.txt"; next=$(( $(date +%s) + 50 ))
        fi
    done
    wait "$pid"; code=$?
    lines=0; [ -f "$csv" ] && lines="$(wc -l <"$csv" | tr -d ' ')"
    log "run $i end exit=$code csv_lines=$lines $(( $(date +%s) - t0 ))s load=$(load1)"
    if [ "$code" -ne 0 ] || [ "$lines" -lt 2 ]; then log "run $i failed: ABORT"; RC=4; break; fi
done
log "==== capture end exit=$RC"
if [ "$RC" -eq 0 ]; then
    # Rule 10: did the runs see one clock? Recorded, not enforced (scripts/check_run_clock.py).
    python3 "$SCRIPT_DIR/check_run_clock.py" --bundle "$BUNDLE" >"$LOG_DIR/clock_check.txt" 2>&1
    log "clock check exit=$? -> logs/clock_check.txt: $(tail -1 "$LOG_DIR/clock_check.txt")"
fi
if [ "$RC" -ne 0 ]; then echo "Partial bundle kept at $BUNDLE; nothing copied to data/." >&2; exit "$RC"; fi

# ── METADATA AND COPY ────────────────────────────────────────────────────────
if [ "$OS_NAME" = darwin ]; then
    CPU_BRAND="$(sysctl -n machdep.cpu.brand_string)"
    PHYS="$(sysctl -n hw.physicalcpu)"; LOGI="$(sysctl -n hw.logicalcpu)"
    OS_DESC="macOS $(sw_vers -productVersion)"
else
    CPU_BRAND="$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
    PHYS="$(lscpu -p=core 2>/dev/null | grep -v '^#' | sort -u | wc -l | tr -d ' ')"; LOGI="$(nproc)"
    OS_DESC="$(uname -sr)"
fi
json() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }
# What the program says it did, not what this script assumes.
TIMING_METHOD="$(sed -n 's/^Timing method: \([^ ]*\).*/\1/p' "$LOG_DIR/strategy_profile_run1.txt" | head -1)"
PLACEMENT="$(sed -n 's/^pin placement (start): //p' "$LOG_DIR/strategy_profile_run1.txt" | head -1)"
cat >"$BUNDLE/metadata.json" <<EOF
{
  "captured_at_utc": "$STAMP",
  "run_id": "$RUN_ID",
  "runs": $RUNS,
  "run_starts_utc": "$RUN_STARTS",
  "git_branch": "$(json "$BRANCH")",
  "git_sha": "$GIT_SHA",
  "tree_dirty": $DIRTY,
  "project_root": "$(json "$PROJECT_ROOT")",
  "build_dir": "$(json "$BUILD_DIR")",
  "build_type": "$BUILD_TYPE",
  "cxx_compiler": "$(json "$CXX_COMPILER")",
  "timing_method": "${TIMING_METHOD:-unknown}",
  "core_placement": "$(json "$PLACEMENT")",
  "gap_us": $GAP_US,
  "include_large": $INCLUDE_LARGE,
  "strategies": "$STRATEGIES",
  "env_pad_bytes": [$(for (( i = 1; i <= RUNS; i++ )); do [ "$i" -gt 1 ] && printf ', '; env_pad "$i" | tr -d '\n'; done)],
  "warmup_s": $WARMUP,
  "quiet_gate": "$GATE, two consecutive 10 s windows",
  "governor": "$GOVERNOR",
  "os": "$(json "$OS_NAME ($OS_DESC)")",
  "arch": "$ARCH",
  "simd_tier_capped": "$TIER_CAP",
  "cpu_brand": "$(json "$CPU_BRAND")",
  "physical_cores": $PHYS,
  "logical_cores": $LOGI
}
EOF
{
    echo "Dispatcher profile bundle"
    echo "========================="
    echo
    echo "Run ID: $RUN_ID"
    echo "Captured at (UTC): $STAMP (script start; runs began $RUN_STARTS)"
    echo
    echo "Files:"
    echo "- metadata.json"
    for (( i = 1; i <= RUNS; i++ )); do echo "- strategy_profile_run$i.csv"; done
    echo "- logs/run.txt                     (gates, warm-ups, run start/end)"
    echo "- logs/clock_check.txt             (scripts/check_run_clock.py: one clock across runs?)"
    echo "- logs/noise_run<i>.txt            (load and the busiest processes, once a minute)"
    echo "- logs/strategy_profile_run<i>.txt (the profiler's console output)"
    echo "- logs/system_inspector.txt"
    echo
    echo "Capture notes:"
    echo "- Written by scripts/capture_dispatcher_profile.sh: $RUNS runs of"
    echo "  \`strategy_profile ${PROFILE_ARGS[*]}\`, each behind the quiet gate in metadata.json"
    echo "  and a ${WARMUP} s discarded warm-up$([ "$OS_NAME" = darwin ] && echo ', under caffeinate')."
    echo "- [Add: machine, compiler, dependencies, quiet record, run-to-run spread.]"
} >"$BUNDLE/manifest.txt"

if $SMOKE; then echo "Smoke run: bundle at $BUNDLE, not copied to data/."; exit 0; fi
TRACKED="$PROJECT_ROOT/data/profiles/dispatcher/$RUN_ID"
cp -R "$BUNDLE" "$TRACKED"
echo "Bundle: $TRACKED"
echo "Next: complete manifest.txt's capture notes, then derive (PLAN.md, step 7 runbook)."
