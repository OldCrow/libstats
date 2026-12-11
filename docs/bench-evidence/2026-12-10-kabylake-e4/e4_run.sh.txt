#!/bin/bash
# Step 5, E4, the quiet measurement (dev's PLAN.md, "E4 runbook" under E4): the rule as it ships,
# at the default thread count (LIBSTATS_THREAD_COUNT unset). Linux or macOS; Z runs the same
# matrix through tools/bench/e4_z.ps1. Two rounds; per round, each line one process behind the
# quiet gate, the second round in reverse order:
#   batch_gap_bench --dist $D --sizes $S --gaps 0,2000,20000        > r<k>_gap_busy.csv
#   batch_gap_bench --sleep --dist $D --sizes $S --gaps 2000,20000  > r<k>_gap_sleep.csv
#   pool_trace GammaCDF 20000 0,2000,20000                          > r<k>_trace_gamma20000.csv
#   pool_trace GammaCDF 15000 0,2000,20000                          > r<k>_trace_gamma15000.csv
#   pool_trace LogNormal 10000 0,2000,20000                         > r<k>_trace_lognormal10000.csv
# with D = Poisson,LogNormal,GammaCDF and S = 4096,10000,15000,25000,50000,100000,200000.
#
# usage: GAP=<batch_gap_bench> TRACE=<pool_trace> LIB=<build>/libstats.a OUT=<dir> \
#        MAX_LOAD=<gate> tools/bench/e4_run.sh
# Build both binaries after the library, with its flags, as the probe is; the script stops if
# either is older than LIB. MAX_LOAD is the quiet gate on the 1-minute load (I: 0.30; K: 2.0);
# M wraps the script in its ambient-CPU gate and sets MAX_LOAD high. ROUNDS (default 2). DELAY
# seconds (default 180) pass before the first gate, to lock the screen. SMOKE=1: one round, sizes
# 4,096 and 25,000, busy gap 0, sleeping gap 2 ms, traces at gap 0, no gate, no delay. The clock
# policy is recorded at the start (environment.txt) and the end (policy_after.txt): on I both must
# read schedutil. About 15 minutes a round plus gates [estimate]. Writes the CSVs, run.txt,
# environment.txt and policy_after.txt in OUT. Read the result with tools/bench/e4_analyze.py.
set -u
: "${GAP:?}" "${TRACE:?}" "${LIB:?}" "${OUT:?}" "${MAX_LOAD:?}"
ROUNDS="${ROUNDS:-2}"
WAIT_MIN="${WAIT_MIN:-90}"
DELAY="${DELAY:-180}"
SMOKE="${SMOKE:-0}"
D=Poisson,LogNormal,GammaCDF
S=4096,10000,15000,25000,50000,100000,200000
G_BUSY=0,2000,20000
G_SLEEP=2000,20000
G_TRACE=0,2000,20000
[ "$SMOKE" = 1 ] && {
    ROUNDS=1
    S=4096,25000
    G_BUSY=0
    G_SLEEP=2000
    G_TRACE=0
}
mkdir -p "$OUT"
RUNLOG="$OUT/run.txt"
unset LIBSTATS_THREAD_COUNT # the default is what ships

if [ "$(uname)" = Darwin ]; then
    load1() { sysctl -n vm.loadavg | awk '{print $2}'; }
    caffeinate -i -m -s -w $$ &
    policy() { pmset -g; }
    sha() { shasum -a 256 "$@"; }
    cpus() { sysctl -n hw.logicalcpu; }
else
    load1() { awk '{print $1}' /proc/loadavg; }
    policy() {
        for f in /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver \
            /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor \
            /sys/devices/system/cpu/intel_pstate/status; do
            [ -r "$f" ] && echo "$f: $(cat "$f")"
        done
    }
    sha() { sha256sum "$@"; }
    cpus() { nproc; }
fi
mark() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) load=$(load1) $*" | tee -a "$RUNLOG"; }

for b in "$GAP" "$TRACE"; do
    [ "$b" -nt "$LIB" ] || {
        mark "$(basename "$b") older than its library"
        exit 1
    }
done
{
    echo "head: $(git rev-parse HEAD)"
    sha "$GAP" "$TRACE" "$LIB"
    echo "logical CPUs: $(cpus); LIBSTATS_THREAD_COUNT unset"
    policy
    uptime
} >"$OUT/environment.txt" 2>&1

wait_quiet() {
    [ "$SMOKE" = 1 ] && return 0
    local _
    for _ in $(seq 1 $((WAIT_MIN * 4))); do
        awk -v l="$(load1)" -v m="$MAX_LOAD" 'BEGIN { exit !(l < m) }' && return 0
        sleep 15
    done
    mark "load did not settle in $WAIT_MIN min"
    mark "ABORT: an unquiet run is not a record"
    exit 2
}

# one <file suffix> <binary> <args...>: one process behind the gate, appended to r<round>_<suffix>
one() {
    local file="$OUT/r${ROUND}_$1" bin=$2
    shift 2
    wait_quiet
    mark "start $(basename "$file")"
    mark "  args: LIBSTATS_THREAD_COUNT=unset $(basename "$bin") $*"
    "$bin" "$@" >>"$file" 2>&1
    mark "end exit=$?"
}
line() { # line <1-5>
    case $1 in
        1) one gap_busy.csv "$GAP" --dist "$D" --sizes "$S" --gaps "$G_BUSY" ;;
        2) one gap_sleep.csv "$GAP" --sleep --dist "$D" --sizes "$S" --gaps "$G_SLEEP" ;;
        3) one trace_gamma20000.csv "$TRACE" GammaCDF 20000 "$G_TRACE" ;;
        4) one trace_gamma15000.csv "$TRACE" GammaCDF 15000 "$G_TRACE" ;;
        5) one trace_lognormal10000.csv "$TRACE" LogNormal 10000 "$G_TRACE" ;;
    esac
}

mark "e4 start sizes=$S busy=$G_BUSY sleep=$G_SLEEP trace=$G_TRACE rounds=$ROUNDS smoke=$SMOKE max_load=$MAX_LOAD"
[ "$SMOKE" = 1 ] || {
    mark "waiting ${DELAY}s"
    sleep "$DELAY"
}
for ROUND in $(seq 1 "$ROUNDS"); do
    if [ $((ROUND % 2)) = 1 ]; then order="1 2 3 4 5"; else order="5 4 3 2 1"; fi
    for l in $order; do line "$l"; done
done
policy >"$OUT/policy_after.txt" 2>&1
mark "e4 DONE"
