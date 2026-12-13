#!/bin/bash
# Step 5 experiment E2, stage 0 (dev's PLAN.md, "What E2 needs built"): does the caller's gain
# after a gap survive a caller that sleeps between calls? sched_probe at the logical thread count,
# Gamma CDF 15,000 and 20,000, rules vec, even, guided and guidedNC, gaps 0, 2 and 20 ms, with
# SCHED_GAP=busy (E1's spinning gap) and SCHED_GAP=sleep (the caller blocks), plus a traced pass
# of guided and guidedNC in each gap mode; two rounds. Linux or macOS; Z runs the same matrix
# through its PowerShell launcher (docs/bench-evidence/<date>-zen4-e2-stage0/, prototype branch).
#
# usage: PROBE=<sched_probe binary> LIB=<build>/libstats.a OUT=<dir> T=<logical CPUs> \
#        MAX_LOAD=<gate> tools/bench/e2_stage0_run.sh
# MAX_LOAD is the quiet gate on the 1-minute load (I: 0.30; K: 2.0). DELAY seconds (default 180)
# pass before the first gate, to lock the screen. SMOKE=1: one short pass, gap 2 ms only, no gate.
# Writes r<k>_<busy|sleep>.csv, trace_r<k>_<busy|sleep>.txt, run.txt and environment.txt in OUT.
set -u
: "${PROBE:?}" "${LIB:?}" "${OUT:?}" "${T:?}" "${MAX_LOAD:?}"
WAIT_MIN="${WAIT_MIN:-60}"
DELAY="${DELAY:-180}"
SMOKE="${SMOKE:-0}"
mkdir -p "$OUT"
RUNLOG="$OUT/run.txt"

if [ "$(uname)" = Darwin ]; then
    load1() { sysctl -n vm.loadavg | awk '{print $2}'; }
    caffeinate -i -m -s -w $$ &
    policy() { pmset -g; }
    sha() { shasum -a 256 "$@"; }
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
fi
mark() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) load=$(load1) $*" | tee -a "$RUNLOG"; }

[ "$PROBE" -nt "$LIB" ] || {
    mark "probe older than its library"
    exit 1
}
{
    echo "head: $(git rev-parse HEAD)"
    sha "$PROBE" "$LIB"
    policy
    uptime
} >"$OUT/environment.txt" 2>&1
mark "e2 stage 0 start t=$T smoke=$SMOKE"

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

S=vec,even,guided,guidedNC
ST=guided,guidedNC
G=0,2000,20000
[ "$SMOKE" = 1 ] && G=2000
one() { # gap mode, file
    wait_quiet
    mark "start gap=$1 $(basename "$2")"
    SCHED_GAP=$1 LIBSTATS_THREAD_COUNT=$T "$PROBE" GammaCDF 15000,20000 "$G" "$S" >>"$2" 2>&1
    mark "end exit=$?"
}
trace() { # gap mode, file
    wait_quiet
    mark "start trace gap=$1"
    SCHED_GAP=$1 SCHED_TRACE=1 LIBSTATS_THREAD_COUNT=$T "$PROBE" GammaCDF 20000 "$G" "$ST" \
        >>"$2" 2>&1
    mark "end exit=$?"
}

[ "$SMOKE" = 1 ] || {
    mark "waiting ${DELAY}s"
    sleep "$DELAY"
}
for r in 1 2; do
    for m in busy sleep; do
        one "$m" "$OUT/r${r}_${m}.csv"
        trace "$m" "$OUT/trace_r${r}_${m}.txt"
    done
    [ "$SMOKE" = 1 ] && break
done
mark "e2 stage 0 DONE"
