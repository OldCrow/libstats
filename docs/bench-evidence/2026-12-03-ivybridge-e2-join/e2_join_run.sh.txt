#!/bin/bash
# Step 5, E2 stage 2 (dev's PLAN.md): the caller joining after its first helper has started
# (guidedJ) against the caller joining at once (guided) and not joining (guidedNC). sched_probe,
# Gamma CDF, rules vec, even, guided, guidedNC and guidedJ, under SCHED_WAKE=loop and batch in one
# sitting; four rounds, the wake order alternating per round; each wake followed by a traced pass
# of guided, guidedNC and guidedJ. Linux or macOS; Z runs the same matrix through its launcher.
# K's record: docs/bench-evidence/2026-12-04-kabylake-e2-join/ (gap 0 only).
#
# usage: PROBE=<sched_probe binary> LIB=<build>/libstats.a OUT=<dir> T=<logical CPUs> \
#        MAX_LOAD=<gate> [G=<gaps us>] tools/bench/e2_join_run.sh
# G (default 0) is the busy gaps, comma-separated; I runs G=0,2000,20000, where its caller's gain
# lives. SIZES (default 15000,20000), ROUNDS (default 4). MAX_LOAD is the quiet gate on the
# 1-minute load (I: 0.30; K: 2.0). DELAY seconds (default 180) pass before the first gate, to
# lock the screen. SMOKE=1: one short round, no gate.
# Writes r<k>_<loop|batch>.csv, trace_r<k>_<loop|batch>.txt, run.txt and environment.txt in OUT.
set -u
: "${PROBE:?}" "${LIB:?}" "${OUT:?}" "${T:?}" "${MAX_LOAD:?}"
G="${G:-0}"
SIZES="${SIZES:-15000,20000}"
ROUNDS="${ROUNDS:-4}"
WAIT_MIN="${WAIT_MIN:-90}"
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
mark "e2 join start t=$T gaps=$G sizes=$SIZES rounds=$ROUNDS smoke=$SMOKE"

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

S=vec,even,guided,guidedNC,guidedJ
ST=guided,guidedNC,guidedJ
[ "$SMOKE" = 1 ] && {
    ROUNDS=1
    SIZES=15000
}
one() { # wake, file
    wait_quiet
    mark "start wake=$1 $(basename "$2")"
    SCHED_WAKE=$1 LIBSTATS_THREAD_COUNT=$T "$PROBE" GammaCDF "$SIZES" "$G" "$S" >>"$2" 2>&1
    mark "end exit=$?"
}
trace() { # wake, file
    wait_quiet
    mark "start trace wake=$1"
    SCHED_WAKE=$1 SCHED_TRACE=1 LIBSTATS_THREAD_COUNT=$T "$PROBE" GammaCDF "$SIZES" "$G" "$ST" \
        >>"$2" 2>&1
    mark "end exit=$?"
}

[ "$SMOKE" = 1 ] || {
    mark "waiting ${DELAY}s"
    sleep "$DELAY"
}
for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) = 1 ]; then order="loop batch"; else order="batch loop"; fi
    for w in $order; do
        one "$w" "$OUT/r${r}_${w}.csv"
        trace "$w" "$OUT/trace_r${r}_${w}.txt"
    done
done
mark "e2 join DONE"
