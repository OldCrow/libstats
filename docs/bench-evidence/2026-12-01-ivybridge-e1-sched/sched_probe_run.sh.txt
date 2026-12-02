#!/bin/bash
# Step 5 experiment E1 (dev's PLAN.md): sched_probe at T_HIGH, T_HIGH-1 and T_LOW threads, quiet
# and with SPIN busy-looping processes, plus a traced quiet pass at T_HIGH and T_HIGH-1; two
# rounds. Linux or macOS; Z runs the same matrix through scripts/windows_quiet_run.ps1. K's runs:
# docs/bench-evidence/2026-12-01-kabylake-e1-sched/ and .../2026-12-01-kabylake-e1-followup/
# (whose rules this matrix uses).
#
# usage: PROBE=<sched_probe binary> LIB=<build>/libstats.a OUT=<dir> T_LOW=4 T_HIGH=8 \
#        MAX_LOAD=<gate> tools/bench/sched_probe_run.sh
# T_HIGH is the machine's logical CPU count, T_LOW the runbook's <low>. MAX_LOAD is the quiet
# gate on the 1-minute load (I: 0.30). SPIN (default 2) busy loops run through each round's
# loaded half; the gate is checked before they start, not while they run. DELAY seconds (default
# 180) pass before the first gate, to lock the screen. SMOKE=1: one short pass, no gate.
# Writes r<k>_t<T>_quiet.csv, r<k>_t<T>_spin<SPIN>.csv, trace_r<k>_t<T>.txt, run.txt and
# environment.txt into OUT.
set -u
: "${PROBE:?}" "${LIB:?}" "${OUT:?}" "${T_LOW:?}" "${T_HIGH:?}" "${MAX_LOAD:?}"
WAIT_MIN="${WAIT_MIN:-60}"
DELAY="${DELAY:-180}"
SPIN_N="${SPIN:-2}"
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
mark "e1 start t_low=$T_LOW t_high=$T_HIGH spin=$SPIN_N smoke=$SMOKE"

SPIN_PIDS=()
spin_start() {
    local _
    for _ in $(seq 1 "$SPIN_N"); do
        sh -c 'while :; do :; done' &
        SPIN_PIDS+=($!)
    done
    mark "spinners ${SPIN_PIDS[*]}"
}
spin_stop() {
    [ -n "${SPIN_PIDS[*]-}" ] || return 0
    kill "${SPIN_PIDS[@]}" 2>/dev/null
    wait "${SPIN_PIDS[@]}" 2>/dev/null
    SPIN_PIDS=()
    mark "spinners stopped"
}
trap 'spin_stop' EXIT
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

S=vec,even,ranges2,claim4,claim16,claim16NC,guided,guidedNC
ST=claim4,claim16,claim16NC,guided,guidedNC
G=0,2000,20000
[ "$SMOKE" = 1 ] && G=0
one() { # threads file
    mark "start t=$1 $(basename "$2")"
    {
        LIBSTATS_THREAD_COUNT=$1 "$PROBE" GammaCDF 15000,20000 "$G" "$S"
        LIBSTATS_THREAD_COUNT=$1 "$PROBE" LogNormal,Poisson 10000 "$G" "$S"
    } >>"$2" 2>&1
    mark "end exit=$?"
}
trace() { # threads file
    mark "start trace t=$1"
    {
        SCHED_TRACE=1 LIBSTATS_THREAD_COUNT=$1 "$PROBE" GammaCDF 20000 "$G" "$ST"
        SCHED_TRACE=1 LIBSTATS_THREAD_COUNT=$1 "$PROBE" LogNormal 10000 "$G" "$ST"
    } >>"$2" 2>&1
    mark "end exit=$?"
}

[ "$SMOKE" = 1 ] || {
    mark "waiting ${DELAY}s"
    sleep "$DELAY"
}
TS="$T_HIGH $((T_HIGH - 1)) $T_LOW"
for r in 1 2; do
    for t in $TS; do
        wait_quiet
        one "$t" "$OUT/r${r}_t${t}_quiet.csv"
        [ "$SMOKE" = 1 ] && break
    done
    for t in $T_HIGH $((T_HIGH - 1)); do
        wait_quiet
        trace "$t" "$OUT/trace_r${r}_t${t}.txt"
        [ "$SMOKE" = 1 ] && break
    done
    wait_quiet
    spin_start
    for t in $TS; do
        one "$t" "$OUT/r${r}_t${t}_spin${SPIN_N}.csv"
        [ "$SMOKE" = 1 ] && break
    done
    spin_stop
    [ "$SMOKE" = 1 ] && break
done
mark "e1 DONE"
