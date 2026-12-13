#!/bin/bash
# Runbook part D (dev's PLAN.md, "Prototype sitting — runbook"): the pool_trace matrix, two rounds,
# Linux or macOS. Z runs the same matrix through scripts/windows_quiet_run.ps1 instead.
#
# usage: PROBE=<pool_trace binary> LIB=<build>/libstats.a OUT=<dir> T_LOW=4 T_HIGH=8 MAX_LOAD=<gate> \
#        tools/bench/pool_trace_run.sh
# T_HIGH is the machine's logical CPU count, T_LOW the runbook's <low>. MAX_LOAD is the machine's
# quiet gate on the 1-minute load (I: 0.30). SMOKE=1 runs one short round with no gate.
# Launch detached, screen locked. Writes r1.txt, r2.txt, run.txt and environment.txt into OUT.
set -u
: "${PROBE:?}" "${LIB:?}" "${OUT:?}" "${T_LOW:?}" "${T_HIGH:?}" "${MAX_LOAD:?}"
WAIT_MIN="${WAIT_MIN:-60}"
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
mark "trace start t_low=$T_LOW t_high=$T_HIGH smoke=$SMOKE"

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
one() { # threads row size gaps file
    wait_quiet
    mark "start t=$1 $2 $3 gaps=$4"
    LIBSTATS_THREAD_COUNT=$1 "$PROBE" "$2" "$3" "$4" >>"$5" 2>&1
    mark "end exit=$?"
}

GG=0,250,500,1000,2000,3000,5000,10000,20000
G3=0,2000,20000
[ "$SMOKE" = 1 ] && GG=0,2000
for r in 1 2; do
    f="$OUT/r${r}.txt"
    # (1) a stranded range: every logical CPU against one fewer and against T_LOW
    one "$T_HIGH" GammaCDF 20000 "$GG" "$f"
    one "$T_HIGH" GammaCDF 15000 "$GG" "$f"
    one "$T_LOW" GammaCDF 20000 "$G3" "$f"
    one $((T_HIGH - 1)) GammaCDF 20000 "$G3" "$f"
    # (2) wake-up cost: worker start times on a row whose ranges are 15-20 us of work on K
    for t in $(seq "$T_LOW" "$T_HIGH"); do one "$t" LogNormal 10000 "$G3" "$f"; done
    [ "$SMOKE" = 1 ] && break
done
mark "trace DONE"
