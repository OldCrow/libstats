#!/bin/bash
# Step 5, E2 stage 2, the floor rules (dev's PLAN.md, "Stage 2, the floor rules" and "Stage 2 —
# where it stands and what each machine needs"). sched_probe with the late join's bounded wait as
# it would ship (SCHED_WAKE=batch, SCHED_JOIN_WAIT=yield, SCHED_JOIN_US=50), rules vec and guided,
# guidedNC and guidedJ, each at floor 0 and at floors 10, 25, 50 and 100 us under the row's cost
# (/F<us>r) and the tier's (/F<us>t); 28 schedules per cell. Per round, each process behind the
# quiet gate:
#   cheap_busy   Poisson and LogNormal, SIZES, busy gaps 0, 2 and 20 ms
#   cheap_sleep  the same rows and sizes, sleeping gaps 2 and 20 ms
#   gamma_sleep  Gamma CDF 15,000 and 20,000, sleeping gaps 2 and 20 ms
# then, with JOIN_ALT set, the same three with SCHED_JOIN_US=JOIN_ALT and only vec and guidedJ's
# nine schedules (the bound's sensitivity; K and I), and a traced pass of vec, guided, guidedNC
# and guidedJ at floor 0 for each of the three (on macOS on Apple silicon with SCHED_CPU=1, which
# tags the cluster a vec call starts on). Rounds alternate the gap modes' order. Linux or macOS;
# Z runs the same matrix through tools/bench/e2_floor_z.ps1.
#
# usage: PROBE=<sched_probe binary> LIB=<build>/libstats.a OUT=<dir> T=<logical CPUs> \
#        MAX_LOAD=<gate> [JOIN_ALT=<us>] tools/bench/e2_floor_run.sh
# K and I: JOIN_ALT=100. MAX_LOAD is the quiet gate on the 1-minute load (I: 0.30; K: 2.0); M
# wraps the script in its ambient-CPU gate and sets MAX_LOAD high. ROUNDS (default 2), SIZES
# (default 4096,6000,10000,15000,25000). DELAY seconds (default 180) pass before the first gate,
# to lock the screen. SMOKE=1: one short round (4,096 and 15,000, gap 2 ms), no gate.
# About 45 minutes a round at 8 threads, 60 with JOIN_ALT (each cell 28 schedules of about
# 1.4 s). Writes r<k>_<busy|sleep>_<cheap|gamma>[_j<us>].csv,
# trace_r<k>_<busy|sleep>_<cheap|gamma>.txt, run.txt and environment.txt in OUT. Read the result
# with tools/bench/e2_floor_analyze.py.
set -u
: "${PROBE:?}" "${LIB:?}" "${OUT:?}" "${T:?}" "${MAX_LOAD:?}"
JOIN_US=50
JOIN_ALT="${JOIN_ALT:-}"
ROUNDS="${ROUNDS:-2}"
SIZES="${SIZES:-4096,6000,10000,15000,25000}"
GSIZES=15000,20000
G_BUSY=0,2000,20000
G_SLEEP=2000,20000
WAIT_MIN="${WAIT_MIN:-90}"
DELAY="${DELAY:-180}"
SMOKE="${SMOKE:-0}"
mkdir -p "$OUT"
RUNLOG="$OUT/run.txt"

CPU_TAG=0
if [ "$(uname)" = Darwin ]; then
    load1() { sysctl -n vm.loadavg | awk '{print $2}'; }
    caffeinate -i -m -s -w $$ &
    policy() { pmset -g; }
    sha() { shasum -a 256 "$@"; }
    [ "$(uname -m)" = arm64 ] && CPU_TAG=1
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

floors() { # rule: the rule at floor 0, then at each floor under the row's and the tier's cost
    local s=$1 f c
    for f in 10 25 50 100; do
        for c in r t; do s="$s,$1/F$f$c"; done
    done
    echo "$s"
}
S="vec,$(floors guided),$(floors guidedNC),$(floors guidedJ)"
SJ="vec,$(floors guidedJ)"
ST=vec,guided,guidedNC,guidedJ
[ "$SMOKE" = 1 ] && {
    ROUNDS=1
    SIZES=4096
    GSIZES=15000
    G_BUSY=2000
    G_SLEEP=2000
}
mark "e2 floor start t=$T join_us=$JOIN_US join_alt=${JOIN_ALT:--} sizes=$SIZES rounds=$ROUNDS cpu_tag=$CPU_TAG smoke=$SMOKE"

# probe <gap mode> <join us> <traced 0|1> <rows> <sizes> <gaps> <schedules> <file>
probe() {
    wait_quiet
    mark "start gap=$1 join_us=$2 trace=$3 $(basename "$8")"
    local cpu=0
    [ "$3" = 1 ] && cpu=$CPU_TAG
    SCHED_GAP=$1 SCHED_WAKE=batch SCHED_JOIN_WAIT=yield SCHED_JOIN_US=$2 SCHED_TRACE=$3 \
        SCHED_CPU=$cpu LIBSTATS_THREAD_COUNT=$T "$PROBE" "$4" "$5" "$6" "$7" >>"$8" 2>&1
    mark "end exit=$?"
}
mode() { # gap mode, round
    local m=$1 r=$2 g
    if [ "$m" = busy ]; then g=$G_BUSY; else g=$G_SLEEP; fi
    probe "$m" $JOIN_US 0 Poisson,LogNormal "$SIZES" "$g" "$S" "$OUT/r${r}_${m}_cheap.csv"
    [ "$m" = sleep ] &&
        probe sleep $JOIN_US 0 GammaCDF "$GSIZES" "$g" "$S" "$OUT/r${r}_sleep_gamma.csv"
    if [ -n "$JOIN_ALT" ]; then
        probe "$m" "$JOIN_ALT" 0 Poisson,LogNormal "$SIZES" "$g" "$SJ" \
            "$OUT/r${r}_${m}_cheap_j${JOIN_ALT}.csv"
        [ "$m" = sleep ] && probe sleep "$JOIN_ALT" 0 GammaCDF "$GSIZES" "$g" "$SJ" \
            "$OUT/r${r}_sleep_gamma_j${JOIN_ALT}.csv"
    fi
    probe "$m" $JOIN_US 1 Poisson,LogNormal "$SIZES" "$g" "$ST" "$OUT/trace_r${r}_${m}_cheap.txt"
    [ "$m" = sleep ] &&
        probe sleep $JOIN_US 1 GammaCDF "$GSIZES" "$g" "$ST" "$OUT/trace_r${r}_sleep_gamma.txt"
    return 0
}

[ "$SMOKE" = 1 ] || {
    mark "waiting ${DELAY}s"
    sleep "$DELAY"
}
for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) = 1 ]; then order="busy sleep"; else order="sleep busy"; fi
    for m in $order; do mode "$m" "$r"; done
done
mark "e2 floor DONE"
