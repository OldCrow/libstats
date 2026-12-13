#!/bin/bash
# Step 5, E2 stage 2 follow-ups on M and K (dev's PLAN.md, "Stage 2 follow-ups"): two experiments
# the stage-2 readings left open, run from one script so both machines produce the same files.
#   wait  SCHED_JOIN_WAIT=spin against yield: a bounded spin keeps the caller's CPU, so the bound
#         can fire on macOS, where a thread that has yielded is not run again until a piece ends
#         (K's and M's stage 2). Schedules vec, guided, guided/F25r, guidedJ, guidedJ/F25r and
#         guidedJ/F50r on Poisson and LogNormal (SIZES; busy gaps 0, 2, 20 ms; sleeping 2, 20 ms),
#         and vec, guided, guidedNC, guidedJ on Gamma CDF 15,000 and 20,000 back to back (K's
#         four-runner state: does a spinning caller delay the workers as a joining one did?) and
#         after sleeping gaps (M's 4.4 ms wait). One wait per process, the order alternating per
#         round; each process followed by a traced pass.
#   ekey  the E-cluster key: the floor suffix E (e.g. guided/F50rE) wakes every helper when the
#         caller starts on an efficiency core and applies the floor otherwise. Each E schedule
#         beside its plain twin and the floor-0 rule, Poisson and LogNormal under busy and
#         sleeping gaps, SCHED_JOIN_WAIT=yield (the stage-2 baseline); a traced pass with
#         SCHED_CPU=1 on Apple silicon. On a machine without efficiency cores the key never fires
#         and the E schedules read as their twins: a control (K).
# Every process SCHED_WAKE=batch, SCHED_JOIN_US=50, behind the quiet gate.
#
# usage: PROBE=<sched_probe> LIB=<build>/libstats.a OUT=<dir> T=<logical CPUs> MAX_LOAD=<gate> \
#        [PART=both|wait|ekey] [ROUNDS=2] [SIZES=...] [DELAY=180] [SMOKE=1] \
#        tools/bench/e2_followup_run.sh
# MAX_LOAD gates on the 1-minute load (K: 2.0); M wraps the script in its ambient-CPU gate as the
# probe's stand-in and sets MAX_LOAD high. DELAY seconds pass before the first gate, to lock the
# screen. SMOKE=1: one short round (4,096 and 15,000, gap 2 ms), no gate. Writes
# r<k>_<busy|sleep|gbusy|gsleep>_<yield|spin>.csv and r<k>_<busy|sleep>_ekey.csv, the matching
# trace_*.txt, run.txt and environment.txt in OUT. About 30 minutes a round for wait and 20 for
# ekey at 8 threads, plus gates. Read the result with tools/bench/e2_followup_analyze.py.
set -u
: "${PROBE:?}" "${LIB:?}" "${OUT:?}" "${T:?}" "${MAX_LOAD:?}"
PART="${PART:-both}"
JOIN_US=50
ROUNDS="${ROUNDS:-2}"
SIZES="${SIZES:-4096,6000,10000,15000,25000}"
GSIZES=15000,20000
G_BUSY=0,2000,20000
G_SLEEP=2000,20000
WAIT_MIN="${WAIT_MIN:-90}"
DELAY="${DELAY:-180}"
SMOKE="${SMOKE:-0}"
case "$PART" in both | wait | ekey) ;; *)
    echo "PART must be both, wait or ekey, not $PART" >&2
    exit 2
    ;;
esac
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

S=vec,guided,guided/F25r,guidedJ,guidedJ/F25r,guidedJ/F50r
ST=vec,guided,guidedJ,guidedJ/F25r
SG=vec,guided,guidedNC,guidedJ
SE=vec,guided,guided/F25r,guided/F25rE,guided/F50r,guided/F50rE
SE="$SE,guidedJ,guidedJ/F25r,guidedJ/F25rE,guidedJ/F50r,guidedJ/F50rE"
STE=vec,guided/F50r,guided/F50rE,guidedJ/F50r,guidedJ/F50rE
[ "$SMOKE" = 1 ] && {
    ROUNDS=1
    SIZES=4096,15000
    GSIZES=15000
    G_BUSY=2000
    G_SLEEP=2000
}
mark "e2 followup start part=$PART t=$T join_us=$JOIN_US sizes=$SIZES rounds=$ROUNDS cpu_tag=$CPU_TAG smoke=$SMOKE"

# probe <gap mode> <wait> <traced 0|1> <cpu tag 0|1> <rows> <sizes> <gaps> <schedules> <file>
probe() {
    wait_quiet
    mark "start gap=$1 wait=$2 trace=$3 cpu=$4 $(basename "$9")"
    SCHED_GAP=$1 SCHED_WAKE=batch SCHED_JOIN_WAIT=$2 SCHED_JOIN_US=$JOIN_US SCHED_TRACE=$3 \
        SCHED_CPU=$4 LIBSTATS_THREAD_COUNT=$T "$PROBE" "$5" "$6" "$7" "$8" >>"$9" 2>&1
    mark "end exit=$?"
}
wait_part() { # round, wait
    local r=$1 w=$2
    probe busy "$w" 0 0 Poisson,LogNormal "$SIZES" "$G_BUSY" "$S" "$OUT/r${r}_busy_${w}.csv"
    probe busy "$w" 1 0 Poisson,LogNormal "$SIZES" "$G_BUSY" "$ST" "$OUT/trace_r${r}_busy_${w}.txt"
    probe sleep "$w" 0 0 Poisson,LogNormal "$SIZES" "$G_SLEEP" "$S" "$OUT/r${r}_sleep_${w}.csv"
    probe sleep "$w" 1 0 Poisson,LogNormal "$SIZES" "$G_SLEEP" "$ST" \
        "$OUT/trace_r${r}_sleep_${w}.txt"
    probe busy "$w" 0 0 GammaCDF "$GSIZES" 0 "$SG" "$OUT/r${r}_gbusy_${w}.csv"
    probe busy "$w" 1 0 GammaCDF "$GSIZES" 0 "$SG" "$OUT/trace_r${r}_gbusy_${w}.txt"
    probe sleep "$w" 0 0 GammaCDF "$GSIZES" "$G_SLEEP" "$SG" "$OUT/r${r}_gsleep_${w}.csv"
    probe sleep "$w" 1 0 GammaCDF "$GSIZES" "$G_SLEEP" "$SG" "$OUT/trace_r${r}_gsleep_${w}.txt"
}
ekey_part() { # round
    local r=$1
    probe busy yield 0 0 Poisson,LogNormal "$SIZES" "$G_BUSY" "$SE" "$OUT/r${r}_busy_ekey.csv"
    probe busy yield 1 "$CPU_TAG" Poisson,LogNormal "$SIZES" "$G_BUSY" "$STE" \
        "$OUT/trace_r${r}_busy_ekey.txt"
    probe sleep yield 0 0 Poisson,LogNormal "$SIZES" "$G_SLEEP" "$SE" "$OUT/r${r}_sleep_ekey.csv"
    probe sleep yield 1 "$CPU_TAG" Poisson,LogNormal "$SIZES" "$G_SLEEP" "$STE" \
        "$OUT/trace_r${r}_sleep_ekey.txt"
}

[ "$SMOKE" = 1 ] || {
    mark "waiting ${DELAY}s"
    sleep "$DELAY"
}
for r in $(seq 1 "$ROUNDS"); do
    if [ "$PART" != ekey ]; then
        if [ $((r % 2)) = 1 ]; then waits="yield spin"; else waits="spin yield"; fi
        for w in $waits; do wait_part "$r" "$w"; done
    fi
    [ "$PART" != wait ] && ekey_part "$r"
done
mark "e2 followup DONE"
