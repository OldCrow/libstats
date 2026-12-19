#!/bin/sh
cd /private/tmp/claude-501/s/608462695527/scratchpad
while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk "BEGIN{exit !($l<2.0)}" && break; echo "gate: load $l"; sleep 30; done
date; sysctl -n vm.loadavg
for rep in 1 2; do for st in 4096 400000 4000000; do for sp in 0 3; do ./clkcell --spinners $sp --steps $st --nogap; done; done; done
date; sysctl -n vm.loadavg; echo DONE
