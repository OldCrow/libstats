#!/bin/sh
W=/private/tmp/claude-501/s/608462695527/scratchpad
gate() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk -v l="$l" 'BEGIN{exit !(l < 2.0)}' && return 0; sleep 20; done; }
for r in 1 2 3 4 5 6; do for s in 0 3; do [ $s = 0 ] && gate; $W/probe3 $s | sed "s/^/spin$s,$r,/"; done; done
