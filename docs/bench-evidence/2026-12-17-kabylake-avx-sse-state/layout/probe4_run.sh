#!/bin/sh
W=/private/tmp/claude-501/s/608462695527/scratchpad
gate() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk -v l="$l" 'BEGIN{exit !(l < 2.0)}' && return 0; sleep 20; done; }
for r in 1 2 3; do
  case $r in 1) order="rel mix jcc";; 2) order="jcc rel mix";; 3) order="mix jcc rel";; esac
  case $r in 1) pads="0 16 32 48";; 2) pads="48 32 16 0";; 3) pads="16 48 0 32";; esac
  for t in $order; do for pad in $pads; do gate; $W/p4_${t}_$pad 0 | sed "s/^/$t,$pad,$r,/"; done; done
done
