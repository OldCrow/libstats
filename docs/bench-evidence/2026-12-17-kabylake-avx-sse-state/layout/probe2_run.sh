#!/bin/sh
W=/private/tmp/claude-501/s/608462695527/scratchpad
gate() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk -v l="$l" 'BEGIN{exit !(l < 2.0)}' && return 0; sleep 20; done; }
for r in 1 2 3 4 5 6 7 8; do
  for pad in 0 16; do gate; $W/p2_build-jcc_$pad 0 Weibull:100000:logpdf Beta:8192:cdf | sed "s/^/jcc$pad,spin0,$r,/"; done
  gate; $W/p2_build-jcc_16 1 Beta:8192:cdf Weibull:100000:logpdf | sed "s/^/jcc16,spin1,$r,/"
done
