#!/bin/sh
S=/private/tmp/claude-501/s/608462695527/scratchpad
O=$S/avx; mkdir -p $O; cd $S
gate() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk "BEGIN{exit !($l<2.0)}" && break; echo "gate: load $l"; sleep 20; done; }
gate; echo "start $(sysctl -n vm.loadavg)"
for c in "gaussian pdf 1024" "lognormal pdf 512" "cauchy logpdf 1024" "uniform cdf 4096"; do
  set -- $c
  for gw in "2000 0" "2000 30" "200 0" "0 0"; do
    set -- $c $gw
    ./calldump2 $1 $2 $3 $4 3000 $5 > $O/$1_$2_$3_g$4_w$5.csv 2>/dev/null
  done
done
echo "end $(sysctl -n vm.loadavg)"
