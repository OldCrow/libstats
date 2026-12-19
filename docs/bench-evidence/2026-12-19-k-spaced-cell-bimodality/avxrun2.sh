#!/bin/sh
S=/private/tmp/claude-501/s/608462695527/scratchpad
O=$S/avx2; mkdir -p $O; cd $S
gate() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk "BEGIN{exit !($l<2.0)}" && break; echo "gate: load $l"; sleep 20; done; }
gate; echo "start $(sysctl -n vm.loadavg)"
for c in "gaussian pdf 1024" "uniform cdf 4096"; do
  set -- $c
  for gwt in "2000 0 1" "2000 100 0" "2000 100 1" "2000 300 1" "300 0 0" "500 0 0" "700 0 0" "1000 0 0" "1400 0 0"; do
    set -- $c $gwt
    ./calldump2 $1 $2 $3 $4 1500 $5 $6 > $O/$1_$2_$3_g$4_w$5_t$6.csv 2>/dev/null
  done
done
echo "end $(sysctl -n vm.loadavg)"
