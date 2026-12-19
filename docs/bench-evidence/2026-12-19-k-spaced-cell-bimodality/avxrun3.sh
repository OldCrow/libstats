#!/bin/sh
S=/private/tmp/claude-501/s/608462695527/scratchpad
O=$S/avx3; mkdir -p $O; cd $S
gate() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk "BEGIN{exit !($l<2.0)}" && break; echo "gate: load $l"; sleep 20; done; }
gate; echo "start $(sysctl -n vm.loadavg)"
for s in 0 1; do for g in 0 2000; do
  ./calldump2 uniform cdf 4096 $g 1500 0 0 $s > $O/uniform_cdf_4096_g${g}_sorted$s.csv 2>/dev/null
  ./calldump2 uniform cdf 4096 $g 1500 100 0 $s > $O/uniform_cdf_4096_g${g}_w100_sorted$s.csv 2>/dev/null
done; done
echo "end $(sysctl -n vm.loadavg)"
