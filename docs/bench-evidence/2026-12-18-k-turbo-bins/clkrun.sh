#!/bin/sh
cd /private/tmp/claude-501/s/608462695527/scratchpad
mkdir -p clk
while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk "BEGIN{exit !($l<2.0)}" && break; echo "gate: load $l"; sleep 30; done
date; sysctl -n vm.loadavg
./clkprobe --seconds 60 --out clk/idle_a.csv
for k in 1 2 3 4 5 6 7; do ./clkprobe --seconds 20 --spinners $k; done
./clkprobe --seconds 20 --spinners 1 --duty-ms 5
./clkprobe --seconds 20 --spinners 3 --duty-ms 5
/usr/bin/top -l 62 -s 1 -o cpu -n 10 -stats pid,command,cpu,idlew > clk/top_b.txt &
./clkprobe --seconds 60 --out clk/idle_b.csv
wait
./clkprobe --seconds 60 --out clk/idle_c.csv
date; sysctl -n vm.loadavg; echo DONE
