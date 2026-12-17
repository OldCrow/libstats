#!/bin/sh
cd /Users/wolfman/Development/libstats/.claude/worktrees/workplan-dependency-sync-5fc6c7 || exit 1
W=/private/tmp/claude-501/s/608462695527/scratchpad
b=build-release
gate() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk -v l="$l" 'BEGIN{exit !(l < 2.0)}' && return 0; sleep 20; done; }
for v in l64 jl64; do
  for pad in 0 16 32 48; do
    printf '__asm__(".text\\n.p2align 6\\n.globl _pad_%s\\n_pad_%s:\\n.space %s, 0x90\\n");\n' $pad $pad $((pad+64)) > $W/pad_$pad.cpp
    /usr/bin/c++ -c $W/pad_$pad.cpp -o $W/pad_$pad.o
    /usr/bin/c++ -std=c++20 -O2 -DNDEBUG -Iinclude -I$b/generated -Itools $W/modes.cpp $W/pad_$pad.o $W/cauchy_$v.o $b/libstats.a $b/_deps/corvus-build/libcorvus.a -L/usr/local/lib -lhwy -lhwy_contrib -lpthread -o $W/ay_${v}_$pad -Wl,-u,_pad_$pad || exit 1
    a=$(nm $W/ay_${v}_$pad | grep 'CauchyDistribution14getProbability' | grep -E '3\$_9clE' | awk '{print $1}' | head -1)
    gate; r1=$($W/ay_${v}_$pad none | grep -oE '[0-9]+:[0-9.]+' | tr '\n' ' ')
    gate; r2=$($W/ay_${v}_$pad none | grep -oE '[0-9]+:[0-9.]+' | tr '\n' ' ')
    printf '%-5s pad=%-3s mod64=%2d  %s| %s\n' "$v" "$pad" $((0x$a % 64)) "$r1" "$r2"
  done
done
