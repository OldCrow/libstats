#!/bin/sh
cd /Users/wolfman/Development/libstats/.claude/worktrees/workplan-dependency-sync-5fc6c7 || exit 1
W=/private/tmp/claude-501/s/608462695527/scratchpad
gate() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk -v l="$l" 'BEGIN{exit !(l < 2.0)}' && return 0; sleep 20; done; }
for lib in build-release build-jcc; do
  t=$(basename $lib)
  for pad in 0 16 32 48; do
    /usr/bin/c++ -std=c++20 -O2 -DNDEBUG -Iinclude -I$lib/generated -Itools $W/multi.cpp $W/pad_$pad.o $lib/libstats.a $lib/_deps/corvus-build/libcorvus.a -L/usr/local/lib -lhwy -lhwy_contrib -lpthread -o $W/mx_${t}_$pad -Wl,-u,_pad_$pad || exit 1
  done
done
for rep in 1 2; do
  for lib in build-release build-jcc; do
    t=$(basename $lib)
    for pad in 0 16 32 48; do
      gate
      $W/mx_${t}_$pad | sed "s/^/$t,$pad,$rep,/" >> $W/multi_results.csv
    done
  done
done
echo done
