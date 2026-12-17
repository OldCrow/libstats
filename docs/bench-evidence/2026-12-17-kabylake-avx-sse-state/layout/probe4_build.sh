#!/bin/sh
cd /Users/wolfman/Development/libstats/.claude/worktrees/workplan-dependency-sync-5fc6c7 || exit 1
W=/private/tmp/claude-501/s/608462695527/scratchpad
# rel: Release libstats + Release corvus; mix: Release libstats + padded corvus; jcc: both padded
for combo in rel:build-release:build-release mix:build-release:build-jcc jcc:build-jcc:build-jcc; do
  t=${combo%%:*}; rest=${combo#*:}; ls=${rest%%:*}; cv=${rest#*:}
  for pad in 0 16 32 48; do
    /usr/bin/c++ -std=c++20 -O2 -DNDEBUG -Iinclude -I$ls/generated -Itools $W/probe4.cpp $W/pad_$pad.o $ls/libstats.a $cv/_deps/corvus-build/libcorvus.a -L/usr/local/lib -lhwy -lhwy_contrib -lpthread -o $W/p4_${t}_$pad -Wl,-u,_pad_$pad || exit 1
  done
done
echo built
