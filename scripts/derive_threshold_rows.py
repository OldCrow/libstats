#!/usr/bin/env python3
"""Derive dispatch-threshold table rows from the committed R8 bundles (PLAN.md R8, decided 2026-10-14).

One script for every ArchTable, so the rules cannot drift between tables. Per table it reads the
three-run bundle at the final head, the previous capture (the "moved for a code reason" test), the
current table in dispatch_thresholds.h, and for K's tables Z's capped same-tier bundle (direction
check only: Z never supplies a value).

The crossover is analyze_crossovers.py's sustained one with the 1.25x margin (gate (6)(d), user
2026-12-12): PARALLEL x 1.25 <= VECTORIZED at a size and every larger one, read from bundles taken
with `strategy_profile --spaced`. The script refuses the margin on a back-to-back new bundle;
`--margin 1` is the earlier strict rule and reproduces every table derived before v3.0.0's capture.
The previous and Z bundles are read with the same rule, so rules 2 and the direction check compare
like with like.

Per (distribution, operation) row, in order:
  1. KEEP (ok)        the K-method candidate (median of three, or the max when the runs spread > 2x)
                      is within one grid step of the table value.
  2. KEEP (override)  the candidate is within one grid step of the previous capture's candidate: the
                      measurement did not move, so the table value is a standing deliberate override.
                      Its comment is listed for the user to judge stale or not. Not applied when the
                      table value is below the fork value (PARALLEL does not fork there, so such a value
                      was never a measured crossover), nor to rows in DROP_OVERRIDE (user's decisions,
                      with the evidence recorded). Rows in KEEP_ROW keep the table value by the user's
                      judgment against the rules, with the evidence recorded. Rows in TAKE_CANDIDATE
                      take the candidate although rule 1 would keep them (one grid step away), where
                      the loaded A/B agrees with the quiet captures; evidence recorded. Rows in
                      BENCH_CROSSOVER take the value given (the fork value, where the profile's
                      candidate was only the max of a > 2x spread and the loaded A/B shows PARALLEL
                      ahead at the fork value in every pass of several quiet rounds); evidence recorded.
  3. SKIP (spread)    the three runs spread more than 2x and the maximum (the conservative pick) is
                      within one grid step of the table: too noisy to change. If the maximum still
                      clears the table by more than a grid step, the maximum is the candidate.
  4. CHANGE (fork)    the candidate is at or below the table's fork zone: not a measured crossover,
                      PARALLEL wins as soon as it forks. Encode the fork value; KEEP if the table
                      already holds it.
  5. CHANGE           otherwise, encode the candidate.
For kAvx2 and kAvx, each CHANGE row reports whether Z's capped same-tier candidate moves in the same
direction relative to the table (earlier, later, NEVER); rows where Z disagrees are flagged.

v3.0.0 (step 7, user 2026-12-16): TABLES are the four spaced bundles, and rule 2 and the four decision
sets (DROP_OVERRIDE, KEEP_ROW, TAKE_CANDIDATE, BENCH_CROSSOVER) do not apply: their evidence is from
back-to-back captures before #320, at margin 1, with the polling pool. Every row that moves goes to the
spaced table A/B (scripts/table_ab_run.sh, scripts/table_ab_judge.py). `--legacy` restores the
pre-v3.0.0 configuration (TABLES_PRE_V300, rule 2 and the decision sets); with `--margin 1` it
reproduces the earlier output byte for byte (the self-test).

Usage: derive_threshold_rows.py [--header PATH] [--out DIR] [--tables kNeon,kAvx2,...] [--margin 1.25]
                                [--legacy]
Writes <out>/rows_<table>.txt (every row and its decision), <out>/summary.txt and
<out>/dispatch_thresholds.h.proposed (the header with the CHANGE rows applied, comments untouched).
"""
import argparse, importlib.util, os, re, statistics, sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
PROF = os.path.join(REPO, "data", "profiles", "dispatcher")
HEADER = os.path.join(REPO, "include", "libstats", "core", "dispatch_thresholds.h")

spec = importlib.util.spec_from_file_location("ac", os.path.join(HERE, "analyze_crossovers.py"))
ac = importlib.util.module_from_spec(spec); spec.loader.exec_module(ac)
NEVER, OPS, INF = ac.NEVER, ac.OPS, float("inf")
MARGIN = ac.MARGIN  # set by --margin; every bundle a derivation reads uses the same rule

# table -> (new bundle, previous bundle, fork value to encode, fork zone upper bound, Z direction bundle)
TABLES_PRE_V300 = OrderedDict([
    ("kAvx512", dict(new="2026-11-24T07-53-40Z_windows-x86_64_dev-v3.0.0-corvus-adoption_sha-164cbce",
                     prev="2026-10-14T02-41-05Z_windows-x86_64_dev-v2.4.2_sha-df78931",
                     fork=8192, fork_zone=8192, confirm=None, machine="Z (Zen 4, clang-cl)")),
    ("kAvx2",   dict(new="2026-10-13T13-11-55Z_darwin-x86_64_dev-v2.4.2_sha-d1adc95",
                     prev="2026-10-05T01-50-52Z_darwin-x86_64_dev-v2.4.2_sha-6f86996",
                     fork=4096, fork_zone=6144,
                     confirm="2026-10-14T03-05-23Z_windows-x86_64_dev-v2.4.2_sha-df78931",
                     machine="K (Kaby Lake, AppleClang 15)")),
    # kAvx takes the Ivy Bridge machine's native values (user 2026-11-19, #291): the only silicon
    # whose native tier is AVX. prev is the capped Kaby Lake capture the v2.5.0 table came from, so
    # rule 2 keeps only rows this machine measures where that build did. PARALLEL is behind
    # VECTORIZED at 4096 on 37 of 81 rows here, so the fork zone ends at the fork value: a
    # candidate of 6144 is a measured crossover and stays 6144. No Z direction check: Z's capped
    # AVX build has FMA and AVX2 hardware under the cap.
    ("kAvx",    dict(new="2026-11-21T21-09-06Z_linux-x86_64_dev-v3.0.0-corvus-adoption_sha-cfbb992",
                     prev="2026-10-13T13-58-00Z_darwin-x86_64_dev-v2.4.2_sha-d1adc95",
                     fork=4096, fork_zone=4096, confirm=None, date="2026-11-21",
                     head="v3.0.0 corvus-adoption head (code e890dec) from the native bundle",
                     machine="I (Ivy Bridge, GCC 13.3), native AVX")),
    # kNeon at the corvus-adoption head. Only Poisson LogPDF was applied (2026-11-22, by hand): the
    # table_ab A/B refused seven of the eight spread-maximum candidates, and the three kNeon
    # TAKE_CANDIDATE entries that move a value here (Logistic LogPDF, Pareto PDF, Weibull LogPDF)
    # cite 2026-10-14 evidence for the October candidate, so their output is not to be applied
    # (docs/bench-evidence/2026-11-22-m1-neon-threshold-rows/).
    ("kNeon",   dict(new="2026-11-22T17-20-47Z_darwin-arm64_dev-v3.0.0-corvus-adoption_sha-cfbb992",
                     prev="2026-10-14T04-39-37Z_darwin-arm64_dev-v2.4.2_sha-d1adc95",
                     fork=2048, fork_zone=2048, confirm=None, date="2026-11-22",
                     head="v3.0.0 corvus-adoption head (cfbb992) from the native bundle",
                     machine="M (M1, AppleClang 21)")),
])
# v3.0.0: the step 7 spaced bundles (gap 2000 us); prev is each table's previous new (used only for the
# "already overrode" note now that rule 2 is off); kAvx2's direction check is Z's AVX2-capped spaced bundle.
TABLES_V300 = OrderedDict([
    ("kAvx512", dict(new="2026-12-20T11-42-15Z_windows-x86_64_dev-v3.0.0-corvus-adoption_sha-377477cd",
                     prev="2026-12-14T00-34-17Z_windows-x86_64_dev-v3.0.0-corvus-adoption_sha-850e05a",
                     fork=8192, fork_zone=8192, confirm=None, machine="Z (Zen 4, clang-cl)",
                     date="2026-12-16", head="v3.0.0 step 7 head from the spaced bundle (gap 2000 us)",
                     rules="PLAN.md step 7: margin 1.25, no rule 2 or decision sets")),
    ("kAvx2",   dict(new="2026-12-19T19-01-46Z_darwin-x86_64_dev-v3.0.0-corvus-adoption_sha-7a37440",
                     prev="2026-10-13T13-11-55Z_darwin-x86_64_dev-v2.4.2_sha-d1adc95",
                     fork=4096, fork_zone=6144,
                     confirm="2026-12-14T03-38-09Z_windows-x86_64_dev-v3.0.0-corvus-adoption_sha-850e05a",
                     machine="K (Kaby Lake, AppleClang 15)",
                     date="2026-12-16", head="v3.0.0 step 7 head from the spaced bundle (gap 2000 us)",
                     rules="PLAN.md step 7: margin 1.25, no rule 2 or decision sets")),
    ("kAvx",    dict(new="2026-12-19T04-26-44Z_linux-x86_64_dev-v3.0.0-corvus-adoption_sha-ee154c8",
                     prev="2026-11-21T21-09-06Z_linux-x86_64_dev-v3.0.0-corvus-adoption_sha-cfbb992",
                     fork=4096, fork_zone=4096, confirm=None, machine="I (Ivy Bridge, GCC 13.3), native AVX",
                     date="2026-12-16", head="v3.0.0 step 7 head from the spaced bundle (gap 2000 us)",
                     rules="PLAN.md step 7: margin 1.25, no rule 2 or decision sets")),
    ("kNeon",   dict(new="2026-12-19T19-21-10Z_darwin-arm64_dev-v3.0.0-corvus-adoption_sha-7a37440",
                     prev="2026-11-22T17-20-47Z_darwin-arm64_dev-v3.0.0-corvus-adoption_sha-cfbb992",
                     fork=2048, fork_zone=2048, confirm=None, machine="M (M1, AppleClang 21)",
                     date="2026-12-16", head="v3.0.0 step 7 head from the spaced bundle (gap 2000 us)",
                     rules="PLAN.md step 7: margin 1.25, no rule 2 or decision sets")),
])
TABLES = TABLES_V300
LEGACY = False  # --legacy: TABLES_PRE_V300, rule 2 and the decision sets (pre-v3.0.0 behaviour)

NAME_MAP = {"negbinomial": "negativebinomial"}  # CSV name -> header row name, after norm()
# The four decision sets below hold pre-v3.0.0 evidence and apply only under --legacy.
# Rows exempted from rule 2 (KEEP override) by the user's decision, with the reason recorded.
DROP_OVERRIDE = {
    ("kNeon", "VonMises", "PDF"): "user 2026-10-14: the 100k override argued from the pre-#111 CDF; 25k measured 2026-10-05 and 2026-10-14; AUTO 1.4x behind PARALLEL at 1e5 (AB_RESULTS)",
    ("kNeon", "VonMises", "LogPDF"): "user 2026-10-14: the 500k override argued from the pre-#111 CDF; 25k measured 2026-10-05 and 2026-10-14; AUTO 2.8-3x behind PARALLEL at 1e5 (AB_RESULTS)",
    ("kNeon", "Gaussian", "CDF"): "table_ab ABAB 2026-10-14: PARALLEL beats VECTORIZED 1.25x at 10k, 2.1x at 25k, 4.7x at 500k under both tables; candidate 10k measured three times",
    ("kNeon", "Discrete", "CDF"): "table_ab ABAB 2026-10-14: AUTO 1.7-3.7x behind PARALLEL at 100k-500k under both tables; candidate 75k measured three times",
    ("kNeon", "Exponential", "PDF"): "table_ab ABAB 2026-10-14: at 25k-50k VECTORIZED (1.6 ns) beats PARALLEL in every pass, so the 25k row is early; candidate 75k measured three times",
    ("kNeon", "Gumbel", "PDF"): "table_ab ABAB 2026-10-14: AUTO 1.45x behind PARALLEL at 50k under both tables; candidate 25k measured three times",
    ("kNeon", "FisherF", "PDF"): "table_ab ABAB 2026-10-14: PARALLEL 1.52x ahead at 4096 under both tables; the 8192 row has disagreed with the 2048 measurement since 2026-10-05",
    ("kAvx512", "Binomial", "LogPDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.35x VECTORIZED from 8192; AUTO 2.8-4.3x behind from 8192 to 500k under both tables; candidate 8192 three times (Bernoulli LogPDF dispatches here)",
    ("kAvx512", "NegBinomial", "PDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.34x from 8192; AUTO 3-4.3x behind from 8192 to 500k under both tables; candidate 6144 (Geometric PDF dispatches here)",
    ("kAvx512", "NegBinomial", "LogPDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.34x from 8192; AUTO 3-4.2x behind from 8192 to 500k under both tables; candidate 8192 three times (Geometric LogPDF dispatches here)",
    ("kAvx512", "StudentT", "CDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.33x from 8192; AUTO 2.9-4.25x behind from 8192 to 500k under both tables; candidate 6144",
    ("kAvx512", "Cauchy", "CDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.65x at 8192, 0.27x from 50k; AUTO 1.5-4.2x behind from 8192 under both tables; candidate 25k",
    ("kAvx512", "Beta", "LogPDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.72x at 8192, 0.51x at 25k, 0.18x at 500k; AUTO 1.9-6.2x behind from 25k under both tables; candidate 25k three times",
    ("kAvx512", "Pareto", "CDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.57x at 8192, 0.25x from 200k; AUTO 1.5-3.9x behind from 8192 under both tables; candidate 25k (max of a 4x spread)",
    ("kAvx512", "Rayleigh", "CDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.65x at 25k, 0.27x from 100k; AUTO 1.55-3.9x behind from 25k to 200k under both tables; candidate 25k three times",
    ("kAvx512", "Exponential", "CDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.75x at 25k, 0.37x from 100k; AUTO 1.3-2.9x behind from 25k to 200k under both tables; candidate 25k three times",
    ("kAvx512", "VonMises", "CDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.35x from 8192; AUTO 2.3-2.8x behind at 8192-10k under both tables; candidate 8192",
    ("kAvx512", "Gaussian", "CDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): PARALLEL 0.56x from 8192; AUTO 1.6-1.8x behind at 8192-10k under both tables; candidate 8192",
    ("kAvx512", "Bernoulli", "PDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): pass-through row (dispatch runs under Binomial's); kept consistent with Binomial PDF 8192; candidate 6144",
    ("kAvx512", "Bernoulli", "LogPDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): pass-through row (dispatch runs under Binomial's); AUTO 1.6-4.1x behind from 8192 with Binomial LogPDF at NEVER; candidate 4096",
    ("kAvx512", "Geometric", "PDF"): "table_ab ABAB 2026-10-15 on Z (quiet, boost): dispatches under NegBinomial's row (identical gaps, 2.7-4.2x from 8192 under both tables); kept consistent with NegBinomial PDF 8192; candidate 8192",
    ("kAvx2", "Uniform", "CDF"): "user 2026-10-15 (K): table_ab ABAB 2026-10-15 on K (quiet, load < 2.0): PARALLEL 0.45-0.65x VECTORIZED from 25k, AUTO 1.5-3.6x behind at 25k-500k under both tables; candidate 25k three times",
    ("kAvx2", "Exponential", "PDF"): "user 2026-10-15 (K): table_ab ABAB 2026-10-15 on K (quiet, load < 2.0): AUTO 1.7-2.2x behind PARALLEL at 50k-100k under both tables; candidate 50k three times",
    ("kAvx2", "Exponential", "CDF"): "user 2026-10-15 (K): table_ab ABAB 2026-10-15 on K (quiet, load < 2.0): AUTO 1.3-2.3x behind PARALLEL at 25k-50k under both tables; the value is BENCH_CROSSOVER's (the rule's 8192 loses)",
    ("kAvx2", "Gaussian", "LogPDF"): "user 2026-10-15 (K): table_ab ABAB 2026-10-15 on K (quiet, load < 2.0): with the 20k override AUTO goes multi-threaded at 25k where VECTORIZED is 1.9x faster; PARALLEL 2.2x behind at 50k, even at 100k, 0.51x at 200k; candidate 150k three times",
}
# Rows kept at their table value by the user's judgment although the rules would change them.
KEEP_ROW = {
    ("kNeon", "Exponential", "CDF"): "user 2026-10-14: the quiet profile's 8192 is marginal for a 2.5 ns/element kernel; on the loaded machine PARALLEL at 8192-10k loses 1.6-2x to VECTORIZED and only matches it at 25k (table_ab ABAB); 25k kept",
    ("kNeon", "Rayleigh", "CDF"): "user 2026-10-14: as Exponential CDF; PARALLEL at 8192 loses 1.8x, wins at 25k (table_ab ABAB); 25k kept",
    ("kAvx", "Rayleigh", "CDF"): "user 2026-11-21 (I): table_ab ABAB 2026-11-21 on I (loaded, two passes per table; docs/bench-evidence/2026-11-21-ivybridge-threshold-rows/): PARALLEL 0.95-1.12x VECTORIZED at 4096 (median 1.01), no gain from the fork value; 8192 kept",
    ("kAvx", "InverseGamma", "PDF"): "user 2026-11-21 (I): table_ab ABAB 2026-11-21 on I (loaded, two passes per table; docs/bench-evidence/2026-11-21-ivybridge-threshold-rows/): PARALLEL 1.02-1.05x VECTORIZED at 8192, 0.99 at 10k, 0.86-0.94 at 25k-100k (the serial fixup loop bounds the gain), and AUTO reads 1.7x slower than either forced strategy wherever it goes multi-threaded; 200k kept",
    ("kAvx", "InverseGamma", "LogPDF"): "user 2026-11-21 (I): table_ab ABAB 2026-11-21 on I (loaded, two passes per table; docs/bench-evidence/2026-11-21-ivybridge-threshold-rows/): PARALLEL 1.07-1.14x slower than VECTORIZED at 8192 and 10k; 25k kept",
}
# Rows within one grid step of the table (rule 1 would keep them) where the user takes the candidate: the
# quiet captures and the loaded A/B agree on the direction at that size.
TAKE_CANDIDATE = {
    ("kNeon", "Gamma", "CDF"): "user 2026-10-14: candidate 2048 in both captures; table_ab round 3: PARALLEL 1.5-1.7x ahead at 2048 in both passes (ChiSquared and Erlang CDF follow this row)",
    ("kNeon", "Beta", "CDF"): "user 2026-10-14: candidate 2048 three times in both captures; PARALLEL 1.6x ahead at 2048 in both passes",
    ("kNeon", "Weibull", "LogPDF"): "user 2026-10-14: candidate 25k; PARALLEL 1.5-1.8x ahead at 25k in both passes",
    ("kNeon", "Logistic", "PDF"): "user 2026-10-14: candidate 25k; PARALLEL 1.5x ahead at 25k in both passes",
    ("kNeon", "Logistic", "LogPDF"): "user 2026-10-14: candidate 25k; PARALLEL 1.45x ahead at 25k in both passes",
    ("kNeon", "LogNormal", "PDF"): "user 2026-10-14: candidate 25k; PARALLEL 1.25-1.4x ahead at 25k in both passes",
    ("kNeon", "Pareto", "PDF"): "user 2026-10-14: candidate 50k; PARALLEL 1.5-1.6x ahead at 50k in both passes",
    ("kNeon", "Gaussian", "PDF"): "user 2026-10-14: candidate 75k three times; VECTORIZED 1.45x ahead of PARALLEL at 50k in both passes (TruncatedNormal LogPDF's AUTO tracks this row)",
    ("kAvx512", "Logistic", "LogPDF"): "user 2026-10-15: candidate three times in the d1adc95 capture; table_ab ABAB on Z (quiet, boost) rounds 1-2: PARALLEL 0.57-0.61x VECTORIZED at 25k in both rounds, AUTO 1.65-1.75x behind",
    ("kAvx512", "Gumbel", "CDF"): "user 2026-10-15: candidate three times in the d1adc95 capture; table_ab ABAB on Z (quiet, boost) rounds 1-2: PARALLEL 0.65-0.69x at 25k, AUTO 1.45-1.54x behind",
    ("kAvx512", "TruncatedNormal", "LogPDF"): "user 2026-10-15: candidate three times in the d1adc95 capture; table_ab ABAB on Z (quiet, boost) rounds 1-2: PARALLEL 0.68-0.73x at 50k, AUTO 1.37-1.45x behind",
    ("kAvx2", "HalfNormal", "PDF"): "user 2026-10-15 (K): candidate 50k three times; table_ab ABAB 2026-10-15 on K (quiet, load < 2.0): AUTO 1.7x behind PARALLEL at 50k under both tables",
    ("kAvx2", "LogNormal", "PDF"): "user 2026-10-15 (K): candidate 25k; table_ab ABAB 2026-10-15 on K (quiet, load < 2.0): AUTO 1.4-1.6x behind PARALLEL at 25k under both tables",
    ("kAvx2", "Gumbel", "PDF"): "user 2026-10-15 (K): candidate 25k three times; table_ab ABAB 2026-10-15 on K (quiet, load < 2.0): AUTO 1.5x behind PARALLEL at 25k under both tables",
    ("kAvx2", "FisherF", "LogPDF"): "user 2026-10-15 (K): candidate 4096; table_ab ABAB 2026-10-15 on K (quiet, load < 2.0): AUTO 1.7-1.8x behind PARALLEL at 4096 under both tables",
}
# Rows whose quiet-profile candidate sits one or two grid steps above the fork value only because the
# three runs spread past 2x (the rule takes their max), where the loaded A/B shows PARALLEL ahead at the
# fork value in every pass of several quiet rounds: encode the value given. User's decisions, with the
# evidence; keyed by table.
BENCH_CROSSOVER = {
    ("kAvx512", "Beta", "PDF"): (8192, "user 2026-10-15 (Z): the profile's three runs spread past 2x so the rule took their max (25k); table_ab ABAB on Z, three quiet rounds (1, 2, 4): PARALLEL 0.51-0.65x VECTORIZED at 8192 and 0.69-0.76x at 10k in every pass, AUTO 1.35-2x behind"),
    ("kAvx512", "Beta", "LogPDF"): (8192, "user 2026-10-15 (Z): the profile's three runs spread past 2x so the rule took their max (25k); table_ab ABAB on Z, three quiet rounds (1, 2, 4): PARALLEL 0.54-0.74x at 8192 and 0.75-0.84x at 10k in every pass, AUTO 1.25-1.85x behind"),
    ("kAvx512", "Pareto", "CDF"): (8192, "user 2026-10-15 (Z): the profile's three runs spread past 2x so the rule took their max (25k); table_ab ABAB on Z, three quiet rounds (1, 2, 4): PARALLEL 0.57-0.61x at 8192 and 0.67-0.68x at 10k in every pass, AUTO 1.5-1.8x behind"),
    ("kAvx512", "Cauchy", "CDF"): (8192, "user 2026-10-15 (Z): the profile's three runs spread past 2x so the rule took their max (25k); table_ab ABAB on Z, three quiet rounds (1, 2, 4): PARALLEL 0.65-0.66x at 8192 and 0.75x at 10k in every pass (the quiet profile read 25k/10k/25k), AUTO 1.3-1.55x behind"),
    ("kAvx2", "Discrete", "CDF"): (25000, "user 2026-10-15 (K): the profile's 50k measures PARALLEL; K's AUTO goes multi-threaded through WORK_STEALING, which table_ab ABAB 2026-10-15 on K (quiet, load < 2.0) shows 1.7x ahead of VECTORIZED at 25k (1.19 vs 2.05 ns) and behind it at 8192-10k; 25k as the compromise between K and the PARALLEL platforms"),
    ("kAvx2", "Exponential", "CDF"): (25000, "user 2026-10-15 (K): table_ab ABAB 2026-10-15 on K (quiet, load < 2.0): PARALLEL 1.4-1.5x behind VECTORIZED at 8192-10k, 0.78x at 25k, 0.45x at 50k; the rule's 8192 (max of a 1024/6144/8192 spread) would regress"),
    ("kAvx2", "Gaussian", "LogPDF"): (100000, "user 2026-10-15 (K): table_ab ABAB 2026-10-15 on K (quiet, load < 2.0), round 2: at 150k AUTO stays VECTORIZED at 100k, where K's WORK_STEALING is 2.2x faster (0.34 vs 0.76 ns); PARALLEL/VECTORIZED at 100k 1.10 median (0.97-1.20) over eight passes, 0.52 at 200k: break-even for PARALLEL platforms"),
    ("kAvx2", "Uniform", "PDF"): (250000, "user 2026-10-15 (K): table_ab ABAB 2026-10-15 on K (quiet, load < 2.0), rounds 1-2, eight passes per tier: PARALLEL/VECTORIZED 0.54-0.57 median at 500k on the AVX2, AVX and SSE2 trees (AUTO 1.9x behind), 0.80-0.88 median at 200k with passes to 1.23, 1.6-2.1 at 100k; the 2000k candidate is the max of a 10x spread (200k/2000k/250k); 250k is the median run"),
    ("kAvx", "Exponential", "CDF"): (8192, "user 2026-11-21 (I): table_ab ABAB 2026-11-21 on I (loaded, two passes per table; docs/bench-evidence/2026-11-21-ivybridge-threshold-rows/): the profile's sub-fork candidate would encode 4096, where PARALLEL is 1.17-1.35x slower than VECTORIZED in all four files; 0.73-0.79x at 8192"),
}
REDERIVE_DATE = "2026-10-14"


def fmt(x):
    return "NEVER" if x == NEVER else (f"{x // 1000}k" if x >= 10000 and x % 1000 == 0 else str(x))


def runs_of(bundle):
    return [ac.load(os.path.join(PROF, bundle, f"strategy_profile_run{i}.csv")) for i in (1, 2, 3)]


def row_values(runs, dist, op):
    return [ac.sustained(r[(dist, op)], MARGIN) for r in runs if (dist, op) in r]


def bundle_gap(bundle):
    return ac.gap_us(os.path.join(PROF, bundle, "strategy_profile_run1.csv"))


def spread(vals):
    v = [INF if x == NEVER else x for x in vals]
    lo, hi = min(v), max(v)
    if lo == INF and hi == INF:
        return 1.0
    return INF if hi == INF else hi / lo


def maxv(vals):
    return NEVER if any(x == NEVER for x in vals) else max(vals)


def direction(cand, table, grid):
    if ac.within_one_step(grid, cand, table):
        return "same"
    if cand == NEVER:
        return "later"
    if table == NEVER:
        return "earlier"
    return "earlier" if cand < table else "later"


ROW_OPEN = re.compile(r"/\*\s*([A-Z_0-9]+?)\((\d+)\)\s*\*/\s*\{")


def table_span(lines, table):
    start = next(i for i, l in enumerate(lines) if re.match(r"\s*constexpr ArchTable %s\b" % table, l))
    end = next(i for i in range(start, len(lines)) if lines[i].strip().startswith("}};"))
    return start, end


def row_spans(lines, start, end):
    """-> {norm_name: (first_line, last_line, values_text, has_comment)}; braces may span lines."""
    rows, i = {}, start + 1
    while i < end:
        m = ROW_OPEN.search(lines[i])
        if not m:
            i += 1; continue
        j, body = i, lines[i][m.end():]
        while "}" not in body:
            j += 1; body += lines[j]
        body = body[:body.index("}")]
        rest = lines[j][lines[j].index("}") + 1:]
        has_comment = "//" in rest
        k = j + 1
        while k < end and lines[k].strip().startswith("//") and (len(lines[k]) - len(lines[k].lstrip())) >= 40:
            has_comment = True; k += 1
        rows[ac.norm(m.group(1))] = (i, j, body, has_comment)
        i = j + 1
    return rows


def parse_table(header, table):
    lines = open(header, encoding="utf-8").read().splitlines(keepends=True)
    start, end = table_span(lines, table)
    out = {}
    for key, (i, j, body, cmt) in row_spans(lines, start, end).items():
        vals = tuple(NEVER if t.strip() == "NEVER" else int(t) for t in body.split(","))
        out[key] = (vals, cmt)
    return out


def derive(table, cfg, header, grid_hint=None):
    new, prev = runs_of(cfg["new"]), runs_of(cfg["prev"])
    conf = runs_of(cfg["confirm"]) if cfg["confirm"] else None
    cur = parse_table(header, table)
    grid = sorted({s for r in new for k in r for s in r[k]})
    dists = sorted({k[0] for r in new for k in r})
    rows = []
    for dist in dists:
        key = NAME_MAP.get(ac.norm(dist), ac.norm(dist))
        if key not in cur:
            sys.exit(f"{table}: no header row for {dist} ({key})")
        tvals, has_comment = cur[key]
        for oi, op in enumerate(OPS):
            vals = row_values(new, dist, op)
            t = tvals[oi]
            cand = ac.candidate(vals)
            pcand = ac.candidate(row_values(prev, dist, op))
            sp = spread(vals)
            zdir = direction(ac.candidate(row_values(conf, dist, op)), t, grid) if conf else "-"
            note = ""
            if not LEGACY:
                bench_x, take_c, keep_r, drop_o = {}, {}, {}, {}
            else:
                bench_x, take_c, keep_r, drop_o = BENCH_CROSSOVER, TAKE_CANDIDATE, KEEP_ROW, DROP_OVERRIDE
            if (table, dist, op) in bench_x:
                pick, ev = bench_x[(table, dist, op)]
                decision, proposed = "CHANGE bench", pick
                note = "bench crossover: " + ev
            elif (table, dist, op) in take_c:
                pick = cand
                if pick != NEVER and pick <= cfg["fork_zone"]:
                    pick = cfg["fork"]
                decision, proposed = "CHANGE taken", pick
                note = "candidate taken: " + take_c[(table, dist, op)]
            elif ac.within_one_step(grid, cand, t):
                decision, proposed = "KEEP ok", t
            elif (table, dist, op) in keep_r:
                decision, proposed = "KEEP judgment", t
                note = keep_r[(table, dist, op)]
            elif LEGACY and ac.within_one_step(grid, cand, pcand) and (table, dist, op) not in drop_o \
                    and not (t != NEVER and t < cfg["fork"]):
                decision, proposed = "KEEP override", t
                note = "measures as before; table comment stands unless stale" if has_comment else "measures as before; no comment on the row"
            else:
                pick = cand
                if (table, dist, op) in drop_o:
                    note = "override dropped: " + drop_o[(table, dist, op)]
                elif t != NEVER and t < cfg["fork"] and ac.within_one_step(grid, cand, pcand):
                    note = f"table {fmt(t)} is below the fork value {cfg['fork']}: not a measured crossover, so not an override"
                if sp > ac.SPREAD_LIMIT:
                    mx = maxv(vals)
                    if ac.within_one_step(grid, mx, t):
                        decision, proposed = "SKIP spread", t
                        note = f"runs spread {sp:.1f}x; max {fmt(mx)} within a step of the table"
                        rows.append((dist, op, t, vals, cand, pcand, decision, proposed, has_comment, zdir, note)); continue
                    pick = mx
                    note = f"runs spread {sp:.1f}x; max {fmt(mx)} still clears the table"
                if pick != NEVER and pick <= cfg["fork_zone"]:
                    if t == cfg["fork"]:
                        decision, proposed = "KEEP ok", t
                        note = "candidate in the fork zone; table already at the fork value"
                    else:
                        decision, proposed = "CHANGE fork", cfg["fork"]
                        note = (note + "; " if note else "") + f"candidate {fmt(pick)} in the fork zone: parallel once it forks"
                else:
                    decision, proposed = "CHANGE", pick
                if decision.startswith("CHANGE") and conf and zdir != direction(proposed, t, grid):
                    note = (note + "; " if note else "") + f"Z direction {zdir}, DIFFERS"
            if not ac.within_one_step(grid, pcand, t) and decision.startswith("CHANGE"):
                note = (note + "; " if note else "") + "table already overrode the previous capture"
            rows.append((dist, op, t, vals, cand, pcand, decision, proposed, has_comment, zdir, note))
    return rows, grid


def write_rows(path, table, cfg, rows, grid):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{table}: rows derived from {cfg['new']} ({cfg['machine']})\n"
                f"previous capture {cfg['prev']}; fork value {cfg['fork']}, fork zone <= {cfg['fork_zone']}"
                + (f"; Z direction from {cfg['confirm']}" if cfg["confirm"] else "") + "\n"
                f"grid: {' '.join(fmt(g) for g in grid)}\n\n")
        f.write(f"{'Distribution':16}{'Op':7}{'table':>7}  {'run1/run2/run3':>22}  {'cand':>6}  {'prev':>6}  {'decision':14}{'proposed':>9}  {'cmt':3}  {'Zdir':7} note\n")
        for dist, op, t, vals, cand, pcand, dec, prop, cmt, zdir, note in rows:
            f.write(f"{dist:16}{op:7}{fmt(t):>7}  {'/'.join(fmt(v) for v in vals):>22}  {fmt(cand):>6}  {fmt(pcand):>6}  "
                    f"{dec:14}{fmt(prop):>9}  {'yes' if cmt else '-':3}  {zdir:7} {note}\n")
        counts = {}
        for r in rows:
            counts[r[6]] = counts.get(r[6], 0) + 1
        f.write("\n" + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())) + f"  total={len(rows)}\n")


def apply(header_text, table, cfg, rows):
    """Replace the braces of CHANGE rows inside `table`; prefix each changed row's trailing comment with a
    re-derivation marker naming the old values, keep the existing prose after it, and add a note block
    above the table."""
    date = cfg.get("date", REDERIVE_DATE)  # a table re-derived later carries its own marker date
    lines = header_text.splitlines(keepends=True)
    start, end = table_span(lines, table)
    changes = {}
    for dist, op, t, vals, cand, pcand, dec, prop, cmt, zdir, note in rows:
        if dec.startswith("CHANGE"):
            changes.setdefault(NAME_MAP.get(ac.norm(dist), ac.norm(dist)), {})[OPS.index(op)] = (t, prop)
    n = 0
    for key, (i, j, body, _) in sorted(row_spans(lines, start, end).items(), key=lambda kv: -kv[1][0]):
        if key not in changes:
            continue
        vals = [v.strip() for v in body.split(",")]
        marks = []
        for oi in sorted(changes[key]):
            t, prop = changes[key][oi]
            vals[oi] = "NEVER" if prop == NEVER else str(prop); n += 1
            marks.append(f"{OPS[oi]} {fmt(t)}\u2192{fmt(prop)}")
        m = ROW_OPEN.search(lines[i])
        rest = lines[j][lines[j].index("}") + 1:]
        marker = f"// {date}: " + ", ".join(marks) + "."
        existing = re.search(r"// %s: (.*?)\.(\s|$)" % re.escape(date), rest)
        prefix = f"// {date}: "
        if existing:  # a marker from an earlier run of this script: merge the new marks into it
            rest = rest[:existing.start(1)] + existing.group(1) + ", " + ", ".join(marks) + rest[existing.end(1):]
        elif prefix in rest:  # an earlier marker wrapped onto the next line by clang-format
            i0 = rest.index(prefix) + len(prefix)
            rest = rest[:i0] + ", ".join(marks) + ", " + rest[i0:]
        elif "//" in rest:
            before, after = rest.split("//", 1)
            rest = before + marker + " " + after.lstrip()
        else:
            rest = rest.rstrip("\n").rstrip() + "  " + marker + "\n"
        lines[i:j + 1] = [lines[i][:m.end()] + ", ".join(vals) + "}" + rest]
    note = (f"// {date}: rows re-derived at the {cfg.get('head', 'v2.5.0 head from the R8 bundle')}\n"
            f"// {cfg['new']}\n"
            f"// by scripts/derive_threshold_rows.py ({cfg.get('rules', 'PLAN.md R8, the 2026-10-14 rules')}; fork value {cfg['fork']}).\n"
            f"// A row marked \"{date}:\" names its old and new values; the prose after the marker\n"
            f"// predates the re-derivation and describes the older measurement.\n")
    if n and not any(note.splitlines()[0].strip() in l for l in lines[max(0, start - 8):start]):
        lines.insert(start, note)
    return "".join(lines), n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--header", default=HEADER)
    ap.add_argument("--out", default=os.path.join(REPO, "build-rows"))
    ap.add_argument("--tables", default=None, help="comma-separated (default: every table)")
    ap.add_argument("--margin", type=float, default=ac.MARGIN,
                    help="PARALLEL wins when PARALLEL x margin <= VECTORIZED (default %(default)s; 1 = the earlier rule)")
    ap.add_argument("--legacy", action="store_true",
                    help="pre-v3.0.0 configuration: TABLES_PRE_V300, rule 2 and the decision sets")
    a = ap.parse_args()
    global MARGIN, TABLES, LEGACY
    if a.legacy:
        TABLES, LEGACY = TABLES_PRE_V300, True
    if a.tables is None:
        a.tables = ",".join(TABLES)
    if a.margin < 1.0:
        ap.error("--margin must be at least 1")
    MARGIN = a.margin
    if MARGIN > 1.0:
        flat = [t for t in a.tables.split(",") if bundle_gap(TABLES[t]["new"]) == 0.0]
        if flat:
            sys.exit("margin %g needs --spaced bundles; back to back: %s. Capture them (step 7) or pass --margin 1."
                     % (MARGIN, ", ".join(f"{t} ({TABLES[t]['new']})" for t in flat)))
    os.makedirs(a.out, exist_ok=True)
    text = open(a.header, encoding="utf-8").read()
    summary = []
    total = 0
    for table in a.tables.split(","):
        cfg = TABLES[table]
        rows, grid = derive(table, cfg, a.header)
        write_rows(os.path.join(a.out, f"rows_{table}.txt"), table, cfg, rows, grid)
        text, n = apply(text, table, cfg, rows)
        total += n
        counts = {}
        for r in rows:
            counts[r[6]] = counts.get(r[6], 0) + 1
        diff = [r for r in rows if r[6].startswith("CHANGE") and "DIFFERS" in r[10]]
        cmt = [r for r in rows if r[6].startswith("CHANGE") and r[8]]
        ovr = [r for r in rows if "already overrode" in r[10]]
        summary.append(f"{table:8} {cfg['machine']}, margin {MARGIN:g}, gap {bundle_gap(cfg['new']):g} us: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
                       + f"; {n} values written" + (f"; Z direction differs on {len(diff)}" if cfg["confirm"] else "")
                       + f"; {len(cmt)} changed rows carry a comment to re-read; {len(ovr)} changed rows already overrode the previous capture")
    with open(os.path.join(a.out, "dispatch_thresholds.h.proposed"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + f"\ntotal values changed: {total}\n")
    print("\n".join(summary)); print(f"total values changed: {total}")


if __name__ == "__main__":
    main()
