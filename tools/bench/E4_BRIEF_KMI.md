# E4 brief for K, M and I (2026-12-10)

**The task:** run E4 on this machine, on prototype `4466ec9` or later, and
report. K, M and I run it concurrently; none needs another's result.

**The authority** is dev's PLAN.md, branch `dev/v3.0.0-corvus-adoption`,
under "E4 runbook". It lists the steps, the matrix and the stop
conditions. This brief adds what changed since that runbook was written
and the exact commands. Where the two differ, PLAN.md wins; say so in
the report.

## What changed since the runbook, and Z's result

- **The wake.** `submitBatch` gives a batch of up to 4 copies one
  `notify_one` each, and a larger batch one `notify_all`
  (`ThreadPool::kDefaultBatchWakeEachMax`). Before, any batch of two or
  more got one `notify_all`. Z's sweep set the cut-off
  (`docs/bench-evidence/2026-12-10-zen4-e4-sweep/`).
- **The rollback.** A `submitBatch` whose push throws now removes the
  copies it already queued, so none of them runs. The new test
  `test_pool_submit_batch_rollback` replaces `operator new`, and it
  skips itself under sanitizers. **n = 140** (139 and this one).
- **The floor** is 25 µs on every platform. Only Windows changed (it
  was 10 µs), so on K, M and I the wake is the only change to the
  pool's behaviour.
- **The stop condition after gaps of 20 ms or more** is now 1.25× on
  the mean, not 1.10× in both rounds. `e4_analyze.py` encodes it.
- **On Apple silicon (M), every sleeping gap** falls under the
  long-gap condition, 1.25× on the mean [user, 2026-12-11]. After a
  sleep the PARALLEL batch runs on the efficiency cluster while a lone
  VECTORIZED thread often starts on a performance core, so P ÷ V after
  a sleep varies between rounds and sittings. `e4_analyze.py --machine
  M` encodes it. K, I and Z keep the rule above.
- **On every machine, a cell where the floor wakes one or two
  helpers** falls under the long-gap condition after any gap, busy or
  sleeping (not back to back) [user, 2026-12-12]. A helper woken after
  a gap does little of its 25 µs share, most on Intel; E2 chose that
  trade for the back-to-back gain, and the release documents state it.
  `e4_analyze.py` computes each cell's helpers from the tier's table
  cost and marks the condition as "N helper(s) after a gap". On I
  (kAvx) this is LogNormal PDF at 4,096 (2 helpers); I's E2 data
  predicts a loss there, now judged at 1.25× on the mean. K's E4 is
  done on this condition and its row-cost A/B (dev's PLAN.md, "E4 on
  K").
- **The repeat rule.** If the only stop is the long-gap condition, run
  the full E4 once more on the same library and conditions. If the
  repeat meets every condition, the machine is done on the repeat;
  record both runs, the first one's stop as a result. Any other stop
  stays a stop.
- **Arithmetic unchanged.** Z's identity hash is unchanged
  (`8b24693940573814`), so each machine expects its native-checks hash.
- **Z's result.** The first run stopped once on the long-gap condition
  (LogNormal 15,000 after a 20 ms sleep, 1.32 on the mean). A repeat of
  the full E4 met every condition, worst 1.18. CI is green on
  `4466ec9`, ThreadSanitizer included. Evidence:
  `docs/bench-evidence/2026-12-10-zen4-e4-rerun/`.

## Ground rules

- **Read first.** At session start, follow `AGENTS.md`. Then run
  `git fetch origin` and `git pull --rebase` in the prototype worktree
  (`proto/v3.0.0-pool-wake`). Confirm the head is `4466ec9` or later.
- **Macs.** Run every binary outside the Claude Code sandbox.
- **Commits.** Only the orchestrating session commits and pushes, and
  only with the user present (the commit is signed with a YubiKey).
  Subagents do not commit, push or switch branches.
- **Library code.** Change none without the user's decision; the other
  machines would have to rerun.

## Correctness (no quiet machine needed), in this order

1. **Build.** In the machine's existing Release directory, run
   `cmake --build <build> --parallel 2>&1 | tee build.log`. It must have
   **0 warnings**: `grep -c "warning:" build.log` reads 0. Then run
   `system_inspector --quick` and check the tier (K AVX2, M NEON,
   I AVX).
2. **Correctness suite.** Run
   `ctest --test-dir <build> --output-on-failure -LE "timing|benchmark" -j 4`.
   It must pass **140/140**.
3. **Repeats.** Each test 20 times:
   - `ctest --test-dir <build> -R test_pool_nested_concurrent --repeat until-fail:20 --output-on-failure`
   - `ctest --test-dir <build> -R test_pool_submit_batch_rollback --repeat until-fail:20 --output-on-failure`

   A timeout is a failure and a stop.
4. **Identity.** Run `<build>/tools/accuracy_sweep - --strategy-identity parallel`
   three times: as is, with `LIBSTATS_THREAD_COUNT=4`, and with
   `LIBSTATS_THREAD_COUNT=7`. Every run must print `mismatched=0`, with
   the same hash each time, and that hash must be the machine's own:

   | Machine | Expected hash |
   |---|---|
   | K | `adb0bb765d3e93d` |
   | M | `4f4cfc92e89b7c79` |
   | I | `2bbe58c1e650ecc5` |

   Then run the control, `... --strategy-identity scalar`. It must exit
   2 with `mismatched` above 0, or the check compares nothing.
5. **Guards.** Run
   `ctest --test-dir <build> -R "test_pool_idle_wake_guards|test_pool_slow_worker_guard" --repeat until-fail:5 --output-on-failure`.
   I uses `until-fail:10`.

**K adds:**
- ThreadSanitizer on macOS, as in K's native checks (`build-tsan`,
  RelWithDebInfo, `-fsanitize=thread`; the recipe is under PLAN.md's
  "Native-checks runbook", "K adds (1)"). Run the whole correctness
  set with `LIBSTATS_STRESS_SCALE=0.1` and
  `TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1:suppressions=$PWD/tests/tsan.supp`.
- Then run `test_pool_nested_concurrent` alone 5 more times in that build.
- The rollback test reports itself skipped under TSan; that is
  expected, and ctest counts it as passed.
- Report every `WARNING: ThreadSanitizer`. Do not run any of this during
  the quiet part.

**M adds:** the woken-helper rerun.
- Build `sched_probe` at the head (`-Wall -Wextra`, 0 warnings, built
  after the library, no x86 definitions, `-L/opt/homebrew/lib`).
- With `LIBSTATS_THREAD_COUNT` and `SCHED_WAKE_EACH_MAX` unset, run
  `SCHED_GAP=sleep <probe> Poisson,LogNormal 10000,15000 2000,20000 vec,lib`
  three times, into `lib_rule.txt`, `lib_rule2.txt` and `lib_rule3.txt`.
- **Expected** in every sleeping `lib` cell: `EKeyFrac` 0.9–1.0 and
  `MinWokenOnE=7`. Where a call started on P, `WokenOnP` equals
  `FloorHelpers`.
- The E key wakes 7 helpers, which is above the cut-off of 4, so it
  still uses `notify_all`. `MinWokenOnE` below 7 is a stop.

## The quiet measurement, last in the sitting

**Conditions:**
- Screen locked, nothing else running, `LIBSTATS_THREAD_COUNT` unset.
- Gates: I needs load below 0.30 and `schedutil`, checked before and
  after the run; K needs load below 2.0; M wraps the script in its
  ambient-CPU gate and sets `MAX_LOAD` high.

**Build the benches.** Build `batch_gap_bench` and `pool_trace` from
`tools/bench/` after the library, with its own flags and against its
`libstats.a`. Do it as in the machine's earlier sittings
(`tools/bench/README.md`; K and I with their tier definitions, M
without x86 ones). Each must have 0 warnings.

**Run:**

    GAP=<batch_gap_bench> TRACE=<pool_trace> LIB=<build>/libstats.a \
      OUT=<run dir outside the repo> MAX_LOAD=<gate> tools/bench/e4_run.sh

`SMOKE=1` first, unquiet, is a quick check of the tools; its numbers
are not a record. The full run is two rounds, about 15 minutes each
plus the gates, and starts after a 180 s delay for locking the screen.
The script stops if either bench is older than `LIB`.

**Analyze:**

    python3 tools/bench/e4_analyze.py <run dir> --machine K|M|I --evidence docs/bench-evidence

It prints table A (P ÷ V and the crossovers beside the machine's
even-split sitting), table B (the trace cells) and the stop conditions.
It exits 3 on a stop.

## Stop and report

Stop and report on any of these:
- a warning;
- a failing or timed-out test;
- `mismatched` above 0;
- a hash that differs between thread counts or from the table above;
- a scalar control that exits 0;
- a ThreadSanitizer warning;
- on M, `MinWokenOnE` below 7;
- any stop `e4_analyze.py` prints.

The exception is a long-gap stop alone: apply the repeat rule above
first. A crossover that moves with the gap is a result, not a stop.

## Report

**Evidence** goes on the prototype branch under
`docs/bench-evidence/<date>-<kabylake|m1|ivybridge>-e4/`:
- `build.log`'s warning count and the ctest summaries;
- the 20× repeats and the identity lines;
- K's ThreadSanitizer summary, or M's `lib_rule*.txt`;
- the CSVs and `run.txt` (a gate reading at each start);
- `environment.txt` and `policy_after.txt`;
- the scripts as `.txt`;
- `e4_analyze.py`'s output;
- a README covering the worst P ÷ V and where it fell, the crossovers
  at 2 ms, at 20 ms and after a sleep, and anything unexpected.

**PLAN.md entry**, in dev's E4 runbook section, beside "E4 on Z":
done or stopped, the head, the compiler, warnings, n/n, the repeats,
the identity lines, the guards, K's or M's addition, the worst P ÷ V
and where, and the crossovers.

Run `git pull --rebase` on both branches before committing, then
commit with the user present.
