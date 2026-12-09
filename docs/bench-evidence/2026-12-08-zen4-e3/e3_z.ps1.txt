# Step 5, E3 on Z (dev's PLAN.md, "E3. Overhead and large sizes"): what a claimed piece costs, how
# that cost grows with the threads sharing the job's one counter, and whether the job is slower
# than the even split it replaced from 50,000 to 200,000 elements. sched_probe through dev's
# scripts/windows_quiet_run.ps1. Copy this file and the sched_probe.exe built for the run into a
# fresh directory outside the repo and run it there. Per round, each process behind the gate:
#   claim  LogNormal and Poisson PDF, 196,608 elements (64 x 3,072, so every piece size divides
#          it at every thread count), busy gaps 0 and 2 ms, at 1, 2, 4, 6, 8 and 12 threads: vec,
#          fixed pieces of 64, 256, 1,024 and 4,096 elements (claim<K>, K = 196,608 / (size x
#          threads)), guided and libq. At one thread a claim rule is the caller alone taking every
#          piece: the cost of a claim with no one to contend with.
#   large  Gamma CDF, LogNormal and Poisson PDF at 50,000, 100,000 and 200,000, busy gaps 0 and
#          2 ms and a sleeping gap of 2 ms, at 12 and 6 threads: vec, ranges1 (the even split: one
#          pool task per thread, the caller waiting), guided, guidedJ, even (the library's job
#          without a floor) and libq (the library's job as a distribution calls it).
# Every process runs SCHED_WAKE=batch, SCHED_JOIN_WAIT=yield and SCHED_JOIN_US=50. Rounds alternate
# the order of the thread counts. Every probe process is launched directly and opted out of power
# throttling; the display is held on; the 8% CPU gate (two 5-second samples) and a clock probe
# precede each process; Kernel-Power 506/507 over the run are logged; each probe's exact arguments
# and environment are logged.
#
# usage: pwsh -NoProfile -File e3_z.ps1 [-Smoke] [-Rounds <n>]
#   -Smoke: one round, threads 1 and 12, gap 0, one large size, no gate, no delay.
# Writes r<k>_claim_t<T>.csv, r<k>_large_<busy|sleep>_t<T>.csv, run.txt and environment.txt beside
# itself. About 15 minutes a round, plus the gates. Read the result with e3_analyze.py.
param([switch]$Smoke, [int]$Rounds = 3)
$ErrorActionPreference = "Continue"
$runDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $runDir
. "C:\Users\gdwol\Development\libstats-v3.0.0\scripts\windows_quiet_run.ps1"
Disable-PowerThrottling ([System.Diagnostics.Process]::GetCurrentProcess()) | Out-Null
$prevState = Hold-Awake
$ProtoDir = "C:\Users\gdwol\Development\libstats-proto-pool-wake"
$probeExe = "$runDir\sched_probe.exe"
$libFile = "$ProtoDir\build-clangcl\stats_static.lib"
$logFile = "$runDir\run.txt"
$Delay = 180
$ClaimN = 196608
$ClaimThreads = if ($Smoke) { 1, 12 } else { 1, 2, 4, 6, 8, 12 }
$LargeThreads = if ($Smoke) { , 12 } else { 12, 6 }
$ClaimGaps = if ($Smoke) { "0" } else { "0,2000" }
$LargeSizes = if ($Smoke) { "50000" } else { "50000,100000,200000" }
$LargeRules = "vec,ranges1,guided,guidedJ,even,libq"
if ($Smoke) { $Rounds = 1 }
function ClaimRules($t) {
  $s = "vec"
  foreach ($size in 64, 256, 1024, 4096) { $s += ",claim$([int]($ClaimN / ($size * $t)))" }
  "$s,guided,libq"
}
function Mark($msg) { "{0}  {1}" -f (Get-Date -Format "yyyy-MM-ddTHH:mm:ss"), $msg | Add-Content $logFile }
function Cpu() { [math]::Round((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 5 -MaxSamples 1).CounterSamples[0].CookedValue, 1) }
function Gate() {
  if ($Smoke) { return "smoke" }
  $deadline = (Get-Date).AddMinutes(60)
  while ((Get-Date) -lt $deadline) { $a = Cpu; $b = Cpu; if ($a -lt 8 -and $b -lt 8) { return "$a,$b" } }
  Mark "gate did not settle in 60 min"; Mark "ABORT: an unquiet run is not a record"
  Release-Awake; exit 2
}
function ClockProbe() {
  $best = 1e9
  1..5 | ForEach-Object { $sw = [Diagnostics.Stopwatch]::StartNew(); $x = 0L; for ($i = 0; $i -lt 2000000; $i++) { $x += $i }; $ms = $sw.Elapsed.TotalMilliseconds; if ($ms -lt $best) { $best = $ms } }
  [math]::Round($best, 1)
}
# One probe process: threads, gap mode, the probe's four arguments, the file.
function Invoke-Probe($threads, $gapMode, $argList, $outFile) {
  Mark "start t=$threads gap=$gapMode $(Split-Path -Leaf $outFile) gate=$(Gate) probe_ms=$(ClockProbe)"
  $env:LIBSTATS_THREAD_COUNT = "$threads"
  $env:SCHED_GAP = $gapMode
  $env:SCHED_WAKE = "batch"
  $env:SCHED_JOIN_WAIT = "yield"
  $env:SCHED_JOIN_US = "50"
  Mark ("  args: SCHED_GAP=$gapMode SCHED_WAKE=batch SCHED_JOIN_WAIT=yield SCHED_JOIN_US=50 LIBSTATS_THREAD_COUNT=$threads " + ($argList -join " | "))
  $tmpOut = "$runDir\_one.txt"
  $proc = Start-Process -FilePath $probeExe -ArgumentList $argList -NoNewWindow -PassThru -RedirectStandardOutput $tmpOut -RedirectStandardError "$tmpOut.err"
  Disable-PowerThrottling $proc | Out-Null
  $proc.WaitForExit()
  Get-Content $tmpOut, "$tmpOut.err" | Add-Content $outFile
  Mark "end exit=$($proc.ExitCode)"
}

if ((Get-Item $probeExe).LastWriteTime -lt (Get-Item $libFile).LastWriteTime) { Mark "probe older than its library"; exit 1 }
@(
  "head: $(git -C $ProtoDir rev-parse HEAD)"
  (Get-FileHash -Algorithm SHA256 $probeExe, $libFile | ForEach-Object { "$($_.Hash.ToLower())  $($_.Path)" })
  "power plan: $((powercfg /getactivescheme) -join ' ')"
  "PowerShell $($PSVersionTable.PSVersion); execution state held (previous 0x$('{0:X}' -f $prevState))"
) | Set-Content "$runDir\environment.txt"
$startTime = Get-Date
Mark "e3 start claim_n=$ClaimN claim_threads=$($ClaimThreads -join ',') large_threads=$($LargeThreads -join ',') rounds=$Rounds smoke=$([int][bool]$Smoke)"
if (-not $Smoke) { Mark "waiting ${Delay}s"; Start-Sleep -Seconds $Delay }
try {
  foreach ($round in 1..$Rounds) {
    $ct = @($ClaimThreads); $lt = @($LargeThreads)
    if ($round % 2 -eq 0) { [array]::Reverse($ct); [array]::Reverse($lt) }
    foreach ($t in $ct) {
      Invoke-Probe $t busy @("LogNormal,Poisson", "$ClaimN", $ClaimGaps, (ClaimRules $t)) "$runDir\r${round}_claim_t$t.csv"
    }
    foreach ($t in $lt) {
      Invoke-Probe $t busy @("GammaCDF,LogNormal,Poisson", $LargeSizes, $ClaimGaps, $LargeRules) "$runDir\r${round}_large_busy_t$t.csv"
      if (-not $Smoke) {
        Invoke-Probe $t sleep @("GammaCDF,LogNormal,Poisson", $LargeSizes, "2000", $LargeRules) "$runDir\r${round}_large_sleep_t$t.csv"
      }
    }
  }
} finally {
  Remove-Item Env:SCHED_GAP, Env:SCHED_WAKE, Env:SCHED_JOIN_WAIT, Env:SCHED_JOIN_US, Env:LIBSTATS_THREAD_COUNT -ErrorAction SilentlyContinue
  $events = Get-StandbyEvents $startTime
  if ($events) { foreach ($ev in $events) { Mark ("MODERN STANDBY event {0} at {1}" -f $ev.Id, $ev.TimeCreated.ToString("HH:mm:ss")) } } else { Mark "no Modern Standby entry or exit during the run" }
  Mark "e3 DONE"
  Release-Awake
  Remove-Item "$runDir\_one.txt", "$runDir\_one.txt.err" -ErrorAction SilentlyContinue
  "done" | Set-Content "$runDir\DONE"
}
