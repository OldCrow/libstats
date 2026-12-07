# Step 5, E2 stage 2, the floor rules on Z (dev's PLAN.md, "Stage 2 — where it stands and what
# each machine needs"): the matrix of tools/bench/e2_floor_run.sh at 12 threads (Z's logical CPUs),
# through dev's scripts/windows_quiet_run.ps1. Copy this file and the sched_probe.exe built for the
# run into a fresh directory outside the repo and run it there. Per round, each process behind the
# gate: cheap_busy (Poisson and LogNormal, 4,096-25,000, busy gaps 0, 2 and 20 ms), cheap_sleep
# (sleeping gaps 2 and 20 ms), gamma_sleep (Gamma CDF 15,000 and 20,000, sleeping gaps 2 and 20 ms),
# each with vec and guided, guidedNC and guidedJ at floors 0, 10, 25, 50 and 100 us under the row's
# and the tier's cost; then with -JoinAlt the same with SCHED_JOIN_US=<JoinAlt> and guidedJ only;
# then a traced pass of vec, guided, guidedNC and guidedJ at floor 0 for each. Every process runs
# SCHED_WAKE=batch, SCHED_JOIN_WAIT=yield and SCHED_JOIN_US=50, the bounded wait as it would ship.
# Rounds alternate the gap modes' order. Every probe process is launched directly and opted out of
# power throttling; the display is held on; the 8% CPU gate (two 5-second samples) and a clock
# probe precede each process; Kernel-Power 506/507 over the run are logged; each probe's exact
# arguments and environment are logged.
#
# usage: pwsh -NoProfile -File e2_floor_z.ps1 [-Smoke] [-Rounds <n>] [-JoinAlt <us>]
#   -Smoke: one round, 4,096 and 15,000 only, gap 2 ms, no gate, no delay.
#   Rounds default 2; JoinAlt unset on Z (the bound's sensitivity is K's and I's question).
# Writes r<k>_<busy|sleep>_<cheap|gamma>[_j<us>].csv, trace_r<k>_<busy|sleep>_<cheap|gamma>.txt,
# run.txt and environment.txt beside itself. About 45 minutes a round (each cell 28 schedules of
# about 1.4 s), plus the gates.
param([switch]$Smoke, [int]$Rounds = 2, [int]$JoinAlt = 0)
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
$Threads = 12
$Delay = 180
$JoinUs = 50
$Sizes = if ($Smoke) { "4096" } else { "4096,6000,10000,15000,25000" }
$GSizes = if ($Smoke) { "15000" } else { "15000,20000" }
$GBusy = if ($Smoke) { "2000" } else { "0,2000,20000" }
$GSleep = if ($Smoke) { "2000" } else { "2000,20000" }
if ($Smoke) { $Rounds = 1 }
function Floors($rule) {
  $s = $rule
  foreach ($f in 10, 25, 50, 100) { foreach ($c in "r", "t") { $s += ",$rule/F$f$c" } }
  $s
}
$Rules = "vec,$(Floors 'guided'),$(Floors 'guidedNC'),$(Floors 'guidedJ')"
$JoinRules = "vec,$(Floors 'guidedJ')"
$TraceRules = "vec,guided,guidedNC,guidedJ"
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
# One probe process: gap mode, join bound, traced, then the probe's four arguments, then the file.
function Invoke-Probe($gapMode, $joinUs, $traced, $argList, $outFile) {
  Mark "start gap=$gapMode join_us=$joinUs trace=$([int][bool]$traced) $(Split-Path -Leaf $outFile) gate=$(Gate) probe_ms=$(ClockProbe)"
  $env:LIBSTATS_THREAD_COUNT = "$Threads"
  $env:SCHED_GAP = $gapMode
  $env:SCHED_WAKE = "batch"
  $env:SCHED_JOIN_WAIT = "yield"
  $env:SCHED_JOIN_US = "$joinUs"
  if ($traced) { $env:SCHED_TRACE = "1" } else { Remove-Item Env:SCHED_TRACE -ErrorAction SilentlyContinue }
  Mark ("  args: SCHED_GAP=$gapMode SCHED_WAKE=batch SCHED_JOIN_WAIT=yield SCHED_JOIN_US=$joinUs SCHED_TRACE=$([int][bool]$traced) LIBSTATS_THREAD_COUNT=$Threads " + ($argList -join " | "))
  $tmpOut = "$runDir\_one.txt"
  $proc = Start-Process -FilePath $probeExe -ArgumentList $argList -NoNewWindow -PassThru -RedirectStandardOutput $tmpOut -RedirectStandardError "$tmpOut.err"
  Disable-PowerThrottling $proc | Out-Null
  $proc.WaitForExit()
  Get-Content $tmpOut, "$tmpOut.err" | Add-Content $outFile
  Mark "end exit=$($proc.ExitCode)"
}
function Run-Mode($m, $r) {
  $g = if ($m -eq "busy") { $GBusy } else { $GSleep }
  Invoke-Probe $m $JoinUs $false @("Poisson,LogNormal", $Sizes, $g, $Rules) "$runDir\r${r}_${m}_cheap.csv"
  if ($m -eq "sleep") { Invoke-Probe sleep $JoinUs $false @("GammaCDF", $GSizes, $g, $Rules) "$runDir\r${r}_sleep_gamma.csv" }
  if ($JoinAlt -gt 0) {
    Invoke-Probe $m $JoinAlt $false @("Poisson,LogNormal", $Sizes, $g, $JoinRules) "$runDir\r${r}_${m}_cheap_j${JoinAlt}.csv"
    if ($m -eq "sleep") { Invoke-Probe sleep $JoinAlt $false @("GammaCDF", $GSizes, $g, $JoinRules) "$runDir\r${r}_sleep_gamma_j${JoinAlt}.csv" }
  }
  Invoke-Probe $m $JoinUs $true @("Poisson,LogNormal", $Sizes, $g, $TraceRules) "$runDir\trace_r${r}_${m}_cheap.txt"
  if ($m -eq "sleep") { Invoke-Probe sleep $JoinUs $true @("GammaCDF", $GSizes, $g, $TraceRules) "$runDir\trace_r${r}_sleep_gamma.txt" }
}

if ((Get-Item $probeExe).LastWriteTime -lt (Get-Item $libFile).LastWriteTime) { Mark "probe older than its library"; exit 1 }
@(
  "head: $(git -C $ProtoDir rev-parse HEAD)"
  (Get-FileHash -Algorithm SHA256 $probeExe, $libFile | ForEach-Object { "$($_.Hash.ToLower())  $($_.Path)" })
  "power plan: $((powercfg /getactivescheme) -join ' ')"
  "PowerShell $($PSVersionTable.PSVersion); execution state held (previous 0x$('{0:X}' -f $prevState))"
) | Set-Content "$runDir\environment.txt"
$startTime = Get-Date
Mark "e2 floor start t=$Threads join_us=$JoinUs join_alt=$(if ($JoinAlt -gt 0) { $JoinAlt } else { '-' }) sizes=$Sizes rounds=$Rounds smoke=$([int][bool]$Smoke)"
if (-not $Smoke) { Mark "waiting ${Delay}s"; Start-Sleep -Seconds $Delay }
try {
  foreach ($round in 1..$Rounds) {
    $order = if ($round % 2 -eq 1) { @("busy", "sleep") } else { @("sleep", "busy") }
    foreach ($m in $order) { Run-Mode $m $round }
  }
} finally {
  Remove-Item Env:SCHED_GAP, Env:SCHED_WAKE, Env:SCHED_JOIN_WAIT, Env:SCHED_JOIN_US, Env:SCHED_TRACE -ErrorAction SilentlyContinue
  $events = Get-StandbyEvents $startTime
  if ($events) { foreach ($ev in $events) { Mark ("MODERN STANDBY event {0} at {1}" -f $ev.Id, $ev.TimeCreated.ToString("HH:mm:ss")) } } else { Mark "no Modern Standby entry or exit during the run" }
  Mark "e2 floor DONE"
  Release-Awake
  Remove-Item "$runDir\_one.txt", "$runDir\_one.txt.err" -ErrorAction SilentlyContinue
  "done" | Set-Content "$runDir\DONE"
}
