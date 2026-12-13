# Step 5, E4 follow-up on Z (dev's PLAN.md, "E4 on Z"): what a forced PARALLEL LogNormal PDF call of
# 10,000-15,000 elements waits on after a gap, where E4 found it up to 1.70x slower than
# VECTORIZED. sched_probe at the default thread count (LIBSTATS_THREAD_COUNT unset), rows
# LogNormal and Poisson (the control: no loss in E4), sizes 10,000 and 15,000, schedules:
#   vec           the baseline
#   lib           the library's job as a distribution calls it (the floor from the AVX-512 table)
#   guided/F10r   the probe's copy of that rule, floor 10 us over the row's cost measured in the
#                 process; traced, it shows who ran each piece and when
#   guided/F25r   the same with a 25 us floor (macOS's and Linux's): the candidate change
# Copy this file into a fresh directory outside the repo and run it there. It builds sched_probe
# into that directory first, with the compile flags of a library TU (from build-clangcl's
# build.ninja), linked against its stats_static.lib, and refuses to run if the probe is older than
# the library. Two rounds; per round, each line one process behind the gate, the second round in
# reverse order:
#   busy   gaps 0, 2000, 20000 us, vec,lib,guided/F10r,guided/F25r      > r<k>_busy.csv
#   sleep  SCHED_GAP=sleep, gaps 2000, 20000, the same schedules        > r<k>_sleep.csv
#   tbusy  SCHED_TRACE=1, busy gaps, vec,guided/F10r,guided/F25r        > r<k>_trace_busy.csv
#   tsleep SCHED_TRACE=1, sleeping gaps, the same                       > r<k>_trace_sleep.csv
# Every process runs SCHED_JOIN_WAIT=yield and SCHED_JOIN_US=50, as E3 did, and SCHED_WAKE from
# -Wakes (default batch, the library's wake).
# Power throttling off, display held on (dev's scripts/windows_quiet_run.ps1), the 8% CPU gate
# (two 5-second samples) and a clock probe before each process, Kernel-Power 506/507 logged.
#
# usage: pwsh -NoProfile -File e4_trace_z.ps1 [-Smoke] [-Rounds <n>] [-Wakes batch,loop]
#        [-Timed <schedules>] [-Traced <schedules>]
#   -Smoke: one round, busy gap 2000 and sleeping gap 2000 only; no gate, no delay.
#   -Wakes: the SCHED_WAKE values to compare (default batch, the run above). With more than one,
#           each line runs once per wake, the wakes adjacent, and the files are named
#           r<k>_<wake>_<line>.csv. loop wakes each helper with its own submitVoid (a lock, a
#           push and a notify_one); batch with one submitBatch (notify_all for two or more). The
#           lib schedule always runs the library's own wake, so under both it is a control.
#   -Timed, -Traced: the schedules of the timed and traced lines (defaults as above).
#   -Combos: wake:late[:each] triples, e.g. batch:0,loop:0,chain:100,batch:0:64, in place of
#           -Wakes. late is SCHED_LATE_CLAIM (0: off); each, if given, SCHED_WAKE_EACH_MAX
#           (unset: the library's default). Files are named
#           r<k>_<wake>[_lc<late>][_em<each>]_<line>.csv.
#   -Sizes: the sizes (default 10000,15000).
#           chain wakes the first helper, and each helper the next (sched_probe's header).
#   -Rows, -TraceRows: the rows of the timed and traced lines (default LogNormal,Poisson).
# Writes the CSVs, run.txt, environment.txt and build.txt beside itself, and DONE at the end.
# About 5 minutes a round per wake plus the gates [estimate from the cell count: 1.5 s a cell].
param([switch]$Smoke, [int]$Rounds = 2, [string[]]$Wakes = @("batch"), [string]$Combos = "",
  [string]$Rows = "LogNormal,Poisson", [string]$TraceRows = "", [string]$Sizes = "10000,15000",
  [string]$Timed = "vec,lib,guided/F10r,guided/F25r", [string]$Traced = "vec,guided/F10r,guided/F25r")
$Wakes = @($Wakes | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if (-not $TraceRows) { $TraceRows = $Rows }
$pairs = if ($Combos) {
  @($Combos -split ',' | Where-Object { $_ } | ForEach-Object { $w, $lc, $em = $_ -split ':'; @{ wake = $w; late = [int]$lc; each = $em } })
} else { @($Wakes | ForEach-Object { @{ wake = $_; late = 0; each = $null } }) }
$ErrorActionPreference = "Continue"
$runDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $runDir
. "C:\Users\gdwol\Development\libstats-v3.0.0\scripts\windows_quiet_run.ps1"
$ProtoDir = "C:\Users\gdwol\Development\libstats-proto-pool-wake"
$BuildDir = "$ProtoDir\build-clangcl"
$libFile = "$BuildDir\stats_static.lib"
$probeExe = "$runDir\sched_probe.exe"
$logFile = "$runDir\run.txt"
$Delay = 180
$GBusy = if ($Smoke) { "2000" } else { "0,2000,20000" }
$GSleep = if ($Smoke) { "2000" } else { "2000,20000" }
if ($Smoke) { $Rounds = 1 }
function Mark($msg) { "{0}  {1}" -f (Get-Date -Format "yyyy-MM-ddTHH:mm:ss"), $msg | Add-Content $logFile }

# Build the probe with the flags of a library TU (src\thread_pool.cpp), in a VS dev shell.
$vsDevShell = "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\Launch-VsDevShell.ps1"
& $vsDevShell -Arch amd64 -HostArch amd64 -SkipAutomaticLocation 2>$null | Out-Null
Set-Location $runDir
$ninja = Get-Content "$BuildDir\build.ninja"
$at = ($ninja | Select-String -SimpleMatch 'src\thread_pool.cpp.obj:' | Select-Object -First 1).LineNumber
$block = $ninja[$at..($at + 8)]
function NinjaVar($name) { (($block | Where-Object { $_ -match "^\s+$name = " }) -replace "^\s+$name = ", "") -split ' ' | Where-Object { $_ } }
$flags = NinjaVar FLAGS; $defines = NinjaVar DEFINES; $includes = NinjaVar INCLUDES
$linkLibs = "$libFile", "$BuildDir\_deps\corvus-build\corvus.lib", "$BuildDir\_deps\highway-build\hwy.lib"
"flags: $flags`ndefines: $defines`nincludes: $includes`nlink: $linkLibs" | Set-Content "$runDir\build.txt"
$out = & clang-cl @flags @defines @includes "-I$ProtoDir\tools\bench" "$ProtoDir\tools\bench\sched_probe.cpp" "/Fe$probeExe" /link @linkLibs 2>&1
$out | Add-Content "$runDir\build.txt"
"sched_probe exit=$LASTEXITCODE warnings=$(@($out | Select-String -Pattern 'warning').Count)" | Add-Content "$runDir\build.txt"
if ($LASTEXITCODE -ne 0) { Mark "build of sched_probe failed (build.txt)"; exit 1 }
Remove-Item "$runDir\*.obj" -ErrorAction SilentlyContinue
if ((Get-Item $probeExe).LastWriteTime -lt (Get-Item $libFile).LastWriteTime) { Mark "probe older than its library"; exit 1 }

Disable-PowerThrottling ([System.Diagnostics.Process]::GetCurrentProcess()) | Out-Null
$prevState = Hold-Awake
Remove-Item Env:LIBSTATS_THREAD_COUNT -ErrorAction SilentlyContinue  # the default is what ships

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
# One probe process: gap mode, trace 0|1, the probe's four arguments, the file.
function Invoke-Probe($gapMode, $traceOn, $wake, $late, $each, $argList, $outFile) {
  Mark "start $(Split-Path -Leaf $outFile) gate=$(Gate) probe_ms=$(ClockProbe)"
  $env:SCHED_GAP = $gapMode
  $env:SCHED_TRACE = "$traceOn"
  $env:SCHED_WAKE = $wake
  $env:SCHED_LATE_CLAIM = "$late"
  if ($each) { $env:SCHED_WAKE_EACH_MAX = "$each" } else { Remove-Item Env:SCHED_WAKE_EACH_MAX -ErrorAction SilentlyContinue }
  $env:SCHED_JOIN_WAIT = "yield"
  $env:SCHED_JOIN_US = "50"
  Mark ("  args: SCHED_GAP=$gapMode SCHED_TRACE=$traceOn SCHED_WAKE=$wake SCHED_LATE_CLAIM=$late SCHED_WAKE_EACH_MAX=$(if ($each) { $each } else { 'default' }) SCHED_JOIN_WAIT=yield SCHED_JOIN_US=50 LIBSTATS_THREAD_COUNT=unset " + ($argList -join " | "))
  $tmpOut = "$runDir\_one.txt"
  $proc = Start-Process -FilePath $probeExe -ArgumentList $argList -NoNewWindow -PassThru -RedirectStandardOutput $tmpOut -RedirectStandardError "$tmpOut.err"
  Disable-PowerThrottling $proc | Out-Null
  $proc.WaitForExit()
  Get-Content $tmpOut, "$tmpOut.err" | Add-Content $outFile
  Mark "end exit=$($proc.ExitCode)"
}
$base = @(
  @{ gap = "busy"; trace = 0; args = @($Rows, $Sizes, $GBusy, $Timed); file = "busy.csv" },
  @{ gap = "sleep"; trace = 0; args = @($Rows, $Sizes, $GSleep, $Timed); file = "sleep.csv" },
  @{ gap = "busy"; trace = 1; args = @($TraceRows, $Sizes, $GBusy, $Traced); file = "trace_busy.csv" },
  @{ gap = "sleep"; trace = 1; args = @($TraceRows, $Sizes, $GSleep, $Traced); file = "trace_sleep.csv" }
)
$lines = foreach ($b in $base) {
  foreach ($c in $pairs) {
    $tag = if ($c.late -gt 0) { "$($c.wake)_lc$($c.late)" } else { $c.wake }
    if ($c.each) { $tag = "${tag}_em$($c.each)" }
    $name = if ($pairs.Count -gt 1) { "${tag}_$($b.file)" } else { $b.file }
    @{ gap = $b.gap; trace = $b.trace; wake = $c.wake; late = $c.late; each = $c.each; args = $b.args; file = $name }
  }
}

@(
  "head: $(git -C $ProtoDir rev-parse HEAD)"
  (Get-FileHash -Algorithm SHA256 $probeExe, $libFile | ForEach-Object { "$($_.Hash.ToLower())  $($_.Path)" })
  "power plan: $((powercfg /getactivescheme) -join ' ')"
  "logical CPUs: $([Environment]::ProcessorCount); LIBSTATS_THREAD_COUNT unset"
  "PowerShell $($PSVersionTable.PSVersion); execution state held (previous 0x$('{0:X}' -f $prevState))"
) | Set-Content "$runDir\environment.txt"
$startTime = Get-Date
Mark "e4 trace start rows=$Rows sizes=$Sizes busy=$GBusy sleep=$GSleep combos=$(($pairs | ForEach-Object { "$($_.wake):$($_.late):$($_.each)" }) -join ',') tracerows=$TraceRows timed=$Timed traced=$Traced rounds=$Rounds smoke=$([int][bool]$Smoke)"
if (-not $Smoke) { Mark "waiting ${Delay}s"; Start-Sleep -Seconds $Delay }
try {
  foreach ($round in 1..$Rounds) {
    $order = @($lines)
    if ($round % 2 -eq 0) { [array]::Reverse($order) }
    foreach ($l in $order) { Invoke-Probe $l.gap $l.trace $l.wake $l.late $l.each $l.args "$runDir\r${round}_$($l.file)" }
  }
} finally {
  Remove-Item Env:SCHED_GAP, Env:SCHED_TRACE, Env:SCHED_WAKE, Env:SCHED_LATE_CLAIM, Env:SCHED_WAKE_EACH_MAX, Env:SCHED_JOIN_WAIT, Env:SCHED_JOIN_US -ErrorAction SilentlyContinue
  $events = Get-StandbyEvents $startTime
  if ($events) { foreach ($ev in $events) { Mark ("MODERN STANDBY event {0} at {1}" -f $ev.Id, $ev.TimeCreated.ToString("HH:mm:ss")) } } else { Mark "no Modern Standby entry or exit during the run" }
  Mark "e4 trace DONE"
  Release-Awake
  Remove-Item "$runDir\_one.txt", "$runDir\_one.txt.err" -ErrorAction SilentlyContinue
  "done" | Set-Content "$runDir\DONE"
}
