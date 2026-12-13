# Step 5, E4 on Z, the quiet measurement (dev's PLAN.md, "E4 runbook" under E4): the rule as it
# ships, at the default thread count (LIBSTATS_THREAD_COUNT unset). Copy this file into a fresh
# directory outside the repo and run it there. It builds batch_gap_bench and pool_trace into that
# directory first, with the compile flags of the library's own TUs (read from build-clangcl's
# build.ninja) and linked against its stats_static.lib, then refuses to run if either is older
# than the library. Two rounds; per round, each line one process behind the gate, the second
# round in reverse order:
#   batch_gap_bench --dist $D --sizes $S --gaps 0,2000,20000        > r<k>_gap_busy.csv
#   batch_gap_bench --sleep --dist $D --sizes $S --gaps 2000,20000  > r<k>_gap_sleep.csv
#   pool_trace GammaCDF 20000 0,2000,20000                          > r<k>_trace_gamma20000.csv
#   pool_trace GammaCDF 15000 0,2000,20000                          > r<k>_trace_gamma15000.csv
#   pool_trace LogNormal 10000 0,2000,20000                         > r<k>_trace_lognormal10000.csv
# with D = Poisson,LogNormal,GammaCDF and S = 4096,10000,15000,25000,50000,100000,200000.
# Every process is launched directly and opted out of power throttling; the display is held on
# (dev's scripts/windows_quiet_run.ps1); the 8% CPU gate (two 5-second samples) and a clock probe
# precede each process; Kernel-Power 506/507 over the run are logged; each process's exact
# arguments are logged.
#
# usage: pwsh -NoProfile -File e4_z.ps1 [-Smoke] [-Rounds <n>]
#   -Smoke: one round, sizes 4096 and 25000, busy gap 0, sleeping gap 2000, traces at gap 0; no
#           gate, no delay. Tests the tools, not a record.
# Writes the CSVs, run.txt, environment.txt and build.txt beside itself, and DONE at the end.
# About 15 minutes a round plus the gates [estimate]. Read the result with e4_analyze.py.
param([switch]$Smoke, [int]$Rounds = 2)
$ErrorActionPreference = "Continue"
$runDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $runDir
. "C:\Users\gdwol\Development\libstats-v3.0.0\scripts\windows_quiet_run.ps1"
$ProtoDir = "C:\Users\gdwol\Development\libstats-proto-pool-wake"
$BuildDir = "$ProtoDir\build-clangcl"
$libFile = "$BuildDir\stats_static.lib"
$gapExe = "$runDir\batch_gap_bench.exe"
$traceExe = "$runDir\pool_trace.exe"
$logFile = "$runDir\run.txt"
$Delay = 180
$D = "Poisson,LogNormal,GammaCDF"
$S = if ($Smoke) { "4096,25000" } else { "4096,10000,15000,25000,50000,100000,200000" }
$GBusy = if ($Smoke) { "0" } else { "0,2000,20000" }
$GSleep = if ($Smoke) { "2000" } else { "2000,20000" }
$GTrace = if ($Smoke) { "0" } else { "0,2000,20000" }
if ($Smoke) { $Rounds = 1 }
function Mark($msg) { "{0}  {1}" -f (Get-Date -Format "yyyy-MM-ddTHH:mm:ss"), $msg | Add-Content $logFile }

# Build both benches with the flags of a library TU (src\thread_pool.cpp), in a VS dev shell.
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
foreach ($n in "batch_gap_bench", "pool_trace") {
  $out = & clang-cl @flags @defines @includes "-I$ProtoDir\tools\bench" "$ProtoDir\tools\bench\$n.cpp" "/Fe$runDir\$n.exe" /link @linkLibs 2>&1
  $out | Add-Content "$runDir\build.txt"
  "$n exit=$LASTEXITCODE warnings=$(@($out | Select-String -Pattern 'warning').Count)" | Add-Content "$runDir\build.txt"
  if ($LASTEXITCODE -ne 0) { Mark "build of $n failed (build.txt)"; exit 1 }
}
Remove-Item "$runDir\*.obj" -ErrorAction SilentlyContinue
foreach ($exe in $gapExe, $traceExe) {
  if ((Get-Item $exe).LastWriteTime -lt (Get-Item $libFile).LastWriteTime) { Mark "$(Split-Path -Leaf $exe) older than its library"; exit 1 }
}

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
# One process: the executable, its arguments, the file.
function Invoke-One($exe, $argList, $outFile) {
  Mark "start $(Split-Path -Leaf $outFile) gate=$(Gate) probe_ms=$(ClockProbe)"
  Mark ("  args: LIBSTATS_THREAD_COUNT=unset $(Split-Path -Leaf $exe) " + ($argList -join " "))
  $tmpOut = "$runDir\_one.txt"
  $proc = Start-Process -FilePath $exe -ArgumentList $argList -NoNewWindow -PassThru -RedirectStandardOutput $tmpOut -RedirectStandardError "$tmpOut.err"
  Disable-PowerThrottling $proc | Out-Null
  $proc.WaitForExit()
  Get-Content $tmpOut, "$tmpOut.err" | Add-Content $outFile
  Mark "end exit=$($proc.ExitCode)"
}
$lines = @(
  @{ exe = $gapExe; args = @("--dist", $D, "--sizes", $S, "--gaps", $GBusy); file = "gap_busy.csv" },
  @{ exe = $gapExe; args = @("--sleep", "--dist", $D, "--sizes", $S, "--gaps", $GSleep); file = "gap_sleep.csv" },
  @{ exe = $traceExe; args = @("GammaCDF", "20000", $GTrace); file = "trace_gamma20000.csv" },
  @{ exe = $traceExe; args = @("GammaCDF", "15000", $GTrace); file = "trace_gamma15000.csv" },
  @{ exe = $traceExe; args = @("LogNormal", "10000", $GTrace); file = "trace_lognormal10000.csv" }
)

@(
  "head: $(git -C $ProtoDir rev-parse HEAD)"
  (Get-FileHash -Algorithm SHA256 $gapExe, $traceExe, $libFile | ForEach-Object { "$($_.Hash.ToLower())  $($_.Path)" })
  "power plan: $((powercfg /getactivescheme) -join ' ')"
  "logical CPUs: $([Environment]::ProcessorCount); LIBSTATS_THREAD_COUNT unset"
  "PowerShell $($PSVersionTable.PSVersion); execution state held (previous 0x$('{0:X}' -f $prevState))"
) | Set-Content "$runDir\environment.txt"
$startTime = Get-Date
Mark "e4 start sizes=$S busy=$GBusy sleep=$GSleep trace=$GTrace rounds=$Rounds smoke=$([int][bool]$Smoke)"
if (-not $Smoke) { Mark "waiting ${Delay}s"; Start-Sleep -Seconds $Delay }
try {
  foreach ($round in 1..$Rounds) {
    $order = @($lines)
    if ($round % 2 -eq 0) { [array]::Reverse($order) }
    foreach ($l in $order) { Invoke-One $l.exe $l.args "$runDir\r${round}_$($l.file)" }
  }
} finally {
  $events = Get-StandbyEvents $startTime
  if ($events) { foreach ($ev in $events) { Mark ("MODERN STANDBY event {0} at {1}" -f $ev.Id, $ev.TimeCreated.ToString("HH:mm:ss")) } } else { Mark "no Modern Standby entry or exit during the run" }
  Mark "e4 DONE"
  Release-Awake
  Remove-Item "$runDir\_one.txt", "$runDir\_one.txt.err" -ErrorAction SilentlyContinue
  "done" | Set-Content "$runDir\DONE"
}
