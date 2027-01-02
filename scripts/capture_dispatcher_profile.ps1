# =============================================================================
# capture_dispatcher_profile.ps1
#
# Captures one dispatcher profile bundle on Windows: N quiet runs of
# strategy_profile into one directory, as strategy_profile_run{1..N}.csv, the
# layout scripts/derive_row_costs.py and analyze_crossovers.py read. The bundle is written under
# <build>\profiles\dispatcher\<run id> and copied to data\profiles\dispatcher\
# (tracked) once every run has passed. Nothing is committed.
#
# USAGE (from the repository root; a Release build of tools\strategy_profile)
#   .\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl     # Z: 3 spaced runs
#   .\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl -ClockProbe C:\path\clock_probe.exe
#   .\scripts\capture_dispatcher_profile.ps1 -Large                      # sizes to 2M
#   .\scripts\capture_dispatcher_profile.ps1 -GapUs 0                    # back to back (no gap)
#   .\scripts\capture_dispatcher_profile.ps1 -Runs 1 -WarmupSec 3 -QuietPct 100 -Only Uniform -Smoke  # plumbing only
#
# Every call is spaced by -GapUs microseconds of serial work (default 2000, the
# accepted conservative gap; strategy_profile --gap-us). The row
# costs are for a caller that leaves a gap.
#
# QUIET RULES (docs/VALIDATION_HISTORY.md, "Zen 4 timing: power throttling";
# helpers in scripts\windows_quiet_run.ps1):
#   - Every measured process is started here and opted out of power throttling
#     (per process, not inherited), so the screen may lock.
#   - The display and system are held awake for the whole capture; a Modern
#     Standby entry (Kernel-Power 506/507) inside a run aborts the capture.
#   - Before each run: total CPU below -QuietPct over two consecutive 5 s
#     samples, waiting up to -QuietMaxWaitMin; then the optional clock probe and
#     a discarded -WarmupSec warm-up of the same command. A gate that does not
#     settle aborts: an unquiet run is not a record.
#   - The other processes' CPU is sampled once a minute during each run
#     (logs\noise_run<i>.txt).
#   - LIBSTATS_THREAD_COUNT is removed from the environment: the default ships.
#
# Exit codes: 0 done; 1 setup error; 2 gate did not settle; 3 standby inside a
# run; 4 a run failed. On a non-zero exit the partial bundle stays under the
# build directory and nothing is copied to data\.
# =============================================================================
[CmdletBinding()]
param(
    [ValidateRange(1, 20)]
    [int]   $Runs = 3,
    [switch]$Large,
    # What to time. The costs and the speedup table read no PARALLEL cell; analyze_crossovers.py
    # needs VECTORIZED,PARALLEL.
    [ValidatePattern('^(SCALAR|VECTORIZED|PARALLEL)(,(SCALAR|VECTORIZED|PARALLEL))*$')]
    [string]$Strategies = 'SCALAR,VECTORIZED',
    [ValidateRange(0, 10000000)]
    [int]   $GapUs = 2000,           # serial work after each call, microseconds; 0 = back to back
    [string]$BuildDir = 'build',     # relative to the project root, or absolute
    [double]$QuietPct = 8.0,         # total CPU %, two consecutive 5 s samples
    [int]   $QuietMaxWaitMin = 60,
    [ValidateRange(0, 600)]
    [int]   $WarmupSec = 25,         # discarded warm-up of the same command; 0 = none
    [string]$ClockProbe = '',        # optional: a clock_probe.exe run for 10 s before each run
    [switch]$AllowDirty,             # measure a tree with uncommitted tracked changes
    [string]$Only = '',              # strategy_profile --only (plumbing checks; implies -Smoke)
    [switch]$Smoke                   # plumbing check: the bundle is not copied to data\
)
if ($Only) { $Smoke = [switch]$true }

Set-StrictMode -Off
$ErrorActionPreference = 'Stop'

# ── PATHS AND TOOLS ──────────────────────────────────────────────────────────
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not [System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir = Join-Path $ProjectRoot $BuildDir }
# Visual Studio generators put the tools under tools\Release; Ninja (clang-cl) under tools.
$ToolsDir = Join-Path $BuildDir 'tools\Release'
if (-not (Test-Path (Join-Path $ToolsDir 'strategy_profile.exe'))) { $ToolsDir = Join-Path $BuildDir 'tools' }
$StrategyProfile = Join-Path $ToolsDir 'strategy_profile.exe'
$SystemInspector = Join-Path $ToolsDir 'system_inspector.exe'
foreach ($t in @($StrategyProfile, $SystemInspector)) {
    if (-not (Test-Path $t)) {
        Write-Error "Required tool not found: $t`nBuild Release: cmake --build $BuildDir --target strategy_profile system_inspector"
        exit 1
    }
}
if ($ClockProbe -and -not (Test-Path $ClockProbe)) { Write-Error "Clock probe not found: $ClockProbe"; exit 1 }
. (Join-Path $PSScriptRoot 'windows_quiet_run.ps1')

$CacheFile = Join-Path $BuildDir 'CMakeCache.txt'
function CacheValue($key) {
    (Get-Content $CacheFile -ErrorAction SilentlyContinue) |
        Where-Object { $_ -match "^${key}:[A-Z]+=(.*)" } | ForEach-Object { $Matches[1] } | Select-Object -First 1
}
$BuildType = CacheValue 'CMAKE_BUILD_TYPE'
if ($BuildType -and $BuildType -ne 'Release') { Write-Error "Build type is $BuildType; capture from a Release build."; exit 1 }
if (-not $BuildType) { $BuildType = 'Release (multi-config generator)' }
$CxxCompiler = CacheValue 'CMAKE_CXX_COMPILER'
$TierCap = CacheValue 'LIBSTATS_MAX_SIMD_TIER'

# ── TREE STATE ───────────────────────────────────────────────────────────────
$BranchName = "$(git -C $ProjectRoot branch --show-current)".Trim()
if (-not $BranchName) { $BranchName = 'detached' }  # a worktree at a commit prints nothing
$GitSha = "$(git -C $ProjectRoot rev-parse --short HEAD)".Trim()
if (-not $GitSha) { Write-Error "Cannot read the git state of $ProjectRoot."; exit 1 }
$Dirty = @(git -C $ProjectRoot status --porcelain --untracked-files=no).Count
if ($Dirty -gt 0 -and -not $AllowDirty) {
    Write-Error "The tree has $Dirty uncommitted tracked change(s); the bundle would not match a commit. Commit, or pass -AllowDirty."
    exit 1
}
# File times, not commit times: committing after a build does not make the build stale, a pull does.
$Newest = git -C $ProjectRoot ls-files -- src include tools/strategy_profile.cpp tools/tool_utils.h 'tools/bench/*.h' |
    ForEach-Object { Get-Item (Join-Path $ProjectRoot $_) -ErrorAction SilentlyContinue } |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($Newest -and (Get-Item $StrategyProfile).LastWriteTime -lt $Newest.LastWriteTime) {
    $msg = "strategy_profile.exe is older than $($Newest.FullName): rebuild it."
    if ($AllowDirty) { Write-Warning $msg } else { Write-Error "$msg (-AllowDirty measures it anyway.)"; exit 1 }
}

$Arch = switch ($env:PROCESSOR_ARCHITECTURE) { 'AMD64' { 'x86_64' } 'ARM64' { 'arm64' } default { $env:PROCESSOR_ARCHITECTURE.ToLower() } }
$Stamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH-mm-ssZ')
$RunId = "${Stamp}_windows-${Arch}_$($BranchName -replace '/', '-')_sha-${GitSha}"
$Bundle = Join-Path $BuildDir "profiles\dispatcher\$RunId"
$LogDir = Join-Path $Bundle 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir 'run.txt'

function Stamp { (Get-Date).ToString('yyyy-MM-dd HH:mm:ss') }
# The repository stores text as LF (.gitattributes) and pre-commit rejects
# mixed endings, but nearly every writer here emits CRLF: the profiler and
# inspector (C++ text mode), Add-Content, ConvertTo-Json and Set-Content's
# final newline. One pass at the end turns CRLF into LF. Latin-1 maps each
# byte to one char and back, so the encoding is left untouched.
function ConvertTo-LfBundle {
    $latin1 = [System.Text.Encoding]::Latin1
    Get-ChildItem -Path $Bundle -Recurse -File -Include *.csv, *.txt, *.json | ForEach-Object {
        $text = [System.IO.File]::ReadAllText($_.FullName, $latin1)
        if ($text.Contains("`r`n")) { [System.IO.File]::WriteAllText($_.FullName, $text.Replace("`r`n", "`n"), $latin1) }
    }
}
function Log($msg) { $line = "$(Stamp) $msg"; Add-Content -Path $Log -Value $line; Write-Host $line }
function CpuPct {
    $s = Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 5 -MaxSamples 1 -ErrorAction SilentlyContinue
    if (-not $s) { return 100.0 }
    [math]::Round($s.CounterSamples[0].CookedValue, 1)
}
function WaitQuiet($label) {
    $deadline = (Get-Date).AddMinutes($QuietMaxWaitMin)
    while ((Get-Date) -lt $deadline) {
        $a = CpuPct; $b = CpuPct
        if ($a -lt $QuietPct -and $b -lt $QuietPct) { Log "$label gate cpu=$a%,$b% quiet"; return $true }
        Log "$label gate cpu=$a%,$b% waiting"
        Start-Sleep -Seconds 20
    }
    Log "$label gate did not settle below $QuietPct% in $QuietMaxWaitMin min: ABORT, an unquiet run is not a record"
    return $false
}
function StartOptedOut($exe, $stdout, $argList) {
    $p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $Bundle -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $stdout -RedirectStandardError "$stdout.err"
    $null = $p.Handle
    $ok = Disable-PowerThrottling $p
    $p | Add-Member -NotePropertyName OptOut -NotePropertyValue "set=$ok $(Get-PowerThrottling $p)"
    return $p
}
# The three busiest other processes over 10 s, in cores.
function NoiseSample($file, $selfId) {
    $a = @{}; Get-Process | ForEach-Object { $a[$_.Id] = $_.TotalProcessorTime.TotalSeconds }
    Start-Sleep -Seconds 10
    $rows = Get-Process | Where-Object { $_.Id -ne $selfId -and $_.Id -ne $PID -and $a.ContainsKey($_.Id) } | ForEach-Object {
        [pscustomobject]@{ Name = $_.ProcessName; Cores = ($_.TotalProcessorTime.TotalSeconds - $a[$_.Id]) / 10.0 }
    } | Sort-Object Cores -Descending | Select-Object -First 3
    $sum = ($rows | Measure-Object Cores -Sum).Sum
    Add-Content $file ("{0} top3={1:N2} cores: {2}" -f (Stamp), $sum, (($rows | ForEach-Object { "{0} {1:N2}" -f $_.Name, $_.Cores }) -join ', '))
}
function ClockCheck($label) {
    if (-not $ClockProbe) { return }
    $o = Join-Path $LogDir "clock_$label.txt"
    $p = StartOptedOut $ClockProbe $o @('10'); $p.WaitForExit()
    Remove-Item "$o.err" -ErrorAction SilentlyContinue
    $vals = Get-Content $o | ForEach-Object { if ($_ -match '([\d.]+) ms') { $Matches[1] } }
    Log "clock[$label] ms/pass=$($vals -join '/')"
}
function ProfileArgs($csv) {
    $a = @('--output-csv', "`"$csv`"", '--gap-us', "$GapUs", '--strategies', $Strategies)
    if ($Large) { $a += '--large' }
    if ($Only) { $a += @('--only', $Only) }
    return $a
}

# ── CAPTURE ──────────────────────────────────────────────────────────────────
Remove-Item Env:LIBSTATS_THREAD_COUNT -ErrorAction SilentlyContinue
Disable-PowerThrottling ([System.Diagnostics.Process]::GetCurrentProcess()) | Out-Null
$null = Hold-Awake
$exitCode = 0
$runStarts = @()
try {
    Log "==== capture $RunId runs=$Runs gap_us=$GapUs large=$($Large.IsPresent) strategies=$Strategies dirty=$Dirty cap=$TierCap smoke=$($Smoke.IsPresent)"
    Log "cpu=$((Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()) os=$((Get-CimInstance Win32_OperatingSystem).Version) power=$((powercfg /getactivescheme) -replace '^.*GUID: ', '')"
    & $SystemInspector --performance *> (Join-Path $LogDir 'system_inspector.txt')

    for ($i = 1; $i -le $Runs; $i++) {
        if (-not (WaitQuiet "run $i")) { $exitCode = 2; break }
        ClockCheck "run$i"
        if ($WarmupSec -gt 0) {
            $tmp = Join-Path $Bundle 'warmup_discard'
            $w = StartOptedOut $StrategyProfile "$tmp.txt" (ProfileArgs "$tmp.csv")
            Start-Sleep -Seconds $WarmupSec
            if (-not $w.HasExited) { Stop-Process -Id $w.Id -Force; $w.WaitForExit() }
            Start-Sleep -Milliseconds 500
            Remove-Item "$tmp.txt", "$tmp.txt.err", "$tmp.csv" -ErrorAction SilentlyContinue
            Log "run $i warm-up ${WarmupSec}s discarded"
        }
        $csv = Join-Path $Bundle "strategy_profile_run$i.csv"
        $stdout = Join-Path $LogDir "strategy_profile_run$i.txt"
        $t0 = Get-Date
        $runStarts += $t0.ToUniversalTime().ToString('HH:mm') + 'Z'
        $p = StartOptedOut $StrategyProfile $stdout (ProfileArgs $csv)
        Log "run $i start ($($p.OptOut))"
        $next = (Get-Date).AddSeconds(50)
        while (-not $p.WaitForExit(1000)) {
            if ((Get-Date) -ge $next) { NoiseSample (Join-Path $LogDir "noise_run$i.txt") $p.Id; $next = (Get-Date).AddSeconds(50) }
        }
        $p.WaitForExit()
        if ((Test-Path "$stdout.err") -and (Get-Item "$stdout.err").Length -eq 0) { Remove-Item "$stdout.err" }
        $lines = if (Test-Path $csv) { (Get-Content $csv).Count } else { 0 }
        Log ("run {0} end exit={1} csv_lines={2} {3:N0}s" -f $i, $p.ExitCode, $lines, ((Get-Date) - $t0).TotalSeconds)
        $standby = @(Get-StandbyEvents -Since $t0)
        if ($standby.Count -gt 0) { Log "run ${i}: $($standby.Count) standby event(s) inside the run: ABORT"; $exitCode = 3; break }
        if ($p.ExitCode -ne 0 -or $lines -lt 2) { Log "run $i failed: ABORT"; $exitCode = 4; break }
    }
    ClockCheck 'after'
    Log "==== capture end exit=$exitCode cpu=$(CpuPct)%"
    if ($exitCode -eq 0) {
        # Rule 10: did the runs see one clock? Recorded, not enforced (scripts/check_run_clock.py).
        $py = Get-Command python3, python -ErrorAction SilentlyContinue | Select-Object -First 1
        $clockLog = Join-Path $LogDir 'clock_check.txt'
        if ($py) {
            & $py.Source (Join-Path $PSScriptRoot 'check_run_clock.py') --bundle $Bundle *> $clockLog
            Log "clock check exit=$LASTEXITCODE -> logs\clock_check.txt: $((Get-Content $clockLog)[-1])"
        } else { Log "clock check skipped: no python on PATH" }
    }
}
finally {
    Release-Awake
}
if ($exitCode -ne 0) { ConvertTo-LfBundle; Write-Host "Partial bundle kept at $Bundle; nothing copied to data\."; exit $exitCode }

# ── METADATA AND COPY ────────────────────────────────────────────────────────
# WMI can fail transiently ("A general error occurred", seen 2026-12-14 after
# a 2.5 h capture): retry, then fall back, so the runs are never lost to it.
function Get-CimRetry([string]$Class) {
    foreach ($try in 1..3) {
        try { return Get-CimInstance $Class -ErrorAction Stop | Select-Object -First 1 }
        catch { Log "metadata: Get-CimInstance $Class failed (try $try): $_"; Start-Sleep -Seconds 5 }
    }
    return $null
}
$cpu = Get-CimRetry Win32_Processor
if (-not $cpu) {
    $cpu = [pscustomobject]@{
        Name                      = (Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0' -Name ProcessorNameString).ProcessorNameString
        NumberOfCores             = 'unknown'
        NumberOfLogicalProcessors = [int]$env:NUMBER_OF_PROCESSORS
    }
}
$os = Get-CimRetry Win32_OperatingSystem
if (-not $os) { $os = [pscustomobject]@{ Caption = 'Windows'; Version = [Environment]::OSVersion.Version.ToString() } }
# What the program says it did, not what this script assumes.
$Run1Log = Get-Content (Join-Path $LogDir 'strategy_profile_run1.txt') -ErrorAction SilentlyContinue
$TimingMethod = $Run1Log | ForEach-Object { if ($_ -match '^Timing method: (\S+)') { $Matches[1] } } | Select-Object -First 1
$Placement = $Run1Log | ForEach-Object { if ($_ -match '^pin placement \(start\): (.*)') { $Matches[1] } } | Select-Object -First 1
if (-not $TimingMethod) { $TimingMethod = 'unknown' }
$meta = [ordered]@{
    captured_at_utc  = $Stamp
    run_id           = $RunId
    runs             = $Runs
    run_starts_utc   = ($runStarts -join ', ')
    git_branch       = $BranchName
    git_sha          = $GitSha
    tree_dirty       = $Dirty
    project_root     = $ProjectRoot -replace '\\', '/'
    build_dir        = $BuildDir -replace '\\', '/'
    build_type       = $BuildType
    cxx_compiler     = $CxxCompiler
    timing_method    = $TimingMethod
    core_placement   = [string]$Placement
    gap_us           = $GapUs
    include_large    = $Large.IsPresent
    strategies       = $Strategies
    warmup_s         = $WarmupSec
    quiet_gate       = "total CPU < $QuietPct% over two 5 s samples"
    os               = "windows ($($os.Caption) $($os.Version))"
    arch             = $Arch
    simd_tier_capped = $(if ($TierCap) { $TierCap } else { '' })
    cpu_brand        = $cpu.Name.Trim()
    physical_cores   = $cpu.NumberOfCores
    logical_cores    = $cpu.NumberOfLogicalProcessors
}
$meta | ConvertTo-Json | Set-Content -Path (Join-Path $Bundle 'metadata.json') -Encoding utf8NoBOM
$runFiles = (1..$Runs | ForEach-Object { "- strategy_profile_run$_.csv" }) -join "`n"
@"
Dispatcher profile bundle
=========================

Run ID: $RunId
Captured at (UTC): $Stamp (script start; runs began $($runStarts -join ', '))

Files:
- metadata.json
$runFiles
- logs/run.txt                     (gates, warm-ups, run start/end, clock probe)
- logs/noise_run<i>.txt            (other processes' CPU, once a minute)
- logs/strategy_profile_run<i>.txt (the profiler's console output)
- logs/system_inspector.txt

Capture notes:
- Written by scripts/capture_dispatcher_profile.ps1: $Runs runs of
  ``strategy_profile --gap-us $GapUs --strategies $Strategies$(if ($Large) { ' --large' })``, each behind the quiet gate in metadata.json
  and a ${WarmupSec} s discarded warm-up, opted out of power throttling, display held on.
- [Add: machine, compiler, dependencies, quiet record, run-to-run spread.]
"@ | Set-Content -Path (Join-Path $Bundle 'manifest.txt') -Encoding utf8NoBOM

ConvertTo-LfBundle
if ($Smoke) { Write-Host "Smoke run: bundle at $Bundle, not copied to data\."; exit 0 }
$Tracked = Join-Path $ProjectRoot "data\profiles\dispatcher\$RunId"
Copy-Item -Recurse -Path $Bundle -Destination $Tracked
Write-Host "Bundle: $Tracked"
Write-Host "Next: complete manifest.txt's capture notes, then derive (PLAN.md, step 7 runbook)."
