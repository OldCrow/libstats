# =============================================================================
# table_ab_run.ps1
#
# Step 7 table A/B on Windows (PLAN.md, step 7 runbook): the port of scripts/table_ab_run.sh.
# AUTO against forced VECTORIZED and PARALLEL under the current dispatch table (old) and the
# candidate header (new), timed spaced by tools/bench/table_ab_bench.cpp, old/new alternated for
# N passes behind the quiet gate. Then scripts/table_ab_judge.py rules on every row the derivation
# changes for this tier's table, and scripts/check_run_clock.py reads the clock.
#
# Trees: old is this checkout, as committed; new is a detached worktree of HEAD at
# build-ab\candidate-src with the candidate header copied over include\libstats\core\. Both build
# libstats_static Release with clang-cl and Ninja (tests, tools, examples off) under build-ab\;
# the bench is compiled from this checkout's tools\ against each with strategy_profile's flags.
# Nothing is committed and data\ is not touched. Run from a vcvars64 environment is not needed:
# the script loads vcvars64 itself for each build.
#
# USAGE (from the repository root, a clean tree)
#   .\scripts\table_ab_run.ps1 -Table kAvx512                 # Z
#   .\scripts\table_ab_run.ps1 -Table kAvx512 -Smoke          # plumbing: 1 pass, one case
#
# Quiet rules as capture_dispatcher_profile.ps1: total CPU below -QuietPct over two 5 s samples
# before each run, each bench process opted out of power throttling, display and system held
# awake, the three busiest other processes logged about once a minute (logs\noise_<run>.txt),
# standby inside a run aborts. Output files are LF.
# Exit codes: 0 done; 1 setup error; 2 gate did not settle; 3 standby inside a run; 4 a run failed.
# =============================================================================
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('kAvx512', 'kAvx2', 'kAvx', 'kNeon')]
    [string]$Table,
    [string]$Candidate = 'docs\bench-evidence\2026-12-16-step7-table-ab\dispatch_thresholds.h.candidate',
    [ValidateRange(1, 10)]
    [int]   $Passes = 2,
    [ValidateRange(0, 10000000)]
    [int]   $GapUs = 2000,
    [double]$QuietPct = 8.0,
    [int]   $QuietMaxWaitMin = 60,
    [ValidateRange(0, 600)]
    [int]   $WarmupSec = 25,
    [string]$Cap = '',               # LIBSTATS_MAX_SIMD_TIER for both builds (a capped tier's A/B)
    [string]$Only = '',              # bench these cases instead of the table's changed ones (implies -Smoke)
    [switch]$Smoke,                  # 1 pass, the first case only, no gate, warm-up 3 s
    [switch]$AllowDirty
)
if ($Only) { $Smoke = [switch]$true }
if ($Smoke) { $Passes = 1; $QuietPct = 100.0; $WarmupSec = 3 }

Set-StrictMode -Off
$ErrorActionPreference = 'Stop'

# ── PATHS ────────────────────────────────────────────────────────────────────
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
. (Join-Path $PSScriptRoot 'windows_quiet_run.ps1')
if (-not [System.IO.Path]::IsPathRooted($Candidate)) { $Candidate = Join-Path $Root $Candidate }
if (-not (Test-Path $Candidate)) { Write-Error "Candidate header not found: $Candidate"; exit 1 }
$GitSha = ([string](git -C $Root rev-parse --short HEAD)).Trim()
$GitHead = ([string](git -C $Root rev-parse HEAD)).Trim()
$Branch = ([string](git -C $Root branch --show-current)).Trim()
if (-not $GitSha) { Write-Error "Cannot read the git state of $Root."; exit 1 }
$Dirty = @(git -C $Root status --porcelain --untracked-files=no).Count
if ($Dirty -gt 0 -and -not $AllowDirty) {
    Write-Error "The tree has $Dirty uncommitted tracked change(s). Commit, or pass -AllowDirty."; exit 1
}
$Py = (Get-Command python3, python -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $Py) { Write-Error 'python not found'; exit 1 }
$Vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
$Vcvars = Join-Path $Vs 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $Vcvars)) { Write-Error "vcvars64.bat not found under $Vs"; exit 1 }

$Ab = Join-Path $Root 'build-ab'
$Arch = switch ($env:PROCESSOR_ARCHITECTURE) { 'AMD64' { 'x86_64' } 'ARM64' { 'arm64' } default { $env:PROCESSOR_ARCHITECTURE.ToLower() } }
$Stamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH-mm-ssZ')
$RunId = "${Stamp}_${Table}_windows-${Arch}_sha-${GitSha}$(if ($Smoke) { '_smoke' })"
$Out = Join-Path $Ab "runs\$RunId"
$LogDir = Join-Path $Out 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir 'run.txt'

function Stamp { (Get-Date).ToString('yyyy-MM-dd HH:mm:ss') }
function Log($msg) { $line = "$(Stamp) $msg"; Add-Content -Path $Log -Value $line; Write-Host $line }
# Text as LF, byte for byte (capture_dispatcher_profile.ps1, ConvertTo-LfBundle).
function ConvertTo-LfDir {
    $latin1 = [System.Text.Encoding]::Latin1
    Get-ChildItem -Path $Out -Recurse -File -Include *.csv, *.txt, *.err | ForEach-Object {
        $text = [System.IO.File]::ReadAllText($_.FullName, $latin1)
        if ($text.Contains("`r`n")) { [System.IO.File]::WriteAllText($_.FullName, $text.Replace("`r`n", "`n"), $latin1) }
    }
}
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
    Log "$label gate did not settle below $QuietPct% in $QuietMaxWaitMin min: ABORT"
    return $false
}
function StartOptedOut($exe, $stdout, $stderr, $argList) {
    $p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $Out -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $null = $p.Handle
    $ok = Disable-PowerThrottling $p
    $p | Add-Member -NotePropertyName OptOut -NotePropertyValue "set=$ok $(Get-PowerThrottling $p)"
    return $p
}
function NoiseSample($file, $selfId) {
    $a = @{}; Get-Process | ForEach-Object { $a[$_.Id] = $_.TotalProcessorTime.TotalSeconds }
    Start-Sleep -Seconds 10
    $rows = Get-Process | Where-Object { $_.Id -ne $selfId -and $_.Id -ne $PID -and $a.ContainsKey($_.Id) } | ForEach-Object {
        [pscustomobject]@{ Name = $_.ProcessName; Cores = ($_.TotalProcessorTime.TotalSeconds - $a[$_.Id]) / 10.0 }
    } | Sort-Object Cores -Descending | Select-Object -First 3
    $sum = ($rows | Measure-Object Cores -Sum).Sum
    Add-Content $file ("{0} top3={1:N2} cores: {2}" -f (Stamp), $sum, (($rows | ForEach-Object { "{0} {1:N2}" -f $_.Name, $_.Cores }) -join ', '))
}

Log "==== table A/B $RunId table=$Table passes=$Passes gap_us=$GapUs gate=cpu<$QuietPct% cap=$(if ($Cap) { $Cap } else { 'none' }) smoke=$($Smoke.IsPresent) dirty=$Dirty"
Log "os=$([Environment]::OSVersion.Version) branch=$Branch"

# ── ROWS AND CASES ───────────────────────────────────────────────────────────
& $Py (Join-Path $Root 'scripts\derive_threshold_rows.py') --tables $Table --out (Join-Path $Out 'derive') *> (Join-Path $LogDir 'derive.txt')
if ($LASTEXITCODE -ne 0) { Log 'derive_threshold_rows.py failed: see logs\derive.txt'; exit 1 }
$RowsFile = Join-Path $Out "derive\rows_$Table.txt"
$Cases = @(Get-Content $RowsFile | ForEach-Object {
        $f = -split $_
        if ($f.Count -ge 2 -and $f[1] -match '^(PDF|LogPDF|CDF)$' -and $_ -match ' CHANGE') { $f[0] }
    } | Sort-Object -Unique)
if ($Only) { $Cases = $Only -split ',' }
elseif ($Smoke -and $Cases.Count -gt 0) { $Cases = @($Cases[0]) }
if ($Cases.Count -eq 0) { Log "no changed rows in ${Table}: nothing to A/B"; exit 1 }
$CaseList = $Cases -join ','
Log "cases: $CaseList"

# ── TREES ────────────────────────────────────────────────────────────────────
$NewSrc = Join-Path $Ab 'candidate-src'
if (Test-Path $NewSrc) {
    git -C $NewSrc checkout -q -f --detach $GitHead *>> $Log
} else {
    git -C $Root worktree add -q --detach $NewSrc HEAD *>> $Log
}
if ($LASTEXITCODE -ne 0) { Log 'candidate worktree failed'; exit 1 }
$NewHeader = Join-Path $NewSrc 'include\libstats\core\dispatch_thresholds.h'
Copy-Item -Force $Candidate $NewHeader
# Copy-Item keeps the source's date. A candidate older than the last build then looked up to date to
# Ninja, and "new" kept the previous candidate's table (seen 2026-12-25).
(Get-Item $NewHeader).LastWriteTime = Get-Date
$hash = (Get-FileHash $Candidate -Algorithm SHA256).Hash.Substring(0, 16).ToLower()
$diffLines = @(Compare-Object (Get-Content (Join-Path $Root 'include\libstats\core\dispatch_thresholds.h')) (Get-Content $Candidate)).Count
Log "candidate=$Candidate sha256=$hash header_diff_lines=$diffLines"

function Build-Tree($src, $b, $tag) {
    $blog = Join-Path $LogDir "build_$tag.txt"
    $capArg = if ($Cap) { "-DLIBSTATS_MAX_SIMD_TIER=$Cap" } else { '' }
    $cfg = "cmake -S `"$src`" -B `"$b`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl " +
           "-DCMAKE_CXX_COMPILER=clang-cl -DLIBSTATS_BUILD_TESTS=OFF -DLIBSTATS_BUILD_TOOLS=OFF " +
           "-DLIBSTATS_BUILD_EXAMPLES=OFF $capArg && cmake --build `"$b`" --target libstats_static"
    cmd /c "`"$Vcvars`" >nul && $cfg" *> $blog
    $rc = $LASTEXITCODE
    $warn = @(Select-String -Path $blog -Pattern 'warning' | Where-Object { $_.Line -notmatch '_deps|CMP0111|Wno-dev|-Wno-deprecated|for project developers' }).Count
    Log "build $tag exit=$rc warning_lines=$warn"
    if ($rc -ne 0) { exit 1 }
    # The bench with strategy_profile's flags and this tree's SIMD definitions.
    $defs = (Select-String -Path (Join-Path $b 'build.ninja') -Pattern '^\s+DEFINES = (.*-DLIBSTATS_HAS_SSE2=1.*)$' |
            Select-Object -First 1).Matches[0].Groups[1].Value
    $arch = if ($defs -match 'LIBSTATS_HAS_AVX512=1') { '/arch:AVX512' } elseif ($defs -match 'LIBSTATS_HAS_AVX2=1') { '/arch:AVX2' } else { '/arch:AVX' }
    $exe = Join-Path $Ab "table_ab_$tag.exe"
    $hwy = @('hwy.lib', 'hwy_contrib.lib') | ForEach-Object { Join-Path $b "_deps\highway-build\$_" } | Where-Object { Test-Path $_ }
    $hwyArgs = ($hwy | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $cc = "clang-cl /nologo /DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG -std:c++20 -MD $arch $defs " +
          "-I`"$src\include`" -I`"$src\include\libstats`" -I`"$b\generated`" -I`"$src\src`" -I`"$Root\tools`" " +
          "`"$Root\tools\bench\table_ab_bench.cpp`" /Fo`"$Ab\table_ab_$tag.obj`" /Fe`"$exe`" /link " +
          "`"$b\stats_static.lib`" `"$b\_deps\corvus-build\corvus.lib`" $hwyArgs"
    cmd /c "`"$Vcvars`" >nul && $cc" *>> $blog
    $rc = $LASTEXITCODE
    Log "bench $tag exit=$rc ($arch)"
    if ($rc -ne 0) { exit 1 }
}
Build-Tree $Root (Join-Path $Ab 'old') 'old'
Build-Tree $NewSrc (Join-Path $Ab 'new') 'new'
Copy-Item -Force (Join-Path $Ab 'table_ab_old.exe'), (Join-Path $Ab 'table_ab_new.exe') $Out
# The two programs must dispatch differently, or the A/B times one table twice (Standards
# PERFORMANCE-MEASUREMENT.md, rule 2).
$fpOld = ([string](& (Join-Path $Ab 'table_ab_old.exe') --fingerprint)).Trim()
$fpNew = ([string](& (Join-Path $Ab 'table_ab_new.exe') --fingerprint)).Trim()
Log "dispatch fingerprint old=$fpOld new=$fpNew"
if (-not $fpOld -or -not $fpNew -or $fpOld -eq $fpNew) {
    Log 'old and new choose the same strategies everywhere (or gave no fingerprint): ABORT'; exit 1
}

# ── RUNS: old, new, old, new ... ─────────────────────────────────────────────
Remove-Item Env:LIBSTATS_THREAD_COUNT -ErrorAction SilentlyContinue
Disable-PowerThrottling ([System.Diagnostics.Process]::GetCurrentProcess()) | Out-Null
$null = Hold-Awake
$rc = 0
try {
    :passes for ($p = 1; $p -le $Passes; $p++) {
        foreach ($v in 'old', 'new') {
            $run = "${v}_$p"
            if (-not (WaitQuiet $run)) { $rc = 2; break passes }
            $exe = Join-Path $Out "table_ab_$v.exe"
            if ($WarmupSec -gt 0) {
                $w = StartOptedOut $exe (Join-Path $Out 'warmup.csv') (Join-Path $Out 'warmup.err') @('--gap-us', "$GapUs", '--only', $Cases[0])
                Start-Sleep -Seconds $WarmupSec
                if (-not $w.HasExited) { Stop-Process -Id $w.Id -Force; $w.WaitForExit() }
                Start-Sleep -Milliseconds 500
                Remove-Item (Join-Path $Out 'warmup.csv'), (Join-Path $Out 'warmup.err') -ErrorAction SilentlyContinue
                Log "$run warm-up ${WarmupSec}s discarded"
            }
            $csv = Join-Path $Out "tab_$run.csv"
            $t0 = Get-Date
            $proc = StartOptedOut $exe $csv (Join-Path $LogDir "$run.err") @('--gap-us', "$GapUs", '--only', $CaseList)
            Log "$run start ($($proc.OptOut))"
            $next = (Get-Date).AddSeconds(50)
            while (-not $proc.HasExited) {
                Start-Sleep -Seconds 1
                if ((Get-Date) -ge $next -and -not $proc.HasExited) {
                    NoiseSample (Join-Path $LogDir "noise_$run.txt") $proc.Id
                    $next = (Get-Date).AddSeconds(50)
                }
            }
            $proc.WaitForExit()
            $lines = if (Test-Path $csv) { (Get-Content $csv).Count } else { 0 }
            Log ("{0} end exit={1} csv_lines={2} {3:N0}s" -f $run, $proc.ExitCode, $lines, ((Get-Date) - $t0).TotalSeconds)
            $standby = @(Get-StandbyEvents -Since $t0)
            if ($standby.Count -gt 0) { Log "${run}: $($standby.Count) standby event(s) inside the run: ABORT"; $rc = 3; break passes }
            if ($proc.ExitCode -ne 0 -or $lines -lt 2) { Log "$run failed: ABORT"; $rc = 4; break passes }
        }
    }
} finally {
    Release-Awake
}
ConvertTo-LfDir

if ($rc -eq 0) {
    $tabs = @(Get-ChildItem (Join-Path $Out 'tab_*.csv') | Sort-Object Name | ForEach-Object FullName)
    & $Py (Join-Path $Root 'scripts\table_ab_judge.py') --rows $RowsFile --header $Candidate @tabs *> (Join-Path $Out 'judge.txt')
    Log "judge exit=$LASTEXITCODE -> judge.txt"
    & $Py (Join-Path $Root 'scripts\check_run_clock.py') @tabs *> (Join-Path $Out 'clock_check.txt')
    Log "clock check exit=$LASTEXITCODE -> clock_check.txt: $((Get-Content (Join-Path $Out 'clock_check.txt'))[-1])"
    ConvertTo-LfDir
}
Log "==== table A/B end exit=$rc"
Write-Host "Run directory: $Out"
exit $rc
