# Helpers for a quiet timing run on Windows. Dot-source from the launching script:
#   . "$repo\scripts\windows_quiet_run.ps1"
#
# A locked screen affects a timing run on Windows in two ways (docs/VALIDATION_HISTORY.md,
# "Zen 4 timing: power throttling"):
#   1. Power throttling (EcoQoS) puts running processes at base clock. Disable-PowerThrottling
#      opts one process out. It is per process and not inherited, so launch every timed binary
#      with Start-Process and opt it out yourself; never time through ctest.
#   2. On a Modern Standby machine the display turning off enters S0 Low Power Idle, and its
#      disconnected phase suspends processes. Hold-Awake holds ES_SYSTEM_REQUIRED and
#      ES_DISPLAY_REQUIRED for the calling thread until Release-Awake (the Windows counterpart
#      of macOS `caffeinate -d -i`): the screen can lock, the display stays on. Neither changes
#      a system setting.
# Get-StandbyEvents lists Kernel-Power 506/507 (standby entry and exit) since a time; a run
# whose window has any is not a record.

Add-Type -Namespace LibstatsQuiet -Name Native -MemberDefinition @'
[StructLayout(LayoutKind.Sequential)]
public struct PROCESS_POWER_THROTTLING_STATE { public uint Version; public uint ControlMask; public uint StateMask; }
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool SetProcessInformation(IntPtr hProcess, int ProcessInformationClass,
    ref PROCESS_POWER_THROTTLING_STATE info, uint size);
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool GetProcessInformation(IntPtr hProcess, int ProcessInformationClass,
    ref PROCESS_POWER_THROTTLING_STATE info, uint size);
[DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@

# PROCESS_POWER_THROTTLING_EXECUTION_SPEED in ControlMask, StateMask 0: never throttle.
function Disable-PowerThrottling([System.Diagnostics.Process]$p) {
    $st = New-Object LibstatsQuiet.Native+PROCESS_POWER_THROTTLING_STATE
    $st.Version = 1; $st.ControlMask = 1; $st.StateMask = 0
    [LibstatsQuiet.Native]::SetProcessInformation($p.Handle, 4, [ref]$st, 12)  # 4 = ProcessPowerThrottling
}

function Get-PowerThrottling([System.Diagnostics.Process]$p) {
    $st = New-Object LibstatsQuiet.Native+PROCESS_POWER_THROTTLING_STATE
    $st.Version = 1
    $ok = [LibstatsQuiet.Native]::GetProcessInformation($p.Handle, 4, [ref]$st, 12)
    "ok=$ok control=$($st.ControlMask) state=$($st.StateMask)"
}

# ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED. Returns the previous state.
function Hold-Awake { [LibstatsQuiet.Native]::SetThreadExecutionState([uint32]"0x80000003") }

# ES_CONTINUOUS alone: clears the hold.
function Release-Awake { [LibstatsQuiet.Native]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null }

function Get-StandbyEvents([datetime]$Since) {
    Get-WinEvent -FilterHashtable @{ LogName = 'System'; ProviderName = 'Microsoft-Windows-Kernel-Power';
        Id = 506, 507; StartTime = $Since } -ErrorAction SilentlyContinue
}
