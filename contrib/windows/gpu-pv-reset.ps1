<#
.SYNOPSIS
  Reset the WSL2 GPU paravirtualization path on the Windows host without a reboot.

.DESCRIPTION
  Under WSL2 every CUDA call crosses dxgkrnl (guest) -> vmbus -> dxgkrnl (host) ->
  the NVIDIA driver. That host-side state degrades with host uptime
  (microsoft/WSL#41701): the guest kernel logs `misc dxg ... wait_for_completion
  failed`, nvidia-smi gets slow, and on 2026-10-05 this machine froze after 4.5 h
  of it. `wsl --shutdown` alone does NOT clear it; restarting the GPU devices does.

  Sequence (the upstream-verified one):
    1. wsl --shutdown                 (repeated until the distro stays down: a boot that
                                       starts before step 2 keeps dead GPU handles)
    2. pnputil /restart-device        for every NVIDIA GPU that is present and started
    3. start the distro again         (systemd + lingering user manager bring the
                                       gateway, Ollama, dashboards and the agent-ci
                                       watchdog timer back; the watchdog restarts
                                       the pipeline loop)

  Screens attached to the restarted GPUs go black for a few seconds, like a driver
  update. VS Code Remote-WSL windows reconnect on their own.

  Runs elevated (pnputil needs it). Registered as the scheduled task
  "agent-ci GPU-PV reset" by register-gpu-pv-reset.ps1 so WSL can start it on
  demand with `schtasks /run` and without a UAC prompt.

  Dry run: create the file %USERPROFILE%\gpu-pv-reset.dryrun and every step is
  logged but nothing is touched.

.NOTES
  Log: %USERPROFILE%\gpu-pv-reset.log
#>
[CmdletBinding()]
param(
  [string]$Distro = "Ubuntu",
  [string]$GpuMatch = "NVIDIA GeForce RTX 3090",
  [int]$ShutdownWaitSeconds = 60,
  [int]$SettleSeconds = 8
)

$ErrorActionPreference = "Continue"
$log = Join-Path $env:USERPROFILE "gpu-pv-reset.log"
$dry = Test-Path (Join-Path $env:USERPROFILE "gpu-pv-reset.dryrun")

function Log([string]$m) {
  $line = "{0:yyyy-MM-dd HH:mm:ss} {1}{2}" -f (Get-Date), ($(if ($dry) { "[dry-run] " } else { "" })), $m
  Add-Content -Path $log -Value $line
  Write-Host $line
}

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole("Administrators")
Log "---- GPU-PV reset start (elevated=$isAdmin, distro=$Distro)"
if (-not $isAdmin -and -not $dry) { Log "ERROR not elevated: pnputil /restart-device needs administrator rights"; exit 2 }

# which GPUs: present + started NVIDIA cards (a stale 'Disconnected' instance is skipped)
$gpus = Get-PnpDevice -Class Display -ErrorAction SilentlyContinue |
  Where-Object { $_.FriendlyName -like "*$GpuMatch*" -and $_.Status -eq "OK" }
if (-not $gpus) { Log "ERROR no started GPU matching '$GpuMatch'"; exit 3 }
$gpus | ForEach-Object { Log ("GPU: {0} [{1}] {2}" -f $_.FriendlyName, $_.Status, $_.InstanceId) }

# 1. stop the VM. Something can start the distro again while we wait (a VS Code Remote-WSL
#    reconnect, a logon task): 2026-12-05 it came back within 60 s, booted BEFORE pnputil
#    restarted the GPUs, and that boot's GPU handles were dead (dxg ioctls failing -19, no GPU
#    in WSL) until another shutdown. So shut down until it stays down, re-check after the
#    device restart, and verify the fresh boot.
function Test-WslRunning {
  return [bool]((& wsl.exe -l -v 2>$null) -replace "`0", "" | Select-String -Pattern "Running" -Quiet)
}
function Stop-Wsl([string]$why) {
  for ($try = 1; $try -le 4; $try++) {
    Log ("wsl --shutdown ({0}, try {1})" -f $why, $try)
    & wsl.exe --shutdown 2>&1 | Out-Null
    $deadline = (Get-Date).AddSeconds($ShutdownWaitSeconds)
    do { Start-Sleep -Seconds 2; $running = Test-WslRunning } while ($running -and (Get-Date) -lt $deadline)
    if (-not $running) { Log "VM is down"; return $true }
    Log "WARN a distro is Running again; shutting down again"
  }
  return $false
}
if (-not $dry) {
  if (-not (Stop-Wsl "before the GPU restart")) {
    Log "ERROR WSL keeps restarting; GPUs NOT restarted (a boot that starts before the restart gets dead GPU handles)"
    exit 5
  }
} else { Log "wsl --shutdown" }

# 2. restart every GPU device (the step that clears the host-side state)
foreach ($g in $gpus) {
  Log ("pnputil /restart-device `"{0}`"" -f $g.InstanceId)
  if (-not $dry) {
    $out = & pnputil.exe /restart-device "$($g.InstanceId)" 2>&1
    Log ("  -> " + (($out | Out-String).Trim() -replace "\s+", " "))
  }
}
if (-not $dry) {
  Start-Sleep -Seconds $SettleSeconds
  $after = Get-PnpDevice -Class Display | Where-Object { $_.FriendlyName -like "*$GpuMatch*" -and $_.Status -eq "OK" }
  Log ("GPUs started after reset: {0} of {1}" -f (@($after).Count), (@($gpus).Count))
  if (@($after).Count -lt @($gpus).Count) { Log "ERROR a GPU did not come back; not starting WSL (a reboot is needed)"; exit 4 }
  # a distro started during the device restart holds handles to the old devices: restart it
  if (Test-WslRunning) {
    Log "WARN a distro started during the GPU restart; its GPU handles are stale"
    if (-not (Stop-Wsl "after the GPU restart")) { Log "ERROR WSL keeps restarting after the GPU restart"; exit 6 }
  }
}

# 3. bring the distro back; systemd and the lingering user manager start everything else.
#    Verify the boot: dxg ioctls failing with -19 (no such device) mean it holds stale GPU
#    handles; then one more WSL restart (the GPUs are already fresh, no device restart).
function Start-Distro {
  Log "starting distro $Distro"
  $sys = & wsl.exe -d $Distro -- timeout 180 systemctl is-system-running --wait 2>&1
  Log ("  system manager: " + (($sys | Out-String).Trim()))
  $usr = & wsl.exe -d $Distro -- timeout 120 systemctl --user is-system-running --wait 2>&1
  Log ("  user manager: " + (($usr | Out-String).Trim()))
  $gw = & wsl.exe -d $Distro -- systemctl is-active ollama-gateway.service ollama.service 2>&1
  Log ("  gateway/ollama: " + ((($gw | Out-String).Trim()) -replace "\s+", " "))
  Start-Sleep -Seconds 20
  $dead = & wsl.exe -d $Distro -- bash -lc "journalctl -k -b --no-pager -q 2>/dev/null | grep -c 'misc dxg.*failed: -19'" 2>&1
  $all = & wsl.exe -d $Distro -- bash -lc "journalctl -k -b --no-pager -q 2>/dev/null | grep -c 'misc dxg'" 2>&1
  Log ("  dxg lines in the fresh boot: {0} (of them -19 no-device: {1})" -f (($all | Out-String).Trim()), (($dead | Out-String).Trim()))
  $n = 0; [void][int]::TryParse((($dead | Out-String).Trim()), [ref]$n)
  return $n
}
if (-not $dry) {
  $stale = Start-Distro
  if ($stale -gt 0) {
    Log "WARN the fresh boot has no GPU (-19 dxg); restarting WSL once more"
    if (-not (Stop-Wsl "stale GPU handles in the fresh boot")) { Log "ERROR WSL keeps restarting"; exit 7 }
    $stale = Start-Distro
    if ($stale -gt 0) { Log "ERROR the boot still has no GPU after a second WSL restart; a reboot is needed"; exit 8 }
  }
} else { Log "starting distro $Distro" }
Log "---- GPU-PV reset done"
exit 0
