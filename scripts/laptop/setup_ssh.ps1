# One-shot SSH setup for the Cerebre training laptop (Windows). Paste into PowerShell run as Administrator.
# Installs and starts OpenSSH Server, opens port 22 in Windows Firewall (also on "Public" networks), adds the
# Mac's public key, then checks everything and prints OK / FAILED for each step.
$ErrorActionPreference = "Continue"
$key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAb+dUTys7PdYc00HfDb0OlDkZTPmfvqrTFtlOeQLIxr cerebre-training-mac"
function Step($name, [scriptblock]$code) {
    try { & $code; Write-Host "OK      $name" -ForegroundColor Green }
    catch { Write-Host "FAILED  $name : $($_.Exception.Message)" -ForegroundColor Red }
}

Step "running as Administrator" {
    $admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $admin) { throw "close this window and open PowerShell with 'Run as administrator'" }
}
Step "OpenSSH Server installed" {
    $cap = Get-WindowsCapability -Online -Name "OpenSSH.Server*"
    if ($cap.State -ne "Installed") { Add-WindowsCapability -Online -Name $cap.Name -ErrorAction Stop | Out-Null }
    if (-not (Get-Service sshd -ErrorAction SilentlyContinue)) { throw "install via Settings > System > Optional features > OpenSSH Server" }
}
Step "sshd started and set to automatic" {
    Set-Service -Name sshd -StartupType Automatic -ErrorAction Stop
    Start-Service sshd -ErrorAction Stop
}
Step "hotspot network marked Private" {
    Get-NetConnectionProfile | ForEach-Object { Set-NetConnectionProfile -InterfaceIndex $_.InterfaceIndex -NetworkCategory Private -ErrorAction Stop }
}
Step "firewall honours allow rules on every profile" {
    Set-NetFirewallProfile -Profile Domain,Private,Public -AllowInboundRules True -ErrorAction Stop
}
Step "firewall rule for port 22 (all profiles)" {
    Get-NetFirewallRule -Name "cerebre-ssh*" -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -Name cerebre-ssh -DisplayName "SSH for Cerebre training" -Enabled True -Direction Inbound `
        -Protocol TCP -Action Allow -LocalPort 22 -Profile Any -ErrorAction Stop | Out-Null
    Get-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -ErrorAction SilentlyContinue | Set-NetFirewallRule -Enabled True -Profile Any
}
Step "Mac key added (administrators)" {
    $f = "$env:ProgramData\ssh\administrators_authorized_keys"
    Set-Content -Force -Path $f -Value $key -ErrorAction Stop
    icacls.exe $f /inheritance:r /grant "*S-1-5-32-544:F" /grant "*S-1-5-18:F" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "icacls failed" }
}
Step "Mac key added (user)" {
    New-Item -ItemType Directory -Force "$env:USERPROFILE\.ssh" | Out-Null
    Set-Content -Force -Path "$env:USERPROFILE\.ssh\authorized_keys" -Value $key -ErrorAction Stop
}
Step "sshd restarted" { Restart-Service sshd -ErrorAction Stop }
Step "port 22 listening" {
    Start-Sleep -Seconds 2
    if (-not (Get-NetTCPConnection -LocalPort 22 -State Listen -ErrorAction SilentlyContinue)) { throw "nothing is listening on port 22" }
}
Step "SSH reachable on this laptop" {
    if (-not (Test-NetConnection 127.0.0.1 -Port 22 -WarningAction SilentlyContinue).TcpTestSucceeded) { throw "local test failed" }
}
Write-Host ""
Write-Host ("USER: " + $env:USERNAME)
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -like "Wi-Fi*" } | ForEach-Object { Write-Host ("IP:   " + $_.IPAddress) }
Get-CimInstance -Namespace root/SecurityCenter2 -ClassName FirewallProduct -ErrorAction SilentlyContinue |
    ForEach-Object { Write-Host ("Other firewall installed: " + $_.displayName + "  (allow sshd / port 22 there too)") -ForegroundColor Yellow }
