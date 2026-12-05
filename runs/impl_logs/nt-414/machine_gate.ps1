# The machine rule before a full suite (RUNBOOK "Traps on this machine"): commit charge below 35 GB, C: at least
# 10 GB free, no other pytest -n process; checked twice, 60 s apart. Prints one line per check and "GATE OK" or
# "GATE WAIT".
$ok = $true
foreach ($i in 1, 2) {
    $os = Get-CimInstance Win32_OperatingSystem
    $commitGB = [math]::Round((($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) * 1KB) / 1GB, 1)
    $freeC = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
    $suites = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "pytest" -and $_.CommandLine -match " -n " })
    $line = "{0} check {1}: commit {2} GB, C: free {3} GB, other pytest -n processes {4}" -f (Get-Date -Format "HH:mm:ss"), $i, $commitGB, $freeC, $suites.Count
    Write-Output $line
    if ($commitGB -ge 35 -or $freeC -lt 10 -or $suites.Count -gt 0) { $ok = $false }
    if ($i -eq 1) { Start-Sleep -Seconds 60 }
}
if ($ok) { Write-Output "GATE OK" } else { Write-Output "GATE WAIT" }
