# NT-337: wait until no other "pytest ... -n 8" runs and the commit charge is under the gate (RUNBOOK "Traps on this
# machine"); then print the state and exit. Usage: powershell -File wait_quiet.ps1 [-GateGB 45] [-MaxMinutes 120]
param([double]$GateGB = 45, [int]$MaxMinutes = 120)
$deadline = (Get-Date).AddMinutes($MaxMinutes)
while ((Get-Date) -lt $deadline) {
    $suites = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'pytest' -and $_.CommandLine -match '-n 8' })
    $commit = [math]::Round(((Get-Counter '\Memory\Committed Bytes').CounterSamples[0].CookedValue)/1GB, 1)
    $freeC = [math]::Round((Get-PSDrive C).Free/1GB, 1)
    if ($suites.Count -eq 0 -and $commit -lt $GateGB -and $freeC -ge 10) {
        "quiet at $((Get-Date).ToUniversalTime().ToString('HH:mm:ss'))Z: commit=$commit GB C_free=$freeC GB, no -n 8 suite"
        exit 0
    }
    Start-Sleep -Seconds 15
}
"still busy after $MaxMinutes min"
exit 1
