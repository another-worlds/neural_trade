# NT-337: memory guard for the implementer's own heavy runs (RUNBOOK "Traps on this machine": the page file grows into
# C:). Every 10 s: if C: has under MinFreeGB, stop every python process whose command line matches Pattern (and its
# children), log it, and exit. Exits on its own after MaxMinutes, or when no process matches for 2 minutes.
# Usage: powershell -File guard_c.ps1 -Pattern "<regex>" -Log <file> [-MinFreeGB 5] [-MaxMinutes 120]
param([string]$Pattern, [string]$Log, [double]$MinFreeGB = 5, [int]$MaxMinutes = 120)
$deadline = (Get-Date).AddMinutes($MaxMinutes)
$idle = 0
while ((Get-Date) -lt $deadline) {
    $procs = Get-CimInstance Win32_Process
    $mine = @($procs | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match $Pattern })
    if ($mine.Count -eq 0) { $idle += 1; if ($idle -ge 12) { exit 0 } } else { $idle = 0 }
    $freeC = (Get-PSDrive C).Free / 1GB
    if ($freeC -lt $MinFreeGB -and $mine.Count -gt 0) {
        $all = New-Object System.Collections.ArrayList
        $queue = @($mine | ForEach-Object { $_.ProcessId })
        while ($queue.Count -gt 0) {
            $id = $queue[0]; $queue = @($queue | Select-Object -Skip 1)
            [void]$all.Add($id)
            $queue += @($procs | Where-Object { $_.ParentProcessId -eq $id } | ForEach-Object { $_.ProcessId })
        }
        foreach ($id in $all) { Stop-Process -Id $id -Force -Confirm:$false -ErrorAction SilentlyContinue }
        $os = Get-CimInstance Win32_OperatingSystem
        "$((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss'))Z guard: C: $([math]::Round($freeC,2)) GB free; stopped $($all.Count) processes matching '$Pattern'; commit after $([math]::Round(($os.TotalVirtualMemorySize - $os.FreeVirtualMemory)/1MB,1)) GB" | Out-File -FilePath $Log -Append -Encoding utf8
        exit 2
    }
    Start-Sleep -Seconds 10
}
exit 0
