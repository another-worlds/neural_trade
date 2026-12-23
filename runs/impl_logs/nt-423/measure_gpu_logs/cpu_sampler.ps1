param([string]$Out, [string]$Lock)
"time,cpu_load_pct" | Out-File -FilePath $Out -Encoding utf8
while (Test-Path $Lock) {
  $l = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
  "$(Get-Date -Format 'HH:mm:ss'),$l" | Out-File -FilePath $Out -Append -Encoding utf8
  Start-Sleep -Seconds 10
}
