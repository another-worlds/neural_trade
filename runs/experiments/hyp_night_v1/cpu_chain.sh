# The CPU queue of the night, beside the GPU cell: one line per job, started when the commit charge is below 62 GB.
PY=C:/Users/Step/miniforge3/envs/nt/python; export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
commit() { powershell -NoProfile -Command "\$os=Get-CimInstance Win32_OperatingSystem; [int]((\$os.TotalVirtualMemorySize-\$os.FreeVirtualMemory)/1MB)" | tr -d '\r'; }
gate() { until c=$(commit); [ -n "$c" ] && [ "$c" -lt "${1:-62}" ]; do sleep 20; done; echo "$(date '+%H:%M:%S') commit $c GB, start: $2"; }
cd "d:/Разобрать/nt/nt_hyp_night/runs/experiments"
gate 63 resting; (cd tail_reversal_s1 && $PY resting.py > out/resting.log 2>&1); echo "$(date '+%H:%M:%S') resting done ($?)"
gate 63 ladder_check; (cd tail_reversal_s1 && $PY ladder_check.py > out/ladder_check.log 2>&1); echo "$(date '+%H:%M:%S') ladder_check done ($?)"
until [ "$(ls learned_periods_s1/out/20*.json 2>/dev/null | wc -l)" -ge 26 ] || grep -q Traceback learned_periods_s1/out/run.log; do sleep 15; done; echo "$(date '+%H:%M:%S') learned_periods finished"
gate 62 planted_boot; (cd seriesnet_s1 && $PY planted_boot.py 4 > out/planted_boot.log 2>&1); echo "$(date '+%H:%M:%S') planted_boot done ($?)"
(cd seriesnet_s1 && $PY report.py > out/report.log 2>&1); echo "$(date '+%H:%M:%S') seriesnet report done ($?)"
gate 62 freshness; (cd freshness_s1 && $PY run.py 8 > out/run.log 2>&1 && $PY report.py > out/report.txt 2>&1); echo "$(date '+%H:%M:%S') freshness done ($?)"
