# The CPU queue of the night, beside the GPU cell: one light numpy job after another. A job starts when the commit charge is below its gate
# (one process of about 1.5 GB: 72; four to eight small ones, 2 to 3 GB: 70; the limit of the machine is 82 to 85) and C: has 10 GB free.
PY=C:/Users/Step/miniforge3/envs/nt/python; export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
look() { powershell -NoProfile -Command "\$os=Get-CimInstance Win32_OperatingSystem; '{0} {1}' -f [int]((\$os.TotalVirtualMemorySize-\$os.FreeVirtualMemory)/1MB), [int]((Get-PSDrive C).Free/1GB)" | tr -d '\r'; }
gate() { while :; do set -- "$1" "$2" $(look); [ -n "$4" ] && [ "$3" -lt "$1" ] && [ "$4" -ge 10 ] && break; sleep 15; done; echo "$(date '+%H:%M:%S') commit $3 GB, C: $4 GB, start: $2"; }
cd "d:/Разобрать/nt/nt_hyp_night/runs/experiments"
gate 72 ladder_check; (cd tail_reversal_s1 && $PY ladder_check.py > out/ladder_check.log 2>&1); echo "$(date '+%H:%M:%S') ladder_check done ($?)"
gate 72 ladder_worst; (cd tail_reversal_s1 && $PY ladder_worst.py > out/ladder_worst.log 2>&1); echo "$(date '+%H:%M:%S') ladder_worst done ($?)"
gate 70 freshness; (cd freshness_s1 && $PY run.py 8 > out/run.log 2>&1 && $PY report.py > out/report.txt 2>&1); echo "$(date '+%H:%M:%S') freshness done ($?)"
gate 70 planted_boot; (cd seriesnet_s1 && $PY planted_boot.py 4 > out/planted_boot.log 2>&1); echo "$(date '+%H:%M:%S') planted_boot done ($?)"
(cd seriesnet_s1 && $PY report.py > out/report.log 2>&1); echo "$(date '+%H:%M:%S') seriesnet report done ($?)"
