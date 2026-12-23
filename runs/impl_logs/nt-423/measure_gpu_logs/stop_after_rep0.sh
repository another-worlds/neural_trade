#!/usr/bin/env bash
LOG="D:/Разобрать/nt/nt_scratch_1223/nt423/measure_console.log"
until grep -q "^rep 0 grouped_off" "$LOG"; do sleep 3; done
echo "stopping the measurement after repeat 0 at $(date '+%Y-%m-%d %H:%M:%S') (decision: one repeat; see measure_gpu.md)" >> "$LOG"
taskkill //F //PID 46192 >> "$LOG" 2>&1
