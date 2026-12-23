#!/usr/bin/env bash
LOG="D:/Разобрать/nt/nt_scratch_1223/nt434/gpu_console.log"
until grep -q "^trial 8 " "$LOG"; do sleep 2; done
taskkill //F //PID 3751554 >> "$LOG" 2>&1
echo "GPU run 1 stopped after trial 8 at $(date '+%Y-%m-%d %H:%M:%S') (GPU budget; trial 12 runs on the CPU)" >> "$LOG"
