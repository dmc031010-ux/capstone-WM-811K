#!/bin/bash
# ends when no GPU job of another tab (pool_kd, retest) has been running for about 80 s, at most 2 h
n=0
for i in $(seq 1 360); do
  if powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\").CommandLine" | grep -q "pool_kd\|retest\.py"; then n=0; else n=$((n+1)); fi
  [ $n -ge 4 ] && { echo "free $(date '+%H:%M:%S')"; exit 0; }
  sleep 20
done
echo "still busy after 2 h"
