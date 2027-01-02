#!/bin/bash
# gate.sh NEED_MB LOG command...: waits (up to 15 min) until free RAM is at least NEED_MB (= peak of the command + 3 GB), then runs the command once
need=$1; log=$2; shift 2
for i in $(seq 1 180); do
  free=$(powershell.exe -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r')
  if [ "$free" -ge "$need" ]; then
    echo "start $(date '+%H:%M:%S') free $free MB" > "$log"
    PYTHONDONTWRITEBYTECODE=1 "$@" >> "$log" 2>&1; echo "exit $? $(date '+%H:%M:%S')" >> "$log"; exit 0
  fi
  sleep 4
done
echo "no free RAM for 15 min" > "$log"
