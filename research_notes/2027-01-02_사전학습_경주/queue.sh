# usage: queue.sh "<method seed>" ... : my turn = no entry with an EARLIER time (file position is ignored) and no python job. Gives up loudly after 20 idle minutes.
H=/f/umm_export/HANDOFF.md; P=/c/Users/HoMe/miniconda3/python.exe
busy(){ powershell -NoProfile -Command '(Get-CimInstance Win32_Process | Where-Object {$_.Name -eq "python.exe" -and $_.CommandLine -notmatch "mlflow"} | Measure-Object).Count' | tr -d '\r'; }
above(){ grep -E '^20[0-9-]+ [0-9:]+ \| (running|queued)' $H | awk -F'|' '{t=$1; if(/cf88c9e7\)/) me=t; else o[n++]=t} END{for(i=0;i<n;i++) if(o[i]<me) c++; print c+0}'; }
q=0; idle=0; while [ $q -lt 2 ]; do b=$(busy); if [ "$b" = 0 ]; then idle=$((idle+1)); [ "$(above)" = 0 ] && q=$((q+1)); else idle=0; q=0; fi; [ $idle -ge 60 ] && { echo "earlier entry listed but GPU idle 10 min: going"; break; }; sleep 10; done
sed -i -E 's/\| queued \(cf88c9e7\)/| running (cf88c9e7)/' $H
for j in "$@"; do while [ "$(busy)" != 0 ]; do sleep 10; done; echo "$(date +%H:%M) start $j"; $P race.py $j > "log_${j// /_}.txt" 2>&1; grep RESULT "log_${j// /_}.txt" || tail -n 3 "log_${j// /_}.txt"; done
