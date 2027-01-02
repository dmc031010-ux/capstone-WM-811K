# usage: queue_yield.sh <old wrapper pid|0> "<method seed>" ... : let the running job end, retire my old wrapper, then before EVERY run
# yield to other tabs' entries that carry an earlier time than mine; go anyway after 10 idle minutes. Antigravity's 02:53 line already had its 10 minutes.
H=/f/umm_export/HANDOFF.md; P=/c/Users/HoMe/miniconda3/python.exe; old=$1; shift
busy(){ powershell -NoProfile -Command '(Get-CimInstance Win32_Process | Where-Object {$_.Name -eq "python.exe" -and $_.CommandLine -notmatch "mlflow"} | Measure-Object).Count' | tr -d '\r'; }
above(){ grep -E '^20[0-9-]+ [0-9:]+ \| (running|queued)' $H | grep -v 'train_lotfact_ssl' | awk -F'|' '/cf88c9e7\)/{me=$1;next} {o[n++]=$1} END{for(i=0;i<n;i++) if(o[i]<me) c++; print c+0}'; }
while [ "$(busy)" != 0 ]; do sleep 5; done
[ "$old" != 0 ] && kill -KILL $old && echo "$(date +%H:%M) old wrapper retired"
for j in "$@"; do idle=0
  while :; do if [ "$(busy)" = 0 ]; then idle=$((idle+1)); [ "$(above)" = 0 ] && break; [ $idle -ge 60 ] && { echo "earlier entry listed but GPU idle 10 min: going"; break; }; else idle=0; fi; sleep 10; done
  echo "$(date +%H:%M) start $j"; case $j in dream*) s=dream.py; a=${j#dream };; *) s=race.py; a=$j;; esac; $P $s $a > "log_${LT}${j// /_}.txt" 2>&1; grep -E "RESULT|GATE" "log_${LT}${j// /_}.txt" || tail -n 3 "log_${LT}${j// /_}.txt"; done
