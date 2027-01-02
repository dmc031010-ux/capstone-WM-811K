#!/bin/bash
# 사용: wait_run.sh <스크립트>. 내 줄이 맨 앞이면 1분, 앞에 멈춘 queued만 있으면 3분 동안 python 작업이 하나도 없을 때 시작한다. 다른 세션의 줄은 고치지 않는다.
H=/f/umm_export/HANDOFF.md; idle=0
st(){ powershell.exe -NoProfile -Command '$f=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB; $a=@(Get-CimInstance Win32_Process); if($a.Count -lt 10){"99 0"}else{$n=@($a | Where-Object {$_.Name -eq "python.exe" -and $_.CommandLine -notmatch "mlflow"}).Count; "{0} {1:N1}" -f $n,$f}' | tr -d '\r'; }
for i in $(seq 1 650); do
  read n ram <<< "$(st)"; up=$(sed '/tab 7a7809b1/,$d' $H | grep -v '2027-01-02 02:53' | grep -cE '^20.*\| (running|queued)'); need=18; [ "$up" = 0 ] && need=6
  if [ "$n" = 0 ] && [ -n "$ram" ] && awk "BEGIN{exit !($ram>=3.0)}"; then idle=$((idle+1)); else idle=0; fi
  if [ $idle -ge $need ]; then
    echo "$(date +%H:%M:%S) 시작 (앞줄 ${up}개, 여유 ${ram}GB)"; sed -i -E '/tab 7a7809b1\)/s/^(20[0-9-]+ )[0-9:]+ \| queued/\1'"$(date +%H:%M)"' | running/' $H
    (sleep 20; echo "시작 직후 python 작업: $(st)") & bash "$1"; rc=$?; sed -i '/^20.*running (tab 7a7809b1)/d' $H; echo "$(date +%H:%M:%S) 끝 exit=$rc"; exit $rc
  fi; sleep 10
done; echo "차례가 오지 않음"; exit 3
