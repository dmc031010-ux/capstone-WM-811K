# 남은 RAM이 need(GB)+3 이상일 때만 파이썬을 시작한다. 사용: wait_run.sh need script log
while :; do
 f=$(powershell.exe -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r')
 [ "$f" -ge $(( $1 + 3072 )) ] && break; sleep 20; done
echo "free ${f}MB $(date +%T)"; C:/Users/HoMe/miniconda3/python.exe -X utf8 -W ignore -u "$2" 2>&1 | tee "$3"; exit ${PIPESTATUS[0]}
