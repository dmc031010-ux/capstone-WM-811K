# usage: run.sh <unlab|lab> <seed...>   끊기면 같은 명령을 다시 실행하면 .ckpt 에서 이어진다
cd "$(dirname "$0")"; PY=/c/Users/HoMe/miniconda3/python.exe; A=$1; shift; L=../../results/ssl_real_defects/$A; mkdir -p $L
for s in "$@"; do
 echo "$(date +%T) ssl $A s$s"; $PY -X utf8 -u ssl_real.py $A $s >> $L/ssl_s$s.log 2>&1 || { echo "FAILED ssl s$s"; tail -15 $L/ssl_s$s.log; exit 1; }
 tail -2 $L/ssl_s$s.log; echo "$(date +%T) ft s$s"; $PY -X utf8 -u ft.py $A $s >> $L/ft_s$s.log 2>&1 || { echo "FAILED ft s$s"; tail -15 $L/ft_s$s.log; exit 1; }
 tail -2 $L/ft_s$s.log
done; echo "$(date +%T) DONE $A $*"
