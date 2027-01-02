# 시드마다 사전학습 뒤 미세조정. 중간에 끊기면 같은 명령을 다시 실행하면 .ckpt 에서 이어진다. usage: run.sh <seed...>
cd "$(dirname "$0")"; PY=/c/Users/HoMe/miniconda3/python.exe; L=../../results/ssl_labeled_only; mkdir -p $L
for s in "$@"; do
 echo "$(date +%T) ssl s$s"; $PY -X utf8 -u ssl_labeled_only.py $s >> $L/ssl_s$s.log 2>&1 || { echo "FAILED ssl s$s"; tail -15 $L/ssl_s$s.log; exit 1; }
 tail -2 $L/ssl_s$s.log; echo "$(date +%T) ft s$s"; $PY -X utf8 -u ft.py $s >> $L/ft_s$s.log 2>&1 || { echo "FAILED ft s$s"; tail -15 $L/ft_s$s.log; exit 1; }
 tail -2 $L/ft_s$s.log
done; echo "$(date +%T) DONE $*"
