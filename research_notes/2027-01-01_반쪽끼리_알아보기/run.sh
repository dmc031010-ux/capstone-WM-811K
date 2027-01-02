# usage: run.sh <H|HA|H0> <seed...>   끊기면 같은 명령으로 .ckpt 에서 이어진다
cd "$(dirname "$0")"; PY=/c/Users/HoMe/miniconda3/python.exe; A=$1; shift; L=../../results/ssl_half/$A; mkdir -p $L
for s in "$@"; do
 echo "$(date +%T) ssl $A s$s"; $PY -X utf8 -u ssl_half.py $A $s >> $L/ssl_s$s.log 2>&1 || { echo "FAILED"; tail -15 $L/ssl_s$s.log; exit 1; }
 tail -1 $L/ssl_s$s.log; $PY -X utf8 -u eval_half.py $s R1=diegrid_similar_die $A=half_$A || exit 1
done; echo "$(date +%T) DONE $A $*"
