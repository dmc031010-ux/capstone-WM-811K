#!/bin/bash
# GPU에서 3 step 점검 뒤 시드 0. sup보다 높은 팔만 0장 대조
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4; PY=/c/Users/HoMe/miniconda3/python.exe
$PY -B -u m.py 0 veto worst share mix --gpusmoke || exit 1
$PY -B -u m.py 0 veto worst share mix || exit 1
N=$($PY -B -X utf8 -c "
import json; f=lambda a: json.load(open(f'../../results/unl_new/{a}_s0.json'))['hidden']['all']['macro_f1']
print(*[a+'0' for a in ('veto','worst','share') if f(a)>f('sup')])" | tr -d '\r')
echo "0장 대조: ${N:-없음}"; [ -z "$N" ] || $PY -B -u m.py 0 $N
