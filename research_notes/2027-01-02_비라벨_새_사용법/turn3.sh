#!/bin/bash
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4; PY=/c/Users/HoMe/miniconda3/python.exe
$PY -B -u m.py 0 twin twin0 mix0 --gpusmoke || exit 1
$PY -B -u m.py 0 twin mix0 && $PY -B -u m.py 1 sup mix mix0 && $PY -B -u m.py 2 sup mix mix0 || exit 1
N=$($PY -B -X utf8 -c "
import json; f=lambda a: json.load(open(f'../../results/unl_new/{a}_s0.json'))['hidden']['all']['macro_f1']
print('twin0' if f('twin')>f('sup') else '')" | tr -d '\r'); [ -z "$N" ] || $PY -B -u m.py 0 twin0
