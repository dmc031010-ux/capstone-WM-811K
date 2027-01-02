#!/bin/bash
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4; PY=/c/Users/HoMe/miniconda3/python.exe
$PY -B -u e1.py 0 --gpusmoke || exit 1
for s in 0 1 2; do $PY -B -u e1.py $s || exit 1; done
