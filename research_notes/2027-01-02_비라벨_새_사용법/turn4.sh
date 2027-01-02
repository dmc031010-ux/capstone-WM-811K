#!/bin/bash
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4; PY=/c/Users/HoMe/miniconda3/python.exe
$PY -B -u m2.py 0 agree --gpusmoke && $PY -B -u m2.py 0 agree && $PY -B -u m2.py 0 agree0
