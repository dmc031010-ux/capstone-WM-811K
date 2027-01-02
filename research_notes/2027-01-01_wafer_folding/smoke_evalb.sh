for f in 0 1; do /c/Users/HoMe/miniconda3/python.exe -W ignore -u nets_b.py 99 $f 20 cpu gap,cell 8 32 || exit 1; done
EVERY=15 /c/Users/HoMe/miniconda3/python.exe -W ignore -u evalb.py 20 99 cpu 6.95 99
