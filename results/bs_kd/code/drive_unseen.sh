set -e
cd /content/orca/bskd/code
C=/content/wafer_cache
for s in 0 1 2; do for r in unseen_product; do for t in raw_kd bs_kd; do
python3 -u scripts/run_dp_kd_sp.py --regime $r --teacher_mode $t --seed $s --init_from_ssl --cache $C --dies $C/wm811k_shapes_dies.npy --fail_ratio $C/fail_ratio.npy --out /content/dpkd_root
done; done; done
