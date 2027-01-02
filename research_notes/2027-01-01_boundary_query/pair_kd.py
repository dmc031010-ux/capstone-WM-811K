"""경계 고르게 증류: 비라벨을 뽑는 무게만 바꾼다. 나머지는 scripts/run_dp_kd.py 의 raw_kd(교사 하나)와 같다.
사용: python -u pair_kd.py --teacher_mode raw_kd --init_from_ssl --seed S --out results/pair_kd --tag random_pair_kd_ssl"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import run_dp_kd as R


def pair_weights(p, power=None):
    p, w = p.astype(np.float64), 0.0
    for a, b in itertools.combinations(range(p.shape[1]), 2):
        q = p[:, a] * p[:, b]
        w = w + q / q.sum()
    print("뽑힐 무게가 큰 웨이퍼 1,000장의 몫", round(float(np.sort(w)[-1000:].sum() / w.sum()), 3),
          "| 교사 이름별 몫", np.round(np.bincount(p.argmax(1), weights=w / w.sum(), minlength=9), 3).tolist(), flush=True)
    return w / w.sum()


R.make_unlab_weights_pow = pair_weights
if __name__ == "__main__":
    R.main()
