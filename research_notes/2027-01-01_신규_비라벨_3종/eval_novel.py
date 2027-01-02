"""Evaluate novel SSL encoders on y5_s0 (exact eval_half.py protocol + per-class F1).

Supports both local mode (reads wafer_cache via mmap) and Colab mode (--stage_dir).
usage:
  Local: eval_novel.py 0 R1=diegrid_similar_die U10=half_H RG=dierg_RG SP=simpt_SP
  Colab: eval_novel.py 0 --stage_dir colab_stage --out /tmp/eval_s0.json RG=/tmp/dierg_RG.pt SP=/tmp/simpt_SP.pt
"""
import argparse
import json
import os
import sys
import warnings

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]

from common_novel import build_rzp_encoder, cap, load_staged_y5, peak
from wafer.data import CLASSES, unpack2bit
from wafer.models import to_input

CACHE = r"F:\umm_export\umm_models\wafer_cache"
SC = r"C:\Users\HoMe\AppData\Roaming\orca\chat-scratch\a199de6b93e9ff9ec5f0b0b7a8aa726b\unl"
OUT_DIR = os.path.join(ROOT, "results", "novel_unlabeled_v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--stage_dir")
    p.add_argument("--out")
    p.add_argument("specs", nargs="+", help="NAME=tag_or_pt_path ...")
    a = p.parse_args()

    torch.set_num_threads(4)
    cap(2.0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s = a.seed

    if a.stage_dir:
        packed_u, packed_e, u, e, b = load_staged_y5(a.stage_dir, seed=s)
        iu = ie = None
    else:
        Y = np.load(os.path.join(CACHE, "wm811k_labels.npy"))
        z = np.load(os.path.join(SC, f"y5_s{s}.npz"))
        iu, ie = z["Ui"], z["Ei"]
        u, e = Y[iu], Y[ie]
        b = np.load(os.path.join(SC, "y5_blob.npy"))
        P = np.load(os.path.join(CACHE, "wm811k_96_packed.npy"), mmap_mode="r")
        packed_u = packed_e = None

    N = len(u)
    i_top = np.flatnonzero((b + np.random.default_rng(0).random(N) * 0.5).argsort().argsort() / N >= 0.8)
    w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.0)

    def feat(val):
        if val.endswith(".pt") and os.path.exists(val):
            path = val
        else:
            path = os.path.join(CACHE, "ver3", "runs", "wmr131k_rzp", "p0.05", f"seed{s}", f"{val}_wmr131k_rzp_e50.pt")
        m = build_rzp_encoder(dev)
        sd = torch.load(path, map_location=dev, weights_only=True)
        r = m.load_state_dict(sd, strict=False)
        print(f"  loaded {os.path.basename(path)}: missing={r.missing_keys} unexpected={r.unexpected_keys}", flush=True)
        assert not r.missing_keys, f"Missing keys in {path}: {r.missing_keys}"
        m.eval()
        out_pair = []
        with torch.inference_mode():
            for is_u in (True, False):
                chunks = []
                if a.stage_dir:
                    arr_src = packed_u if is_u else packed_e
                    for st in range(0, len(arr_src), 256):
                        xb = to_input(unpack2bit(torch.from_numpy(arr_src[st:st + 256]).to(dev)))
                        chunks.append(m(xb).cpu().numpy())
                else:
                    ix = iu if is_u else ie
                    for st in range(0, len(ix), 256):
                        xb = to_input(unpack2bit(torch.from_numpy(np.array(P[ix[st:st + 256]], copy=True)).to(dev)))
                        chunks.append(m(xb).cpu().numpy())
                out_pair.append(np.concatenate(chunks, axis=0))
        return out_pair

    def metrics(pred):
        c = np.zeros((9, 9))
        np.add.at(c, (e, pred), w)
        f = 2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)
        return float(100.0 * f.mean()), float(100.0 * f[6]), {CLASSES[k]: round(float(100.0 * f[k]), 2) for k in range(9)}

    R = {}
    for spec in a.specs:
        name, val = spec.split("=", 1)
        U, E = feat(val)
        mu, sd = U.mean(0), U.std(0) + 1e-6
        U = ((U - mu) / sd).astype(np.float32)
        E = ((E - mu) / sd).astype(np.float32)

        def lin_pred(t):
            return LogisticRegression(C=1.0, max_iter=100).fit(U, t).predict(E)

        ceil_mac, ceil_scr, ceil_pc = metrics(lin_pred(u))
        R[name] = {
            "source": val,
            "ceiling": [ceil_mac, ceil_scr],
            "ceiling_per_class": ceil_pc,
        }
        for K in (10, 20, 30):
            vals = []
            for r in range(6):
                km = KMeans(K, n_init=1, random_state=100 * s + r, max_iter=40).fit(U[i_top])
                med = km.transform(U[i_top]).argmin(0)
                t = np.full(N, 8)
                t[i_top] = u[i_top[med]][km.labels_]
                mac, scr, _ = metrics(lin_pred(t))
                vals.append([mac, scr])
            R[name][str(K)] = {
                "mean_macro": float(np.mean([v[0] for v in vals])),
                "mean_scr": float(np.mean([v[1] for v in vals])),
                "runs_macro": [round(v[0], 2) for v in vals],
            }
        print(
            f"s{s} {name:4s} | ceiling {ceil_mac:.1f} (Scr {ceil_scr:.1f}) | "
            + " ".join(f"K={K}: {R[name][str(K)]['mean_macro']:.1f} (Scr {R[name][str(K)]['mean_scr']:.1f})" for K in (10, 20, 30))
            + f" | peak={peak()[0]:.2f}GB",
            flush=True,
        )
        print(f"       per-class: {ceil_pc}", flush=True)

    out_path = a.out or os.path.join(OUT_DIR, f"eval_s{s}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    old = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    old.update(R)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(old, fh, indent=2, ensure_ascii=False)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
