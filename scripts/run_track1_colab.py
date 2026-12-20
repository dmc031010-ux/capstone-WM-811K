"""Colab runner for Track 1 (k11.x pretraining + FT + frozen/stratified evaluation)."""

import argparse
import os
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="k11.2")
    args = p.parse_args()

    m = args.method
    m_tag = m.replace(".", "_")
    enc_ckpt = f"/content/wafer_cache/ver3/runs/resnet18/p0.05/seed0/simclr_cmv_{m_tag}_e50.pt"
    ft_dir = f"runs/resnet18/p0.05/seed0/{m}_ssl50_ft30"
    out_json = f"results/{m_tag}_eval.json"

    cmds = [
        [
            sys.executable,
            "wafixmatch.py",
            "run",
            "--cache",
            "/content/wafer_cache",
            "--frac",
            "0.05",
            "--method",
            m,
            "--seed",
            "0",
        ],
        [
            sys.executable,
            "scripts/eval_frozen_and_stratified.py",
            "--cache",
            "/content/wafer_cache",
            "--dies",
            "/content/wafer_cache/wm811k_shapes_dies.npy",
            "--encoders",
            f"{m}={enc_ckpt}",
            "--ft_dirs",
            f"{m}={ft_dir}",
            "--out",
            out_json,
        ],
    ]
    for cmd in cmds:
        print(">>>", " ".join(cmd), flush=True)
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise SystemExit(res.returncode)

    if os.path.exists(out_json):
        print(f"=== {out_json} ===", flush=True)
        with open(out_json, encoding="utf-8") as fh:
            print(fh.read(), flush=True)


if __name__ == "__main__":
    main()
