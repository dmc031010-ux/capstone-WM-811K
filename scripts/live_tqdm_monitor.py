"""Live multi-GPU tqdm monitor for Colab L4 and Local RTX 4060 training."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

from tqdm import tqdm


_RE_COLAB_METHOD = re.compile(r"--method\s+([^\s]+)|^---\s+([^\s]+)\s+self-supervised", re.MULTILINE)
_RE_COLAB_SSL = re.compile(r"ssl\s+epoch=(\d+)(?:/(\d+))?\s+loss=([0-9.]+)\s+sec=([0-9.]+)")
_RE_COLAB_FT_WAFIX = re.compile(r"^epoch=(\d+)\s+val_macro_f1=([0-9.]+)", re.MULTILINE)
_RE_COLAB_FT_SP = re.compile(r"(?:\[FT\]\s+)?ep(?:och)?=(\d+)/(\d+)\s+loss=([0-9.]+)\s+val_macro=([0-9.]+)")
_RE_COLAB_DONE = re.compile(r"Saved\s+results/|\[task\s+[^\]]+\]\s+(succeeded|failed)", re.IGNORECASE)


def _query_local_gpu() -> str:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 3:
                util, mem_u, mem_t = int(float(parts[0])), float(parts[1]) / 1024.0, float(parts[2]) / 1024.0
                return f"{util}% {mem_u:.1f}/{mem_t:.1f}G"
    except Exception:
        pass
    return "n/a"


def _read_colab_status(default_log: str, meta_path: str) -> dict:
    log_path = default_log
    job_name = "k11.2"
    ssl_total = 50
    ft_total = 90
    if meta_path and os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8-sig") as fh:
                meta = json.load(fh)
            log_path = meta.get("log_path") or log_path
            job_name = meta.get("name") or job_name
            ssl_total = int(meta.get("ssl_total", ssl_total))
            ft_total = int(meta.get("ft_total", ft_total))
        except Exception:
            pass

    state = {
        "desc": f"[Colab L4] {job_name} SSL",
        "n": 0,
        "total": ssl_total,
        "postfix": {"status": "waiting"},
    }
    if not log_path or not os.path.exists(log_path):
        return state

    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except Exception:
        return state

    m_method = _RE_COLAB_METHOD.search(text)
    if m_method:
        detected = m_method.group(1) or m_method.group(2)
        if detected:
            job_name = detected

    ssl_matches = _RE_COLAB_SSL.findall(text)
    ft_wafix = _RE_COLAB_FT_WAFIX.findall(text)
    ft_sp = _RE_COLAB_FT_SP.findall(text)
    done_match = _RE_COLAB_DONE.search(text)

    if ft_sp:
        ep, tot, loss, val_m = ft_sp[-1]
        state["desc"] = f"[Colab L4] {job_name} FT"
        state["n"] = int(ep)
        state["total"] = int(tot)
        state["postfix"] = {"loss": f"{float(loss):.4f}", "val": f"{float(val_m):.4f}"}
    elif ft_wafix:
        ep, val_m = ft_wafix[-1]
        state["desc"] = f"[Colab L4] {job_name} FT"
        state["n"] = int(ep)
        state["total"] = ft_total
        state["postfix"] = {"val": f"{float(val_m):.4f}"}
    elif ssl_matches:
        ep, tot_str, loss, sec = ssl_matches[-1]
        tot = int(tot_str) if tot_str else ssl_total
        state["desc"] = f"[Colab L4] {job_name} SSL"
        state["n"] = int(ep)
        state["total"] = tot
        state["postfix"] = {"loss": f"{float(loss):.4f}", "sec": f"{float(sec):.1f}s"}
    else:
        state["desc"] = f"[Colab L4] {job_name}"
        state["postfix"] = {"status": "init"}

    if done_match:
        verdict = (done_match.group(1) or "DONE").upper()
        state["n"] = state["total"]
        state["postfix"]["status"] = verdict

    return state


def _read_local_status(local_state_path: str) -> dict:
    fallback = {
        "tag": "initializing",
        "preset_idx": 0,
        "preset_total": 3,
        "ep": 0,
        "total_ep": 60,
        "loss": 0.0,
        "val_macro": 0.0,
        "best_val_macro": 0.0,
        "s_f1": 0.0,
        "status": "waiting",
    }
    if not local_state_path or not os.path.exists(local_state_path):
        return fallback
    try:
        with open(local_state_path, encoding="utf-8") as fh:
            data = json.load(fh)
        fallback.update({k: v for k, v in data.items() if v is not None})
    except Exception:
        pass
    return fallback


def _sync_bar(bar: tqdm, desc: str, n: int, total: int, postfix: dict) -> None:
    total = max(int(total), 1)
    n = max(0, min(int(n), total))
    if bar.total != total:
        bar.total = total
    bar.n = n
    bar.set_description_str(desc, refresh=False)
    bar.set_postfix(postfix, refresh=False)
    bar.refresh()


def main() -> None:
    p = argparse.ArgumentParser(description="Live Dual-GPU tqdm monitor")
    p.add_argument("--colab_log", default=r"C:\Users\HoMe\.orca-colab\tasks\task-tq8x67-0295.log")
    p.add_argument(
        "--colab_meta",
        default=r"F:\umm_export\capstone-WM-811K\results\sp_wnet_v2_tourney\colab_active.json",
    )
    p.add_argument(
        "--local_state",
        default=r"F:\umm_export\capstone-WM-811K\results\sp_wnet_v2_tourney\live_progress.json",
    )
    p.add_argument("--interval", type=float, default=2.0)
    args = p.parse_args()

    fmt = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
    bar_colab = tqdm(total=50, position=0, leave=True, dynamic_ncols=True, ascii=True, bar_format=fmt, file=sys.stdout)
    bar_queue = tqdm(total=3, position=1, leave=True, dynamic_ncols=True, ascii=True, bar_format=fmt, file=sys.stdout)
    bar_epoch = tqdm(total=60, position=2, leave=True, dynamic_ncols=True, ascii=True, bar_format=fmt, file=sys.stdout)

    gpu_str = _query_local_gpu()
    last_gpu_poll = time.monotonic()

    try:
        while True:
            now = time.monotonic()
            if now - last_gpu_poll >= 5.0:
                gpu_str = _query_local_gpu()
                last_gpu_poll = now

            c_st = _read_colab_status(args.colab_log, args.colab_meta)
            l_st = _read_local_status(args.local_state)

            _sync_bar(bar_colab, c_st["desc"], c_st["n"], c_st["total"], c_st["postfix"])

            q_idx = int(l_st.get("preset_idx", 0))
            q_tot = int(l_st.get("preset_total", 3))
            tag = str(l_st.get("tag", "waiting"))
            status = str(l_st.get("status", "waiting"))
            _sync_bar(
                bar_queue,
                "[Local 4060 Queue]",
                q_idx,
                q_tot,
                {"model": tag, "status": status},
            )

            ep = int(l_st.get("ep", 0))
            tot_ep = int(l_st.get("total_ep", 60))
            ep_post = {
                "loss": f"{float(l_st.get('loss', 0.0)):.4f}",
                "val": f"{float(l_st.get('val_macro', 0.0)):.4f}",
                "best": f"{float(l_st.get('best_val_macro', 0.0)):.4f}",
                "S": f"{float(l_st.get('s_f1', 0.0)):.3f}",
                "gpu": gpu_str,
            }
            _sync_bar(bar_epoch, f"[Local 4060] {tag}", ep, tot_ep, ep_post)

            time.sleep(max(0.5, args.interval))
    except KeyboardInterrupt:
        pass
    finally:
        bar_epoch.close()
        bar_queue.close()
        bar_colab.close()


if __name__ == "__main__":
    main()
