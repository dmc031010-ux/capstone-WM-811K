"""같은 LLM이 같은 문장을 읽고 웨이퍼를 직접 판정하는 대조. 사용: judge.py SET.npz OUT.json CLAUDE [묶음 수]

웨이퍼 12장씩, 한 장에 그림 하나(384x384). 도구, 프로젝트 파일, 메모리는 끈다.
"""
import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

PER, WORKERS = 12, 4
GREY = np.array([255, 200, 0], np.uint8)               # 0 웨이퍼 밖, 1 합격, 2 불합격
HERE = os.path.dirname(os.path.abspath(__file__))
RULES = re.search(r"(P1: .*?\n)P8: ", open(os.path.join(HERE, "..", "prompt8.txt"), encoding="utf-8").read(), re.S).group(1)
TEXT = f"""Each of the {{n}} images above is a map of one disc-shaped object divided into a grid of cells. White: outside the disc. Light grey: the cell passed. Black: the cell failed. Healthy discs already contain some scattered failing cells.

An engineer describes seven failure patterns in words.

{RULES}
Every disc above has exactly one of these patterns. Look at each disc carefully and decide which pattern fits it best.

Reply with a JSON list of {{n}} strings, one per image in the order shown, for example ["P1", "P4", ...], and nothing else."""


def png(x):
    b = io.BytesIO()
    Image.fromarray(np.repeat(np.repeat(GREY[x], 4, 0), 4, 1)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def ask(xs, claude):
    content = []
    for i, x in enumerate(xs):
        content += [{"type": "text", "text": f"Image {i + 1}:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png(x)}}]
    content.append({"type": "text", "text": TEXT.format(n=len(xs))})
    msg = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
    cmd = [claude, "-p", "--safe-mode", "--strict-mcp-config", "--tools", "", "--no-session-persistence", "--model", "claude-opus-5-6",
           "--system-prompt", "You are a careful visual inspector.", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
    r = subprocess.run(cmd, input=msg, capture_output=True, text=True, encoding="utf-8", timeout=400, cwd=tempfile.mkdtemp())
    res = [e for e in map(json.loads, filter(None, r.stdout.splitlines())) if e.get("type") == "result"]
    if not res or res[-1].get("is_error"):
        return None, (r.stdout[-300:] + r.stderr[-300:])
    ans = json.loads(re.search(r"\[.*\]", res[-1]["result"], re.S).group(0))
    assert len(ans) == len(xs) and set(ans) <= {f"P{k}" for k in range(1, 8)}, ans
    return ans, dict(ms=res[-1].get("duration_ms"), usage=res[-1].get("usage", {}))


def main():
    d, out, claude = np.load(sys.argv[1]), sys.argv[2], sys.argv[3]
    parts = [range(i, min(i + PER, len(d["x"]))) for i in range(0, len(d["x"]), PER)][:int(sys.argv[4]) if len(sys.argv) > 4 else None]
    done = json.load(open(out)) if os.path.exists(out) else {}
    todo = [p for p in parts if str(p[0]) not in done]
    with ThreadPoolExecutor(WORKERS) as ex:
        for p, (ans, info) in zip(todo, ex.map(lambda p: ask(d["x"][p[0]:p[-1] + 1], claude), todo)):
            print(p[0], ans, info if ans is None else (info["ms"], info["usage"].get("input_tokens"), info["usage"].get("cache_creation_input_tokens"), info["usage"].get("output_tokens")), flush=True)
            if ans is not None:
                done[str(p[0])] = dict(ans=ans, **info)
                json.dump(done, open(out, "w"))
    print(len(done), "of", len(parts), "groups done")


if __name__ == "__main__":
    main()
