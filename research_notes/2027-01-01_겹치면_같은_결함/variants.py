"""개발 절반 전용 확인: 촘촘한 격자, 반으로 나누지 않기, 겹침만으로 붙인 이름의 혼동표. 판정에 쓰지 않는다."""
import sys, numpy as np, torch
import overlap as V
mode = sys.argv.pop(1)
if "fine" in mode:
    V.R, V.S = 18, 72
    V.torch_exp = torch.exp
    conv = V.F.conv2d
    g = torch.exp(-torch.arange(-4, 5.) ** 2 / (2 * .8 ** 2)); k = (g[:, None] * g[None] / g.sum() ** 2)[None, None]
    V.F.conv2d = lambda t, _k, padding=4: conv(t, k, padding=padding)
if "full" in mode:                     # 맞출 때와 채점할 때 모두 웨이퍼 전체를 쓴다
    cp = V.cand_polar
    V.cand_polar = lambda m: cp(m[:, [2, 2, 2]])
mt = V.match
def match(C, B, cls):
    out, gap = mt(C, B, cls, chunk=16)
    b = out["F2", 5].numpy()
    V.last = b
    n = len(b) - 900
    y = np.repeat(np.arange(9), 100)
    if len(b) >= 900 and (V.np.bincount(y)[7] == 100):
        p = b[-len(y):].argmax(1) if n > 0 else None
        if p is not None: print("  Scratch 100장을 겹침으로 부른 이름:", dict(zip(V.NAMES, np.bincount(p[600:700], minlength=9).tolist())))
    return out, gap
V.match = match
V.main()
