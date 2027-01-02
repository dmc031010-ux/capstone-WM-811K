"""y23 집계·판정 (val 만). S, K4 (power 0): 묶음 0 runs/y16, 1·2 runs/y20. KA = y21-A (runs/y21). SA: runs/y23. ft.history·ft.val.all·ft.last_val.all·valprobs 만 읽는다. --selftest: 판정 함수 시험. --dry: SA 자리에 S 를 넣어 코드만 시험."""
import json, sys
import numpy as np
sys.dont_write_bytecode = True
C = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]; I = C.index; SC = 6; DRY = "--dry" in sys.argv
MIN = ["Near-full", "Donut", "Random", "Scratch", "Loc"]; LS = [(L, s) for L in range(3) for s in range(3)]; ARM = ("S", "SA", "K4", "KA"); EPS = 1e-9  # 경계값 비교의 부동소수점 오차만 흡수


def verdict(dm, ds):
    """dm, ds: 9쌍 KA − SA (LS 순서), 61-90 macro / Scratch F1"""
    g = lambda v: np.asarray(v, float).reshape(3, 3).mean(1); c = [bool((g(dm) > EPS).all()), float(np.mean(dm)) >= .008 - EPS, bool((g(ds) > EPS).all())]
    return c, "유지됨" if all(c) else "부분 유지" if c[0] else "유지 안 됨"


def selftest():
    T = [([.008] * 9, [.1] * 9, "유지됨"), ([.838 - .830] * 9, [.1] * 9, "유지됨"), ([.0079] * 9, [.1] * 9, "부분 유지"), ([.03] * 6 + [0.] * 3, [.1] * 9, "유지 안 됨"), ([.03] * 6 + [-.001] * 3, [.1] * 9, "유지 안 됨"), ([.03] * 9, [.1] * 6 + [0.] * 3, "부분 유지"), ([.05, -.01, .01] * 3, [.1] * 9, "유지됨"), ([-.01] * 9, [.1] * 9, "유지 안 됨"), ([.03] * 9, [-.01] * 9, "부분 유지")]
    ok = True
    for a, b, e in T: v = verdict(a, b)[-1]; ok &= v == e; print("OK  " if v == e else "FAIL", e, v)
    print("selftest", ok); return ok


def f1(cm): t = np.diag(cm); return 2 * t / np.maximum(cm.sum(0) + cm.sum(1), 1)


def load(a, L, s):
    src = "S" if a == "SA" and DRY else a; r, t = {"SA": ("y23", f"SA_lab{L}"), "KA": ("y21", f"A_lab{L}")}.get(src, ("y16" if L == 0 else "y20", f"{src}_wc_lab{L}")); d = json.load(open(f"runs/{r}/{t}_s{s}_eval.json", encoding="utf8")); f = d["ft"]; h = f["history"]
    assert d["label_seed"] == L and d["seed"] == s and d["n_labeled"] == 6919 and d["schedule"] == "warmcos" and d["no_test"] and [e["epoch"] for e in h] == list(range(1, 91)) and d.get("sample_pow", 0) == (.5 if src in ("SA", "KA") else 0) and not d.get("shrink")
    assert d["enc_ckpt"].replace("\\", "/").endswith(f"seed{s}/" + ("simclr_random_cut_e50.pt" if a[0] == "S" else "k13_4_lab0_e50.pt"))
    m = np.array([e["val_macro_f1"] for e in h]); pc = np.array([[e["val_per_class_f1"][c] for c in C] for e in h]); assert np.isfinite(m).all() and abs(m.max() - f["val"]["all"]["macro_f1"]) < 1e-9 and int(m.argmax()) + 1 == f["best_epoch"]
    z = np.load(f"runs/{r}/ver3ft_resnet18_{t}_s{s}_valprobs.npz"); return dict(best=m.max(), bep=f["best_epoch"], late=m[60:].mean(), sd=m[60:].std(), last=m[89], lpc=pc[60:].mean(0), bpc=f1(np.array(f["val"]["all"]["confusion"])), cl=np.array(f["last_val"]["all"]["confusion"]), vi=z["val_idx"], p=z["last"].argmax(1))


def main():
    if DRY: print("*** --dry: SA 자리에 S (power 0) 를 넣은 코드 시험. 결과 아님 ***")
    W = {(a, *q): load(a, *q) for a in ARM for q in LS}; vi = W[("S", 0, 0)]["vi"]; assert all(np.array_equal(r["vi"], vi) for r in W.values()); print(f"val_idx {len(W)}개 서로 같음\n\n[첫 표] 묶음 seed 팔 | best (ep) | 61-90 | SD | ep90")
    G = lambda a, g: np.array([g(W[(a, *q)]) for q in LS]); D = lambda x, y, g: G(x, g) - G(y, g); late = lambda r: r["late"]; sc = lambda r: r["lpc"][SC]
    for q in LS:
        for a in ("SA", "KA"): r = W[(a, *q)]; print(f"{q[0]} {q[1]} {a} | {r['best']:.6f} ({r['bep']}) | {r['late']:.6f} | {r['sd']:.4f} | {r['last']:.6f}")
    show = lambda n, v: print(f"  {n:22s} " + " ".join(f"{u:+.6f}" for u in v) + " | 묶음 " + " ".join(f"{u:+.6f}" for u in v.reshape(3, 3).mean(1)) + f" | 평균 {v.mean():+.6f} 양수 {(v > 0).sum()}/9")
    dm, dsc = D("KA", "SA", late), D("KA", "SA", sc); c, v = verdict(dm, dsc); print("\n[KA - SA] 쌍 순서 = 묶음 0(s0,1,2), 1, 2"); show("macro 61-90", dm); show("Scratch F1 61-90", dsc); print(f"  조건 1-3: {c} => 판정: {v}")
    for n, k in (("best", "best"), ("ep90", "last"), ("SD", "sd")): show(n, D("KA", "SA", lambda r: r[k]))
    print("  인코더 seed 하나 뺀 6쌍 macro: " + " ".join(f"-s{o} {np.mean([u for u, q in zip(dm, LS) if q[1] != o]):+.6f}" for o in range(3)))
    for j in MIN: u = D("KA", "SA", lambda r: r["lpc"][I(j)]); show(f"{j} 61-90" + (" 경보" if u.mean() < -.03 - EPS else ""), u);  print("      -0.03 미만 쌍: " + (", ".join(f"L{q[0]}s{q[1]} {v_:+.4f}" for v_, q in zip(u, LS) if v_ < -.03) or "없음")); u = D("KA", "SA", lambda r: r["bpc"][I(j)]); print(f"      best 참고 평균 {u.mean():+.6f} 양수 {(u > 0).sum()}/9")
    print("\n[2x2] 9회 평균±SD (ddof=1) | S | SA | K4 | KA"); ms = lambda a, g: f"{G(a, g).mean():.4f}±{G(a, g).std(ddof=1):.4f}"
    for n, g in [("macro 61-90", late), ("macro best", lambda r: r["best"]), ("macro ep90", lambda r: r["last"])] + [(f"{k} 61-90", lambda r, j=j: r["lpc"][j]) for j, k in enumerate(C)] + [(f"{k} best", lambda r, j=j: r["bpc"][j]) for j, k in enumerate(C)]: print(f"  {n:16s} | " + " | ".join(ms(a, g) for a in ARM))
    print("\n[power 0.5 의 효과, 관찰만]")
    for n, g in (("macro 61-90", late), ("macro best", lambda r: r["best"]), ("macro ep90", lambda r: r["last"]), ("Scratch 61-90", sc)): show(n + " SA-S", D("SA", "S", g)); show(n + " KA-K4", D("KA", "K4", g)); show(n + " (KA-K4)-(SA-S)", D("KA", "K4", g) - D("SA", "S", g)); show(n + " K4-S", D("K4", "S", g))
    sys.path.insert(0, "C:/Users/annan/umm_y21"); _l = np.load; np.load = lambda p, *a, **k: _l(p, mmap_mode="r") if "packed" in str(p) else _l(p, *a, **k)
    from wafer.data import WM811K
    from scripts.shrink_aug import down_grid, largest
    ds = WM811K("C:/Users/annan/wafer_cache", size=96, split_seed=0); sh = np.load("C:/Users/annan/wafer_cache/wm811k_shapes_dies.npy")[vi]; y = ds.labels[vi]; assert np.array_equal(vi, ds.val); print("\nval_idx == ds.val (split_seed 0) 확인"); print("\n[마지막 epoch, 9회 평균] 팔 | none->결함 | 결함->none | 결함끼리 | 결함 검출 정밀도 | 재현율 | 결함→none 회차별")
    for a in ARM:
        e = []
        for q in LS: m = np.bincount(y * 9 + W[(a, *q)]["p"], minlength=81).reshape(9, 9); assert np.array_equal(m, W[(a, *q)]["cl"]); t = m[:8, :8]; e.append([m[8, :8].sum(), m[:8, 8].sum(), t.sum() - np.trace(t), t.sum() / m[:, :8].sum(), t.sum() / m[:8].sum()])
        e = np.array(e); u = e.mean(0); print(f"  {a:2s} | {u[0]:.1f} | {u[1]:.1f} | {u[2]:.1f} | {u[3]:.3f} | {u[4]:.3f} | {e[:, 1].astype(int).tolist()}")
    print("\n[Scratch, 마지막 epoch, 9회 평균] 팔 | 정밀도 | 재현율 | 맞힘/오검출/놓침 | none->Scratch | Scratch->none")
    for a in ARM: e = np.array([[m[SC, SC] / m[:, SC].sum(), m[SC, SC] / m[SC].sum(), m[SC, SC], m[:, SC].sum() - m[SC, SC], m[SC].sum() - m[SC, SC], m[8, SC], m[SC, 8]] for m in (W[(a, *q)]["cl"] for q in LS)]).mean(0); print(f"  {a:2s} | {e[0]:.3f} | {e[1]:.3f} | {e[2]:.1f}/{e[3]:.1f}/{e[4]:.1f} | {e[5]:.1f} | {e[6]:.1f}")
    print("\n[가장 큰 덩어리 크기별 재현율, 마지막 epoch 9회 평균, 격자 한 변 <= 96] 클래스 크기 (장수) | S | SA | K4 | KA")
    for k in ("Scratch", "Loc", "Edge-Loc", "Center", "Donut", "Edge-Ring", "Random", "Near-full"):
        z = np.nonzero(y == I(k))[0]; j = z[sh[z, :2].max(1) <= 96]; n = np.array([len(largest(down_grid(ds.fetch([vi[i]], "cpu")[0, 0].numpy(), *sh[i, :2]))) for i in j])
        for nm, m in (("<15", n < 15), ("15-30", (n >= 15) & (n <= 30)), (">30", n > 30)):
            if m.sum(): print(f"  {k:9s} {nm:5s} ({m.sum()}) | " + " | ".join(f"{np.mean([(W[(a, *q)]['p'][j[m]] == I(k)).mean() for q in LS]):.3f}" for a in ARM))
        b = z[sh[z, :2].max(1) > 96]
        if len(b): print(f"  {k:9s} 한 변>96, 크기 못 잼 ({len(b)}) | " + " | ".join(f"{np.mean([(W[(a, *q)]['p'][b] == I(k)).mean() for q in LS]):.3f}" for a in ARM))


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1) if "--selftest" in sys.argv else main()
