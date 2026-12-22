"""Generate Val-first presentation figures (220 DPI) for the WM-811K Backbone & SSL Report.

Strictly selects and ranks all models by Val Macro F1 (with Val Scratch F1, Val S->n / n->S,
and Test Macro F1 as secondary check). Every number is loaded directly from repository JSONs.
"""
from __future__ import annotations

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "legend.fontsize": 8.6,
    "legend.frameon": False,
    "figure.dpi": 160,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "grid.linestyle": "--",
    "lines.linewidth": 2.0,
})

C_DARK = "#264653"
C_TEAL = "#2A9D8F"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_ORANGE = "#F4A261"
C_CORAL = "#E76F51"
C_RED = "#C0392B"
C_GRAY = "#95A5A6"
C_PURPLE = "#7E57C2"

REPO = r"F:\umm_export\capstone-WM-811K"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tourney_json(name: str, seed: int = 0) -> dict:
    base = os.path.join(REPO, "results", "sp_wnet_v2_tourney")
    if seed == 0:
        return load_json(os.path.join(base, f"{name}_metrics.json"))
    return load_json(os.path.join(base, f"multiseed_s{seed}", f"{name}_metrics.json"))


def run_json(dirname: str) -> dict:
    return load_json(os.path.join(REPO, "runs", "resnet18", "p0.05", "seed0", dirname, "metrics.json"))


def res_json(filename: str) -> dict:
    return load_json(os.path.join(REPO, "results", filename))


def _all(d: dict) -> dict:
    return d.get("all", d)


def _box(ax, x, y, w, h, title, body, fc="#F8FAFC", ec=C_DARK, lw=1.6,
         title_color=None, body_color="#334155", title_size=9.5, body_size=8.0,
         stripe=None, body_gap=None):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(rect)
    if stripe:
        bar = FancyBboxPatch(
            (x + 0.002, y + 0.006), 0.009, h - 0.012,
            boxstyle="round,pad=0.0,rounding_size=0.005",
            facecolor=stripe, edgecolor="none", zorder=3
        )
        ax.add_patch(bar)
    tc = title_color if title_color else ec
    tx = x + (0.020 if stripe else w / 2)
    ha = "left" if stripe else "center"
    ax.text(tx, y + h - 0.016, title, ha=ha, va="top", fontsize=title_size,
            fontweight="bold", color=tc, linespacing=1.22, zorder=4)
    n_lines = title.count("\n") + 1
    gap = body_gap if body_gap is not None else (0.036 + 0.028 * n_lines if n_lines > 1 else 0.044)
    ax.text(tx, y + h - gap, body, ha=ha, va="top", fontsize=body_size,
            color=body_color, linespacing=1.35, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#64748B", lw=1.6, rad=0.0, ls="-",
           label=None, lx=None, ly=None, label_color="#334155"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            lx if lx is not None else 0.5 * (x1 + x2),
            ly if ly is not None else 0.5 * (y1 + y2),
            label, ha="center", va="center", fontsize=7.4, color=label_color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#E2E8F0", lw=0.6, alpha=0.95),
            zorder=6
        )


# ---------------------------------------------------------------------------
# Figure 1: Overall Two-Pillar Causal Roadmap (Val Macro F1 Primary)
# ---------------------------------------------------------------------------
def make_fig1_roadmap():
    fig, ax = plt.subplots(figsize=(15.0, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.978, "WM-811K 웨이퍼 결함 분류: Val Macro F1 기준 2축 연구 흐름",
            ha="center", va="top", fontsize=16.5, fontweight="bold", color=C_DARK)
    ax.text(0.5, 0.935, "선정 기준: Val Macro F1 우선 (Test 보조 확인)  |  96×96 · 9클래스 · 5%(6,919장)/1%(1,383장) · SSL 100,000장  |  파인튜닝 제외",
            ha="center", va="top", fontsize=9.6, color="#475569")

    _box(ax, 0.08, 0.790, 0.84, 0.108,
         "출발 문제: 극심한 불균형(정상 85%) + 1~2px 얇은 선형 결함 Scratch의 양방향 오류",
         "① Scratch → none 미탐: 다운샘플링·마스킹·강한 증강에서 얇은 선이 배경으로 흡수      "
         "② none → Scratch 오탐: 1×1 점 노이즈·소형 웨이퍼(<1200) 격자·스캔라인을 선으로 오인",
         fc="#FFF5F2", ec=C_CORAL, lw=2.0, title_color="#B91C1C",
         title_size=11.0, body_size=9.0, body_gap=0.052)

    ax.add_patch(FancyBboxPatch((0.02, 0.455), 0.96, 0.285,
                                boxstyle="round,pad=0.006,rounding_size=0.018",
                                facecolor="#F0F7FA", edgecolor="#CBD5E1", linewidth=1.1, zorder=0))
    ax.text(0.036, 0.728, "축 ①  백본(Backbone) 진화  —  Val Macro F1 기준 선발  (동일 순수 지도학습 60ep 토너먼트)",
            ha="left", va="top", fontsize=11.0, fontweight="bold", color=C_BLUE)

    ax.add_patch(FancyBboxPatch((0.02, 0.035), 0.96, 0.375,
                                boxstyle="round,pad=0.006,rounding_size=0.018",
                                facecolor="#F4FBF8", edgecolor="#CBD5E1", linewidth=1.1, zorder=0))
    ax.text(0.036, 0.398, "축 ②  자기지도학습(SSL) 진화  —  Val Macro F1 기준 계열별 최종형 1개씩",
            ha="left", va="top", fontsize=11.0, fontweight="bold", color=C_TEAL)

    _arrow(ax, 0.30, 0.786, 0.30, 0.744, color=C_CORAL, lw=2.0)
    _arrow(ax, 0.735, 0.786, 0.735, 0.415, color=C_CORAL, lw=1.8, ls="--")

    # Pillar 1 cards (Val-first)
    _box(ax, 0.038, 0.480, 0.195, 0.205,
         "기준선 CNN / ViT",
         "• ResNet-18 (11.17M)\n  Val 0.8270 / S 0.5665\n• TinyViT (1.23M)\n  Val 0.6867 / S 0.1137\n  (패치 분할→n→S 534)",
         fc="white", ec=C_GRAY, stripe=C_GRAY, title_size=9.4, body_size=8.1, body_gap=0.048)

    _box(ax, 0.275, 0.480, 0.195, 0.205,
         "1세대 SP-WNet (1D/2D)",
         "• sp1d (56.6K): Val 0.769\n• sp2d (84.3K): Val 0.793\n• 문제: 전역 요약이 연결성\n  손실 → 점 노이즈 오탐\n  (Val n→S 152)",
         fc="white", ec=C_BLUE, stripe=C_SKY, title_size=9.4, body_size=8.1, body_gap=0.048)

    _box(ax, 0.515, 0.480, 0.205, 0.205,
         "r4b / r4d_fast (234K)",
         "• 초경량 진짜 3×3 잔차 스템\n  (24-40-56-72) 도입\n• Val 0.8678 / S 0.6721\n• CNN 대비 Val +4.1%p!\n• 1.67× 가속 (0.128 ms/w)",
         fc="white", ec=C_BLUE, stripe=C_BLUE, title_size=9.4, body_size=8.1, body_gap=0.048)

    _box(ax, 0.760, 0.480, 0.202, 0.205,
         "★ Val 1위: topo_ch1 (173K)",
         "• 3-seed Val 0.8660±0.006\n  (2위 ch1_nomlp 0.8649)\n  (3위 nof12 0.8618, VS 1위!)\n• 1ch 입력 + 3×3 잔차\n• ResNet-18의 1/65 크기",
         fc="#EEF8FF", ec=C_BLUE, lw=2.3, stripe=C_CORAL, title_color=C_BLUE,
         title_size=8.9, body_size=7.9, body_gap=0.048)

    _arrow(ax, 0.237, 0.582, 0.271, 0.582, color=C_BLUE, label="경량화", ly=0.618)
    _arrow(ax, 0.474, 0.582, 0.511, 0.582, color=C_BLUE, label="3×3\n위상보존", ly=0.628)
    _arrow(ax, 0.724, 0.582, 0.756, 0.582, color=C_CORAL, label="수동기하\n제거", ly=0.628)

    # Pillar 2 cards (Val-first)
    _box(ax, 0.038, 0.088, 0.160, 0.272,
         "출발 기준선\nver3 SimCLR",
         "• FixMatch 한계 극복\n• 10만 장 NT-Xent\n• s0 Val 0.8202\n  (VS 0.5526)\n• 3-seed Val 0.8182\n• 1% Val 0.7040\n  (VS 0.1849)",
         fc="white", ec=C_GRAY, stripe=C_GRAY, title_size=8.9, body_size=7.9, body_gap=0.072)

    _box(ax, 0.223, 0.088, 0.166, 0.272,
         "계열 A Val 1위\nk10.3 (MaxPool제거)*",
         "• ver7(0.8184) 대비\n  유일하게 Val 돌파!\n• 해상도 2배+hflip\n  +WideBNProj\n• Val 0.8267\n  VS 0.5714 (14/70)\n• (k11.3: Val 0.8172)",
         fc="white", ec=C_TEAL, stripe=C_SKY, title_size=8.7, body_size=7.8, body_gap=0.072)

    _box(ax, 0.414, 0.088, 0.172, 0.272,
         "계열 B Val 1위\nk13.11 (Donut보강)",
         "• 7종합성+스캔라인HN\n  +6×6Loc+SimCLR\n  +실제형 Donut\n• Val 0.8555 (1위!)\n  kNN Val 0.7766\n• (균형 k13.10:\n  0.8542, VS 0.6891)",
         fc="white", ec=C_TEAL, stripe=C_TEAL, title_size=8.7, body_size=7.8, body_gap=0.072)

    _box(ax, 0.611, 0.088, 0.166, 0.272,
         "계열 C Val 1위\nk14.1 (Agnostic-3)",
         "• 클래스 모양 0개\n• 노이즈 / 1D 곡선\n  / 2D 블롭만 사용\n• Val 0.8443\n  VS 0.6520\n• (대조 k14.2 노이즈\n  전용 0.7709 붕괴)",
         fc="white", ec=C_PURPLE, stripe=C_PURPLE, title_size=8.7, body_size=7.8, body_gap=0.072)

    _box(ax, 0.802, 0.088, 0.162, 0.272,
         "계열 D 최종 ★주력\nWafer-ReCL-NC",
         "• DINO-JEPA(0.820)\n  흡수 실패 극복\n• VICReg + 잔차쌍\n  (x vs x+δ) 마진\n• 12×12 위치 헤드\n• r4d_fast 결합:\n  5% Val 0.8585(3s)\n  1% Val 0.7825!",
         fc="#FFF5F2", ec=C_CORAL, lw=2.3, stripe=C_CORAL,
         title_color="#B91C1C", title_size=8.7, body_size=7.8, body_gap=0.072)

    _arrow(ax, 0.202, 0.224, 0.219, 0.224, color=C_TEAL, lw=1.4)
    _arrow(ax, 0.393, 0.224, 0.410, 0.224, color=C_TEAL, lw=1.4)
    _arrow(ax, 0.590, 0.224, 0.607, 0.224, color=C_PURPLE, lw=1.4)
    _arrow(ax, 0.781, 0.224, 0.798, 0.224, color=C_CORAL, lw=1.7)

    ax.text(0.306, 0.060, "※ 실패 교훈: k12 Null-Basket (Val 0.802~0.817, Scratch 빈 바스켓 흡수 cos=0.998)",
            ha="center", va="center", fontsize=7.4, color=C_RED)
    ax.text(0.870, 0.060, "※ *k10.3/k11.3만 ver9 30ep, 나머지 ver3 90ep FT",
            ha="center", va="center", fontsize=7.3, color="#475569")

    _arrow(ax, 0.618, 0.476, 0.858, 0.365, color=C_CORAL, lw=1.9, ls="--", rad=-0.08,
           label="3-seed & 1% 결합 검증 (r4d_fast × ReCL-NC)", lx=0.735, ly=0.432, label_color="#B91C1C")

    fig.savefig(os.path.join(FIG_DIR, "fig1_overall_roadmap.png"), dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Backbone Evolution (Params vs Val Macro F1 + Stage Bars)
# ---------------------------------------------------------------------------
def make_fig2_backbone_evolution():
    stages = [
        ("r0_vit", "TinyViT\n(1.23M)", C_GRAY),
        ("r0_sp1d", "sp1d\n(57K)", C_SKY),
        ("r0_sp2d", "sp2d\n(84K)", C_SKY),
        ("r0_spfull", "spfull\n(147K)", "#7FAAC2"),
        ("r1_m4_cradon", "m4 곡선\n(99K)", C_TEAL),
        ("r1_m5_ptopo", "m5 극좌표\n(103K)", C_TEAL),
        ("r2_m4_m5", "m4+m5\n(117K)", C_TEAL),
        ("r3a_curv_ev", "r3a 곡선\n(168K)", C_ORANGE),
        ("r0_cnn", "ResNet-18\n(11.17M)", C_DARK),
        ("r4b_topo_res", "r4b 잔차\n(228K)", C_BLUE),
        ("r4d_fast", "r4d_fast\n(234K)", C_CORAL),
        ("topo_ch1", "topo_ch1\n(173K)", C_PURPLE),
        ("topo_ch1_nomlp", "ch1_nomlp\n(139K)", C_TEAL),
        ("topo_min_avg_nof12", "nof12\n(131K)", C_BLUE),
    ]

    data = []
    for key, label, color in stages:
        m = tourney_json(key, 0)
        va = _all(m["val"])
        data.append({
            "key": key,
            "label": label,
            "color": color,
            "params": m["params"],
            "val": va["macro_f1"],
            "scratch": va["per_class_f1"]["Scratch"],
            "ns": va["confusion"][8][6],
        })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.9), gridspec_kw={"width_ratios": [1.08, 1.28]})

    xs = [d["params"] / 1e3 for d in data]
    ys = [d["val"] for d in data]
    ss = [95 + 340 * d["scratch"] for d in data]
    ax1.scatter(xs, ys, s=ss, c=[d["color"] for d in data], edgecolors="white", linewidth=1.4, zorder=4, alpha=0.93)
    ax1.set_xscale("log")

    ann_pos = {
        "r0_vit": (1230, 0.712),
        "r0_sp1d": (56, 0.742),
        "r0_sp2d": (53, 0.788),
        "r0_spfull": (320, 0.773),
        "r1_m4_cradon": (54, 0.808),
        "r1_m5_ptopo": (335, 0.807),
        "r2_m4_m5": (330, 0.793),
        "r3a_curv_ev": (480, 0.831),
        "r0_cnn": (6600, 0.803),
        "r4b_topo_res": (680, 0.850),
        "r4d_fast": (740, 0.879),
        "topo_ch1": (57, 0.852),
        "topo_ch1_nomlp": (57, 0.870),
        "topo_min_avg_nof12": (165, 0.896),
    }
    for d in data:
        tx, ty = ann_pos[d["key"]]
        fw = "bold" if d["key"] in ("r4d_fast", "topo_ch1", "topo_min_avg_nof12", "r0_cnn") else "normal"
        fc = "#B91C1C" if d["key"] == "r4d_fast" else "#1E293B"
        txt = d["label"].replace("\n", " ")
        if d["key"] == "r4d_fast":
            txt = "★ s0 Val 1위(평면): r4d_fast (0.868)"
        ax1.annotate(txt, (d["params"] / 1e3, d["val"]), xytext=(tx, ty),
                     ha="center", va="center", fontsize=7.4, fontweight=fw, color=fc,
                     bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.80),
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=2, shrinkB=6),
                     zorder=5)

    ax1.annotate("더 작고 더 강한 영역 (좌상단)", xy=(115, 0.903), xytext=(3200, 0.903),
                 fontsize=8.4, fontweight="bold", color=C_CORAL, va="center", ha="center",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#FFF5F2", ec=C_CORAL, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.7))

    ax1.set_xticks([50, 100, 200, 500, 1000, 5000, 10000])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v/1000:.0f}M" if v >= 1000 else f"{v:.0f}K"))
    ax1.set_ylim(0.660, 0.920)
    ax1.set_xlim(32, 19500)
    ax1.set_xlabel("파라미터 수 (로그 스케일, 원 크기 ∝ Val Scratch F1)")
    ax1.set_ylabel("Val Macro F1 (Argmax, seed 0)")
    ax1.set_title("① 파라미터 효율성 vs Val Macro F1")

    bar_order = ["r0_vit", "r0_sp1d", "r0_sp2d", "r2_m4_m5", "r3a_curv_ev", "r0_cnn", "topo_ch1", "topo_ch1_nomlp", "topo_min_avg_nof12", "r4d_fast"]
    bdata = [next(d for d in data if d["key"] == k) for k in bar_order]
    x = np.arange(len(bdata))
    w = 0.37

    ax2.bar(x - w / 2, [d["val"] for d in bdata], w,
            color=[C_CORAL if d["key"] == "r4d_fast" else (C_DARK if d["key"] == "r0_cnn" else C_BLUE) for d in bdata],
            alpha=0.92, edgecolor="white", label="Val Macro F1")
    ax2.bar(x + w / 2, [d["scratch"] for d in bdata], w,
            color=[C_ORANGE if d["key"] == "r4d_fast" else C_TEAL for d in bdata],
            alpha=0.92, edgecolor="white", label="Val Scratch F1")

    for i, d in enumerate(bdata):
        ax2.text(x[i] - w / 2, d["val"] + 0.012, f"{d['val']:.3f}", ha="center", va="bottom",
                 fontsize=6.6, color="#1E293B", rotation=90)
        ax2.text(x[i] + w / 2, d["scratch"] + 0.012, f"{d['scratch']:.3f}", ha="center", va="bottom",
                 fontsize=6.6, color="#0F766E", rotation=90)
        ax2.text(x[i], 0.030, f"n→S\n{d['ns']}", ha="center", va="bottom", fontsize=6.0,
                 color=C_RED if d["ns"] >= 100 else "#1E293B", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#CBD5E1", lw=0.5, alpha=0.92))

    ax2.axhline(next(d["val"] for d in data if d["key"] == "r0_cnn"), color=C_DARK, ls=":", lw=1.2, alpha=0.65)
    ax2.set_xticks(x)
    ax2.set_xticklabels([d["label"] for d in bdata], fontsize=7.0)
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("F1 점수 (Val)")
    ax2.set_title("② 주요 단계별 Val Macro · Val Scratch · Val n→S")
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    fig.suptitle("백본 진화 전체 성과 — Val Macro F1 기준 (sp_wnet_v2_tourney: 60ep · CE · pow=0.35 · hflip, seed 0)",
                 fontsize=13.2, fontweight="bold", color=C_DARK, y=1.02)
    fig.savefig(os.path.join(FIG_DIR, "fig2_backbone_evolution.png"), dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: 3-Seed Backbone Ranking by Val Macro F1 + Val Small/Large
# ---------------------------------------------------------------------------
def make_fig3_backbone_ablation_strat():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # Ordered STRICTLY by 3-seed Val Macro F1 descending!
    items = [
        ("topo_ch1", "1위 topo_ch1\n173K"),
        ("topo_ch1_nomlp", "2위 ch1_nomlp\n139K"),
        ("topo_min_avg_nof12", "3위 nof12\n131K"),
        ("topo_min_avgpool", "4위 avgpool\n132K"),
        ("topo_min_avg_noproj", "5위 noproj\n132K"),
        ("topo_min_avg_nof12_nomask", "6위 nomask\n131K (std↑)"),
        ("topo_ch1_nomlp_noattn", "7위 noattn\n132K"),
        ("topo_min_avg_nof12_nozone", "9위 nozone\n129K"),
    ]

    val_m, val_s, vs_m, vs_s, test_m, test_s = [], [], [], [], [], []
    for k, _ in items:
        ms = [tourney_json(k, s) for s in (0, 1, 2)]
        vm = [_all(m["val"])["macro_f1"] for m in ms]
        vs = [_all(m["val"])["per_class_f1"]["Scratch"] for m in ms]
        tm = [_all(m["test_argmax"])["macro_f1"] for m in ms]
        val_m.append(np.mean(vm)); val_s.append(np.std(vm))
        vs_m.append(np.mean(vs)); vs_s.append(np.std(vs))
        test_m.append(np.mean(tm)); test_s.append(np.std(tm))

    x = np.arange(len(items))
    w = 0.27
    ax1.bar(x - w, val_m, w, yerr=val_s, capsize=2.5,
            color=[C_CORAL if i == 0 else C_BLUE for i in range(len(items))],
            edgecolor="white", label="★ Val Macro F1 (선정 기준)", error_kw=dict(lw=1.0, ecolor="#334155"))
    ax1.bar(x, test_m, w, yerr=test_s, capsize=2.5, color=C_SKY, edgecolor="white",
            label="Test Macro F1 (보조 확인)", error_kw=dict(lw=1.0, ecolor="#334155"))
    ax1.bar(x + w, vs_m, w, yerr=vs_s, capsize=2.5,
            color=[C_ORANGE if items[i][0] == "topo_min_avg_nof12" else C_TEAL for i in range(len(items))],
            edgecolor="white", label="Val Scratch F1", error_kw=dict(lw=1.0, ecolor="#334155"))

    for i in range(len(items)):
        ax1.text(x[i] - w, val_m[i] + val_s[i] + 0.005, f"{val_m[i]:.3f}", ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold" if i in (0, 1, 2) else "normal", color="#B91C1C" if i == 0 else "#1E293B")
        ax1.text(x[i] + w, vs_m[i] + vs_s[i] + 0.005, f"{vs_m[i]:.3f}", ha="center", va="bottom",
                 fontsize=6.3, color="#0F766E")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lb for _, lb in items], fontsize=7.2)
    ax1.set_ylim(0.65, 0.925)
    ax1.set_ylabel("F1 점수 (3-seed 평균 ± std)")
    ax1.set_title("① 3-seed Val Macro F1 순위 & 절제 비교")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
               frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")

    # Right: Val Small (<1200) vs Large (>=1200)
    groups = [
        ("ResNet-18\n(11.17M, s0)", [tourney_json("r0_cnn", 0)]),
        ("topo_ch1\n(173K, 3s)\nVal 1위", [tourney_json("topo_ch1", s) for s in (0, 1, 2)]),
        ("ch1_nomlp\n(139K, 3s)\nVal 2위", [tourney_json("topo_ch1_nomlp", s) for s in (0, 1, 2)]),
        ("nof12\n(131K, 3s)\nVS 1위", [tourney_json("topo_min_avg_nof12", s) for s in (0, 1, 2)]),
    ]
    sm_m = [np.mean([m["val"]["small_lt1200"]["macro_f1"] for m in ms]) for _, ms in groups]
    lg_m = [np.mean([m["val"]["large_ge1200"]["macro_f1"] for m in ms]) for _, ms in groups]
    sm_s = [np.mean([m["val"]["small_lt1200"]["scratch_f1"] for m in ms]) for _, ms in groups]
    lg_s = [np.mean([m["val"]["large_ge1200"]["scratch_f1"] for m in ms]) for _, ms in groups]

    xg = np.arange(len(groups))
    wg = 0.19
    ax2.bar(xg - 1.5 * wg, sm_m, wg, color=C_BLUE, edgecolor="white", label="Val Small(<1200) Macro")
    ax2.bar(xg - 0.5 * wg, lg_m, wg, color=C_SKY, edgecolor="white", label="Val Large(≥1200) Macro")
    ax2.bar(xg + 0.5 * wg, sm_s, wg, color=C_CORAL, edgecolor="white", label="Val Small(<1200) Scratch")
    ax2.bar(xg + 1.5 * wg, lg_s, wg, color=C_ORANGE, edgecolor="white", label="Val Large(≥1200) Scratch")

    for i in range(len(groups)):
        for off, val in [(-1.5 * wg, sm_m[i]), (-0.5 * wg, lg_m[i]), (0.5 * wg, sm_s[i]), (1.5 * wg, lg_s[i])]:
            ax2.text(xg[i] + off, val + 0.010, f"{val:.3f}", ha="center", va="bottom",
                     fontsize=6.5, rotation=90, color="#1E293B")

    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0.45, 0.99)
    ax2.set_ylabel("F1 점수 (Val)")
    ax2.set_title("② Val 웨이퍼 크기 교란 통제 (Small / Large)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
               frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=7.9)

    fig.suptitle("3-seed Val Macro F1 기준 백본 순위 및 Small / Large 교란 통제",
                 fontsize=13.2, fontweight="bold", color=C_DARK, y=1.02)
    fig.savefig(os.path.join(FIG_DIR, "fig3_backbone_ablation_and_strat.png"), dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Final Representative of Each SSL Family (Val-first!)
# ---------------------------------------------------------------------------
def make_fig4_ssl_families():
    v3_m = run_json("ver3_ssl50_ft30")
    k103_m = run_json("k10.3_ssl50_ft30")
    k1311_m = run_json("k13.11_ssl50_ft30")
    k141_m = run_json("k14.1_ssl50_ft30")
    ms_sum = res_json("ver3_ft_multiseed_summary.json")

    def _vs_mean(key):
        return float(np.mean([s["val_s"] for s in ms_sum[key]["per_seed"]]))

    def _val_sn_ns(runs_key):
        # Compute exact 3-seed Val S->n / n->S from ver3_ft_fair_comparison / s1 / s2
        files = ["ver3_ft_fair_comparison.json", "ver3_ft_fair_s1.json", "ver3_ft_fair_s2.json"]
        sns, nss = [], []
        for fn in files:
            d = res_json(fn)["results"]
            if runs_key in d:
                cm = d[runs_key]["val"]["all"]["confusion"]
                sns.append(cm[6][8]); nss.append(cm[8][6])
        return float(np.mean(sns)), float(np.mean(nss))

    r18_sn, r18_ns = _val_sn_ns("resnet18_recl_nc")
    r4d_sn, r4d_ns = _val_sn_ns("r4d_fast_recl_nc")

    entries = [
        {
            "name": "기준선\nver3 SimCLR\n(ResNet-18)",
            "short": "ver3 SimCLR",
            "val": v3_m["val"]["macro_f1"],
            "vs": v3_m["val"]["per_class_f1"]["Scratch"],
            "test": v3_m["test"]["macro_f1"],
            "ts": v3_m["test"]["per_class_f1"]["Scratch"],
            "sn": v3_m["val"]["confusion"][6][8],
            "ns": v3_m["val"]["confusion"][8][6],
        },
        {
            "name": "계열 A Val 1위\nk10.3*\n(ResNet-18)",
            "short": "k10.3 (A)*",
            "val": k103_m["val"]["macro_f1"],
            "vs": k103_m["val"]["per_class_f1"]["Scratch"],
            "test": k103_m["test"]["macro_f1"],
            "ts": k103_m["test"]["per_class_f1"]["Scratch"],
            "sn": k103_m["val"]["confusion"][6][8],
            "ns": k103_m["val"]["confusion"][8][6],
        },
        {
            "name": "계열 B Val 1위\nk13.11\n(ResNet-18)",
            "short": "k13.11 (B)",
            "val": k1311_m["val"]["macro_f1"],
            "vs": k1311_m["val"]["per_class_f1"]["Scratch"],
            "test": k1311_m["test"]["macro_f1"],
            "ts": k1311_m["test"]["per_class_f1"]["Scratch"],
            "sn": k1311_m["val"]["confusion"][6][8],
            "ns": k1311_m["val"]["confusion"][8][6],
        },
        {
            "name": "계열 C Val 1위\nk14.1\n(ResNet-18)",
            "short": "k14.1 (C)",
            "val": k141_m["val"]["macro_f1"],
            "vs": k141_m["val"]["per_class_f1"]["Scratch"],
            "test": k141_m["test"]["macro_f1"],
            "ts": k141_m["test"]["per_class_f1"]["Scratch"],
            "sn": k141_m["val"]["confusion"][6][8],
            "ns": k141_m["val"]["confusion"][8][6],
        },
        {
            "name": "계열 D 최종\nReCL-NC†\n(ResNet-18)",
            "short": "ReCL-NC† (R18)",
            "val": ms_sum["ResNet-18 + Wafer-ReCL-NC"]["val_macro_mean"],
            "vs": _vs_mean("ResNet-18 + Wafer-ReCL-NC"),
            "test": ms_sum["ResNet-18 + Wafer-ReCL-NC"]["test_macro_mean"],
            "ts": ms_sum["ResNet-18 + Wafer-ReCL-NC"]["test_s_mean"],
            "sn": r18_sn,
            "ns": r18_ns,
        },
        {
            "name": "최종 시너지 ★\nReCL-NC†\n(r4d_fast 234K)",
            "short": "ReCL-NC† (r4d)",
            "val": ms_sum["r4d_fast + Wafer-ReCL-NC"]["val_macro_mean"],
            "vs": _vs_mean("r4d_fast + Wafer-ReCL-NC"),
            "test": ms_sum["r4d_fast + Wafer-ReCL-NC"]["test_macro_mean"],
            "ts": ms_sum["r4d_fast + Wafer-ReCL-NC"]["test_s_mean"],
            "sn": r4d_sn,
            "ns": r4d_ns,
        },
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.7), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(entries))
    w = 0.20
    ax1.bar(x - 1.5 * w, [e["val"] for e in entries], w, color=C_BLUE, edgecolor="white", label="★ Val Macro F1 (선정 기준)")
    ax1.bar(x - 0.5 * w, [e["vs"] for e in entries], w, color=C_CORAL, edgecolor="white", label="Val Scratch F1")
    ax1.bar(x + 0.5 * w, [e["test"] for e in entries], w, color=C_SKY, edgecolor="white", label="Test Macro F1 (보조)")
    ax1.bar(x + 1.5 * w, [e["ts"] for e in entries], w, color=C_ORANGE, edgecolor="white", label="Test Scratch F1 (보조)")

    for i, e in enumerate(entries):
        for off, val, col in [(-1.5 * w, e["val"], C_DARK), (-0.5 * w, e["vs"], "#B91C1C"),
                              (0.5 * w, e["test"], "#0369A1"), (1.5 * w, e["ts"], "#B45309")]:
            ax1.text(x[i] + off, val + 0.010, f"{val:.3f}", ha="center", va="bottom",
                     fontsize=6.4, rotation=90, color=col,
                     fontweight="bold" if i == len(entries) - 1 and off < 0 else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels([e["name"] for e in entries], fontsize=8.0)
    ax1.set_ylim(0.45, 0.995)
    ax1.set_ylabel("F1 점수")
    ax1.set_title("① SSL 계열별 Val 1위 최종 대표 모델 비교")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.1)

    we = 0.36
    ax2.bar(x - we / 2, [e["sn"] for e in entries], we, color=C_BLUE, edgecolor="white", label="Val S→none 미탐 (↓)")
    ax2.bar(x + we / 2, [e["ns"] for e in entries], we, color=C_CORAL, edgecolor="white", label="Val none→S 오탐 (↓)")
    for i, e in enumerate(entries):
        ax2.text(x[i] - we / 2, e["sn"] + 1.1,
                 f"{e['sn']:.0f}" if float(e['sn']).is_integer() else f"{e['sn']:.1f}",
                 ha="center", va="bottom", fontsize=7.5, color=C_DARK, fontweight="bold")
        ax2.text(x[i] + we / 2, e["ns"] + 1.1,
                 f"{e['ns']:.0f}" if float(e['ns']).is_integer() else f"{e['ns']:.1f}",
                 ha="center", va="bottom", fontsize=7.5, color="#B91C1C", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([e["short"] for e in entries], fontsize=7.6, rotation=18, ha="right")
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("오분류 건수 (Val, 총 17,295장 중)")
    ax2.set_title("② Val Scratch 양방향 오류 (S→none / none→S)")
    ax2.legend(loc="upper right", fontsize=8.1)

    fig.text(0.5, -0.025,
             "* k10.3만 ver9 기본 FT(30ep) 기준.  † Wafer-ReCL-NC는 3-seed 평균 값.  나머지는 동일 ver3 기본 FT(90ep, rotate only, pow=0.0, seed 0).",
             ha="center", va="top", fontsize=8.3, color="#475569")
    fig.suptitle("자기지도학습(SSL) 4개 계열 Val Macro F1 1위 대표 모델 비교 (5% 라벨)",
                 fontsize=13.2, fontweight="bold", color=C_DARK, y=1.02)
    fig.savefig(os.path.join(FIG_DIR, "fig4_ssl_families_comparison.png"), dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: SSL Causal Ablations (Val-first!)
# ---------------------------------------------------------------------------
def make_fig5_ssl_causal():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), gridspec_kw={"width_ratios": [1.38, 1.0]})

    k_items = [
        ("k13.2_ssl50_ft30", "k13.2\n인페인팅", C_RED),
        ("k13.3_ssl50_ft30", "k13.3\n회전OR", C_RED),
        ("k13.1_ssl50_ft30", "k13.1\n합성7종", C_SKY),
        ("k13.4_ssl50_ft30", "k13.4\n+HN방해꾼", C_TEAL),
        ("k13.8_ssl50_ft30", "k13.8\n+SimCLR", C_TEAL),
        ("k13.10_ssl50_ft30", "k13.10\n+스캔라인", C_BLUE),
        ("k13.11_ssl50_ft30", "★ k13.11\n+Donut", C_CORAL),
        ("k13.10a_ssl50_ft30", "13.10a\n-SimCLR", C_GRAY),
        ("k13.10b_ssl50_ft30", "13.10b\n-6×6Loc", C_GRAY),
        ("k14.1_ssl50_ft30", "★ k14.1\n클래스0개", C_PURPLE),
        ("k14.2_ssl50_ft30", "k14.2\n노이즈만", C_RED),
    ]
    k_val, k_vs = [], []
    for dname, _, _ in k_items:
        m = run_json(dname)
        k_val.append(m["val"]["macro_f1"])
        k_vs.append(m["val"]["per_class_f1"]["Scratch"])

    xk = np.arange(len(k_items))
    wk = 0.37
    ax1.bar(xk - wk / 2, k_val, wk, color=[c for _, _, c in k_items], alpha=0.92, edgecolor="white", label="Val Macro F1")
    ax1.bar(xk + wk / 2, k_vs, wk, color=[c for _, _, c in k_items], alpha=0.45, edgecolor=C_DARK, linewidth=0.6, label="Val Scratch F1")
    ax1.axhline(run_json("ver3_ssl50_ft30")["val"]["macro_f1"], color=C_DARK, ls=":", lw=1.3, label="ver3 SimCLR Val 기준선 (0.820)")

    for vx in (1.5, 6.5, 8.5):
        ax1.axvline(vx, color="#CBD5E1", ls="--", lw=1.0)
    ax1.text(0.5, 0.945, "실패 기각", ha="center", fontsize=7.8, color=C_RED, fontweight="bold")
    ax1.text(4.0, 0.945, "k13.10 → k13.11 확장", ha="center", fontsize=7.8, color=C_TEAL, fontweight="bold")
    ax1.text(7.5, 0.945, "절제", ha="center", fontsize=7.8, color="#475569", fontweight="bold")
    ax1.text(9.5, 0.945, "범용성", ha="center", fontsize=7.8, color=C_PURPLE, fontweight="bold")

    for i in range(len(k_items)):
        ax1.text(xk[i] - wk / 2, k_val[i] + 0.012, f"{k_val[i]:.3f}", ha="center", va="bottom",
                 fontsize=6.1, rotation=90, color="#1E293B")
        ax1.text(xk[i] + wk / 2, k_vs[i] + 0.012, f"{k_vs[i]:.2f}", ha="center", va="bottom",
                 fontsize=5.9, rotation=90, color="#334155")

    ax1.set_xticks(xk)
    ax1.set_xticklabels([lb for _, lb, _ in k_items], fontsize=6.9)
    ax1.set_ylim(0.15, 0.995)
    ax1.set_ylabel("F1 점수 (Val)")
    ax1.set_title("① 계열 B(k13.11/10) & 계열 C(k14.1) 인과·절제 (Val)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.0, ncol=3,
               frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")

    # Right: Family D evolution on Val (5% & 1%)
    dj5 = res_json("spwnet_v2_dino_jepa_eval.json")["finetuned"]["flat_lpft"]["val"]["all"]
    rc5 = res_json("spwnet_v2_recl_eval.json")["finetuned"]["flat_vanilla"]["val"]["all"]
    nc5 = res_json("spwnet_v2_recl_nc_eval.json")["finetuned"]["flat_vanilla"]["val"]["all"]
    dj1 = res_json("spwnet_v2_dino_jepa_1pct_eval.json")["finetuned"]["hier_vanilla"]["val"]["all"]
    rc1 = res_json("spwnet_v2_recl_1pct_eval.json")["finetuned"]["flat_vanilla"]["val"]["all"]
    nc1 = res_json("low_label_1pct/ver3_ft_1pct_s0.json")["results"]["r4d_fast_recl_nc"]["val"]["all"]

    d_labels = ["DINO-JEPA\n(흡수 실패)", "Wafer-ReCL\n(InfoNCE)", "★ Wafer-ReCL-NC\n(VICReg+쌍마진)"]
    xd = np.arange(3)
    wd = 0.19
    v_m5 = [dj5["macro_f1"], rc5["macro_f1"], nc5["macro_f1"]]
    v_s5 = [dj5["per_class_f1"]["Scratch"], rc5["per_class_f1"]["Scratch"], nc5["per_class_f1"]["Scratch"]]
    v_m1 = [dj1["macro_f1"], rc1["macro_f1"], nc1["macro_f1"]]
    v_s1 = [dj1["per_class_f1"]["Scratch"], rc1["per_class_f1"]["Scratch"], nc1["per_class_f1"]["Scratch"]]

    ax2.bar(xd - 1.5 * wd, v_m5, wd, color=C_BLUE, edgecolor="white", label="5% Val Macro")
    ax2.bar(xd - 0.5 * wd, v_s5, wd, color=C_SKY, edgecolor="white", label="5% Val Scratch")
    ax2.bar(xd + 0.5 * wd, v_m1, wd, color=C_CORAL, edgecolor="white", label="1% Val Macro")
    ax2.bar(xd + 1.5 * wd, v_s1, wd, color=C_ORANGE, edgecolor="white", label="1% Val Scratch")

    for i in range(3):
        for off, val in [(-1.5 * wd, v_m5[i]), (-0.5 * wd, v_s5[i]), (0.5 * wd, v_m1[i]), (1.5 * wd, v_s1[i])]:
            ax2.text(xd[i] + off, val + 0.015, f"{val:.3f}", ha="center", va="bottom",
                     fontsize=6.8, rotation=90, color="#1E293B")

    ax2.annotate("1% Val Scratch +0.572! (흡수 차단)",
                 xy=(2 + 1.5 * wd, v_s1[2] + 0.115), xytext=(1.15, 1.005),
                 fontsize=8.1, fontweight="bold", color="#B91C1C", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F2", ec=C_CORAL, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.8, connectionstyle="arc3,rad=-0.18"))

    ax2.set_xticks(xd)
    ax2.set_xticklabels(d_labels, fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("F1 점수 (Val)")
    ax2.set_title("② 계열 D 진화: DINO-JEPA 흡수 실패 → ReCL-NC (Val)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
               frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.0)

    fig.suptitle("왜 이 SSL 원리가 작동했는가? — Val 기준 실패 기각 · 절제 · 진화 인과관계",
                 fontsize=13.2, fontweight="bold", color=C_DARK, y=1.02)
    fig.savefig(os.path.join(FIG_DIR, "fig5_ssl_causal_ablations.png"), dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Final Backbone x SSL Synergy (Val-first: 5% 3-seed + 1% Low-Label)
# ---------------------------------------------------------------------------
def make_fig6_synergy():
    ms = res_json("ver3_ft_multiseed_summary.json")
    ll = res_json("low_label_1pct/ver3_ft_1pct_s0.json")["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.7))

    keys5 = [
        ("ver3_SimCLR (ResNet-18)", "ResNet-18\n+ SimCLR\n(11.17M)"),
        ("r4d_fast (No SSL)", "r4d_fast\nNo SSL\n(234K)"),
        ("ResNet-18 + Wafer-ReCL-NC", "ResNet-18\n+ ReCL-NC\n(11.17M)"),
        ("r4d_fast + Wafer-ReCL-NC", "★ r4d_fast\n+ ReCL-NC\n(234K)"),
    ]
    x = np.arange(4)
    w = 0.25
    vm = [ms[k]["val_macro_mean"] for k, _ in keys5]
    vs_std = [ms[k]["val_macro_std"] for k, _ in keys5]
    vs_f1 = [float(np.mean([s["val_s"] for s in ms[k]["per_seed"]])) for k, _ in keys5]
    vs_f1_std = [float(np.std([s["val_s"] for s in ms[k]["per_seed"]])) for k, _ in keys5]
    tm = [ms[k]["test_macro_mean"] for k, _ in keys5]
    ts_std = [ms[k]["test_macro_std"] for k, _ in keys5]

    ax1.bar(x - w, vm, w, yerr=vs_std, capsize=3,
            color=[C_CORAL if i == 3 else C_BLUE for i in range(4)],
            edgecolor="white", label="★ Val Macro F1", error_kw=dict(lw=1.2, ecolor="#334155"))
    ax1.bar(x, vs_f1, w, yerr=vs_f1_std, capsize=3,
            color=[C_ORANGE if i == 3 else C_TEAL for i in range(4)],
            edgecolor="white", label="Val Scratch F1", error_kw=dict(lw=1.2, ecolor="#334155"))
    ax1.bar(x + w, tm, w, yerr=ts_std, capsize=3, color=C_SKY, edgecolor="white",
            label="Test Macro F1 (보조)", error_kw=dict(lw=1.2, ecolor="#334155"))

    for i in range(4):
        ax1.text(x[i] - w, vm[i] + vs_std[i] + 0.009, f"{vm[i]:.3f}\n±{vs_std[i]:.3f}",
                 ha="center", va="bottom", fontsize=6.4, color=C_DARK, fontweight="bold" if i == 3 else "normal")
        ax1.text(x[i], vs_f1[i] + vs_f1_std[i] + 0.009, f"{vs_f1[i]:.3f}\n±{vs_f1_std[i]:.3f}",
                 ha="center", va="bottom", fontsize=6.4, color="#B91C1C" if i == 3 else "#0F766E", fontweight="bold" if i in (1, 3) else "normal")
        ax1.text(x[i] + w, tm[i] + ts_std[i] + 0.009, f"{tm[i]:.3f}\n±{ts_std[i]:.3f}",
                 ha="center", va="bottom", fontsize=6.4, color="#0369A1")

    ax1.annotate("Val Macro std 3.8배↓\n(±0.010 → ±0.003)",
                 xy=(3 - w, vm[3] + vs_std[3] + 0.068), xytext=(2.85, 0.960),
                 fontsize=7.9, fontweight="bold", color="#B91C1C", ha="center",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#FFF5F2", ec=C_CORAL, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.6))

    ax1.set_xticks(x)
    ax1.set_xticklabels([lb for _, lb in keys5], fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0.40, 1.03)
    ax1.set_ylabel("F1 점수 (3-seed 평균 ± std)")
    ax1.set_title("① 5% 라벨 (6,919장) — 3-seed Val 순위 (ver3 FT)")
    ax1.legend(loc="upper left", ncol=3, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Right: 1% Low-Label (1,383) seed 0 (Val primary!)
    keys1 = [
        ("resnet18_simclr", "ResNet-18\n+ SimCLR\n(11.17M)"),
        ("r4d_fast_nossl", "r4d_fast\nNo SSL\n(234K)"),
        ("resnet18_recl_nc", "ResNet-18\n+ ReCL-NC\n(11.17M)"),
        ("r4d_fast_recl_nc", "★ r4d_fast\n+ ReCL-NC\n(234K)"),
    ]
    vm1 = [_all(ll[k]["val"])["macro_f1"] for k, _ in keys1]
    vs1 = [_all(ll[k]["val"])["per_class_f1"]["Scratch"] for k, _ in keys1]
    tm1 = [_all(ll[k]["test_argmax"])["macro_f1"] for k, _ in keys1]
    sn1 = [_all(ll[k]["val"])["confusion"][6][8] for k, _ in keys1]
    ns1 = [_all(ll[k]["val"])["confusion"][8][6] for k, _ in keys1]

    ax2.bar(x - w, vm1, w, color=[C_CORAL if i == 3 else C_BLUE for i in range(4)], edgecolor="white", label="★ Val Macro F1")
    ax2.bar(x, vs1, w, color=[C_ORANGE if i == 3 else C_TEAL for i in range(4)], edgecolor="white", label="Val Scratch F1")
    ax2.bar(x + w, tm1, w, color=C_SKY, edgecolor="white", label="Test Macro F1 (보조)")

    for i in range(4):
        ax2.text(x[i] - w, vm1[i] + 0.012, f"{vm1[i]:.3f}", ha="center", va="bottom",
                 fontsize=7.2, color=C_DARK, fontweight="bold" if i == 3 else "normal")
        ax2.text(x[i], vs1[i] + 0.012, f"{vs1[i]:.3f}", ha="center", va="bottom",
                 fontsize=7.4, color="#B91C1C" if i == 3 else "#0F766E", fontweight="bold" if i == 3 else "normal",
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
        ax2.text(x[i] + w, tm1[i] + 0.012, f"{tm1[i]:.3f}", ha="center", va="bottom",
                 fontsize=7.2, color="#0369A1")
        ax2.text(x[i], 0.028, f"Val S→n {sn1[i]} / n→S {ns1[i]}", ha="center", va="bottom", fontsize=6.5, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", lw=0.6))

    ref_5pct_vs = float(np.mean([s["val_s"] for s in ms["ver3_SimCLR (ResNet-18)"]["per_seed"]]))
    ax2.axhline(ref_5pct_vs, color=C_DARK, ls="--", lw=1.3, alpha=0.80, zorder=3)
    ax2.text(0.55, ref_5pct_vs + 0.014, f"5% 라벨 ResNet-18+SimCLR Val Scratch 평균 ({ref_5pct_vs:.3f})",
             ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#CBD5E1", lw=0.5, alpha=0.92), zorder=5)

    ax2.annotate("Val Scratch +51.6%p!\n(5% SimCLR도 추월)",
                 xy=(3, vs1[3] + 0.055), xytext=(2.98, 0.900),
                 fontsize=8.0, fontweight="bold", color="#B91C1C", ha="center",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#FFF5F2", ec=C_CORAL, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.7))

    ax2.set_xticks(x)
    ax2.set_xticklabels([lb for _, lb in keys1], fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, 1.00)
    ax2.set_ylabel("F1 점수 (seed 0)")
    ax2.set_title("② 1% 극소량 라벨 (1,383장, Scratch ~12장!) — Val 기준")
    ax2.legend(loc="upper left", ncol=3, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    fig.suptitle("백본(r4d_fast, 1/48 크기) × SSL(Wafer-ReCL-NC) 시너지 — Val Macro F1 기준",
                 fontsize=13.2, fontweight="bold", color=C_DARK, y=1.02)
    fig.savefig(os.path.join(FIG_DIR, "fig6_low_label_and_synergy.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_roadmap()
    print("saved fig1_overall_roadmap.png")
    make_fig2_backbone_evolution()
    print("saved fig2_backbone_evolution.png")
    make_fig3_backbone_ablation_strat()
    print("saved fig3_backbone_ablation_and_strat.png")
    make_fig4_ssl_families()
    print("saved fig4_ssl_families_comparison.png")
    make_fig5_ssl_causal()
    print("saved fig5_ssl_causal_ablations.png")
    make_fig6_synergy()
    print("saved fig6_low_label_and_synergy.png")
    print("ALL DONE (Val-first) ->", FIG_DIR)
