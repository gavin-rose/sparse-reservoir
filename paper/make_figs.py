#!/usr/bin/env python3
"""Figures for the preprint, from the saved per-subject test results in results/.

    uvx --with numpy --with matplotlib python -I paper/make_figs.py
"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.join(ROOT, "results", "hyser")
OUT = os.path.join(ROOT, "paper", "figs")

RES, LDA, INK, MUTED, GRID = "#2a6fdb", "#e0782a", "#1f2328", "#6b7280", "#e5e7eb"
CTRL = "#9ca3af"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42, "axes.titlesize": 9.5})


def load(folder, key):
    return np.array(json.load(open(os.path.join(H, folder, "test.json")))[key])


def tidy(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_electrodes():
    chs = [8, 16, 32, 64]
    folder = {8: "out_ch8", 16: "out_ch16", 32: "out_ch32", 64: "out"}
    esn = {c: load(folder[c], "D2c|esn") * 100 for c in chs}
    lda = {c: load(folder[c], "D2c|lda_td") * 100 for c in chs}
    conf = {"16a": 16, "16b": 16, "8a": 8, "8b": 8}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    x = np.arange(len(chs))
    pos = {c: i for i, c in enumerate(chs)}
    for ax in (a, b):
        ax.set_xticks(x, [str(c) for c in chs])
        ax.set_xlabel("electrodes")
        tidy(ax)
    a.plot(x, [esn[c].mean() for c in chs], "-o", color=RES, lw=1.8, ms=6, mec="white", mew=1.5, label="reservoir")
    a.plot(x, [lda[c].mean() for c in chs], "-o", color=LDA, lw=1.8, ms=6, mec="white", mew=1.5, label="LDA-TD")
    for name, c in conf.items():
        off = -0.08 if name.endswith("a") else 0.08
        a.plot(pos[c] + off, load(f"out_ch{name}", "D2c|esn").mean() * 100, "D", color=RES, ms=4, mfc="white", mew=1.2)
        a.plot(pos[c] + off, max(load(f"out_ch{name}", k).mean() for k in ("D2c|lda_td", "D2c|lda_tdar")) * 100,
               "D", color=LDA, ms=4, mfc="white", mew=1.2)
    a.set_ylabel("new-day accuracy (%), 34 gestures")
    a.set_title("(a) Accuracy after ~2 min recalibration", loc="left", color=INK)
    a.plot([], [], "D", color=MUTED, ms=4, mfc="white", mew=1.2, label="alternative layouts")
    a.legend(frameon=False, loc="lower right", fontsize=8)
    rng = np.random.default_rng(0)
    for i, c in enumerate(chs):
        d = esn[c] - lda[c]
        b.scatter(i + rng.uniform(-0.11, 0.11, len(d)), d, s=10, color=RES, alpha=0.45, lw=0)
        b.plot([i - 0.24, i + 0.24], [d.mean()] * 2, color=INK, lw=1.8)
        b.annotate(f"{d.mean():+.1f}", (i + 0.27, d.mean()), va="center", fontsize=8, color=INK)
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_ylabel("reservoir − LDA-TD (points)")
    b.set_title("(b) Gain per test subject (n = 14)", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "electrodes.pdf"))


def fig_controls():
    rows = [("Reservoir", "ctrl", "D2c|esn", RES), ("LDA-TD (clinical standard)", "ctrl", "D2c|lda_td", LDA),
            ("TD + random features", "ctrl", "D2c|td_rf", CTRL), ("Lagged TD, linear", "ctrl2", "D2c|tdlag", CTRL),
            ("Lagged TD + random features", "ctrl2", "D2c|tdlag_rf", CTRL),
            ("Lagged frames + random features", "ctrl", "D2c|lag_rf", CTRL), ("Reservoir without recurrence", "ctrl", "D2c|static", CTRL)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    rng = np.random.default_rng(1)
    for ax, ch in zip(axes, (16, 8)):
        y = np.arange(len(rows))[::-1]
        for yi, (name, suf, key, col) in zip(y, rows):
            v = load(f"out_ch{ch}_{suf}", key) * 100
            ax.barh(yi, v.mean(), color=col, height=0.62, alpha=0.9 if col != CTRL else 0.55)
            ax.scatter(v, yi + rng.uniform(-0.18, 0.18, len(v)), s=5, color=INK, alpha=0.35, lw=0)
            ax.annotate(f"{v.mean():.1f}", (v.max() + 1.5, yi), va="center", fontsize=7.5, color=INK)
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_xlim(30, 104)
        ax.set_xlabel("new-day accuracy (%)")
        ax.set_title(f"{ch} electrodes", loc="left", color=INK)
        tidy(ax, "x")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "controls.pdf"))


def fig_force():
    rows = [("Reservoir", "esn", RES), ("Wiener + random features", "wiener_rf", CTRL), ("Wiener filter", "wiener", LDA),
            ("Envelope regression", "env", LDA), ("Reservoir without recurrence", "static", CTRL)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.0), sharey=True)
    for ax, (sc, title) in zip(axes, (("D2c", "New day (~2 min recalibration)"), ("W", "Same day"))):
        y = np.arange(len(rows))[::-1]
        for yi, (name, key, col) in zip(y, rows):
            v = load("force_ch16_ctrl", f"{sc}|{key}")
            ax.barh(yi, v.mean(), color=col, height=0.62, alpha=0.9 if col != CTRL else 0.55)
            ax.annotate(f"{v.mean():.3f}", (v.mean() + 0.01, yi), va="center", fontsize=7.5, color=INK)
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("task-finger force $R^2$")
        ax.set_title(title, loc="left", color=INK)
        tidy(ax, "x")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "force.pdf"))


def fig_rejection():
    R = os.path.join(ROOT, "results")
    j = lambda *p: json.load(open(os.path.join(R, *p)))
    tests = [("Held-out gestures\nHyser, 16 el.", j("hyser", "grow_ch16", "test.json"), "open|{}|dist|auroc"),
             ("Held-out gestures\nGRABMyo, 16 el.", j("grabmyo", "open", "test.json"), "{}|dist|auroc"),
             ("Free finger movement\nHyser, 16 el.", j("hyser", "free_ch16", "test.json"), "{}|auroc")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for i, (name, d, k) in enumerate(tests):
        e, l = np.array(d[k.format("esn")]), np.array(d[k.format("lda_td")])
        for u, v in zip(l, e):
            a.plot([i - 0.14, i + 0.14], [u, v], color=GRID, lw=0.8, zorder=1)
        a.scatter(np.full(len(l), i - 0.14), l, s=9, color=LDA, lw=0, zorder=2)
        a.scatter(np.full(len(e), i + 0.14), e, s=9, color=RES, lw=0, zorder=2)
        a.annotate(f"{int((e > l).sum())}/{len(e)}", (i, 1.005), ha="center", va="bottom", fontsize=7.5, color=INK)
    a.set_xticks(range(3), [t[0] for t in tests], fontsize=7.5)
    a.set_ylim(0.45, 1.04)
    a.set_ylabel("AUROC, known vs unknown")
    a.set_title("(a) Per test subject (reservoir higher: n/N)", loc="left", color=INK)
    a.scatter([], [], s=12, color=RES, label="reservoir")
    a.scatter([], [], s=12, color=LDA, label="LDA-TD")
    a.legend(frameon=False, fontsize=7.5, loc="lower left")
    tidy(a)
    chs = ["8", "16", "64"]
    for lab, fold, key, ls in (("held-out gestures", "grow_ch{}", "open|{}|dist|auroc", "-"), ("free movement", "free_ch{}", "{}|auroc", "--")):
        for fam, col in (("esn", RES), ("lda_td", LDA)):
            v = [np.mean(j("hyser", fold.format(c), "test.json")[key.format(fam)]) for c in chs]
            b.plot(range(3), v, ls, marker="o", color=col, lw=1.6, ms=4.5, mec="white", mew=1)
    b.plot([], [], "-", color=MUTED, label="held-out gestures")
    b.plot([], [], "--", color=MUTED, label="free movement")
    b.legend(frameon=False, fontsize=7.5, loc="lower right")
    b.set_xticks(range(3), chs)
    b.set_xlabel("electrodes (Hyser)")
    b.set_ylim(0.6, 1.0)
    b.set_title("(b) Mean AUROC, Hyser", loc="left", color=INK)
    tidy(b)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "rejection.pdf"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_electrodes()
    fig_controls()
    fig_force()
    fig_rejection()
    print("ok")
