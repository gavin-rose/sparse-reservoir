#!/usr/bin/env python3
"""Threshold follow-up: ratio score and self-adjusting threshold (protocol: protocols/rejection.md).
    python threshold/analyze2.py"""
import json
import os
import pickle

import numpy as np
from scipy.stats import rankdata, wilcoxon

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "threshold")
DS = {"Hyser16": "hyser16", "GRABMyo": "grabmyo"}
FAMS = ("esn", "lda_td")
TARGET, WIN = 0.9, 200
_RM = {}


def load(mode):
    return {n: pickle.load(open(os.path.join(HERE, "dumps", f"{f}_{mode}_v2.pkl"), "rb")) for n, f in DS.items()}


def score(a, kind):
    return a[:, 0] if kind == "d" else a[:, 0] / np.maximum(a[:, 1], 1e-12)


def running_median(x, init, W=WIN):
    """median of the previous W values of x (window pre-filled with init values)"""
    buf = np.r_[np.resize(init, W), x]
    from numpy.lib.stride_tricks import sliding_window_view
    return np.median(sliding_window_view(buf, W)[:len(x)], 1)


def thresholds(rule, kind, r, param):
    t = score(r["test"], kind)
    oof = score(r["oof"], kind)
    if rule == "R0a":
        return np.full(len(t), np.percentile(oof, 90))
    if rule == "R2":
        return np.full(len(t), param * np.median(oof))
    if rule == "R4":
        return np.full(len(t), np.percentile(oof, param))
    if rule == "fixed":
        return np.full(len(t), param)
    if rule == "online":
        key = (id(r), kind)
        if key not in _RM:
            _RM[key] = running_median(t, oof)
        return param * _RM[key]
    if rule == "oracle":
        return np.full(len(t), np.percentile(t[r["flag"] == 1], 100 * TARGET))
    raise ValueError(rule)


def evaluate(D, fam, rule, kind, param=None):
    out = {}
    for n, R in D.items():
        acc, fire = [], []
        for s in sorted(R):
            a, f = [], []
            for r in R[s]:
                r = r[fam]
                t = score(r["test"], kind)
                ok = t <= thresholds(rule, kind, r, param)
                a.append(ok[r["flag"] == 1].mean())
                f.append(ok[r["flag"] == 2].mean())
            acc.append(np.mean(a))
            fire.append(np.mean(f))
        out[n] = (np.array(acc), np.array(fire))
    return out


def auroc_of(D, fam, kind):
    out = {}
    for n, R in D.items():
        v = []
        for s in sorted(R):
            a = []
            for r in R[s]:
                r = r[fam]
                t = -score(r["test"], kind)
                pos, neg = t[r["flag"] == 1], t[r["flag"] == 2]
                rk = rankdata(np.r_[pos, neg])
                a.append((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
            v.append(np.mean(a))
        out[n] = np.array(v)
    return out


GRIDS = {"R2": np.exp(np.linspace(np.log(0.3), np.log(30), 300)), "R4": np.linspace(50, 99.9, 300),
         "fixed": np.linspace(0.05, 1.0, 300), "online": np.exp(np.linspace(np.log(0.3), np.log(10), 300))}


def fit(D, fam, rule, kind):
    if rule not in GRIDS:
        return None
    grid = GRIDS[rule] if not (rule == "fixed" and kind == "d") else None
    if grid is None:
        return None
    return float(min(grid, key=lambda v: abs(np.mean([np.mean(a) for a, _ in evaluate(D, fam, rule, kind, v).values()]) - TARGET)))


def main():
    dev, test = load("dev"), load("test")
    L, summ = [], {}
    for fam in FAMS:
        L.append(f"{fam}:")
        for kind in ("d", "ratio"):
            au = auroc_of(test, fam, kind)
            L.append(f"  score {kind}: test AUROC " + "  ".join(f"{n} {v.mean():.3f}" for n, v in au.items()))
            summ[f"{fam}|{kind}|auroc"] = {n: v.tolist() for n, v in au.items()}
            for rule in ("R0a", "R2", "R4", "fixed", "online", "oracle"):
                if rule == "fixed" and kind == "d":
                    continue
                prm = fit(dev, fam, rule, kind)
                ed, et = evaluate(dev, fam, rule, kind, prm), evaluate(test, fam, rule, kind, prm)
                dmad = np.mean([np.mean(np.abs(a - TARGET)) for a, _ in ed.values()])
                ps = "" if prm is None else f" {prm:.3g}"
                L.append(f"    {rule:7s}{ps:7s} dev MAD {dmad * 100:4.1f} | test " + "  ".join(
                    f"{n}: acc {a.mean() * 100:5.1f} (MAD {np.mean(np.abs(a - TARGET)) * 100:4.1f}) fire {f.mean() * 100:5.1f}" for n, (a, f) in et.items()))
                summ[f"{fam}|{kind}|{rule}"] = {"param": prm, "dev_mad": dmad, "test": {n: {"acc": a.tolist(), "fire": f.tolist()} for n, (a, f) in et.items()}}
    # reservoir vs LDA-TD for each rule (same rule and score for both)
    L.append("reservoir vs LDA-TD, same score and rule (test): unknown fire, known accepted")
    for kind in ("d", "ratio"):
        for rule in ("R2", "online"):
            for n in DS:
                e, l = summ[f"esn|{kind}|{rule}"]["test"][n], summ[f"lda_td|{kind}|{rule}"]["test"][n]
                fe, fl = np.array(e["fire"]), np.array(l["fire"])
                L.append(f"  {kind:5s} {rule:6s} {n:8s} accepted {np.mean(e['acc']) * 100:5.1f} vs {np.mean(l['acc']) * 100:5.1f}; "
                         f"fire {fe.mean() * 100:5.1f} vs {fl.mean() * 100:5.1f}, reservoir lower {int((fe < fl).sum())}/{len(fe)}, p = {wilcoxon(fe, fl).pvalue:.2g}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(HERE, "result2.txt"), "w").write(txt + "\n")
    json.dump(summ, open(os.path.join(HERE, "result2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
