#!/usr/bin/env python3
"""Threshold rules (protocol: protocols/rejection.md, "Rejection threshold"). Reads dumps/*.pkl.
    python threshold/analyze.py"""
import json
import os
import pickle

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "threshold")
DS = {"Hyser16": "hyser16", "GRABMyo": "grabmyo"}
FAMS = ("esn", "lda_td")
TARGET = 0.9
KS = np.exp(np.linspace(np.log(0.3), np.log(30), 400))
PS = np.linspace(50, 99.9, 500)


def v1(r):
    """the first-round analysis used nearest-class distances only; derive them from the saved top-2 distances"""
    return {"known": r["test"][r["flag"] == 1, 0], "unk": r["test"][r["flag"] == 2, 0], "oof": r["oof"][:, 0], "d1": r["d1"][:, 0]}


def load(mode):
    out = {}
    for name, f in DS.items():
        R = pickle.load(open(os.path.join(HERE, "dumps", f"{f}_{mode}_v2.pkl"), "rb"))
        out[name] = {s: [{fam: v1(r[fam]) for fam in r} for r in rs] for s, rs in R.items()}
    return out


def rule_thr(rule, r, param=None):
    if rule == "R0a":
        return np.percentile(r["oof"], 90)
    if rule == "R0b":
        return np.percentile(r["oof"], 80)
    if rule == "R1":
        return np.percentile(r["d1"], 90)
    if rule == "R2":
        return param * np.median(r["oof"])
    if rule == "R3":
        return param * np.median(r["d1"])
    if rule == "R4":
        return np.percentile(r["oof"], param)
    if rule == "R5":
        return np.percentile(r["d1"], param)
    if rule == "oracle":
        return np.percentile(r["known"], 100 * TARGET)
    raise ValueError(rule)


def evaluate(D, fam, rule, param=None):
    """per dataset: per-subject acceptance and fire rate (mean over splits/days)"""
    out = {}
    for name, R in D.items():
        acc, fire = [], []
        for s in sorted(R):
            a, f = [], []
            for r in R[s]:
                t = rule_thr(rule, r[fam], param)
                a.append(np.mean(r[fam]["known"] <= t))
                f.append(np.mean(r[fam]["unk"] <= t))
            acc.append(np.mean(a))
            fire.append(np.mean(f))
        out[name] = (np.array(acc), np.array(fire))
    return out


def dev_dev(ev):
    """mean absolute deviation from the target, datasets weighted equally"""
    return float(np.mean([np.mean(np.abs(a - TARGET)) for a, _ in ev.values()]))


def fit_param(D, fam, rule):
    grid = KS if rule in ("R2", "R3") else PS
    # fit to pooled mean acceptance = target (datasets weighted equally)
    best = min(grid, key=lambda v: abs(np.mean([np.mean(a) for a, _ in evaluate(D, fam, rule, v).values()]) - TARGET))
    return float(best)


def main():
    dev, test = load("dev"), load("test")
    L, summ = [], {}
    for fam in FAMS:
        L.append(f"{fam}:")
        rows = []
        for rule in ("R0a", "R0b", "R1", "R2", "R3", "R4", "R5", "oracle"):
            param = fit_param(dev, fam, rule) if rule in ("R2", "R3", "R4", "R5") else None
            ed, et = evaluate(dev, fam, rule, param), evaluate(test, fam, rule, param)
            rows.append((rule, param, dev_dev(ed), ed, et))
        pick = min((r for r in rows if r[0] != "oracle"), key=lambda r: r[2])[0]
        summ[fam] = {"pick": pick}
        for rule, param, dd, ed, et in rows:
            cells = "  ".join(f"{n}: acc {np.mean(a) * 100:5.1f} (MAD {np.mean(np.abs(a - TARGET)) * 100:4.1f}) fire {np.mean(f) * 100:5.1f}"
                              for n, (a, f) in et.items())
            ps = "" if param is None else (f" k={param:.2f}" if rule in ("R2", "R3") else f" p={param:.1f}")
            L.append(f"  {rule:6s}{'*' if rule == pick else ' '}{ps:9s} dev MAD {dd * 100:4.1f} | test {cells}")
            summ[fam][rule] = {"param": param, "test": {n: {"acc": a.tolist(), "fire": f.tolist()} for n, (a, f) in et.items()}}
    # reservoir vs LDA-TD at each family's picked rule
    L.append("reservoir vs LDA-TD at each family's picked rule (test):")
    for n in DS:
        ae, fe = (np.array(summ["esn"][summ["esn"]["pick"]]["test"][n][k]) for k in ("acc", "fire"))
        al, fl = (np.array(summ["lda_td"][summ["lda_td"]["pick"]]["test"][n][k]) for k in ("acc", "fire"))
        L.append(f"  {n}: known accepted {ae.mean() * 100:.1f} vs {al.mean() * 100:.1f}; unknown fire {fe.mean() * 100:.1f} vs {fl.mean() * 100:.1f}, "
                 f"reservoir lower for {int((fe < fl).sum())}/{len(fe)}, p = {wilcoxon(fe, fl).pvalue:.2g}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(HERE, "result.txt"), "w").write(txt + "\n")
    json.dump(summ, open(os.path.join(HERE, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
