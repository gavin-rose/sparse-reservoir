#!/usr/bin/env python3
"""
DELTA exploratory follow-up (protocols/emg.md). Choices on day 2 only; days 3-6 reported once.
    uvx --with numpy --with scipy --with h5py python scripts/delta_explore.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import emg_amputee as A  # noqa: E402
import emg_gestures as E  # noqa: E402

TUNE = A.scenarios(A.DELTA(), "tune")
TEST = [s for s in A.scenarios(A.DELTA(), "test") if s[0] != "D2"]
CFGS = [dict(N=N, leak=lk, leak_min=lk / r, inp=i) for N in (1000, 2000) for lk in (0.3, 1.0) for r in (1, 30) for i in (0.5, 1.0, 2.0)]


class DeltaCAR(A.DELTA):
    name = "delta_car"

    def load(self, s):
        sess, n = A.DELTA.load(self, s)
        return {k: [(x - x.mean(1, keepdims=True), y, r) for x, y, r in u] for k, u in sess.items()}, n


def lda_td(S, ncls, scens, c):
    m0 = S[0]
    tr = A.sel(S, 0, {1, 2})
    rd = tr[m0["y"][tr] == 0]
    rs = np.concatenate([np.arange(t - m0["WN"], t) for t in m0["dec"][rd]])
    rms = np.sqrt((m0["x"][rs].astype(np.float64) ** 2).mean(0)) + 1e-12
    TD = {k: A.td(v["x"].astype(np.float64), v["dec"], v["WN"], c * rms) for k, v in S.items()}
    return TD, A.lda_family(S, TD, ncls, scens)


def run(args):
    p, car = args
    ds = DeltaCAR() if car else A.DELTA()
    S, ncls = A.build(ds, p)
    scens = TUNE + TEST
    out = {}
    TD, out["lda_td"] = lda_td(S, ncls, scens, 0.25)
    U = {k: A.frames(v["x"], v["FR"]) for k, v in S.items()}
    nin = U[0].shape[1]
    keys = sorted(U)
    frs = [(S[k]["dec"] // S[k]["FR"]) - 1 for k in keys]
    # per-day rescaling with the day's update repetitions (the locked choice was 'calib')
    Un = {}
    for k in keys:
        ci = A.sel(S, k, {1, 2})
        fr = (S[k]["dec"][ci] // S[k]["FR"]) - 1
        Un[k] = ((U[k] - U[k][fr].mean(0)) / (U[k][fr].std(0) + 1e-9)).astype(np.float32)
    grid = CFGS if not car else CFGS
    for cfg in grid:
        esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), 0.5)
        X = dict(zip(keys, A.esn_run(esn, [Un[k] for k in keys], frs)))
        Z = {k: np.c_[np.ones(len(fr)), Un[k][fr], X[k]] for k, fr in zip(keys, frs)}
        tag = json.dumps(cfg, sort_keys=True)
        out["esn|" + tag] = A.ridge_family(S, Z, ncls, scens, [("pool", 1), ("pool", 3)], (1e-2, 1e-1))
        tdz = {k: (TD[k] - TD[0].mean(0)) / (TD[0].std(0) + 1e-9) for k in keys}
        Zf = {k: np.c_[Z[k], tdz[k]] for k in keys}
        out["fusion|" + tag] = A.ridge_family(S, Zf, ncls, scens, [("pool", 1), ("pool", 3)], (1e-2, 1e-1))
    return p, out


def main():
    rows = {}
    for car in (False, True):
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "4"))) as ex:
            res = dict(ex.map(run, [(p, car) for p in A.DELTA.subjects]))
        subs = A.DELTA.subjects
        fams = sorted({k.split("|")[0] for k in res[subs[0]]})
        for fam in fams:
            variants = [k for k in res[subs[0]] if k.split("|")[0] == fam]
            cands = []
            for v in variants:
                for key in res[subs[0]][v]:
                    if key[0] != "D2":
                        continue
                    sc = np.mean([res[p][v][key] for p in subs])
                    cands.append((sc, v, key[1:]))
            sc, v, rest = max(cands, key=lambda t: t[0])
            test = np.array([np.mean([res[p][v][(d,) + rest] for d in ("D3", "D4", "D5", "D6")]) for p in subs])
            rows[("CAR " if car else "") + fam] = dict(day2=sc, test=test.tolist(), variant=v, setting=str(rest))
    from scipy.stats import wilcoxon
    base = np.array(rows["lda_td"]["test"])
    print("DELTA exploratory (choice on day 2; days 3-6 mean, 7 subjects; P07 = limb difference)")
    for k, r in rows.items():
        t = np.array(r["test"])
        d = t - base
        pv = wilcoxon(t, base).pvalue if np.any(d != 0) else float("nan")
        print(f"  {k:<14} day2 {r['day2']*100:5.1f}  days3-6 {t.mean()*100:5.1f}  vs LDA-TD {d.mean()*100:+5.2f} ({int((d>0).sum())}/7, p={pv:.2g})  P07 {t[6]*100:5.1f}  [{r['variant']} {r['setting']}]")
    json.dump(rows, open("results/emg-amp/delta-explore.json", "w"), indent=1)


if __name__ == "__main__":
    main()
