#!/usr/bin/env python3
"""Distance scores for threshold rules, Hyser (protocol: protocols/rejection.md, "Rejection threshold").
    CH=16 WORKERS=3 python threshold/hyser_dump.py dev|test"""
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DUMPS = os.path.join(os.path.dirname(HERE), "results", "threshold", "dumps")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hyser"))
import grow as G  # noqa: E402

A, E, H = G.A, G.E, G.H
NG, NBASE = G.NG, G.NBASE


def fit(Z0, y0, Z1, y1, w1, lam_unit, f0, f1, wl, g, base):
    """reservoir ridge + LDA-TD on (day-1 rows, day-2 rows weighted); returns distance functions"""
    rd = G.Ridge(Z0.shape[1], lam_unit)
    rd.add(Z0, y0, 1.0)
    rd.add(Z1, y1, w1)
    W = rd.solve()[:, base]
    O = np.r_[Z0 @ W, Z1 @ W]
    yy = np.r_[y0, y1]
    ww = np.r_[np.ones(len(y0)), np.full(len(y1), w1)]
    yi = np.searchsorted(base, yy)
    mu = np.stack([np.average(O[yi == i], 0, ww[yi == i]) for i in range(NBASE)])
    R = O - mu[yi]
    SO = (R * ww[:, None]).T @ R / ww.sum()
    SOi = np.linalg.inv(0.99 * SO + 0.01 * np.trace(SO) / NBASE * np.eye(NBASE))

    def de(Z):
        D = (Z @ W)[:, None, :] - mu[None]
        return np.sort(np.einsum("nci,ij,ncj->nc", D, SOi, D), 1)[:, :2]
    ld = G.IncLDA(f0.shape[1])
    ld.add(f0, y0, 1.0)
    ld.add(f1, y1, wl)
    m = ld.model(g)

    def dl(F):
        s = m.scores(F)
        return np.sort(np.einsum("ni,ij,nj->n", F, m.Si, F)[:, None] - 2 * s[:, base], 1)[:, :2]
    return de, dl


def subject(p):
    t0 = time.time()
    S, TD, U = G.features(p)
    y0, y1 = S[0]["y"], S[1]["y"]
    tr0 = A.sel(S, 0, {1, 2})
    cal_all = A.sel(S, 1, {1})
    tst = A.sel(S, 1, {2})
    ton = G.onset_time(S, 1)
    enorm, elam, erc, eK = G.tl(G.LOCK["D2c|esn"])
    c_td, (g, lnorm), lrc, lK = G.tl(G.LOCK["D2c|lda_td"])
    avail = np.array([c for c in range(NG) if all(np.any(S[k]["y"][A.sel(S, k, {r})] == c) for k, r in ((0, 1), (0, 2), (1, 1), (1, 2)))])
    out = []
    Zd1 = None
    for base, new in G.splits(p, avail):
        trb = tr0[np.isin(y0[tr0], base)]
        calb = cal_all[np.isin(y1[cal_all], base)]
        if enorm == "calib":
            Z = G.esn_Z(S, U, "calib", calb)
        else:
            Zd1 = Zd1 if Zd1 is not None else G.esn_Z(S, U, "day1", None)
            Z = Zd1
        mu_, sd_ = TD[0][trb].mean(0), TD[0][trb].std(0) + 1e-9
        f1 = (TD[1] - TD[1][calb].mean(0)) / (TD[1][calb].std(0) + 1e-9) if lnorm == "calib" else (TD[1] - mu_) / sd_
        f0 = (TD[0] - mu_) / sd_
        trn = [(0, {1, 2})]
        we = A.pool_w(erc[1], len(trb), trn, len(calb), (1, {1}))
        wl = A.pool_w(lrc[1], len(trb), trn, len(calb), (1, {1}))
        Za = Z[0][trb]
        lam_unit = elam * np.trace(Za.T @ Za) / Za.shape[1]
        known, unk = tst[np.isin(y1[tst], base)], tst[np.isin(y1[tst], new)]
        de, dl = fit(Za, y0[trb], Z[1][calb], y1[calb], we, lam_unit, f0[trb], f1[calb], wl, g, base)
        rows = tst[np.isin(y1[tst], np.r_[base, new])]               # stream order
        flag = np.where(np.isin(y1[rows], base), 1, 2)
        r = {"esn": {"test": de(Z[1][rows]), "flag": flag, "oof": [], "d1": []},
             "lda_td": {"test": dl(f1[rows]), "flag": flag, "oof": [], "d1": []}}
        for half in (ton[calb] < 2.1, ton[calb] >= 2.1):
            de2, dl2 = fit(Za, y0[trb], Z[1][calb[half]], y1[calb[half]], 2 * we, lam_unit, f0[trb], f1[calb[half]], 2 * wl, g, base)
            r["esn"]["oof"].append(de2(Z[1][calb[~half]]))
            r["lda_td"]["oof"].append(dl2(f1[calb[~half]]))
        rep0 = S[0]["rep"][trb]
        for hold in (1, 2):
            k = rep0 != hold
            de2, dl2 = fit(Za[k], y0[trb][k], Z[1][calb], y1[calb], we, lam_unit, f0[trb][k], f1[calb], wl, g, base)
            r["esn"]["d1"].append(de2(Za[~k]))
            r["lda_td"]["d1"].append(dl2(f0[trb][~k]))
        for fam in r:
            r[fam]["oof"] = np.concatenate(r[fam]["oof"])
            r[fam]["d1"] = np.concatenate(r[fam]["d1"])
        out.append(r)
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, out


if __name__ == "__main__":
    mode = sys.argv[1]
    subs = H.DEV if mode == "dev" else H.TEST
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = dict(ex.map(subject, subs))
    os.makedirs(DUMPS, exist_ok=True)
    pickle.dump(R, open(os.path.join(DUMPS, f"hyser{G.CH}_{mode}_v2.pkl"), "wb"))
