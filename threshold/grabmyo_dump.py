#!/usr/bin/env python3
"""Distance scores for threshold rules, GRABMyo (protocol: protocols/rejection.md, "Rejection threshold").
    WORKERS=5 python threshold/grabmyo_dump.py dev|test"""
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DUMPS = os.path.join(os.path.dirname(HERE), "results", "threshold", "dumps")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "grabmyo"))
import open as O  # noqa: E402

S, E = O.S, O.E
NDEC, REST = O.NDEC, O.REST


def subject(p):
    t0 = time.time()
    X = E.load_subject(p)
    rms = np.sqrt((X[0, REST].reshape(-1, E.NCH) ** 2).mean(0))
    TD = E.td_features(X, (O.LOCK["lda_td"]["c"] * rms).astype(np.float32))
    Uraw = np.concatenate([E.frame_logmav(X), E.frame_logwl(X)], -1)
    del X
    cfg = O.LOCK["esn"]["cfg"]
    esn = E.make_esn(cfg["N"], Uraw.shape[-1], cfg["leak"], cfg["leak_min"], cfg["inp"], cfg["sr"])
    lam, ae = O.LOCK["esn"]["ridge"], O.LOCK["esn"]["recal"][1]
    g, al = O.LOCK["lda_td"]["gamma"][0], O.LOCK["lda_td"]["recal"][1]
    n = Uraw.shape[-1]
    out = []
    for known, unknown in O.splits(p):
        mu, sd = Uraw[0][known].reshape(-1, n).mean(0), Uraw[0][known].reshape(-1, n).std(0) + 1e-9
        V = (Uraw - mu) / sd
        for d in (1, 2):
            c = Uraw[d][known][:, :1].reshape(-1, n)
            V[d] = (Uraw[d] - c.mean(0)) / (c.std(0) + 1e-9)
        Zd = S.stream_states(esn, V.astype(np.float32), p)
        for d in (1, 2):
            trn, cal, tst = "d0_all", f"d{d}_t0", f"d{d}_t1-6"
            yA, yC, yT = (S.trials_of(k)[2] for k in (trn, cal, tst))
            kA, kC = np.isin(yA, known), np.isin(yC, known)
            Za, ya = E.flat(Zd[trn][kA], yA[kA])
            Zc, yc = E.flat(Zd[cal][kC], yC[kC])
            Zt, yt = E.flat(Zd[tst], yT)
            wc = ae * len(ya) / len(yc) / 7
            Ta, ta = E.flat(*S.take(TD, trn))
            Tc, tc = E.flat(*S.take(TD, cal))
            Tt, tt = E.flat(*S.take(TD, tst))
            ma, mc = np.isin(ta, known), np.isin(tc, known)
            m1, s1 = Ta[ma].mean(0), Ta[ma].std(0) + 1e-9
            m2, s2 = Tc[mc].mean(0), Tc[mc].std(0) + 1e-9
            Xa, Xc, Xt = (Ta[ma] - m1) / s1, (Tc[mc] - m2) / s2, (Tt - m2) / s2
            wl = al * ma.sum() / mc.sum() / 7
            ka = np.isin(yt, known) & (yt != REST)
            un = np.isin(yt, unknown)

            def dists(rowsA, rowsC, w_e, w_l):
                W, muO, SOi = O.ridge(Za[rowsA], ya[rowsA], Zc[rowsC], yc[rowsC], w_e, lam, known)
                f, Si = O.lda(np.r_[Xa[rowsA], Xc[rowsC]], np.r_[ya[rowsA], yc[rowsC]],
                              np.r_[np.ones(rowsA.sum()), np.full(rowsC.sum(), w_l)], known, g)
                def de(Z):
                    D = (Z @ W)[:, None, :] - muO[None]
                    return np.sort(np.einsum("nci,ij,ncj->nc", D, SOi, D), 1)[:, :2]

                def dl(F):
                    return np.sort(np.einsum("ni,ij,nj->n", F, Si, F)[:, None] - 2 * f(F), 1)[:, :2]
                return de, dl
            allA, allC = np.ones(len(ya), bool), np.ones(len(yc), bool)
            assert np.array_equal(ta[ma], ya)
            de, dl = dists(allA, allC, wc, wl)
            pm = S.order(p, tst, len(yT))
            rows = (pm[:, None] * NDEC + np.arange(NDEC)).ravel()       # decisions in stream order
            flag = np.where(ka, 1, np.where(un, 2, 0))[rows]
            r = {"esn": {"test": de(Zt[rows]), "flag": flag, "oof": [], "d1": []},
                 "lda_td": {"test": dl(Xt[rows]), "flag": flag, "oof": [], "d1": []}}
            tdec = np.tile(E.DEC_T, kC.sum())
            for half in (tdec < O.SPLIT_T, tdec >= O.SPLIT_T):
                de2, dl2 = dists(allA, half, 2 * wc, 2 * wl)
                act = (~half) & (yc != REST)
                r["esn"]["oof"].append(de2(Zc[act]))
                r["lda_td"]["oof"].append(dl2(Xc[act]))
            trial = np.tile(np.repeat(np.arange(7), NDEC), kA.sum() // 7)     # day-1 trial index of each row
            assert len(trial) == len(ya)
            for hold in range(7):
                k = trial != hold
                de2, dl2 = dists(k, allC, wc, wl)
                act = (~k) & (ya != REST)
                r["esn"]["d1"].append(de2(Za[act]))
                r["lda_td"]["d1"].append(dl2(Xa[act]))
            for fam in r:
                r[fam]["oof"] = np.concatenate(r[fam]["oof"])
                r[fam]["d1"] = np.concatenate(r[fam]["d1"])
            out.append(r)
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, out


if __name__ == "__main__":
    mode = sys.argv[1]
    subs = E.TUNE if mode == "dev" else E.TEST
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "5"))) as ex:
        R = dict(ex.map(subject, subs))
    os.makedirs(DUMPS, exist_ok=True)
    pickle.dump(R, open(os.path.join(DUMPS, f"grabmyo_{mode}_v2.pkl"), "wb"))
