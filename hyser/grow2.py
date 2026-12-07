#!/usr/bin/env python3
"""
Grow-a-grip follow-ups (exploratory; protocol: protocols/rejection.md, "Grow-a-grip follow-ups").
1. balanced weights for added gestures; 2. rejection threshold from calibration data only.

    CH=16 WORKERS=3 python hyser/grow2.py dev|test
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grow as G  # noqa: E402

A, E, H = G.A, G.E, G.H
CH, OUT, LOCK, NG, NBASE = G.CH, G.OUT, G.LOCK, G.NG, G.NBASE
WEIGHTS = ("count", "cal", "full")
SPLIT_T = 2.1
QS = (10, 20, 30, 40, 50, 60)


def fit(S, Z, f0, f1, trb, calrows, base, elam_unit, we, wl, g):
    """base models (reservoir ridge + LDA-TD) and their Mahalanobis known-scores for every day-2 decision"""
    y0, y1 = S[0]["y"], S[1]["y"]
    rd = G.Ridge(Z[0].shape[1], elam_unit)
    rd.add(Z[0][trb], y0[trb], 1.0)
    rd.add(Z[1][calrows], y1[calrows], we)
    W = rd.solve()
    Otr = np.r_[Z[0][trb] @ W, Z[1][calrows] @ W][:, base]
    ytr = np.r_[y0[trb], y1[calrows]]
    wtr = np.r_[np.ones(len(trb)), np.full(len(calrows), we)]
    bi = {c: i for i, c in enumerate(base)}
    yi = np.array([bi[c] for c in ytr])
    muO = np.stack([np.average(Otr[yi == i], 0, wtr[yi == i]) for i in range(NBASE)])
    R = Otr - muO[yi]
    SO = (R * wtr[:, None]).T @ R / wtr.sum()
    SOi = np.linalg.inv(0.99 * SO + 0.01 * np.trace(SO) / NBASE * np.eye(NBASE))
    D = (Z[1] @ W)[:, base][:, None, :] - muO[None]
    se = -np.einsum("nci,ij,ncj->nc", D, SOi, D).min(1)
    ld = G.IncLDA(f0.shape[1])
    ld.add(f0[trb], y0[trb], 1.0)
    ld.add(f1[calrows], y1[calrows], wl)
    m = ld.model(g)
    sc = m.scores(f1)
    sl = -(np.einsum("ni,ij,nj->n", f1, m.Si, f1) - 2 * sc[:, base].max(1))
    pe = base[(Z[1] @ W)[:, base].argmax(1)]
    pl = base[sc[:, base].argmax(1)]
    return {"esn": (se, pe), "lda_td": (sl, pl)}, rd, ld


def subject(p):
    t0 = time.time()
    S, TD, U = G.features(p)
    y0, y1 = S[0]["y"], S[1]["y"]
    tr0 = A.sel(S, 0, {1, 2})
    cal_all = A.sel(S, 1, {1})
    tst = A.sel(S, 1, {2})
    ton = G.onset_time(S, 1)
    enorm, elam, erc, eK = G.tl(LOCK["D2c|esn"])
    c_td, (g, lnorm), lrc, lK = G.tl(LOCK["D2c|lda_td"])
    avail = np.array([c for c in range(NG) if all(np.any(S[k]["y"][A.sel(S, k, {r})] == c) for k, r in ((0, 1), (0, 2), (1, 1), (1, 2)))])
    Zday1 = None
    res = []
    for base, new in G.splits(p, avail):
        r = {}
        trb = tr0[np.isin(y0[tr0], base)]
        calb = cal_all[np.isin(y1[cal_all], base)]
        if enorm == "calib":
            Z = G.esn_Z(S, U, "calib", calb)
        else:
            Zday1 = Zday1 if Zday1 is not None else G.esn_Z(S, U, "day1", None)
            Z = Zday1
        mu_, sd_ = TD[0][trb].mean(0), TD[0][trb].std(0) + 1e-9
        if lnorm == "calib":
            f1 = (TD[1] - TD[1][calb].mean(0)) / (TD[1][calb].std(0) + 1e-9)
        else:
            f1 = (TD[1] - mu_) / sd_
        f0 = (TD[0] - mu_) / sd_
        trn = [(0, {1, 2})]
        we = A.pool_w(erc[1], len(trb), trn, len(calb), (1, {1}))
        wl = A.pool_w(lrc[1], len(trb), trn, len(calb), (1, {1}))
        Za = Z[0][trb]
        lam_unit = elam * np.trace(Za.T @ Za) / Za.shape[1]
        known, unk = np.isin(y1[tst], base), np.isin(y1[tst], new)
        # ---- 2. threshold from calibration data only (2-fold split of each calibration trial)
        full, rd, ld = fit(S, Z, f0, f1, trb, calb, base, lam_unit, we, wl, g)
        oof = {"esn": [], "lda_td": []}
        for half in (ton[calb] < SPLIT_T, ton[calb] >= SPLIT_T):
            fh, _, _ = fit(S, Z, f0, f1, trb, calb[half], base, lam_unit, we * 2, wl * 2, g)
            for fam in oof:
                oof[fam].append(fh[fam][0][calb[~half]])
        for fam in ("esn", "lda_td"):
            s, pred = full[fam]
            st = s[tst]
            correct = (pred == y1)[tst]
            for q in QS:
                thr = np.percentile(np.concatenate(oof[fam]), q)
                acc = known & (st >= thr)
                r[("thr", fam, q)] = dict(known_acc=float(np.mean(st[known] >= thr)), fire=float(np.mean(st[unk] >= thr)),
                                          acc_acc=float(correct[acc].mean()) if acc.any() else float("nan"))
        # ---- 1. balanced weights for added gestures
        n_cal_pc = len(calb) / len(base)
        n_d1_pc = len(trb) / len(base)
        for wmode in WEIGHTS:
            for t in G.TS:
                rdt = G.Ridge(1, 0)
                rdt.G, rdt.B, rdt.lam_unit = rd.G.copy(), rd.B.copy(), rd.lam_unit
                ldt = G.IncLDA(1)
                ldt.s1, ldt.n, ldt.M, ldt.W = ld.s1.copy(), ld.n.copy(), ld.M.copy(), ld.W
                for c in new:
                    rows = cal_all[(y1[cal_all] == c) & (ton[cal_all] <= t + 1e-9)]
                    n = len(rows)
                    if wmode == "count":
                        w_e, w_l = we, wl
                    elif wmode == "cal":
                        w_e, w_l = we * n_cal_pc / n, wl * n_cal_pc / n
                    else:
                        w_e, w_l = (n_d1_pc + we * n_cal_pc) / n, (n_d1_pc + wl * n_cal_pc) / n
                    rdt.add(Z[1][rows], y1[rows], w_e)
                    ldt.add(f1[rows], y1[rows], w_l)
                W = rdt.solve()
                m = ldt.model(g)
                for fam, sc, K in (("esn", Z[1] @ W, eK), ("lda_td", m.scores(f1), lK)):
                    r[("grow", wmode, fam, t)] = dict(new=G.vote_acc(sc, avail, S, 1, tst[unk], K),
                                                      base=G.vote_acc(sc, avail, S, 1, tst[known], K),
                                                      all=G.vote_acc(sc, avail, S, 1, tst[known | unk], K))
        res.append(r)
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, res


def mean_over(R, s, key, fld):
    return float(np.nanmean([r[key][fld] for r in R[s]]))


def main():
    mode = sys.argv[1]
    subs = H.DEV if mode == "dev" else H.TEST
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = dict(ex.map(subject, subs))
    L = [f"grow follow-ups ({mode}, exploratory), {CH} electrodes, subjects {subs[0]}-{subs[-1]} ({time.time() - t0:.0f} s)"]
    summ = {"subjects": subs}
    L.append("  1. new-gesture accuracy % by weighting (new / base / all):")
    for wmode in WEIGHTS:
        for t in G.TS:
            row = []
            for fam in ("esn", "lda_td"):
                for fld in ("new", "base", "all"):
                    summ[f"grow|{wmode}|{fam}|{t}|{fld}"] = [mean_over(R, s, ("grow", wmode, fam, t), fld) for s in subs]
                v = lambda fld: np.mean(summ[f"grow|{wmode}|{fam}|{t}|{fld}"]) * 100
                row.append(f"{fam} {v('new'):5.1f} / {v('base'):5.1f} / {v('all'):5.1f}")
            e, l = np.array(summ[f"grow|{wmode}|esn|{t}|new"]), np.array(summ[f"grow|{wmode}|lda_td|{t}|new"])
            L.append(f"    {wmode:5s} t={t:.0f}s  " + "   ".join(row) +
                     f"   new: {np.mean(e - l) * 100:+.1f} pts, {int((e > l).sum())}/{len(e)}, p = {wilcoxon(e, l).pvalue:.2g}")
    L.append("  2. threshold from calibration data only, percentile q of out-of-fold known scores "
             "(known accepted / unknown fire / accuracy of accepted known):")
    qpath = os.path.join(H.ROOT, "results", "hyser", "grow_ch16", "followup_q.json")
    for fam in ("esn", "lda_td"):
        for q in QS:
            for fld in ("known_acc", "fire", "acc_acc"):
                summ[f"thr|{fam}|{q}|{fld}"] = [mean_over(R, s, ("thr", fam, q), fld) for s in subs]
    if mode == "dev" and CH == "16":
        qc = {fam: min(QS, key=lambda q: abs(np.mean(summ[f"thr|{fam}|{q}|known_acc"]) - 0.9)) for fam in ("esn", "lda_td")}
        json.dump(qc, open(qpath, "w"))
    qc = json.load(open(qpath))
    summ["q_choice"] = qc
    for fam in ("esn", "lda_td"):
        L.append(f"    {fam:7s} " + "  ".join(
            f"q{q}{'*' if qc[fam] == q else ''} {np.mean(summ[f'thr|{fam}|{q}|known_acc']) * 100:.0f}/{np.mean(summ[f'thr|{fam}|{q}|fire']) * 100:.0f}/"
            f"{np.nanmean(summ[f'thr|{fam}|{q}|acc_acc']) * 100:.1f}" for q in QS))
    e, l = np.array(summ[f"thr|esn|{qc['esn']}|fire"]), np.array(summ[f"thr|lda_td|{qc['lda_td']}|fire"])
    ek, lk = np.array(summ[f"thr|esn|{qc['esn']}|known_acc"]), np.array(summ[f"thr|lda_td|{qc['lda_td']}|known_acc"])
    L.append(f"    at the dev-chosen q: known accepted {ek.mean() * 100:.1f} vs {lk.mean() * 100:.1f}; unknown fire {e.mean() * 100:.1f} vs {l.mean() * 100:.1f}, "
             f"reservoir lower for {int((e < l).sum())}/{len(e)}, p = {wilcoxon(e, l).pvalue:.2g}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"followup_{mode}.txt"), "w").write(txt + "\n")
    json.dump(summ, open(os.path.join(OUT, f"followup_{mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
