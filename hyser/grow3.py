#!/usr/bin/env python3
"""
Short-demonstration fix (exploratory; protocol: protocols/rejection.md, "Short-demonstration fix").
Reservoir: demonstration states from the live stream or from a fresh zero-state copy, and skipping the
first 0 / 0.25 / 0.5 s; LDA-TD: skipping. Full-matched balanced weights throughout.

    CH=16 WORKERS=3 uvx --with numpy --with scipy python -I hyser/grow3.py dev|test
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
import grow2 as G2  # noqa: E402

A, E, H = G.A, G.E, G.H
CH, OUT, LOCK, NG = G.CH, G.OUT, G.LOCK, G.NG
SKIPS = (0.0, 0.25, 0.5)
STARTS = ("stream", "zero")
CHOICE = os.path.join(H.ROOT, "results", "hyser", "grow_ch16", "shortdemo_choice.json")


def unorm(S, U, norm, cal_idx):
    m0 = S[0]
    tr0 = A.sel(S, 0, {1, 2})
    Utr = U[0][(m0["dec"][tr0] // m0["FR"]) - 1]
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
    f = (S[1]["dec"][cal_idx] // S[1]["FR"]) - 1 if norm == "calib" else None
    return {k: (((u - u[f].mean(0)) / (u[f].std(0) + 1e-9)) if (norm == "calib" and k == 1) else ((u - mu) / sd)).astype(np.float32)
            for k, u in U.items()}


def zero_start_Z(esn, Un1, S, rows):
    """[1, u, x] at the given day-2 rows, x from a zero-state reservoir started at the rows' trial onset"""
    m = S[1]
    FR = m["FR"]
    assert G.TRIAL % FR == 0
    starts = G.TRIAL * ((m["dec"][rows] - 1) // G.TRIAL)
    assert len(set(starts.tolist())) == 1, "rows from more than one trial"
    fs = int(starts[0]) // FR
    fr = (m["dec"][rows] // FR) - 1
    X = A.esn_run(esn, [Un1[fs:fr.max() + 1]], [fr - fs])[0]
    return np.c_[np.ones(len(fr)), Un1[fr], X].astype(np.float64)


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
    cfg = A.LOCK["cfg"]
    nin = U[0].shape[1]
    esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
    avail = np.array([c for c in range(NG) if all(np.any(S[k]["y"][A.sel(S, k, {r})] == c) for k, r in ((0, 1), (0, 2), (1, 1), (1, 2)))])
    Zday1, res = None, []
    for base, new in G.splits(p, avail):
        r = {}
        trb = tr0[np.isin(y0[tr0], base)]
        calb = cal_all[np.isin(y1[cal_all], base)]
        if enorm == "calib":
            Z = G.esn_Z(S, U, "calib", calb)
        else:
            Zday1 = Zday1 if Zday1 is not None else G.esn_Z(S, U, "day1", None)
            Z = Zday1
        Un1 = unorm(S, U, enorm, calb)[1]
        mu_, sd_ = TD[0][trb].mean(0), TD[0][trb].std(0) + 1e-9
        f1 = (TD[1] - TD[1][calb].mean(0)) / (TD[1][calb].std(0) + 1e-9) if lnorm == "calib" else (TD[1] - mu_) / sd_
        f0 = (TD[0] - mu_) / sd_
        trn = [(0, {1, 2})]
        we = A.pool_w(erc[1], len(trb), trn, len(calb), (1, {1}))
        wl = A.pool_w(lrc[1], len(trb), trn, len(calb), (1, {1}))
        Za = Z[0][trb]
        lam_unit = elam * np.trace(Za.T @ Za) / Za.shape[1]
        known, unk = np.isin(y1[tst], base), np.isin(y1[tst], new)
        _, rd, ld = G2.fit(S, Z, f0, f1, trb, calb, base, lam_unit, we, wl, g)
        n_cal_pc, n_d1_pc = len(calb) / len(base), len(trb) / len(base)
        zcache = {}
        for t in G.TS:
            for skip in SKIPS:
                rows_of = {c: cal_all[(y1[cal_all] == c) & (ton[cal_all] <= t + 1e-9) & (ton[cal_all] > skip + 1e-9)] for c in new}
                # reservoir
                for start in STARTS:
                    rdt = G.Ridge(1, 0)
                    rdt.G, rdt.B, rdt.lam_unit = rd.G.copy(), rd.B.copy(), rd.lam_unit
                    for c in new:
                        rows = rows_of[c]
                        if start == "stream":
                            Zr = Z[1][rows]
                        else:
                            allr = cal_all[(y1[cal_all] == c) & (ton[cal_all] <= 4.0 + 1e-9)]
                            if c not in zcache:
                                zcache[c] = dict(zip(allr.tolist(), zero_start_Z(esn, Un1, S, allr)))
                            Zr = np.array([zcache[c][i] for i in rows.tolist()])
                        rdt.add(Zr, y1[rows], (n_d1_pc + we * n_cal_pc) / len(rows))
                    sc = Z[1] @ rdt.solve()
                    r[("esn", start, skip, t)] = dict(new=G.vote_acc(sc, avail, S, 1, tst[unk], eK),
                                                      base=G.vote_acc(sc, avail, S, 1, tst[known], eK),
                                                      all=G.vote_acc(sc, avail, S, 1, tst[known | unk], eK),
                                                      rows=float(np.mean([len(v) for v in rows_of.values()])))
                # LDA-TD
                ldt = G.IncLDA(1)
                ldt.s1, ldt.n, ldt.M, ldt.W = ld.s1.copy(), ld.n.copy(), ld.M.copy(), ld.W
                for c in new:
                    rows = rows_of[c]
                    ldt.add(f1[rows], y1[rows], (n_d1_pc + wl * n_cal_pc) / len(rows))
                sc = ldt.model(g).scores(f1)
                r[("lda_td", "-", skip, t)] = dict(new=G.vote_acc(sc, avail, S, 1, tst[unk], lK),
                                                   base=G.vote_acc(sc, avail, S, 1, tst[known], lK),
                                                   all=G.vote_acc(sc, avail, S, 1, tst[known | unk], lK),
                                                   rows=float(np.mean([len(v) for v in rows_of.values()])))
        res.append(r)
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, res


def mv(R, s, key, fld):
    return float(np.mean([r[key][fld] for r in R[s]]))


def main():
    mode = sys.argv[1]
    subs = H.DEV if mode == "dev" else H.TEST
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = dict(ex.map(subject, subs))
    keys = sorted({k[:3] for k in R[subs[0]][0]})
    short = lambda k: np.mean([mv(R, s, k + (t,), "new") for s in subs for t in (1.0, 2.0)])
    L = [f"short-demonstration fix ({mode}, exploratory), {CH} electrodes, subjects {subs[0]}-{subs[-1]} ({time.time() - t0:.0f} s)"]
    if mode == "dev" and CH == "16":
        ch = {fam: list(max([k for k in keys if k[0] == fam], key=short)) for fam in ("esn", "lda_td")}
        json.dump(ch, open(CHOICE, "w"), indent=1)
    ch = {fam: tuple(v) for fam, v in json.load(open(CHOICE)).items()}
    L.append(f"  choice (dev, 16 electrodes, mean new accuracy over t = 1, 2 s): {ch}")
    summ = {"subjects": subs, "choice": {k: list(v) for k, v in ch.items()}}
    L.append("  all variants, new-gesture accuracy % at t = 1 / 2 / 4 s (decisions per new gesture at 1 s):")
    for k in keys:
        vals = [np.mean([mv(R, s, k + (t,), "new") for s in subs]) * 100 for t in G.TS]
        for t in G.TS:
            for fld in ("new", "base", "all"):
                summ[f"{'|'.join(map(str, k))}|{t}|{fld}"] = [mv(R, s, k + (t,), fld) for s in subs]
        L.append(f"    {k[0]:7s} start {k[1]:6s} skip {k[2]:.2f}: " + " / ".join(f"{v:5.1f}" for v in vals)
                 + f"  ({np.mean([mv(R, s, k + (1.0,), 'rows') for s in subs]):.0f})" + ("  <- chosen" if ch[k[0]] == k else ""))
    L.append("  chosen variants, reservoir vs LDA-TD:")
    for t in G.TS:
        e = np.array(summ[f"{'|'.join(map(str, ch['esn']))}|{t}|new"])
        l = np.array(summ[f"{'|'.join(map(str, ch['lda_td']))}|{t}|new"])
        eb = np.mean(summ[f"{'|'.join(map(str, ch['esn']))}|{t}|base"]) * 100
        lb = np.mean(summ[f"{'|'.join(map(str, ch['lda_td']))}|{t}|base"]) * 100
        L.append(f"    t={t:.0f}s new: reservoir {e.mean() * 100:5.1f}  LDA-TD {l.mean() * 100:5.1f}  diff {np.mean(e - l) * 100:+.1f}, "
                 f"reservoir better {int((e > l).sum())}/{len(e)}, p = {wilcoxon(e, l).pvalue:.2g}   (base: {eb:.1f} / {lb:.1f})")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"shortdemo_{mode}.txt"), "w").write(txt + "\n")
    json.dump(summ, open(os.path.join(OUT, f"shortdemo_{mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
