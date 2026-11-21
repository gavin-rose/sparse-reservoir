#!/usr/bin/env python3
"""
DELTA with common-average referencing for every family (protocol in protocols/emg.md).
Choices on day 2; days 3-6 scored once.
    uvx --with numpy --with scipy --with h5py python scripts/delta_car.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import delta_explore as D  # noqa: E402
import emg_amputee as A  # noqa: E402
import emg_gestures as E  # noqa: E402

SCENS = D.TUNE + D.TEST
ESN_CFG = dict(N=2000, leak=1.0, leak_min=1.0 / 30, inp=0.5)


def win_sum(ind, dec, wn):
    c = np.concatenate([np.zeros((1, ind.shape[1])), np.cumsum(ind, 0)], 0)
    return (c[dec] - c[np.maximum(dec - wn, 0)]) / 1.0


def td(x, dec, wn, thr):
    d = np.diff(x, axis=0, prepend=x[:1])
    zc = np.r_[((x[:-1] * x[1:] < 0) & (np.abs(x[:-1] - x[1:]) >= thr)).astype(np.float32), np.zeros((1, x.shape[1]), np.float32)]
    dl, dr = x[1:-1] - x[:-2], x[1:-1] - x[2:]
    ssc = np.r_[np.zeros((1, x.shape[1])), (dl * dr >= thr ** 2), np.zeros((1, x.shape[1]))]
    return np.concatenate([win_sum(np.abs(x), dec, wn) / wn, win_sum(np.abs(d), dec, wn), win_sum(zc, dec, wn), win_sum(ssc, dec, wn)], 1)


def ar(x, dec, wn, order=4):
    lags = [win_sum(np.r_[np.zeros((k, x.shape[1])), x[k:] * x[:len(x) - k]], dec, wn) for k in range(order + 1)]
    rr = np.stack(lags, -1)
    R = np.empty(rr.shape[:-1] + (order, order))
    for i in range(order):
        for j in range(order):
            R[..., i, j] = rr[..., abs(i - j)]
    R += 1e-9 * np.eye(order)
    return np.linalg.solve(R, rr[..., 1:, None])[..., 0].reshape(len(dec), -1)


def run(p):
    ds = D.DeltaCAR()
    S, ncls = A.build(ds, p)
    out = {}
    m0 = S[0]
    tr = A.sel(S, 0, {1, 2})
    rd = tr[m0["y"][tr] == 0]
    rs = np.concatenate([np.arange(t - m0["WN"], t) for t in m0["dec"][rd]])
    rms = np.sqrt((m0["x"][rs].astype(np.float64) ** 2).mean(0)) + 1e-12
    fs = ds.fs
    for wms in (100, 200, 300):
        wn = fs * wms // 1000
        ARf = {k: ar(v["x"].astype(np.float64), v["dec"], wn) for k, v in S.items()}
        for c in (0.25, 0.5, 1.0):
            T = {k: td(v["x"].astype(np.float64), v["dec"], wn, c * rms) for k, v in S.items()}
            out[("lda_td", f"w{wms}c{c}")] = A.lda_family(S, T, ncls, SCENS)
            out[("lda_tdar", f"w{wms}c{c}")] = A.lda_family(S, {k: np.c_[T[k], ARf[k]] for k in S}, ncls, SCENS)
    # paper baselines (RMS 200 ms, per-day min-max on update repetitions)
    R = {}
    for k, v in S.items():
        f = A.rms(v["x"], v["dec"], v["WN"])
        ci = A.sel(S, k, {1, 2})
        lo, hi = f[ci].min(0), f[ci].max(0)
        R[k] = (f - lo) / (hi - lo + 1e-12)
    lams = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
    out[("irlsc", "0")] = A.ridge_family(S, {k: np.c_[np.ones(len(r)), r] for k, r in R.items()}, ncls, SCENS, [("pool", 1)], lams)
    rng = np.random.default_rng(7)
    for gam in (5e-4, 5e-3, 5e-2, 0.5, 5.0, 50.0):
        Wr = rng.normal(0, np.sqrt(2 * gam), (R[0].shape[1], 500))
        br = rng.uniform(0, 2 * np.pi, 500)
        out[("irfrlsc", str(gam))] = A.ridge_family(S, {k: np.c_[np.ones(len(r)), np.sqrt(2 / 500) * np.cos(r @ Wr + br)] for k, r in R.items()},
                                                   ncls, SCENS, [("pool", 1)], lams)
    # reservoir at its CAR structure
    U = {k: A.frames(v["x"], v["FR"]) for k, v in S.items()}
    keys = sorted(U)
    nin = U[0].shape[1]
    frs = [(S[k]["dec"] // S[k]["FR"]) - 1 for k in keys]
    Un = {}
    for k in keys:
        ci = A.sel(S, k, {1, 2})
        fr = (S[k]["dec"][ci] // S[k]["FR"]) - 1
        Un[k] = ((U[k] - U[k][fr].mean(0)) / (U[k][fr].std(0) + 1e-9)).astype(np.float32)
    cfg = ESN_CFG
    esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), 0.5)
    X = dict(zip(keys, A.esn_run(esn, [Un[k] for k in keys], frs)))
    Z = {k: np.c_[np.ones(len(fr)), Un[k][fr], X[k]] for k, fr in zip(keys, frs)}
    out[("esn", "car2000")] = A.ridge_family(S, Z, ncls, SCENS, [("pool", 1), ("pool", 3)], (1e-2, 1e-1))
    return p, out


def main():
    subs = A.DELTA.subjects
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "4"))) as ex:
        res = dict(ex.map(run, subs))
    fams = ["esn", "lda_td", "lda_tdar", "irfrlsc", "irlsc"]
    rows = {}
    for fam in fams:
        cands = []
        for (f, var), r in res[subs[0]].items():
            if f != fam:
                continue
            for key in r:
                if key[0] == "D2":
                    cands.append((np.mean([res[p][(f, var)][key] for p in subs]), var, key[1:]))
        sc, var, rest = max(cands, key=lambda t: t[0])
        test = np.array([np.mean([res[p][(fam, var)][(d,) + rest] for d in ("D3", "D4", "D5", "D6")]) for p in subs])
        rows[fam] = dict(day2=sc, test=test.tolist(), setting=f"{var} {rest}")
    from scipy.stats import wilcoxon
    e = np.array(rows["esn"]["test"])
    print("DELTA, CAR for every model (choice on day 2; days 3-6, 7 subjects; P07 = limb difference)")
    for fam in fams:
        t = np.array(rows[fam]["test"])
        line = f"  {fam:<9} day2 {rows[fam]['day2']*100:5.1f}  days3-6 {t.mean()*100:5.2f}  error {100 - t.mean()*100:4.2f}%  P07 {t[6]*100:5.1f}"
        if fam != "esn":
            d = e - t
            line += f"   reservoir {d.mean()*100:+.2f} pp, better {int((d > 0).sum())}/7, p={wilcoxon(e, t).pvalue:.2g}, error ratio {(1 - e.mean()) / (1 - t.mean()):.2f}"
        print(line + f"   [{rows[fam]['setting']}]")
    print("per subject:", {f: np.round(np.array(rows[f]['test']) * 100, 1).tolist() for f in fams})
    json.dump(rows, open("results/emg-amp/delta-car.json", "w"), indent=1)


if __name__ == "__main__":
    main()
