#!/usr/bin/env python3
"""
TMR across surgery with k = 1, 2, 3 recalibration repetitions (protocol in protocols/emg.md).
    uvx --with numpy --with scipy python scripts/tmr_calib.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import delta_car as DC  # noqa: E402
import emg_amputee as A  # noqa: E402
import emg_gestures as E  # noqa: E402

KS = (1, 2, 3)
CFGS = [dict(N=N, leak=lk, leak_min=lk / 30, inp=i) for N in (1000, 2000) for lk in (0.3, 1.0) for i in (0.5, 1.0, 2.0)]


class TMR2(A.TMR):
    name = "tmr2"
    first_reps = {1: {1, 2, 3}}


def scen(k):
    cal = (1, set(range(1, k + 1)))
    return [(f"k{k}tune", [(0, set(range(1, 9)))], cal, (1, {4, 5})), (f"k{k}test", [(0, set(range(1, 9)))], cal, (1, {6, 7, 8}))]


def run(p):
    ds = TMR2()
    S, ncls = A.build(ds, p)
    out = {}
    m0 = S[0]
    tr = A.sel(S, 0, set(range(1, 9)))
    rd = tr[m0["y"][tr] == 0]
    rs = np.concatenate([np.arange(t - m0["WN"], t) for t in m0["dec"][rd]])
    rms = np.sqrt((m0["x"][rs].astype(np.float64) ** 2).mean(0)) + 1e-12
    for k in KS:
        for wms in (100, 200, 300):
            wn = ds.fs * wms // 1000
            ARf = {s: DC.ar(v["x"].astype(np.float64), v["dec"], wn) for s, v in S.items()}
            for c in (0.25, 0.5, 1.0):
                T = {s: DC.td(v["x"].astype(np.float64), v["dec"], wn, c * rms) for s, v in S.items()}
                out[(k, "lda_td", f"w{wms}c{c}")] = A.lda_family(S, T, ncls, scen(k))
                out[(k, "lda_tdar", f"w{wms}c{c}")] = A.lda_family(S, {s: np.c_[T[s], ARf[s]] for s in S}, ncls, scen(k))
    U = {s: A.frames(v["x"], v["FR"]) for s, v in S.items()}
    keys = sorted(U)
    nin = U[0].shape[1]
    frs = [(S[s]["dec"] // S[s]["FR"]) - 1 for s in keys]
    tr_fr = frs[0][A.sel(S, 0, set(range(1, 9)))]
    mu, sd = U[0][tr_fr].mean(0), U[0][tr_fr].std(0) + 1e-9
    norms = {"day1": None, **{f"calib{k}": k for k in KS}}
    for cfg in CFGS:
        esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), 0.5)
        tag = json.dumps(cfg, sort_keys=True)
        for nm, kk in norms.items():
            Un = {0: ((U[0] - mu) / sd).astype(np.float32)}
            if kk is None:
                Un[1] = ((U[1] - mu) / sd).astype(np.float32)
            else:
                ci = A.sel(S, 1, set(range(1, kk + 1)))
                fr = (S[1]["dec"][ci] // S[1]["FR"]) - 1
                Un[1] = ((U[1] - U[1][fr].mean(0)) / (U[1][fr].std(0) + 1e-9)).astype(np.float32)
            X = dict(zip(keys, A.esn_run(esn, [Un[s] for s in keys], frs)))
            Z = {s: np.c_[np.ones(len(fr)), Un[s][fr], X[s]] for s, fr in zip(keys, frs)}
            for k in KS:
                if kk is not None and kk != k:
                    continue                          # rescaling may only use the k calibration repetitions
                out[(k, "esn", f"{tag}|{nm}")] = A.ridge_family(S, Z, ncls, scen(k), A.ESN_RECAL, A.RIDGE)
    return p, out


def main():
    subs = A.TMR.subjects
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "6"))) as ex:
        res = dict(ex.map(run, subs))
    from scipy.stats import wilcoxon
    report = {}
    for k in KS:
        rows = {}
        for fam in ("esn", "lda_td", "lda_tdar"):
            cands = []
            for (kk, f, var), r in res[subs[0]].items():
                if kk != k or f != fam:
                    continue
                for key in r:
                    if key[0] == f"k{k}tune":
                        cands.append((np.mean([res[p][(kk, f, var)][key] for p in subs]), var, key[1:]))
            sc, var, rest = max(cands, key=lambda t: t[0])
            test = np.array([res[p][(k, fam, var)][(f"k{k}test",) + rest] for p in subs])
            rows[fam] = dict(tune=sc, test=test.tolist(), setting=f"{var} {rest}")
        report[k] = rows
        e = np.array(rows["esn"]["test"])
        print(f"\nk = {k} calibration repetition(s){' (primary)' if k == 2 else ''}: test reps 6-8, 6 amputees")
        for fam in ("esn", "lda_td", "lda_tdar"):
            t = np.array(rows[fam]["test"])
            line = f"  {fam:<9} tune {rows[fam]['tune']*100:5.1f}  test {t.mean()*100:5.1f}  {np.round(t*100, 1).tolist()}"
            if fam != "esn":
                d = e - t
                line += f"   reservoir {d.mean()*100:+.2f} pp, better {int((d > 0).sum())}/6, p={wilcoxon(e, t).pvalue:.2g}"
            print(line)
        print("  settings:", {f: rows[f]["setting"] for f in rows})
    json.dump({str(k): v for k, v in report.items()}, open("results/emg-amp/tmr-calib.json", "w"), indent=1)


if __name__ == "__main__":
    main()
