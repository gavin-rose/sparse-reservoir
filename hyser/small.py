#!/usr/bin/env python3
"""
Smaller reservoirs for on-device learning (protocol: protocols/rejection.md, "Smaller reservoirs").
N in {100, 200, 300, 500, 1000}, 3 reservoir seeds; D2c accuracy, held-out gesture AUROC, free-movement AUROC.
Only the ridge is re-chosen per N (subjects 1-6, per layout).

    CH=16 WORKERS=3 uvx --with numpy --with scipy python -I hyser/small.py dev|test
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
import ctrlrej as C  # noqa: E402

A, E, H, G, F = C.A, C.E, C.H, C.G, C.F
CH, NG = C.CH, C.NG
OUT = os.path.join(H.ROOT, "results", "hyser", f"small_ch{CH}")
NS = (100, 200, 300, 500, 1000)
SEEDS = (42, 43, 44)
LAMS = (0.001, 0.01, 0.1, 1.0)
NORM, LAM0, RC, K = G.tl(G.LOCK["D2c|esn"])
assert NORM == "day1" and RC[0] == "pool"


def fit(Z0, y0, Z1, y1, w1, lam, base):
    """pooled ridge (lambda in units of trace(Z0'Z0)/dim); returns full weights and the distance function"""
    Zs, ys, ws = np.r_[Z0, Z1], np.r_[y0, y1], np.r_[np.ones(len(y0)), np.full(len(y1), w1)]
    G_ = (Zs * ws[:, None]).T @ Zs
    unit = np.trace(Z0.T @ Z0) / Z0.shape[1]
    W = np.linalg.solve(G_ + lam * unit * np.eye(len(G_)), (Zs * ws[:, None]).T @ A.onehot(ys, NG))
    if base is None:
        return W, None
    Wb = W[:, base]
    O = Zs @ Wb
    k = len(base)
    yi = np.searchsorted(base, ys)
    mu = np.stack([np.average(O[yi == i], 0, ws[yi == i]) for i in range(k)])
    R = O - mu[yi]
    SO = (R * ws[:, None]).T @ R / ws.sum()
    SOi = np.linalg.inv(0.99 * SO + 0.01 * np.trace(SO) / k * np.eye(k))

    def dist(Z):
        D = (Z @ Wb)[:, None, :] - mu[None]
        return np.einsum("nci,ij,ncj->nc", D, SOi, D).min(1)
    return W, dist


def subject(args):
    p, mode, lamsel = args
    t0 = time.time()
    # accuracy and held-out gestures on the plain day-2 stream; free movement on the stream with the random-task
    # recordings interleaved (the builder shuffles them in, so its day-2 states differ)
    S, _ = A.build(H.HYSER(), p)
    SR, _ = A.build(C.HYSERR(), p)
    assert np.array_equal(S[0]["x"], SR[0]["x"])
    y0, y1, yR = S[0]["y"], S[1]["y"], SR[1]["y"]
    tr0, cal_all, tst = A.sel(S, 0, {1, 2}), A.sel(S, 1, {1}), A.sel(S, 1, {2})
    calR, tstR = A.sel(SR, 1, {1}), A.sel(SR, 1, {2})
    avail = np.array([c for c in range(NG) if all(np.any(S[k]["y"][A.sel(S, k, {r})] == c) for k, r in ((0, 1), (0, 2), (1, 1), (1, 2)))])
    rnd = np.flatnonzero(SR[1]["valid"] & (SR[1]["rep"] >= F.RTAG))
    fr = {0: (S[0]["dec"] // S[0]["FR"]) - 1, 1: (S[1]["dec"] // S[1]["FR"]) - 1, "R": (SR[1]["dec"] // SR[1]["FR"]) - 1}
    U = {0: A.frames(S[0]["x"], S[0]["FR"]), 1: A.frames(S[1]["x"], S[1]["FR"]), "R": A.frames(SR[1]["x"], SR[1]["FR"])}
    Utr = U[0][fr[0][tr0]]
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
    Un = {k: ((u - mu) / sd).astype(np.float32) for k, u in U.items()}
    keys = (0, 1, "R")
    nin = Un[0].shape[1]
    cfg = A.LOCK["cfg"]
    w_all = A.pool_w(RC[1], len(tr0), [(0, {1, 2})], len(cal_all), (1, {1}))
    trA = tr0[np.isin(y0[tr0], avail)]
    calA = calR[np.isin(yR[calR], avail)]
    knownA = tstR[np.isin(yR[tstR], avail)]
    out = {}
    for N in NS:
        lams = LAMS if mode == "dev" else [lamsel[str(N)]] + ([LAM0] if N == 1000 else [])
        for seed in SEEDS:
            esn = E.make_esn(N, nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"], seed=seed)
            X = dict(zip(keys, A.esn_run(esn, [Un[k] for k in keys], [fr[k] for k in keys])))
            Z = {k: np.c_[np.ones(len(fr[k])), Un[k][fr[k]], X[k]].astype(np.float64) for k in keys}
            for lam in sorted(set(lams)):
                # D2c accuracy: all gestures, day 1 + day-2 calibration repetition, test repetition 2
                W, _ = fit(Z[0][tr0], y0[tr0], Z[1][cal_all], y1[cal_all], w_all, lam, None)
                out.setdefault(("acc", N, lam), []).append(A.acc_of(Z[1] @ W, S, 1, tst, K))
                if mode == "dev":
                    continue
                # held-out gestures
                a = []
                for base, new in G.splits(p, avail):
                    trb = tr0[np.isin(y0[tr0], base)]
                    calb = cal_all[np.isin(y1[cal_all], base)]
                    w1 = A.pool_w(RC[1], len(trb), [(0, {1, 2})], len(calb), (1, {1}))
                    _, dist = fit(Z[0][trb], y0[trb], Z[1][calb], y1[calb], w1, lam, base)
                    kn, un = tst[np.isin(y1[tst], base)], tst[np.isin(y1[tst], new)]
                    a.append(C.auroc(-dist(Z[1][kn]), -dist(Z[1][un])))
                out.setdefault(("heldout", N, lam), []).append(float(np.mean(a)))
                # free movement
                w1 = A.pool_w(RC[1], len(trA), [(0, {1, 2})], len(calA), (1, {1}))
                _, dist = fit(Z[0][trA], y0[trA], Z["R"][calA], yR[calA], w1, lam, avail)
                out.setdefault(("free", N, lam), []).append(C.auroc(-dist(Z["R"][knownA]), -dist(Z["R"][rnd])))
                if seed == 42:
                    out[("seed42", "acc", N, lam)] = [out[("acc", N, lam)][-1]]
                    out[("seed42", "heldout", N, lam)] = [out[("heldout", N, lam)][-1]]
                    out[("seed42", "free", N, lam)] = [out[("free", N, lam)][-1]]
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, {k: float(np.mean(v)) for k, v in out.items()}


def cost(N, nin):
    F_ = 1 + nin + N
    Gm = np.random.default_rng(0).standard_normal((F_, 4 * F_))
    Gm = Gm @ Gm.T
    B = np.random.default_rng(1).standard_normal((F_, NG))
    ts = time.perf_counter()
    for _ in range(3):
        np.linalg.solve(Gm, B)
    return dict(G_kb=F_ * (F_ + 1) / 2 * 4 / 1024, mmac_s=(0.1 * N * N + N * nin) * 100 / 1e6,
                solve_ms=(time.perf_counter() - ts) / 3 * 1000, readout_kb=F_ * NG * 4 / 1024)


def main():
    mode = sys.argv[1]
    subs = H.DEV if mode == "dev" else H.TEST
    os.makedirs(OUT, exist_ok=True)
    lpath = os.path.join(OUT, "ridge_choice.json")
    lamsel = json.load(open(lpath)) if mode == "test" else None
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = dict(ex.map(subject, [(p, mode, lamsel) for p in subs]))
    L = [f"small reservoirs ({mode}), {CH} electrodes, subjects {subs[0]}-{subs[-1]} ({time.time() - t0:.0f} s)"]
    if mode == "dev":
        ch = {}
        for N in NS:
            sc = {lam: np.mean([R[s][("acc", N, lam)] for s in subs]) for lam in LAMS}
            ch[str(N)] = max(sc, key=sc.get)
            L.append(f"  N {N:4d}: " + "  ".join(f"ridge {lam:g} {v * 100:.1f}" for lam, v in sc.items()) + f"  -> {ch[str(N)]:g}")
        json.dump(ch, open(lpath, "w"), indent=1)
    else:
        lock = json.load(open(os.path.join(H.ROOT, "results", "hyser", f"out_ch{CH}", "test.json")))
        gr = json.load(open(os.path.join(H.ROOT, "results", "hyser", f"grow_ch{CH}", "test.json")))
        fr = json.load(open(os.path.join(H.ROOT, "results", "hyser", f"free_ch{CH}", "test.json")))
        ref = {"acc": np.array(lock["D2c|esn"]), "heldout": np.array(gr["open|esn|dist|auroc"]), "free": np.array(fr["esn|auroc"])}
        lda = {"acc": np.array(lock["D2c|lda_td"]), "heldout": np.array(gr["open|lda_td|dist|auroc"]), "free": np.array(fr["lda_td|auroc"])}
        chk = {m: np.mean(np.array([R[s][("seed42", m, 1000, LAM0)] for s in subs]) - ref[m]) for m in ref}
        L.append("  code check (N 1000, seed 42, locked ridge) minus stored: " + "  ".join(f"{m} {v:+.4f}" for m, v in chk.items())
                 + ("  OK" if abs(chk["acc"]) <= 0.002 and abs(chk["heldout"]) <= 0.002 and abs(chk["free"]) <= 0.002 else "  MISMATCH, STOP"))
        summ = {"subjects": subs, "ridge": lamsel, "code_check": chk}
        nin = 2 * {"16": 16, "8": 8, "64": 64}.get(CH, 16)
        big = {m: np.array([R[s][(m, 1000, lamsel["1000"])] for s in subs]) for m in ref}
        for N in NS:
            c = cost(N, nin)
            V = {m: np.array([R[s][(m, N, lamsel[str(N)])] for s in subs]) for m in ref}
            summ[str(N)] = {m: v.tolist() for m, v in V.items()} | {"cost": c}
            L.append(f"  N {N:4d} (ridge {lamsel[str(N)]:g}): acc {V['acc'].mean() * 100:5.1f}  heldout {V['heldout'].mean():.3f}  free {V['free'].mean():.3f}   "
                     f"| G {c['G_kb']:.0f} KB, readout {c['readout_kb']:.0f} KB, {c['mmac_s']:.1f} MMAC/s, solve {c['solve_ms']:.1f} ms")
            for m, sc, mg in (("acc", 100, 2.0), ("heldout", 1, 0.02), ("free", 1, 0.02)):
                for nm, other in (("LDA-TD", lda[m]), ("N1000", big[m])):
                    if nm == "N1000" and N == 1000:
                        continue
                    d = (V[m] - other) * sc
                    p_ = wilcoxon(V[m], other).pvalue
                    v = "BETTER" if d.mean() >= mg and (d > 0).sum() >= 10 and p_ < 0.05 else \
                        "WORSE" if -d.mean() >= mg and (d < 0).sum() >= 10 and p_ < 0.05 else "MATCH"
                    L.append(f"      {m:7s} vs {nm:6s} {d.mean():+.3f}, better {int((d > 0).sum())}/{len(d)}, p = {p_:.2g} -> {v}")
        L.append(f"  (LDA-TD: acc {lda['acc'].mean() * 100:.1f}  heldout {lda['heldout'].mean():.3f}  free {lda['free'].mean():.3f})")
        json.dump(summ, open(os.path.join(OUT, f"{mode}.json"), "w"), indent=1, default=float)
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"{mode}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
