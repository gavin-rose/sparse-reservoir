#!/usr/bin/env python3
"""
GRABMyo gesture decoding in continuous-stream mode (protocol amendment in protocols/emg.md).

Each evaluation set is one stream: its trials joined in a fixed random order, with no state reset
between trials, so a model with long memory pays for the lag after every gesture switch. Majority
votes also run causally across trial boundaries. Decision positions are the same as in
emg_gestures.py (from 244 ms into each trial).

    uvx --with numpy --with scipy python scripts/emg_stream.py tune
    uvx --with numpy --with scipy python scripts/emg_stream.py test
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import emg_gestures as E  # noqa: E402

NG, NT, NDEC, NCH = E.NG, E.NT, E.NDEC, E.NCH
# memory now costs lag at gesture switches, so faster time constants are back in the grid
E.ESN_GRID = [dict(N=1000, leak=lk, leak_min=lk / lm, inp=i, sr=0.5) for lk in (0.1, 0.3, 1.0) for lm in (1, 30) for i in (1.0, 3.0)]
E.ESN_VARIANTS = [("mavwl", "day1"), ("mavwl", "calib")]
OUT = E.OUT
STREAMS = {"d0_t0-4": (0, range(0, 5)), "d0_t5-6": (0, range(5, 7)), "d0_all": (0, range(7))}
for d in (1, 2):
    STREAMS[f"d{d}_t0"] = (d, range(0, 1))
    STREAMS[f"d{d}_t1-6"] = (d, range(1, 7))
SPLITS = [("S0", "d0_t0-4", None, "d0_t5-6")]
for d in (1, 2):
    SPLITS.append((f"S1d{d+1}", "d0_all", None, f"d{d}_t1-6"))
    SPLITS.append((f"S2d{d+1}", "d0_all", f"d{d}_t0", f"d{d}_t1-6"))


def order(p, name, n):
    """fixed random trial order of a stream (same for every model)"""
    seed = (p * 1000 + sum(map(ord, name))) % (2 ** 32)
    return np.random.default_rng(seed).permutation(n)


def trials_of(name):
    d, tr = STREAMS[name]
    tr = list(tr)
    y = np.repeat(np.arange(NG), len(tr))
    return d, tr, y


def take(F, name):
    """F (3, 17, 7, NDEC, f) -> (n, NDEC, f), y; trials in canonical (gesture, trial) order"""
    d, tr, y = trials_of(name)
    return F[d][:, tr].reshape(NG * len(tr), NDEC, -1), y


def acc_stream(scores, y, K, perm):
    """scores (n, NDEC, NG) in canonical order; the stream visits trials in perm order"""
    p = scores[perm].argmax(-1).reshape(1, -1)
    v = E.vote(p, K).reshape(len(perm), NDEC)
    ys = y[perm]
    ok = v == ys[:, None]
    act = ys != NG - 1
    return float(ok.mean()), float(ok[act].mean())


# ------------------------------------------------------------------ ESN states over streams
def stream_states(esn, U, p):
    """U (3, 17, 7, frames, nin) -> {stream: Z (n, NDEC, F)} with Z = [1, u, x] at decision frames"""
    W, Win, b, a = esn if esn is not None else (None, None, None, None)
    names = list(STREAMS)
    seqs, maps = [], []
    for nm in names:
        d, tr, y = trials_of(nm)
        tri = U[d][:, tr].reshape(NG * len(tr), U.shape[-2], U.shape[-1])
        pm = order(p, nm, len(tri))
        seqs.append(tri[pm].reshape(-1, U.shape[-1]))
        maps.append(pm)
    T = max(len(s) for s in seqs)
    B = len(seqs)
    nin = U.shape[-1]
    Ub = np.zeros((B, T, nin), np.float32)
    for i, s in enumerate(seqs):
        Ub[i, :len(s)] = s
    fr = U.shape[-2]
    dec = E.DEC_T // E.FRAME - 1                                     # decision frames within a trial
    if esn is None:
        X = None
    else:
        N = W.shape[0]
        X = np.zeros((B, T, N), np.float32) if False else None
        want = np.zeros(T, bool)
        for k in range(T // fr):
            want[k * fr + dec] = True
        idx = np.flatnonzero(want)
        Xs = np.zeros((B, len(idx), N), np.float32)
        x = np.zeros((B, N), np.float32)
        UW = Ub @ Win.T
        j = 0
        for t in range(T):
            x = (1 - a) * x + a * np.tanh(x @ W.T + UW[:, t] + b)
            if want[t]:
                Xs[:, j] = x
                j += 1
        pos = {t: i for i, t in enumerate(idx)}
    out = {}
    for i, nm in enumerate(names):
        n = len(maps[i])
        Zs = np.zeros((n, NDEC, 1 + nin + (0 if esn is None else W.shape[0])))
        for k in range(n):                                            # k-th trial in the stream
            frames = k * fr + dec
            Zs[k, :, 0] = 1
            Zs[k, :, 1:1 + nin] = Ub[i, frames]
            if esn is not None:
                Zs[k, :, 1 + nin:] = Xs[i, [pos[f] for f in frames]]
        Z = np.empty_like(Zs)
        Z[maps[i]] = Zs                                               # back to canonical order
        out[nm] = Z
    return out


def run_esn_stream(Zd, p):
    res = {}
    for name, trn, cal, tst in SPLITS:
        Za, ya = E.flat(Zd[trn], trials_of(trn)[2])
        Ya = E.onehot(ya)
        Zt, yt = Zd[tst], trials_of(tst)[2]
        pm = order(p, tst, len(yt))
        Ztf = Zt.reshape(-1, Zt.shape[-1])
        G = Za.T @ Za
        unit = np.trace(G) / G.shape[0]
        recals = E.ESN_RECAL if cal else [("none",)]
        if cal:
            Zc, ycf = E.flat(Zd[cal], trials_of(cal)[2])
            Yc = E.onehot(ycf)
        for lam in E.RIDGE:
            I = lam * unit * np.eye(G.shape[0])
            W0 = np.linalg.solve(G + I, Za.T @ Ya)
            for rc in recals:
                if rc[0] == "none":
                    W = W0
                elif rc[0] == "calib":
                    W = E.ridge_fit(Zc, Yc, lam)
                elif rc[0] == "pool":
                    wc = rc[1] * len(ya) / len(ycf) / 7
                    W = np.linalg.solve(G + wc * Zc.T @ Zc + I, Za.T @ Ya + wc * Zc.T @ Yc)
                elif rc[0] == "bias":
                    W = W0.copy()
                    W[0] += (Yc - Zc @ W0).mean(0)
                else:
                    W = W0 + np.linalg.solve(Zc.T @ Zc + rc[1] * len(Zc) * unit * np.eye(G.shape[0]), Zc.T @ (Yc - Zc @ W0))
                sc = (Ztf @ W).reshape(len(yt), NDEC, NG)
                for K in E.VOTES:
                    res[(name, lam, rc, K)] = acc_stream(sc, yt, K, pm)
    return res


def subject_esn(args):
    p, mode, choice = args
    X = E.load_subject(p)
    if mode == "tune":
        variants, grid = E.ESN_VARIANTS, E.ESN_GRID + [E.ABLATION]
    else:
        variants = sorted({tuple(choice[f]["variant"]) for f in ("esn", "readout_u")} | {(choice["esn"]["variant"][0], "day1")})
        grid = None
    ins = {v: E.esn_inputs(X, *v) for v in variants}
    del X
    out = {}
    combos = [(cfg, v) for cfg in grid for v in variants] if mode == "tune" else \
             [(choice[f]["cfg"], tuple(choice[f]["variant"])) for f in ("esn", "readout_u")] + \
             ([(choice["esn"]["cfg"], (choice["esn"]["variant"][0], "day1"))] if choice["esn"]["variant"][1] == "calib" else [])
    for cfg, v in combos:
        U = ins[v]
        esn = E.make_esn(cfg["N"], U.shape[-1], cfg["leak"], cfg["leak_min"], cfg["inp"], cfg["sr"]) if cfg["N"] else None
        Zd = stream_states(esn, U, p)
        r = run_esn_stream(Zd, p)
        out[json.dumps(dict(cfg, inputs=v[0], norm=v[1]), sort_keys=True)] = r
    # S0/S1 may not use calibration statistics: take them from the day-1-normalized run when present
    for key in list(out):
        c = json.loads(key)
        if c["norm"] == "calib":
            base = json.dumps(dict(c, norm="day1"), sort_keys=True)
            if base in out:
                out[key] = {**{k: v for k, v in out[base].items() if not k[0].startswith("S2")},
                            **{k: v for k, v in out[key].items() if k[0].startswith("S2")}}
            else:
                out[key] = {k: v for k, v in out[key].items() if k[0].startswith("S2")}
    return p, out


def run_lda_stream(F, p):
    res = {}
    for name, trn, cal, tst in SPLITS:
        A, y = take(F, trn)
        Xa, ya = E.flat(A, y)
        mu_, sd_ = Xa.mean(0), Xa.std(0) + 1e-9
        nz = lambda X: (X - mu_) / sd_
        Xa = nz(Xa)
        At_raw, yt = take(F, tst)
        pm = order(p, tst, len(yt))
        mu0, S0 = E.lda_stats(Xa, ya)
        recals = E.LDA_RECAL if cal else [("none",)]
        norms = ("day1", "calib") if cal else ("day1",)
        if cal:
            Ac_raw, yc = take(F, cal)
        for norm in norms:
            if cal:
                if norm == "calib":
                    cf = Ac_raw.reshape(-1, Ac_raw.shape[-1])
                    cmu, csd = cf.mean(0), cf.std(0) + 1e-9
                    f = lambda X: (X - cmu) / csd
                else:
                    f = nz
                At = f(At_raw)
                Xc, ycf = E.flat(f(Ac_raw), yc)
                muc, Sc = E.lda_stats(Xc, ycf)
            else:
                At = nz(At_raw)
            for g in E.LDA_GAMMA:
                for rc in recals:
                    if rc[0] == "none":
                        m = E.LDA(mu0, S0, g)
                    elif rc[0] == "calib":
                        m = E.LDA(muc, Sc, g)
                    elif rc[0] == "pool":
                        w = np.r_[np.ones(len(ya)), np.full(len(ycf), rc[1] * len(ya) / len(ycf) / 7)]
                        m = E.LDA(*E.lda_stats(np.r_[Xa, Xc], np.r_[ya, ycf], w), g)
                    else:
                        bb = rc[1]
                        m = E.LDA((1 - bb) * mu0 + bb * muc, (1 - bb) * S0 + bb * Sc, g)
                    sc = m.scores(At.reshape(-1, At.shape[-1])).reshape(len(yt), NDEC, NG)
                    for K in E.VOTES:
                        res[(name, (g, norm), rc, K)] = acc_stream(sc, yt, K, pm)
    return res


def subject_lda(args):
    p, mode, choice = args
    X = E.load_subject(p)
    rms = np.sqrt((X[0, NG - 1].reshape(-1, NCH) ** 2).mean(0))
    cs = (0.25, 0.5, 1.0) if mode == "tune" else sorted({choice["lda_td"]["c"], choice["lda_tdar"]["c"]})
    AR = E.ar_features(X)
    out = {}
    for c in cs:
        TD = E.td_features(X, (c * rms).astype(np.float32))
        out[("lda_td", c)] = run_lda_stream(TD, p)
        out[("lda_tdar", c)] = run_lda_stream(np.concatenate([TD, AR], -1), p)
    return p, out


def s2(r, k):
    return np.mean([r[("S2d2",) + k][0], r[("S2d3",) + k][0]])


def rows(fam_res, fixed=None):
    keys = {k[1:] for k in fam_res[0] if k[0] == "S2d2"}
    best = fixed if fixed is not None else max(keys, key=lambda k: np.mean([s2(r, k) for r in fam_res]))
    a, rc, K = best
    a0 = (a[0], "day1") if isinstance(a, tuple) else a
    none = (a0, ("none",), K)
    summ = {"S2": [np.mean([r[("S2d2",) + best], r[("S2d3",) + best]], 0) for r in fam_res],
            "S2d2": [r[("S2d2",) + best] for r in fam_res], "S2d3": [r[("S2d3",) + best] for r in fam_res]}
    if ("S0",) + none in fam_res[0]:
        summ["S0"] = [r[("S0",) + none] for r in fam_res]
        summ["S1"] = [np.mean([r[("S1d2",) + none], r[("S1d3",) + none]], 0) for r in fam_res]
    return best, summ


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "tune"
    subs = E.TUNE if mode == "tune" else E.TEST
    choice = json.load(open(f"{OUT}/stream-choice.json")) if mode == "test" else None
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "6"))) as ex:
        lda = dict(ex.map(subject_lda, [(p, mode, choice) for p in subs]))
        print(f"LDA done {time.time()-t0:.0f}s", flush=True)
        esn = dict(ex.map(subject_esn, [(p, mode, choice) for p in subs]))
        print(f"ESN done {time.time()-t0:.0f}s", flush=True)
    report, choices = {}, {}
    for fam in ("lda_td", "lda_tdar"):
        cands = {}
        for c in sorted({k[1] for k in lda[subs[0]] if k[0] == fam}):
            fx = None
            if mode == "test":
                if c != choice[fam]["c"]:
                    continue
                fx = (tuple(choice[fam]["gamma"]), tuple(choice[fam]["recal"]), choice[fam]["K"])
            best, summ = rows([lda[p][(fam, c)] for p in subs], fx)
            cands[c] = (np.mean(summ["S2"], 0)[0], best, summ)
        c = max(cands, key=lambda k: cands[k][0])
        _, best, summ = cands[c]
        choices[fam] = {"c": c, "gamma": list(best[0]), "recal": list(best[1]), "K": best[2]}
        report[fam] = summ
    top = None
    for fam in ("readout_u", "esn"):
        cands = {}
        want = None
        if mode == "test":
            ch = choice[fam]
            want = json.dumps(dict(ch["cfg"], inputs=ch["variant"][0], norm=ch["variant"][1]), sort_keys=True)
        for cfg in esn[subs[0]]:
            if (json.loads(cfg)["N"] == 0) != (fam == "readout_u") or (want and cfg != want):
                continue
            fx = (choice[fam]["ridge"], tuple(choice[fam]["recal"]), choice[fam]["K"]) if mode == "test" else None
            best, summ = rows([esn[p][cfg] for p in subs], fx)
            cands[cfg] = (np.mean(summ["S2"], 0)[0], best, summ)
        cfg = max(cands, key=lambda k: cands[k][0])
        _, best, summ = cands[cfg]
        cj = json.loads(cfg)
        choices[fam] = {"cfg": {k: cj[k] for k in ("N", "leak", "leak_min", "inp", "sr")}, "variant": [cj["inputs"], cj["norm"]],
                        "ridge": best[0], "recal": list(best[1]), "K": best[2]}
        report[fam] = summ
        if fam == "esn":
            top = sorted(cands.items(), key=lambda kv: -kv[1][0])[:6]
    if mode == "tune":
        json.dump(choices, open(f"{OUT}/stream-choice.json", "w"), indent=1)
        print("top ESN configs (tuning, stream S2):")
        for k, v in top:
            print(f"  {v[0]*100:5.1f}%  {k}  {v[1]}")
    json.dump({f: {k: np.array(v).tolist() for k, v in s.items()} for f, s in report.items()} | {"choices": choices},
              open(f"{OUT}/stream-{mode}-results.json", "w"), indent=1)
    print(f"\n{mode} subjects {subs[0]}-{subs[-1]}, continuous streams (accuracy %, mean over subjects; active-only in brackets)")
    print(f"{'model':<10}{'S0 within':>16}{'S1 no recal':>16}{'S2 recal':>16}{'S2 day2':>10}{'S2 day3':>10}")
    for f in ("lda_td", "lda_tdar", "readout_u", "esn"):
        m = {k: np.mean(v, 0) * 100 for k, v in report[f].items()}
        cell = lambda k: f"{m[k][0]:8.1f} ({m[k][1]:4.1f})" if k in m else f"{'n/a':>16}"
        print(f"{f:<10}{cell('S0'):>16}{cell('S1'):>16}{cell('S2'):>16}{m['S2d2'][0]:10.1f}{m['S2d3'][0]:10.1f}")
    print("choices:", json.dumps(choices))
    if mode == "test":
        from scipy.stats import wilcoxon
        e = np.array(report["esn"]["S2"])[:, 0]
        for f in ("lda_td", "lda_tdar"):
            l = np.array(report[f]["S2"])[:, 0]
            print(f"ESN - {f}: {np.mean(e - l)*100:+.2f} pp, ESN better for {np.sum(e > l)}/{len(e)}, Wilcoxon p = {wilcoxon(e, l).pvalue:.2g}")


if __name__ == "__main__":
    main()
