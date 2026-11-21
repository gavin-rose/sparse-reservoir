#!/usr/bin/env python3
"""
DB3 at matched operating points (protocol in protocols/emg.md): one rest threshold per model and subject,
tuned on repetition 3 for balanced accuracy, everything else locked to the db3s choices.

    uvx --with numpy --with scipy --with h5py python scripts/emg_matched.py db3s
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import emg_amputee as A  # noqa: E402
import emg_gestures as E  # noqa: E402

QS = np.arange(1, 100)


def margin(sc):
    return sc[:, 0] - sc[:, 1:].max(1)


def decide(sc, thr):
    mv = sc[:, 1:].argmax(1) + 1
    return np.where(margin(sc) > thr, 0, mv)


def bal(q, y):
    return float(np.mean([np.mean(q[y == c] == c) for c in np.unique(y)]))


def scores_for(S, ts, ncls, train_reps, fam, choice, rmsr, cache):
    """train on train_reps of session ts, return scores for every decision of the session"""
    v = S[ts]
    tri = A.sel(S, ts, train_reps)
    y_tr = v["y"][tri]
    if fam == "esn":
        norm, lam, rc, K = choice["W|esn"]
        if "Z" not in cache:
            U = A.frames(v["x"], v["FR"])
            nin = U.shape[1]
            cfg = A.LOCK["cfg"]
            esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
            fr = (v["dec"] // v["FR"]) - 1
            cache["U"], cache["fr"], cache["esn"] = U, fr, esn
        U, fr = cache["U"], cache["fr"]
        Utr = U[fr[tri]]
        mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
        key = ("Z", tuple(sorted(train_reps)))
        if key not in cache:
            Un = ((U - mu) / sd).astype(np.float32)
            X = A.esn_run(cache["esn"], [Un], [fr])[0]
            cache[key] = np.c_[np.ones(len(fr)), Un[fr], X].astype(np.float64)
        Z = cache[key]
        Za = Z[tri]
        G = Za.T @ Za
        W = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Za.T @ A.onehot(y_tr, ncls))
        return Z @ W, K, tri
    c, (g, norm), rc, K = choice[f"W|{fam}"]
    key = (fam, c)
    if key not in cache:
        F = A.td(v["x"].astype(np.float64), v["dec"], v["WN"], c * rmsr)
        if fam == "lda_tdar":
            F = np.c_[F, A.ar(v["x"].astype(np.float64), v["dec"], v["WN"])]
        cache[key] = F
    F = cache[key]
    Xa = F[tri]
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    mu0, S0 = A.lda_stats((Xa - mu) / sd, y_tr, ncls)
    return E.LDA(mu0, S0, g).scores((F - mu) / sd), K, tri


CAP = 0.10


def choose_q(sc, K, m_tr, val, y, clinical):
    if not clinical:
        return max(QS, key=lambda q: bal(A.vote_seq(decide(sc, np.percentile(m_tr, q)), K)[val], y[val]))
    yv = y[val]
    stats = []
    for q in QS:
        d = A.vote_seq(decide(sc, np.percentile(m_tr, q)), K)[val]
        fm = np.mean(d[yv == 0] != 0)
        act = np.mean(d[yv != 0] == yv[yv != 0])
        stats.append((q, fm, act))
    ok = [t for t in stats if t[1] <= CAP]
    return int(max(ok, key=lambda t: t[2])[0]) if ok else int(min(stats, key=lambda t: t[1])[0])


def run(args):
    dsname, p, clinical = args
    ds = A.DATASETS[dsname]()
    choice = json.load(open(f"{A.OUT}/{dsname}-choice.json"))
    S, ncls = A.build(ds, p)
    ts = 0
    v = S[ts]
    tr0 = A.sel(S, ts, {1, 3, 4, 6})
    rest_dec = tr0[v["y"][tr0] == 0]
    rest_samples = np.concatenate([np.arange(t - v["WN"], t) for t in v["dec"][rest_dec]])
    rmsr = np.sqrt((v["x"][rest_samples].astype(np.float64) ** 2).mean(0)) + 1e-12
    val, test = A.sel(S, ts, {3}), A.sel(S, ts, {2, 5})
    y = v["y"]
    out = {}
    cache = {}
    for fam in ("esn", "lda_td", "lda_tdar"):
        sc, K, tri = scores_for(S, ts, ncls, {1, 4, 6}, fam, choice, rmsr, cache)
        m_tr = margin(sc[tri])
        best = choose_q(sc, K, m_tr, val, y, clinical)
        sc, K, tri = scores_for(S, ts, ncls, {1, 3, 4, 6}, fam, choice, rmsr, cache)
        thr = np.percentile(margin(sc[tri]), best)
        q = A.vote_seq(decide(sc, thr), K)[test]
        q0 = A.vote_seq(sc.argmax(1), K)[test]
        yt = y[test]
        act, rest = yt != 0, yt == 0
        out[fam] = dict(q=int(best), balanced=bal(q, yt), overall=float(np.mean(q == yt)), active=float(np.mean(q[act] == yt[act])),
                        rest_false_move=float(np.mean(q[rest] != 0)), missed_move=float(np.mean(q[act] == 0)),
                        wrong_movement=float(np.mean((q[act] != 0) & (q[act] != yt[act]))),
                        balanced_argmax=bal(q0, yt), overall_argmax=float(np.mean(q0 == yt)))
    return p, out


def main():
    dsname = sys.argv[1]
    clinical = len(sys.argv) > 2 and sys.argv[2] == "clinical"
    ds = A.DATASETS[dsname]()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "4"))) as ex:
        res = dict(ex.map(run, [(dsname, p, clinical) for p in ds.subjects]))
    fams = ("esn", "lda_td", "lda_tdar")
    from scipy.stats import wilcoxon
    print("reproduction check (overall accuracy with plain argmax vs the test run):")
    prev = json.load(open(f"{A.OUT}/{dsname}-test-results.json"))
    for f in fams:
        mine = np.array([res[p][f]["overall_argmax"] for p in ds.subjects])
        print(f"  {f:<9} max |diff| = {np.max(np.abs(mine - np.array(prev[f'W|{f}']))) * 100:.3f} pp")
    print(f"\n{dsname} at matched operating points (rest threshold tuned per subject on repetition 3), mean % over {len(ds.subjects)}:")
    print(f"{'metric':<34}" + "".join(f"{f:>11}" for f in fams))
    for k in ("balanced", "active", "overall", "rest_false_move", "missed_move", "wrong_movement", "balanced_argmax"):
        print(f"{k:<34}" + "".join(f"{np.mean([res[p][f][k] for p in ds.subjects])*100:11.1f}" for f in fams))
    prim = "active" if clinical else "balanced"
    e = np.array([res[p]["esn"][prim] for p in ds.subjects])
    for f in ("lda_td", "lda_tdar"):
        l = np.array([res[p][f][prim] for p in ds.subjects])
        print(f"{prim}: ESN - {f}: {np.mean(e - l)*100:+.2f} pp, ESN better {np.sum(e > l)}/{len(e)}, Wilcoxon p = {wilcoxon(e, l).pvalue:.2g}")
    print(f"per subject {prim} ESN:", np.round(e * 100, 1).tolist())
    print(f"per subject {prim} LDA-TD:", np.round([res[p]['lda_td'][prim] * 100 for p in ds.subjects], 1).tolist())
    print("per subject rest false-activation:", {f: np.round([res[p][f]['rest_false_move'] * 100 for p in ds.subjects], 1).tolist() for f in fams})
    print("chosen percentiles:", {f: [res[p][f]["q"] for p in ds.subjects] for f in fams})
    json.dump(res, open(f"{A.OUT}/{dsname}-{'clinical' if clinical else 'matched'}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
