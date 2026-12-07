#!/usr/bin/env python3
"""
Breakdown of a finished EMG test with its locked settings (no tuning, no new choices):
overall / active-only / balanced accuracy, rest false-activation, missed movements, per-class recall.

    uvx --with numpy --with scipy --with h5py python scripts/emg_breakdown.py db3s
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import emg_amputee as A  # noqa: E402
import emg_gestures as E  # noqa: E402


def preds(args):
    dsname, p = args
    ds = A.DATASETS[dsname]()
    choice = json.load(open(f"{A.OUT}/{dsname}-choice.json"))
    S, ncls = A.build(ds, p)
    name, trn, cal, tst = A.scenarios(ds, "test")[0]
    assert cal is None
    ts, reps = tst
    idx = A.sel(S, ts, reps)
    tri = np.concatenate([A.sel(S, s, r) for s, r in trn])
    y_tr = np.concatenate([S[s]["y"][A.sel(S, s, r)] for s, r in trn])
    out = {"y": S[ts]["y"][idx]}
    # LDA families (same feature code and threshold as emg_amputee.subject)
    first = A.scenarios(ds, "test")[-1][1][0]
    tr0 = A.sel(S, *first)
    m0 = S[first[0]]
    rest_dec = tr0[m0["y"][tr0] == 0]
    rest_samples = np.concatenate([np.arange(t - m0["WN"], t) for t in m0["dec"][rest_dec]])
    rmsr = np.sqrt((m0["x"][rest_samples].astype(np.float64) ** 2).mean(0)) + 1e-12
    v = S[ts]
    for fam in ("lda_td", "lda_tdar"):
        c, (g, norm), rc, K = choice[f"W|{fam}"]
        F = A.td(v["x"].astype(np.float64), v["dec"], v["WN"], c * rmsr)
        if fam == "lda_tdar":
            F = np.c_[F, A.ar(v["x"].astype(np.float64), v["dec"], v["WN"])]
        Xa = F[tri]
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
        mu0, S0 = A.lda_stats((Xa - mu) / sd, y_tr, ncls)
        sc = E.LDA(mu0, S0, g).scores((F - mu) / sd)
        out[fam] = A.vote_seq(sc.argmax(1), K)[idx]
    # reservoir (locked structure, day-1 normalization, ridge from the choice)
    norm, lam, rc, K = choice["W|esn"]
    U = A.frames(v["x"], v["FR"])
    nin = U.shape[1]
    cfg = A.LOCK["cfg"]
    esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
    fr_all = (v["dec"] // v["FR"]) - 1
    Utr = U[fr_all[tri]]
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
    Un = ((U - mu) / sd).astype(np.float32)
    X = A.esn_run(esn, [Un], [fr_all])[0]
    Z = np.c_[np.ones(len(fr_all)), Un[fr_all], X].astype(np.float64)
    Za = Z[tri]
    G = Za.T @ Za
    W = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Za.T @ A.onehot(y_tr, ncls))
    out["esn"] = A.vote_seq((Z @ W).argmax(1), K)[idx]
    out["ncls"] = ncls
    return p, out


def main():
    dsname = sys.argv[1]
    ds = A.DATASETS[dsname]()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "4"))) as ex:
        res = dict(ex.map(preds, [(dsname, p) for p in ds.subjects]))
    prev = json.load(open(f"{A.OUT}/{dsname}-test-results.json"))
    fams = ("esn", "lda_td", "lda_tdar")
    print("reproduction check (overall accuracy vs the test run):")
    for f in fams:
        mine = [np.mean(res[p][f] == res[p]["y"]) for p in ds.subjects]
        print(f"  {f:<9} max |diff| = {np.max(np.abs(np.array(mine) - np.array(prev[f'W|{f}']))) * 100:.3f} pp")
    rows = {f: {k: [] for k in ("overall", "active", "balanced", "rest_false_move", "missed_move", "wrong_movement")} for f in fams}
    ncls = res[ds.subjects[0]]["ncls"]
    percls = {f: np.zeros((len(ds.subjects), ncls)) * np.nan for f in fams}
    for i, p in enumerate(ds.subjects):
        y = res[p]["y"]
        act, rest = y != 0, y == 0
        for f in fams:
            q = res[p][f]
            rows[f]["overall"].append(np.mean(q == y))
            rows[f]["active"].append(np.mean(q[act] == y[act]))
            rec = [np.mean(q[y == c] == c) for c in range(ncls) if np.any(y == c)]
            rows[f]["balanced"].append(np.mean(rec))
            rows[f]["rest_false_move"].append(np.mean(q[rest] != 0))
            rows[f]["missed_move"].append(np.mean(q[act] == 0))
            rows[f]["wrong_movement"].append(np.mean((q[act] != 0) & (q[act] != y[act])))
            for c in range(ncls):
                if np.any(y == c):
                    percls[f][i, c] = np.mean(q[y == c] == c)
    from scipy.stats import wilcoxon
    print(f"\n{dsname}: test repetitions, {len(ds.subjects)} subjects (mean %; rest is {np.mean([np.mean(res[p]['y'] == 0) for p in ds.subjects])*100:.0f}% of decisions)")
    print(f"{'metric':<38}" + "".join(f"{f:>11}" for f in fams) + "   ESN vs LDA-TD")
    labels = {"overall": "overall accuracy", "active": "accuracy on movements only", "balanced": "balanced accuracy (mean per-class)",
              "rest_false_move": "rest decoded as a movement (lower better)", "missed_move": "movement decoded as rest (lower better)",
              "wrong_movement": "movement decoded as another movement"}
    for k, lab in labels.items():
        e, l = np.array(rows["esn"][k]), np.array(rows["lda_td"][k])
        better = np.sum(e > l) if k in ("overall", "active", "balanced") else np.sum(e < l)
        print(f"{lab:<38}" + "".join(f"{np.mean(rows[f][k])*100:11.1f}" for f in fams) +
              f"   {np.mean(e - l)*100:+.1f} pp, ESN better {better}/{len(e)}, p={wilcoxon(e, l).pvalue:.2g}")
    d = np.nanmean(percls["esn"], 0) - np.nanmean(percls["lda_td"], 0)
    print(f"\nper class (mean recall over subjects): ESN better on {int(np.sum(d[1:] > 0))} of {ncls - 1} movements; "
          f"rest {np.nanmean(percls['esn'][:, 0])*100:.1f} vs {np.nanmean(percls['lda_td'][:, 0])*100:.1f}")
    order = np.argsort(d[1:]) + 1
    print("  largest ESN gains:", [(int(c), round(float(d[c]) * 100, 1)) for c in order[::-1][:5]])
    print("  largest ESN losses:", [(int(c), round(float(d[c]) * 100, 1)) for c in order[:5]])
    json.dump({"rows": {f: {k: list(map(float, v)) for k, v in r.items()} for f, r in rows.items()},
               "per_class_esn": np.nanmean(percls["esn"], 0).tolist(), "per_class_lda_td": np.nanmean(percls["lda_td"], 0).tolist()},
              open(f"{A.OUT}/{dsname}-breakdown.json", "w"), indent=1)


if __name__ == "__main__":
    main()
