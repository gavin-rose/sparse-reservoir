#!/usr/bin/env python3
"""
Rejection of held-out movements in amputees (protocol: protocols/rejection.md, "Rejection in amputees").
DB3 scenario W, TMR scenario T0 (pre and post); paper's locked settings; AUROC over movement decisions.

    cd <repo root>
    WORKERS=3 uvx --with numpy --with scipy python -I scripts/amp_open.py db3|tmr
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import rankdata, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
import emg_amputee as A  # noqa: E402

E = A.E
OUT = os.path.join(ROOT, "results", "emg-amp", "open")
os.makedirs(OUT, exist_ok=True)
SPLITS = 3
FRAC = 2 / 3


def auroc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tl(v):
    return tuple(tl(u) for u in v) if isinstance(v, list) else v


def scen_list(dsname):
    """(name, train (sess, reps), test (sess, reps)); normalization always from the pipeline's first training set"""
    if dsname == "db3":
        return [("W", (0, {1, 3, 4, 6}), (0, {2, 5}))], (0, {1, 3, 4, 6})
    return [("T0pre", (0, set(range(1, 7))), (0, {7, 8})), ("T0post", (1, set(range(1, 7))), (1, {7, 8}))], (0, set(range(1, 9)))


def subject(args):
    dsname, p = args
    t0 = time.time()
    ds = A.DATASETS[dsname]()
    S, ncls = A.build(ds, p)
    ch = json.load(open(os.path.join(ROOT, "results", "emg-amp", f"{dsname}-choice.json")))
    g = "W" if dsname == "db3" else "T0"
    enorm, elam, erc, eK = tl(ch[f"{g}|esn"])
    c_td, (gam, lnorm), lrc, lK = tl(ch[f"{g}|lda_td"])
    assert enorm == "day1" and lnorm == "day1" and erc == ("none",) and lrc == ("none",)
    scens, first = scen_list(dsname)
    # ---- features exactly as the pipeline builds them
    tr0 = A.sel(S, *first)
    m0 = S[first[0]]
    rest_dec = tr0[m0["y"][tr0] == 0]
    rest_samples = np.concatenate([np.arange(t - m0["WN"], t) for t in m0["dec"][rest_dec]])
    rmsr = np.sqrt((m0["x"][rest_samples].astype(np.float64) ** 2).mean(0)) + 1e-12
    TD = {k: A.td(v["x"].astype(np.float64), v["dec"], v["WN"], c_td * rmsr) for k, v in S.items()}
    U = {k: A.frames(v["x"], v["FR"]) for k, v in S.items()}
    nin = next(iter(U.values())).shape[1]
    cfg = A.LOCK["cfg"]
    esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
    Utr = U[first[0]][(m0["dec"][tr0] // m0["FR"]) - 1]
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
    Un = {k: ((u - mu) / sd).astype(np.float32) for k, u in U.items()}
    keys = sorted(Un)
    frs = [(S[k]["dec"] // S[k]["FR"]) - 1 for k in keys]
    X = dict(zip(keys, A.esn_run(esn, [Un[k] for k in keys], frs)))
    Z = {k: np.c_[np.ones(len(fr)), Un[k][fr], X[k]].astype(np.float64) for k, fr in zip(keys, frs)}
    out = {"check_esn": [], "check_lda": [], "esn": [], "lda_td": [], "n_mov": None}
    for name, (ss, sr), (ts, trs) in scens:
        tri, tsi = A.sel(S, ss, sr), A.sel(S, ts, trs)
        ya, yt = S[ss]["y"][tri], S[ts]["y"][tsi]
        Za = Z[ss][tri]
        unit = np.trace(Za.T @ Za) / Za.shape[1]
        Xa = TD[ss][tri]
        fm, fs = Xa.mean(0), Xa.std(0) + 1e-9
        Fa, Ft = (Xa - fm) / fs, (TD[ts] - fm) / fs
        # code check: all classes known
        W = np.linalg.solve(Za.T @ Za + elam * unit * np.eye(Za.shape[1]), Za.T @ A.onehot(ya, ncls))
        out["check_esn"].append(A.acc_of(Z[ts] @ W, S, ts, tsi, eK))
        m = E.LDA(*A.lda_stats(Fa, ya, ncls), gam)
        out["check_lda"].append(A.acc_of(m.scores(Ft), S, ts, tsi, lK))
        # open set
        movs = np.array(sorted(set(np.unique(ya)) - {0}))
        out["n_mov"] = len(movs)
        ae, al = [], []
        for si in range(SPLITS):
            perm = np.random.default_rng(9000 + 31 * p + si).permutation(movs)
            kn = np.sort(perm[:int(round(FRAC * len(movs)))])
            base = np.r_[0, kn]
            keep = np.isin(ya, base)
            Zk, yk = Za[keep], ya[keep]
            Wk = np.linalg.solve(Zk.T @ Zk + elam * (np.trace(Zk.T @ Zk) / Zk.shape[1]) * np.eye(Zk.shape[1]), Zk.T @ A.onehot(yk, ncls))[:, base]
            O = Zk @ Wk
            yi = np.searchsorted(base, yk)
            k = len(base)
            muO = np.stack([O[yi == i].mean(0) for i in range(k)])
            R = O - muO[yi]
            SO = R.T @ R / len(R)
            SOi = np.linalg.inv(0.99 * SO + 0.01 * np.trace(SO) / k * np.eye(k))
            D = (Z[ts][tsi] @ Wk)[:, None, :] - muO[None]
            de = np.einsum("nci,ij,ncj->nc", D, SOi, D).min(1)
            # LDA-TD (normalization from the known-class training windows)
            Xk = TD[ss][tri][keep]
            km, ks = Xk.mean(0), Xk.std(0) + 1e-9
            Fk, Fti = (Xk - km) / ks, (TD[ts][tsi] - km) / ks
            muL, SL = A.lda_stats(Fk, yk, ncls)
            muL = muL[base]
            d_ = SL.shape[0]
            Si = np.linalg.inv((1 - gam) * SL + gam * np.trace(SL) / d_ * np.eye(d_))
            DL = Fti[:, None, :] - muL[None]
            dl = np.einsum("nci,ij,ncj->nc", DL, Si, DL).min(1)
            isk, isu = np.isin(yt, kn), (yt > 0) & ~np.isin(yt, base)
            ae.append(auroc(-de[isk], -de[isu]))
            al.append(auroc(-dl[isk], -dl[isu]))
        out["esn"].append(float(np.mean(ae)))
        out["lda_td"].append(float(np.mean(al)))
    print(f"  {dsname} subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in out.items()}


def main():
    dsname = sys.argv[1]
    ds = A.DATASETS[dsname]()
    subs = ds.subjects
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = dict(ex.map(subject, [(dsname, p) for p in subs]))
    st = json.load(open(os.path.join(ROOT, "results", "emg-amp", f"{dsname}-test-results.json")))
    g = "W" if dsname == "db3" else "T0"
    ce = np.mean([R[s]["check_esn"] for s in subs]) - np.mean(st[f"{g}|esn"])
    cl = np.mean([R[s]["check_lda"] for s in subs]) - np.mean(st[f"{g}|lda_td"])
    e = np.array([R[s]["esn"] for s in subs])
    l = np.array([R[s]["lda_td"] for s in subs])
    d = e - l
    need = 9 if len(subs) == 11 else len(subs)
    p_ = wilcoxon(e, l).pvalue
    v = "RESERVOIR BETTER" if d.mean() >= 0.02 and (d > 0).sum() >= need and p_ < 0.05 else \
        "LDA-TD BETTER" if -d.mean() >= 0.02 and (d < 0).sum() >= need and p_ < 0.05 else "MATCH"
    L = [f"amputee rejection, {dsname} ({len(subs)} subjects, {time.time() - t0:.0f} s); movements per subject {R[subs[0]]['n_mov']}, "
         f"{round(FRAC * R[subs[0]]['n_mov'])} known",
         f"  code check (ungated accuracy, all classes) minus stored: reservoir {ce * 100:+.2f} pts, LDA-TD {cl * 100:+.2f} pts"
         + ("  OK" if abs(ce) <= 0.001 and abs(cl) <= 0.001 else "  MISMATCH, STOP"),
         f"  held-out movement AUROC: reservoir {e.mean():.3f}  LDA-TD {l.mean():.3f}  diff {d.mean():+.3f}, "
         f"reservoir better {int((d > 0).sum())}/{len(d)}, Wilcoxon p = {p_:.2g} -> {v}",
         "  per subject (reservoir / LDA-TD): " + "  ".join(f"{s}: {R[s]['esn']:.3f}/{R[s]['lda_td']:.3f}" for s in subs)]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"{dsname}.txt"), "w").write(txt + "\n")
    json.dump({"subjects": subs, "esn": e.tolist(), "lda_td": l.tolist(), "check": [ce, cl]}, open(os.path.join(OUT, f"{dsname}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
