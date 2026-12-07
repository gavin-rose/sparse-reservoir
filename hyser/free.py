#!/usr/bin/env python3
"""
Rejecting free finger movement (Hyser random task, day 2). Protocol: protocols/rejection.md
("Rejecting free finger movement"). Locked D2c models trained on all gestures; nothing tuned.

    CH=16 WORKERS=3 python hyser/free.py dev|test
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import rankdata, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grow as G  # noqa: E402

A, E, H = G.A, G.E, G.H
NG, CH = G.NG, G.CH
RAND = os.path.join(G.H.ROOT, "data", "hyser", "random_dataset")
OUT = os.path.join(G.H.ROOT, "results", "hyser", f"free_ch{CH}")
TH = json.load(open(os.path.join(G.H.ROOT, "results", "threshold", "result2.json")))
CUT = {"esn": TH["esn|ratio|fixed"]["param"], "lda_td": TH["lda_td|ratio|fixed"]["param"]}
RTAG = 100000                                     # rep code of random-task samples: RTAG * recording + sample index

_orig_load = H.HYSER.load


class RepArr(np.ndarray):
    """per-sample rep codes that the stream builder can test for set membership (never a calibration rep)"""
    __hash__ = object.__hash__


def load_with_random(self, s):
    sess, ncls = _orig_load(self, s)
    ref = None
    d = os.path.join(RAND, f"subject{s:02d}_session2")
    for i in range(1, 6):
        x, names = H.read_record(os.path.join(d, f"random_preprocess_sample{i}"))
        if ref is None:
            _, ref = H.read_record(os.path.join(H.DATA, f"subject{s:02d}_session2", "maintenance_preprocess_sample1"))
        assert names == ref, (s, i)
        sess[1].append((x, np.full(len(x), NG), (RTAG * i + np.arange(len(x))).view(RepArr)))
    return sess, ncls


H.HYSER.load = load_with_random


def read_force(base):
    lines = open(base + ".hea").read().splitlines()
    nsig, n = int(lines[0].split()[1]), int(lines[0].split()[3])
    gain, zero = [], []
    for ln in lines[1:1 + nsig]:
        g = ln.split()[2].split("/")[0]
        gain.append(float(g.split("(")[0]))
        zero.append(float(g.split("(")[1].rstrip(")")) if "(" in g else 0.0)
    f = (np.fromfile(base + ".dat", "<i2").reshape(n, nsig) - np.array(zero)) / np.array(gain)
    return np.abs(f).sum(1)


def auroc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(Z0, y0, Z1, y1, w1, lam_unit, f0, f1, wl, g, base):
    """locked reservoir ridge and LDA-TD on all gestures; returns (sorted top-2 distances, predicted class) functions"""
    k = len(base)
    rd = G.Ridge(Z0.shape[1], lam_unit)
    rd.add(Z0, y0, 1.0)
    rd.add(Z1, y1, w1)
    W = rd.solve()[:, base]
    O = np.r_[Z0 @ W, Z1 @ W]
    yy = np.r_[y0, y1]
    ww = np.r_[np.ones(len(y0)), np.full(len(y1), w1)]
    yi = np.searchsorted(base, yy)
    mu = np.stack([np.average(O[yi == i], 0, ww[yi == i]) for i in range(k)])
    R = O - mu[yi]
    SO = (R * ww[:, None]).T @ R / ww.sum()
    SOi = np.linalg.inv(0.99 * SO + 0.01 * np.trace(SO) / k * np.eye(k))

    def de(Z):
        s = Z @ W
        D = s[:, None, :] - mu[None]
        return np.sort(np.einsum("nci,ij,ncj->nc", D, SOi, D), 1)[:, :2], base[s.argmax(1)]
    ld = G.IncLDA(f0.shape[1])
    ld.add(f0, y0, 1.0)
    ld.add(f1, y1, wl)
    m = ld.model(g)

    def dl(F):
        s = m.scores(F)[:, base]
        return np.sort(np.einsum("ni,ij,nj->n", F, m.Si, F)[:, None] - 2 * s, 1)[:, :2], base[s.argmax(1)]
    return de, dl


def subject(p):
    t0 = time.time()
    S, TD, U = G.features(p)
    y0, y1 = S[0]["y"], S[1]["y"]
    tr0 = A.sel(S, 0, {1, 2})
    cal_all = A.sel(S, 1, {1})
    enorm, elam, erc, eK = G.tl(G.LOCK["D2c|esn"])
    c_td, (g, lnorm), lrc, lK = G.tl(G.LOCK["D2c|lda_td"])
    avail = np.array([c for c in range(NG) if all(np.any(S[k]["y"][A.sel(S, k, {r})] == c) for k, r in ((0, 1), (0, 2), (1, 1), (1, 2)))])
    trb = tr0[np.isin(y0[tr0], avail)]
    calb = cal_all[np.isin(y1[cal_all], avail)]
    Z = G.esn_Z(S, U, enorm, calb if enorm == "calib" else None)
    mu_, sd_ = TD[0][trb].mean(0), TD[0][trb].std(0) + 1e-9
    f1 = (TD[1] - TD[1][calb].mean(0)) / (TD[1][calb].std(0) + 1e-9) if lnorm == "calib" else (TD[1] - mu_) / sd_
    f0 = (TD[0] - mu_) / sd_
    trn = [(0, {1, 2})]
    we = A.pool_w(erc[1], len(trb), trn, len(calb), (1, {1}))
    wl = A.pool_w(lrc[1], len(trb), trn, len(calb), (1, {1}))
    Za = Z[0][trb]
    lam_unit = elam * np.trace(Za.T @ Za) / Za.shape[1]
    de, dl = fit(Za, y0[trb], Z[1][calb], y1[calb], we, lam_unit, f0[trb], f1[calb], wl, g, avail)
    m = S[1]
    known = A.sel(S, 1, {2})
    known = known[np.isin(y1[known], avail)]
    rnd = np.flatnonzero(m["valid"] & (m["rep"] >= RTAG))
    assert np.all(y1[rnd] == NG) and len(rnd) > 0
    # active random-task decisions: summed finger force above 20% of that recording's 95th percentile
    rec, smp = m["rep"][rnd] // RTAG, m["rep"][rnd] % RTAG
    active = np.zeros(len(rnd), bool)
    d = os.path.join(RAND, f"subject{p:02d}_session2")
    for i in range(1, 6):
        f = read_force(os.path.join(d, f"random_force_sample{i}"))
        k = rec == i
        idx = np.minimum((smp[k] * 100 / 2048).astype(int), len(f) - 1)
        active[k] = f[idx] > 0.2 * np.percentile(f, 95)
    r = {"n_known": len(known), "n_random": len(rnd), "frac_active": float(active.mean())}
    for fam, fn, F in (("esn", de, Z[1]), ("lda_td", dl, f1)):
        dk, pk = fn(F[known])
        dr, _ = fn(F[rnd])
        rk, rr = dk[:, 0] / dk[:, 1], dr[:, 0] / dr[:, 1]
        acc_k = rk <= CUT[fam]
        r[fam] = dict(auroc=auroc(-dk[:, 0], -dr[:, 0]), auroc_active=auroc(-dk[:, 0], -dr[active, 0]),
                      auroc_ratio=auroc(-rk, -rr), known_acc=float(acc_k.mean()),
                      fire=float(np.mean(rr <= CUT[fam])), fire_active=float(np.mean(rr[active] <= CUT[fam])),
                      acc_acc=float(np.mean(pk[acc_k] == y1[known][acc_k])), known_accuracy=float(np.mean(pk == y1[known])))
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, r


def main():
    mode = sys.argv[1]
    subs = H.DEV if mode == "dev" else H.TEST
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = dict(ex.map(subject, subs))
    L = [f"free finger movement ({mode}), {CH} electrodes, subjects {subs[0]}-{subs[-1]} ({time.time() - t0:.0f} s); "
         f"random-task decisions per subject ~{np.mean([R[s]['n_random'] for s in subs]):.0f}, active {np.mean([R[s]['frac_active'] for s in subs]) * 100:.0f}%"]
    flds = ("auroc", "auroc_active", "auroc_ratio", "known_acc", "fire", "fire_active", "acc_acc", "known_accuracy")
    summ = {"subjects": subs, "cut": CUT}
    for fam in ("esn", "lda_td"):
        for f in flds:
            summ[f"{fam}|{f}"] = [R[s][fam][f] for s in subs]
        v = lambda f: np.mean(summ[f"{fam}|{f}"])
        L.append(f"  {fam:7s} AUROC {v('auroc'):.3f} (active {v('auroc_active'):.3f}, ratio {v('auroc_ratio'):.3f}) | fixed ratio cut: "
                 f"known accepted {v('known_acc') * 100:.1f}%, random fires {v('fire') * 100:.1f}% (active {v('fire_active') * 100:.1f}%), "
                 f"accepted accuracy {v('acc_acc') * 100:.1f}% (all known {v('known_accuracy') * 100:.1f}%)")
    for f, lab in (("auroc", "PRIMARY AUROC"), ("auroc_active", "AUROC active only"), ("fire_active", "active random fire")):
        e, l = np.array(summ[f"esn|{f}"]), np.array(summ[f"lda_td|{f}"])
        better = int((e > l).sum()) if "auroc" in f else int((e < l).sum())
        L.append(f"  {lab}: reservoir - LDA-TD {np.mean(e - l) * (1 if 'auroc' in f else 100):+.3f}, reservoir better for {better}/{len(e)}, "
                 f"Wilcoxon p = {wilcoxon(e, l).pvalue:.2g}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"{mode}.txt"), "w").write(txt + "\n")
    json.dump(summ, open(os.path.join(OUT, f"{mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
